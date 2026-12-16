"""Branch isolation and ordering for SAIL's shared PPU execution path."""

import copy
import json
import shutil
import subprocess
import sys

import pytest
import yaml
from test_ppu_lifecycle import FakeGitHub
from test_ppu_quick import ROOT, auth, ci, context

BRANCHES = ("main", "dev")


def request_event(github, body=None):
    repo = github.pull["base"]["repo"]
    github.comment = {
        "id": 456,
        "user": {"id": 42, "login": "maintainer", "type": "User"},
        "body": body or "/ci " + github.pull["head"]["sha"],
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "issue_url": f"https://api.github.com/repos/{repo['full_name']}/issues/7",
    }
    return {
        "action": "created",
        "repository": repo.copy(),
        "issue": {"number": 7, "pull_request": {"url": "pulls/7"}},
        "comment": copy.deepcopy(github.comment),
    }


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("permission", ["write", "maintain", "admin"])
@pytest.mark.parametrize("url", [True, False])
def test_ci_comment_checks_write_access_and_pins_merge(branch, permission, url):
    github = FakeGitHub()
    github.permission = permission
    github.pull["base"]["ref"] = branch
    ctx = context("issue_comment")
    prefix = f"https://github.com/{ctx['repository']}/commit/" if url else ""
    event = request_event(github, "/ci " + prefix + github.pull["head"]["sha"])
    github.pull["labels"] = [{"name": "Run functional tests"}]
    result = auth.authorize(event, {}, ctx, github)
    assert "collaborators/maintainer/permission" in github.calls
    assert result["allowed"] and not result["manual_pr"] and result["comment_id"] == 456
    assert result["base_ref"] == f"refs/heads/{branch}"
    assert result["target_sha"] == github.pull["merge_commit_sha"]
    assert result["functional_policy"]["functional_scope"] == "L1"
    config = ci.select_config(event, "issue_comment", {"build": False, "unit_test": False})
    assert config["trigger_kind"] == "pr" and config["build"] and config["unit_test"]
    github.pull["draft"] = True
    assert auth.authorize(event, {}, ctx, github)["decision"] == "draft"


@pytest.mark.parametrize("body", [
    "/ci", "/ci HEAD", "/ci " + "a" * 7, "/ci " + "b" * 40, "/ci " + "a" * 41,
    "/ci https://github.com/other/fork/commit/" + "a" * 40,
    "/ci " + "a" * 40 + "\nsecond line", "quoted /ci " + "a" * 40,
    "/ci " + "a" * 40 + " --full", "/ci $(id)", "/ok to test " + "a" * 40,
])
def test_ci_requires_one_exact_current_head(body):
    github = FakeGitHub()
    with pytest.raises(ValueError):
        auth.authorize(request_event(github, body), {}, context("issue_comment"), github)
    assert not github.writes


@pytest.mark.parametrize("change", [
    "read", "triage", "none", "bot", "actor", "issue", "edited", "edited_live",
    "wrong_issue", "fork", "closed", "ref", "workflow", "changed_head", "denied_retry",
])
def test_ci_rejects_untrusted_or_changed_request(change):
    github = FakeGitHub()
    ctx = context("issue_comment")
    event = request_event(github)
    if change in ("read", "triage", "none"):
        github.permission = change
    elif change == "bot":
        event["comment"]["user"]["type"] = "Bot"
    elif change == "actor":
        ctx["actor"] = "other"
    elif change == "issue":
        del event["issue"]["pull_request"]
    elif change == "edited":
        event["action"] = "edited"
    elif change == "edited_live":
        github.comment["updated_at"] = "2026-01-02T00:00:00Z"
    elif change == "wrong_issue":
        github.comment["issue_url"] += "0"
    elif change == "fork":
        github.pull["head"]["repo"]["full_name"] = "other/fork"
    elif change == "closed":
        github.pull["state"] = "closed"
    elif change == "ref":
        ctx["ref"] = "refs/heads/dev"
    elif change == "workflow":
        ctx["workflow_ref"] = ctx["workflow_ref"].replace("cicd-ppu", "other")
    elif change == "changed_head":
        github.pull["head"]["sha"] = "9" * 40
    else:
        ctx.update(run_attempt="2", triggering_actor="reader")
        github.mutate = lambda path: setattr(github, "permission", "read") if "reader" in path else None
    with pytest.raises(ValueError):
        auth.authorize(event, {}, ctx, github)
    assert not github.writes


@pytest.mark.parametrize("event,inputs", [
    ("pull_request_target", {}), ("workflow_run", {}),
    ("workflow_dispatch", {"pr_number": "7"}), ("workflow_dispatch", {"pr_sha": "a" * 40}),
])
def test_cli_rejects_old_pr_entry_points(monkeypatch, event, inputs):
    ctx = context(event)
    for key in ("event_name", "ref", "sha", "repository", "actor", "triggering_actor", "run_id", "run_attempt"):
        monkeypatch.setenv("GITHUB_" + key.upper(), ctx[key])
    for key in ("workflow_ref", "control_sha"):
        monkeypatch.setenv("PPU_" + key.upper(), ctx[key])
    monkeypatch.setenv("PPU_CALLER_SHA", ctx["sha"])
    monkeypatch.setenv("PPU_JOB_WORKFLOW_REF", ctx["workflow_ref"])
    monkeypatch.setenv("PPU_INPUTS", json.dumps(inputs))
    monkeypatch.setattr(sys, "argv", ["ppu_pr_authorize.py", "authorize"])
    with pytest.raises(ValueError, match="PR tests require /ci"):
        auth.main()


def test_ci_rechecks_permission_before_execution(monkeypatch):
    github = FakeGitHub()
    result = auth.authorize(request_event(github), {}, context("issue_comment"), github)
    monkeypatch.setenv("GITHUB_RUN_ID", result["run_id"])
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    github.permission = "read"
    with pytest.raises(ValueError, match="write"):
        auth.resume_authorization(result, github)


@pytest.mark.parametrize("branch", BRANCHES)
def test_manual_dispatch_is_bound_to_its_trusted_workflow(branch):
    ref = f"refs/heads/{branch}"
    result = auth.authorize({}, {}, context(ref=ref), FakeGitHub())
    assert result["allowed"] and result["base_ref"] == ref
    wrong = context(ref=ref)
    wrong["workflow_ref"] = wrong["workflow_ref"].replace("cicd-ppu.yml", "untrusted.yml")
    with pytest.raises(ValueError, match="trusted"):
        auth.authorize({}, {}, wrong, FakeGitHub())
    assert ci.select_config({"ref": ref}, "workflow_dispatch", {})["scope"] == "quick"


@pytest.mark.parametrize("branch", BRANCHES)
def test_pr_guard_reads_the_actual_base_branch(branch, monkeypatch):
    github = FakeGitHub()
    github.pull["base"]["ref"] = branch
    event = {"number": 7, "action": "opened", "pull_request": copy.deepcopy(github.pull)}
    result = auth.authorize(event, {}, context("pull_request_target"), github)
    assert result["allowed"] and result["base_ref"] == f"refs/heads/{branch}"
    assert f"git/ref/heads/{branch}" in github.calls
    assert auth.current_pr(github.pull, result, github.pull["base"]["repo"]["full_name"])
    github.pull["base"]["ref"] = "untrusted"
    assert not auth.current_pr(github.pull, result, github.pull["base"]["repo"]["full_name"])


@pytest.mark.parametrize(
    "ref", ["refs/heads/feature", "refs/heads/davidsophus/unreviewed", "refs/tags/v1"]
)
def test_manual_dispatch_rejects_other_refs(ref):
    with pytest.raises(ValueError):
        auth.authorize({}, {}, context(ref=ref), FakeGitHub())


@pytest.mark.parametrize("workflow,job", [
    ("ppu-execute", "functional-assets"), ("ppu-execute", "build"),
    ("ppu-ut", "test"), ("ppu-ut", "result"),
    ("ppu-functional", "test"), ("ppu-functional", "result"),
])
def test_device_and_result_jobs_use_only_the_trusted_plan(workflow, job):
    path = ROOT / ".github/workflows" / f"{workflow}.yml"
    steps = yaml.safe_load(path.read_text())["jobs"][job]["steps"]
    assert not any(step.get("uses", "").startswith("actions/checkout") for step in steps)
    assert steps[0]["uses"] == "actions/download-artifact@v4"
    assert steps[0]["with"]["name"] == "${{ inputs.artifact_prefix }}ppu-plan"
    assert steps[0]["with"]["path"] == ".ppu-ci"
    scripts = "\n".join(step.get("run", "") for step in steps)
    assert "control/.github/scripts/" not in scripts
    if job in ("test", "build"):
        assert ".ppu-ci/control/ppu_pr_authorize.py guard" in scripts
        assert ".ppu-ci/control/ppu_ci_container.py verify-image" in scripts


def test_combined_functional_job_requires_successful_unit_tests():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ppu-execute.yml").read_text())
    condition = workflow["jobs"]["functional-tests"]["if"]
    assert "test_kind == 'combined' && needs.unit-tests.result == 'success'" in condition
    result = workflow["jobs"]["result"]["steps"][0]["run"]
    assert '[[ "$UT_RESULT" == success && "$UT_ENABLED" == true ]]' in result
    build = yaml.safe_load((ROOT / ".github/workflows/cicd-ppu.yml").read_text())
    assert build["jobs"]["execute"]["concurrency"] == {
        "group": "sail-ppu-hardware",
        "queue": "max",
        "cancel-in-progress": False,
    }


@pytest.mark.parametrize(
    "failure", ["", "functional-assets", "runtime-environment", "unit-tests", "functional-tests"]
)
def test_combined_summary_reports_failure_and_preserves_gate(tmp_path, failure):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ppu-execute.yml").read_text())
    script = workflow["jobs"]["result"]["steps"][0]["run"]
    summary, outputs = tmp_path / "summary", tmp_path / "outputs"
    stages = {
        "configure": "CONFIGURE_RESULT",
        "functional-assets": "ASSETS_RESULT",
        "admit-build": "ADMISSION_RESULT",
        "runtime-environment": "RUNTIME_RESULT",
        "build": "BUILD_RESULT",
        "unit-tests": "UT_RESULT",
        "functional-tests": "FT_RESULT",
    }
    env = {
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(outputs),
        "UT_ENABLED": "true",
        "TEST_KIND": "combined",
        "FUNCTIONAL_SUCCESS": "false" if failure else "true",
        "TARGET_SHA": "a" * 40,
        "CONTROL_SHA": "b" * 40,
        "ARTIFACT_PREFIX": "sync-dev-",
    }
    outcome = "success"
    for stage, key in stages.items():
        env[key] = "failure" if stage == failure else outcome
        if stage == failure:
            outcome = "skipped"
    run = subprocess.run(["bash", "-eo", "pipefail", "-c", script], env=env)
    assert run.returncode == int(bool(failure))
    assert outputs.read_text().splitlines() == [
        f"failed_stage={failure}",
        f"execution_success={str(not failure).lower()}",
    ]
    for stage, key in stages.items():
        assert f"| {stage} | {env[key]} |" in summary.read_text()


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("kind", ["smoke", "combined"])
def test_manual_dispatch_cannot_request_a_test_only_combined_route(branch, kind):
    with pytest.raises(ValueError, match="test_kind must be unit or functional"):
        auth.authorize({}, {"test_kind": kind}, context(ref=f"refs/heads/{branch}"), FakeGitHub())


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("docs/usage.rst", True),
        (".github/workflows/cicd-ppu.yml", True),
        (".github/scripts/tests/test_ppu_ci.py", True),
        (".github/scripts/ppu_ci_run.sh", False),
        (".github/scripts/ppu_functional_runtime.py", False),
        (".github/docker/control-requirements.txt", False),
        ("tests/functional_tests/test_cases/gpt/example/golden_values_dev_m890.json", False),
        ("tests/test_utils/recipes/h100/gpt.yaml", False),
        ("megatron/core/transformer/transformer_config.py", False),
        ("pyproject.toml", False),
    ],
)
def test_cpu_only_filter_preserves_runtime_and_dependency_coverage(filename, expected):
    pull = FakeGitHub().pull
    assert auth.cpu_only(7, pull, lambda _: [{"filename": filename}]) is expected
    if expected:
        renamed = [
            {
                "filename": filename,
                "status": "renamed",
                "previous_filename": "megatron/core/utils.py",
            }
        ]
        assert not auth.cpu_only(7, pull, lambda _: renamed)


def dev_context(ctx, control):
    return dict(
        ctx,
        job_workflow_ref=f"{ctx['repository']}/.github/workflows/cicd-ppu.yml@{auth.DEV_REF}",
        caller_sha=ctx["sha"],
        control_sha=control,
    )


def test_direct_dev_capture_uses_current_dev_control(monkeypatch):
    github = FakeGitHub()
    sha = github.base_ref_sha
    ctx = dev_context(dict(context(ref=auth.DEV_REF), sha=sha), sha)
    inputs = {
        "test_kind": "functional",
        "functional_mode": "regression",
        "functional_capture_ref": "dev",
        "functional_capture_sha": sha,
    }
    result = auth.authorize_dev({}, inputs, ctx, api=github)
    assert result["golden_capture_sha"] == result["control_sha"] == sha
    monkeypatch.setenv("GITHUB_RUN_ID", ctx["run_id"])
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", ctx["run_attempt"])
    assert auth.execution_guard(result, github)
    github.base_ref_sha = "9" * 40
    assert not auth.execution_guard(result, github)


@pytest.mark.parametrize("event_name", ["push", "workflow_dispatch"])
def test_dev_direct_workflow_binds_current_control(event_name):
    github = FakeGitHub()
    ctx = context(event_name, auth.DEV_REF)
    ctx["sha"] = github.base_ref_sha
    ctx = dev_context(ctx, ctx["sha"])
    result = auth.authorize_dev({}, {}, ctx, api=github)
    assert result["allowed"] and result["target_sha"] == result["control_sha"] == ctx["sha"]
    if event_name == "push":
        assert result["test_kind"] == "combined"
        assert result["functional_policy"] == auth.policy.event_policy("push")
    assert auth.execution_guard(result, github)
    github.base_ref_sha = "9" * 40
    assert not auth.execution_guard(result, github)
    with pytest.raises(auth.StaleSnapshot):
        auth.authorize_dev({}, {}, ctx, api=github)


@pytest.mark.parametrize("change", ["caller_sha", "workflow_ref", "job_workflow_ref", "control_sha", "base", "fork"])
def test_dev_receiver_rejects_wrong_source_or_caller(change):
    github = FakeGitHub()
    github.pull["base"]["ref"] = "main" if change == "base" else "dev"
    if change == "fork":
        github.pull["head"]["repo"]["full_name"] = "someone/fork"
    ctx = dev_context(context("issue_comment"), github.base_ref_sha)
    if change in ctx:
        ctx[change] = "f" * 40
    with pytest.raises(ValueError):
        auth.authorize_dev(request_event(github), {}, ctx, api=github)
    assert not github.writes


@pytest.mark.parametrize("change", ["head", "labels", "base", "draft", "none"])
def test_dev_status_is_bound_to_merge_and_current_pr(monkeypatch, change):
    github = FakeGitHub()
    github.pull["base"]["ref"] = "dev"
    ctx = dev_context(context("issue_comment"), github.base_ref_sha)
    monkeypatch.setenv("GITHUB_REPOSITORY", ctx["repository"])
    monkeypatch.setenv("GITHUB_RUN_ID", ctx["run_id"])
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", ctx["run_attempt"])
    event = request_event(github)
    result = auth.authorize_dev(event, {}, ctx, api=github)
    assert result["allowed"] and result["target_sha"] == github.pull["merge_commit_sha"]
    assert result["control_sha"] == result["base_sha"] != ctx["caller_sha"]
    assert result["caller_sha"] == ctx["caller_sha"] and result["comment_id"] == 456
    assert auth.publish_status(result, "pending", result["reason"], github) == "published"
    assert github.writes[0]["context"] == "PPU dev PR Quick"
    assert auth.execution_guard(result, github)
    if change == "head":
        github.pull["head"]["sha"] = "f" * 40
    elif change == "labels":
        github.pull["labels"] = [{"name": "Run tests"}]
    elif change == "base":
        github.base_ref_sha = "f" * 40
    elif change == "draft":
        github.pull["draft"] = True
        draft = auth.authorize_dev(event, {}, ctx, api=github)
        assert draft["decision"] == "draft" and not draft["target_sha"]
        summary = auth.preflight_summary(draft, {})
        assert "| target_sha | `—` |" in summary
        assert f"| caller_sha | `{ctx['caller_sha']}` |" in summary
    else:
        assert auth.publish_status(result, "success", "passed", github) == "published"
        return
    assert not auth.execution_guard(result, github)
    assert auth.publish_status(result, "success", "passed", github) == "stale"
    assert len(github.writes) == 1


def test_dev_sync_uses_published_control_and_rejects_superseded_commit():
    request, caller, api, state = sync_fixture("dev")
    ctx = dev_context(caller, request["target_sha"])
    result = auth.authorize_dev({}, {}, ctx, request, api)
    assert result["event_name"] == "push"
    assert result["target_sha"] == result["control_sha"] != caller["sha"]
    with pytest.raises(ValueError):
        auth.authorize_dev({}, {}, ctx, dict(request, target_branch="main"), api)
    state["head"] = "f" * 40
    assert not auth.execution_guard(result, api)
    with pytest.raises(auth.StaleSnapshot):
        auth.authorize_dev({}, {}, ctx, request, api)


def sync_fixture(branch):
    from test_ppu_quick import BASE_SHA, MERGE_SHA, REPOSITORY

    ref = auth.BRANCH
    ctx = context("workflow_dispatch", ref)
    ctx["workflow_ref"] = f"{REPOSITORY}/.github/workflows/copilot-upstream-sync.yml@{ref}"
    ctx["artifact_prefix"] = f"sync-{branch}-"
    base = BASE_SHA
    upstream = "e" * 40
    source = "dev" if branch == "dev" else f"sync/upstream-main/{upstream}"
    request = dict(
        target_branch=branch,
        source_ref=source,
        base_sha=base,
        upstream_sha=upstream,
        target_sha=MERGE_SHA,
    )
    state = {"head": MERGE_SHA, "base": base}

    def api(path):
        if path == f"git/ref/heads/{source}":
            return {"object": {"sha": state["head"]}}
        if path == f"git/ref/heads/{branch}":
            return {"object": {"sha": state["base"]}}
        if path == f"git/commits/{MERGE_SHA}":
            return {"parents": [{"sha": base}, {"sha": upstream}]}
        raise AssertionError(path)

    return request, ctx, api, state


def test_dev_sync_and_direct_push_plan_the_same_checks(tmp_path, monkeypatch):
    request, caller, api, _ = sync_fixture("dev")
    caller["event_name"] = "schedule"
    published = request["target_sha"]
    direct = dict(context("push", auth.DEV_REF), sha=published)
    plans = []
    for ctx, handoff in ((caller, request), (direct, None)):
        result = auth.authorize_dev({}, {}, dev_context(ctx, published), handoff, api)
        assert result["functional_policy"] == auth.policy.event_policy("push")
        assert result["target_sha"] == result["control_sha"] == published
        directory = tmp_path / ctx["event_name"]
        directory.mkdir()
        (directory / "authorization.json").write_text(json.dumps(result))
        event = directory / "event.json"
        event.write_text(json.dumps({"ref": ctx["ref"]}))
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
        monkeypatch.setenv("GITHUB_EVENT_NAME", ctx["event_name"])
        monkeypatch.setenv("GITHUB_REF", ctx["ref"])
        monkeypatch.setenv("GITHUB_OUTPUT", str(directory / "outputs"))
        inputs = {"sync_request": json.dumps(handoff), "artifact_prefix": "sync-dev-"} if handoff else {}
        monkeypatch.setenv("PPU_INPUTS", json.dumps(inputs))
        monkeypatch.setenv("PPU_DEFAULTS", '{"build":"no","unit_test":"no","repeat":0}')
        monkeypatch.setattr(sys, "argv", ["ppu_ci.py", "configure", "--output", str(directory)])
        ci.main()
        plan = json.loads((directory / "manifest.json").read_text())
        assert plan["config"]["build"] and plan["config"]["unit_test"]
        assert plan["config"]["trigger_kind"] == "push"
        assert plan["config"]["scope"] == "quick" and plan["config"]["threshold_percent"] == 100
        plans.append((plan["config"], plan["unit"]))
    assert plans[0] == plans[1]


def test_sync_invalidation_uses_publication_instead_of_main_caller(tmp_path, monkeypatch):
    request, caller, api, _ = sync_fixture("dev")
    ctx = dev_context(caller, request["target_sha"])
    publication = auth.authorize_dev({}, {}, ctx, request, api)
    (tmp_path / "authorization.json").write_text(json.dumps(publication))
    for key in ("repository", "ref", "sha", "run_id", "run_attempt"):
        monkeypatch.setenv("GITHUB_" + key.upper(), ctx[key])
    github = FakeGitHub()
    github.pull["base"]["ref"] = "dev"
    github.base_ref_sha = request["target_sha"]
    github.statuses = [
        {"context": name, "state": "success", "target_url": auth.run_url("122")}
        for name in ("PPU PR Quick", auth.STATUS_CONTEXT)
    ]
    monkeypatch.setattr(auth, "github_api", github)
    monkeypatch.setattr(
        sys, "argv", ["ppu_pr_authorize.py", "invalidate-base", "--output", str(tmp_path)]
    )
    auth.main()
    assert len(github.writes) == 1
    status = github.writes[0]
    assert status["context"] == "PPU dev PR Quick" and status["state"] == "pending"
    assert status["description"].endswith("base=" + request["target_sha"])
    assert "git/ref/heads/main" not in github.calls
    assert "pulls?state=open&base=dev&per_page=100&page=1" in github.calls
    auth.main()
    assert len(github.writes) == 1


@pytest.mark.parametrize("branch", ["main", "dev"])
@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_sync_handoff_uses_published_commit_and_rechecks_before_execution(branch, event):
    from test_ppu_functional import functional

    request, ctx, api, state = sync_fixture(branch)
    ctx["event_name"] = event
    result = auth.authorize_sync(request, ctx, api)
    assert result["allowed"] and result["target_sha"] == request["target_sha"]
    assert result["test_kind"] == "combined" and result["pr_number"] == 0
    assert result["functional_policy"] == functional.event_policy("push")
    assert auth.execution_guard(result, api)
    state["head"] = "f" * 40
    assert not auth.execution_guard(result, api)
    with pytest.raises(auth.StaleSnapshot):
        auth.authorize_sync(request, ctx, api)


@pytest.mark.parametrize(
    "change",
    [
        "caller",
        "ref",
        "event",
        "prefix",
        "control",
        "destination",
        "parents",
        "extra",
        "branch",
        "base",
    ],
)
def test_sync_handoff_rejects_forged_or_stale_provenance(change):
    request, ctx, api, state = sync_fixture("main")
    if change == "caller":
        ctx["workflow_ref"] = ctx["workflow_ref"].replace("copilot-upstream-sync", "cicd-ppu")
    elif change == "ref":
        ctx["ref"] = "refs/heads/dev"
        ctx["workflow_ref"] = ctx["workflow_ref"].replace("refs/heads/main", ctx["ref"])
    elif change == "event":
        ctx["event_name"] = "pull_request_target"
    elif change == "prefix":
        ctx["artifact_prefix"] = ""
    elif change == "control":
        ctx["control_sha"] = "f" * 40
    elif change == "destination":
        request["source_ref"] = "main"
    elif change == "parents":
        request["base_sha"] = "f" * 40
    elif change == "extra":
        request["override"] = True
    elif change == "branch":
        request["target_branch"] = "release"
    else:
        state["base"] = "f" * 40
    with pytest.raises(ValueError):
        auth.authorize_sync(request, ctx, api)


def test_manual_main_control_can_authorize_a_dev_pr():
    from test_ppu_quick import BASE_SHA, SHA

    github = FakeGitHub()
    github.pull["base"]["ref"] = "dev"
    request = {"pr_number": "7", "pr_sha": SHA, "pr_base_sha": BASE_SHA}
    result = auth.authorize({}, request, context(), github)
    assert result["allowed"] and result["base_ref"] == "refs/heads/dev"
    assert "git/ref/heads/dev" in github.calls


@pytest.mark.parametrize("cards", [1, 2, 4, 8])
@pytest.mark.parametrize("escape", [False, True])
def test_upstream_dev_multimodal_bucket_keeps_its_directory_boundary(
    tmp_path, monkeypatch, escape, cards
):
    recipe = yaml.safe_load((ROOT / ci.RECIPE_PATH).read_text())
    recipe["spec"]["gpus"] = cards
    recipe["products"] = [
        {
            "test_case": ["examples/multimodal_dev/tests/**/*.py"],
            "products": [
                {
                    "environment": ["dev"],
                    "tag": ["latest"],
                    "scope": ["unit-tests"],
                    "n_repeat": [1],
                }
            ],
        }
    ]
    recipe_path = tmp_path / ci.RECIPE_PATH
    recipe_path.parent.mkdir(parents=True)
    recipe_path.write_text(yaml.safe_dump(recipe))
    case = tmp_path / "examples/multimodal_dev/tests/test_example.py"
    case.parent.mkdir(parents=True)
    if escape:
        outside = tmp_path / "not_a_test.py"
        outside.write_text("def test_wrong_directory(): pass\n")
        case.symlink_to(outside)
    else:
        case.write_text("def test_supported_bucket(): pass\n")
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    monkeypatch.setattr(ci, "policy_exclusions", lambda: {})
    config = {"suite_family": "nvidia-dev", "repeat": 1, "timeout": 30}
    if escape:
        with pytest.raises(ValueError, match="escapes"):
            ci.unit_cases(config)
    else:
        cases = ci.unit_cases(config)
        assert len(cases) == 1
        assert next(iter(cases.values()))["cards"] == cards
        assert next(iter(cases.values()))["files"] == [
            "examples/multimodal_dev/tests/test_example.py"
        ]


@pytest.mark.parametrize("cards", [2, 4, 8])
def test_gtp_world_size_matches_upstream_script(tmp_path, monkeypatch, cards):
    recipe = yaml.safe_load((ROOT / ci.RECIPE_PATH).read_text())
    recipe["spec"]["gpus"] = cards
    recipe["products"] = [
        {
            "test_case": ["tests/unit_tests/generalized_tensor_parallel/**/*.py"],
            "products": [
                {
                    "environment": ["dev"],
                    "tag": ["latest"],
                    "scope": ["unit-tests"],
                    "n_repeat": [1],
                }
            ],
        }
    ]
    recipe_path = tmp_path / ci.RECIPE_PATH
    recipe_path.parent.mkdir(parents=True)
    recipe_path.write_text(yaml.safe_dump(recipe))
    case = tmp_path / "tests/unit_tests/generalized_tensor_parallel/test_gtp.py"
    case.parent.mkdir(parents=True)
    case.write_text("def test_world_size(): pass\n")
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    monkeypatch.setattr(ci, "policy_exclusions", lambda: {})
    config = {"suite_family": "nvidia-dev", "repeat": 1, "timeout": 30}
    if cards == 2:
        with pytest.raises(ValueError, match="override requires adaptation"):
            ci.unit_cases(config)
    else:
        assert next(iter(ci.unit_cases(config).values()))["cards"] == 4


@pytest.mark.parametrize(
    "event,inputs",
    [
        ("push", {}),
        ("workflow_dispatch", {}),
        (
            "workflow_dispatch",
            {"test_kind": "functional", "functional_mode": "regression", "functional_scope": "L0"},
        ),
    ],
)
def test_admission_runs_without_the_functional_planner(tmp_path, event, inputs):
    # The admission artifact must work with only its standard-library policy;
    # missing planner/HF/recipe files must not break PR or manual preflight.
    for name in ("ppu_pr_authorize.py", "ppu_policy.py"):
        shutil.copyfile(ROOT / ".github/scripts" / name, tmp_path / name)
    code = """
import json, runpy, sys
module = runpy.run_path(sys.argv[1])
request = json.load(sys.stdin)
def api(path):
    assert path.startswith("collaborators/"), path
    return {"permission": "write"}
result = module["authorize"]({}, request["inputs"], request["context"], api)
print(json.dumps(result))
"""
    run = subprocess.run(
        [sys.executable, "-I", "-c", code, str(tmp_path / "ppu_pr_authorize.py")],
        input=json.dumps({"inputs": inputs, "context": context(event)}),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["allowed"]
