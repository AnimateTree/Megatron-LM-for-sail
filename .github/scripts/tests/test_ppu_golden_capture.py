"""Coverage for branch-local capture and candidate evidence."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from test_ppu_functional import ROOT, functional, metric
from test_ppu_functional_results import envelope, results, training_outputs
from test_ppu_functional_runtime import runtime
from test_ppu_quick import BASE_SHA, CONTROL_SHA, auth, context

DEV_REF = "refs/heads/dev"
CAPTURE = {
    "test_kind": "functional",
    "functional_mode": "regression",
    "functional_scope": "L0",
    "functional_capture_ref": "dev",
    "functional_capture_sha": BASE_SHA,
}


def capture_api(path):
    if path.startswith("collaborators/"):
        return {"permission": "write"}
    branches = {"git/ref/heads/main": CONTROL_SHA, "git/ref/heads/dev": BASE_SHA}
    return {"object": {"sha": branches[path]}}


@pytest.mark.parametrize("branch,sha", [("main", CONTROL_SHA), ("dev", BASE_SHA)])
def test_capture_retry_keeps_the_selected_source(monkeypatch, branch, sha):
    request = {**CAPTURE, "functional_capture_ref": branch, "functional_capture_sha": sha}
    ctx = dict(context(ref=f"refs/heads/{branch}"), sha=sha, control_sha=sha)
    decision = auth.authorize({}, request, ctx, capture_api)
    assert decision["target_sha"] == decision["golden_capture_sha"] == sha
    assert decision["golden_capture_ref"] == branch
    assert decision["control_sha"] == sha
    assert decision["pr_number"] == 0
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert auth.execution_guard(decision, capture_api)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert not auth.execution_guard(decision, capture_api)
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "maintainer")
    resumed = auth.resume_authorization(decision, capture_api)
    assert auth.execution_guard(resumed, capture_api)
    retried = auth.authorize({}, request, {**ctx, "run_attempt": "2"}, capture_api)
    assert retried["target_sha"] == sha and retried["run_attempt"] == 2
    with pytest.raises(ValueError, match="current SHA"):
        auth.authorize({}, {**request, "functional_capture_sha": "d" * 40}, ctx, capture_api)
    assert not auth.execution_guard(resumed, lambda path: {"object": {"sha": "e" * 40}})
    assert not auth.execution_guard(dict(resumed, control_sha="d" * 40), capture_api)


@pytest.mark.parametrize("branch,other", [("main", "dev"), ("dev", "main")])
def test_capture_rejects_cross_branch_workflows(branch, other):
    with pytest.raises(ValueError, match="same branch"):
        auth.authorize(
            {},
            {**CAPTURE, "functional_capture_ref": other},
            context(ref=f"refs/heads/{branch}"),
            capture_api,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"test_kind": "unit"},
        {"pr_number": "7"},
        {"functional_mode": "assets"},
        {"functional_scope": "auto"},
        {"functional_repeat": 2},
        {"functional_capture_sha": "dev"},
        {"functional_capture_sha": "", "functional_capture_ref": "main"},
        {"functional_capture_ref": "none"},
        {"functional_capture_ref": "other"},
    ],
)
def test_capture_rejects_other_admission_routes_and_partial_work(changes):
    ctx = dict(context(ref=DEV_REF), sha=BASE_SHA, control_sha=BASE_SHA)
    with pytest.raises(ValueError):
        auth.authorize({}, {**CAPTURE, **changes}, ctx, capture_api)


def test_first_capture_requires_explicit_active_case(tmp_path):
    ordinary = functional.select_config({"functional_mode": "regression", "functional_scope": "L0"})
    cases = list(functional.catalogue(ROOT, ROOT, ordinary)["functional"].values())
    tokenizer_sources = Path("megatron/core/tokenizers")
    shutil.copytree(ROOT / tokenizer_sources, tmp_path / tokenizer_sources)
    for case in cases:
        for key in ("config_path", "training_script", "recipe_path"):
            relative = Path(case[key])
            (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, tmp_path / relative)
    parser = Path("tests/test_utils/python_scripts/recipe_parser.py")
    (tmp_path / parser).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / parser, tmp_path / parser)
    existing, new = cases[:2]
    golden = existing["golden_path"]
    shutil.copyfile(ROOT / golden, tmp_path / golden)
    batch = functional.catalogue(tmp_path, tmp_path, functional.select_config(CAPTURE))
    assert [row["name"] for row in batch["functional"].values()] == [existing["name"]]
    assert new["name"] in {row["name"] for row in batch["coverage"]["ignored_missing_golden"]}
    request = functional.select_config({**CAPTURE, "functional_cases": new["name"]})
    plan = functional.catalogue(tmp_path, tmp_path, request)
    (row,) = plan["functional"].values()
    assert row["name"] == new["name"]
    assert row["observation"] == "golden_capture"
    assert row["effective_train_iters"] == row["train_iters"]
    assert row["golden_sha256"] is None
    assert not (tmp_path / row["golden_path"]).exists()
    with pytest.raises(ValueError, match="missing from the target"):
        functional.catalogue(tmp_path, ROOT, ordinary)


@pytest.mark.parametrize("bad", ["nan", "legacy", "missing", "short"])
def test_capture_rejects_incomplete_or_non_finite_required_metrics(tmp_path, bad):
    path = tmp_path / "observation.json"
    values = {"lm loss": metric(precision="full"), "num-zeros": metric(precision="full")}
    if bad == "nan":
        values["lm loss"]["values"]["4"] = "nan"
    elif bad == "legacy":
        del values["num-zeros"]["value_precision"]
    elif bad == "missing":
        del values["num-zeros"]
    else:
        values["num-zeros"] = metric(end=3, precision="full")
    path.write_text(json.dumps(values))
    case = {"name": "gpt/example", "metrics": ["lm loss", "num-zeros"], "effective_train_iters": 4}
    with pytest.raises(ValueError, match="Incomplete or non-finite golden capture"):
        results.golden_candidate(path, case)


def test_candidate_artifact_keeps_full_precision_and_reports_missing_cases(tmp_path):
    def case(name, case_id):
        return {
            "name": name,
            "id": case_id,
            "golden_path": f"tests/functional_tests/test_cases/{name}/golden_values_dev_m890.json",
            "metrics": ["lm loss"],
            "effective_train_iters": 4,
        }

    captured, missing = case("gpt/ready", "functional-000"), case("gpt/missing", "functional-001")
    manifest = {
        "functional": {row["id"]: row for row in (captured, missing)},
        "identity": {"target_sha": BASE_SHA},
        "config": {"scope": "all", "golden_capture_ref": "dev"},
    }
    summary = {
        "success": False,
        "manifest_sha256": "d" * 64,
        "cases": [{"success": True, "attempts": [{"index": 1}]}, {"success": False}],
    }
    observed = tmp_path / captured["id"] / "attempt-1" / "repeat-1" / "observation.json"
    observed.parent.mkdir(parents=True)
    expected = metric(precision="full")
    expected["values"]["3"] = 1.0123456789
    observed.write_text(json.dumps({"lm loss": expected, "iteration-time": metric()}))
    results.write_golden_candidates(manifest, summary, tmp_path)
    output = tmp_path / "golden-candidates"
    saved = output / captured["golden_path"]
    assert json.loads(saved.read_text()) == {"lm loss": expected}
    assert not (output / missing["golden_path"]).exists()
    provenance = json.loads((output / "provenance.json").read_text())
    assert not provenance["complete"]
    assert provenance["identity"]["target_sha"] == BASE_SHA
    assert provenance["source_branch"] == "dev"
    assert provenance["captured"] == [
        {
            "case": captured["name"],
            "path": captured["golden_path"],
            "sha256": functional.sha256(saved),
        }
    ]


class CaptureRunner:
    """Produce synthetic worker outputs then exercise real capture evidence validation."""

    cancelled = False
    timed_out = False

    def __init__(self, manifest, case, failure):
        self.manifest = manifest
        self.case = case
        self.failure = failure
        self.extractions = []
        self.resume_called = False

    def run(self, command, *, cwd, env, log, deadline):
        directory = Path(env["OUTPUT_PATH"])
        if command[0] == "bash":
            config_path = directory / "model_config.yaml"
            config = yaml.safe_load(config_path.read_text())
            assert config["ENV_VARS"]["SKIP_PYTEST"] == 1
            assert env["ENABLE_LIGHTWEIGHT_MODE"] == "false"
            config["MODEL_ARGS"]["--exit-interval"] = self.case["train_iters"]
            config_path.write_text(yaml.safe_dump(config))
            training_outputs(self.manifest, self.case, directory, 1, 1)
            for path in directory.glob("*.json"):
                path.unlink()
            log.write_text("Training completed\n")
        elif command[1:3] == ["-m", "pytest"]:
            self.resume_called = True
            if self.failure == "missing_resume":
                return 0
            node = "test_pretraining_resume_checkpoint_pipeline.py::test_resume_checkpoint_pipeline"
            inputs = {
                arg: functional.sha256(Path(command[command.index("--" + arg) + 1]))
                for arg in (
                    "model-config-path",
                    "actual-values-first-run-path",
                    "actual-values-second-run-path",
                )
            }
            (directory / "pytest-resume.json").write_text(
                json.dumps(
                    {
                        **results.identity_fields(self.manifest, self.case, 1, 1),
                        "phase": "resume",
                        "inputs": inputs,
                        "train_iters": self.case["train_iters"],
                        "complete": True,
                        "exitstatus": 0,
                        "duration_seconds": 0.1,
                        "approximate": "--allow-nondeterministic-algo" in command,
                        "collection_errors": [],
                        "collected": [node],
                        "tests": {
                            node: {
                                "setup": "passed",
                                "call": "failed" if self.failure == "failed_resume" else "passed",
                                "teardown": "passed",
                            }
                        },
                    }
                )
            )
        else:
            output = Path(command[command.index("--output-path") + 1])
            self.extractions.append(output.name)
            if self.failure == "extraction":
                return 1
            train_iters = self.case["train_iters"]
            resumed = output.name == "observation_2nd.json"
            start = train_iters // 2 + 1 if resumed else 1
            end = train_iters - (resumed and self.failure == "truncated_resume")
            output.write_text(
                json.dumps(
                    {
                        name: metric(start=start, end=end, precision="full")
                        for name in self.case["metrics"]
                    }
                )
            )
        return 0


@pytest.mark.parametrize(
    "test_type,failure",
    [
        ("regular", None),
        ("regular", "extraction"),
        ("ckpt-resume", None),
        ("ckpt-resume", "missing_resume"),
        ("ckpt-resume", "failed_resume"),
        ("ckpt-resume", "truncated_resume"),
    ],
)
def test_capture_runtime_only_exports_verified_training(tmp_path, monkeypatch, test_type, failure):
    config = functional.select_config(CAPTURE)
    catalogue = functional.catalogue(ROOT, ROOT, config)
    case = next(row for row in catalogue["functional"].values() if row["test_type"] == test_type)
    case["assets"] = []
    case["tokenizer_dependencies"] = []
    # A passing approximate comparison alone must not accept a missing resumed step.
    case["approximate"] = test_type == "ckpt-resume"
    manifest = {
        **catalogue,
        "schema_version": 2,
        "test_kind": "functional",
        "functional": {case["id"]: case},
        "config": config,
        "source_files": {},
        "identity": {
            "target_sha": BASE_SHA,
            "control_sha": CONTROL_SHA,
            "run_id": "123",
            "run_attempt": 1,
        },
    }
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "fixture.txt").write_text("mock worker assets\n")
    monkeypatch.setenv("PPU_POD_ASSETS_ROOT", str(assets))
    directory = tmp_path / case["id"]
    runner = CaptureRunner(manifest, case, failure)
    record = runtime.run_case(manifest, ROOT, case["id"], directory, runner=runner)
    assert record["success"] is (failure is None)
    assert runner.resume_called is (test_type == "ckpt-resume")
    assert len(runner.extractions) == (2 if test_type == "ckpt-resume" else 1)
    envelope(manifest, case, directory)
    summary = results.summarize(manifest, tmp_path)
    assert summary["success"] is (failure is None)
    assert not summary["numerical_validation"]
    results.write_golden_candidates(manifest, summary, tmp_path)
    saved = tmp_path / "golden-candidates" / case["golden_path"]
    assert saved.is_file() is (failure is None)
