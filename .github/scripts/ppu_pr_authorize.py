"""SAIL PR admission and result binding; test selection rules live in ppu_policy."""

import argparse
import importlib.util
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BRANCH = "refs/heads/main"
DEV_REF = "refs/heads/dev"
STATUS_CONTEXT = "PPU dev PR Quick"


_policy_spec = importlib.util.spec_from_file_location(
    "ppu_policy", Path(__file__).with_name("ppu_policy.py")
)
policy = importlib.util.module_from_spec(_policy_spec)
exec(compile(Path(_policy_spec.origin).read_bytes(), _policy_spec.origin, "exec"), policy.__dict__)
SCOPE_LABELS = policy.SCOPE_LABELS


def github_api(path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def full_sha(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise ValueError("A full 40-character commit SHA is required")
    return value.lower()


def cpu_only(number: int, pr: dict, api=github_api) -> bool:
    count = pr.get("changed_files")
    if type(count) is not int or not 0 < count < 3000:
        return False
    files = []
    try:
        for page in range(1, (count + 99) // 100 + 1):
            rows = api(f"pulls/{number}/files?per_page=100&page={page}")
            if not isinstance(rows, list):
                return False
            files.extend(rows)
        if len(files) != count or len({row["filename"] for row in files}) != count:
            return False
        for row in files:
            paths = [row["filename"]]
            if row.get("status") == "renamed":
                paths.append(row["previous_filename"])
            if any(not policy.cpu_only_path(p) for p in paths):
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def snapshot(pr: dict) -> tuple:
    return full_sha(pr["head"]["sha"]), full_sha(pr["base"]["sha"])


class StaleSnapshot(ValueError):
    """The event no longer describes the current PR."""


def scope_labels(pr: dict) -> list:
    return sorted({label["name"] for label in pr.get("labels") or []} & set(SCOPE_LABELS))


def pr_identity(pr: dict) -> tuple:
    return (
        *snapshot(pr),
        pr["base"]["repo"]["full_name"],
        pr["base"]["ref"],
        (pr["head"].get("repo") or {}).get("full_name"),
        pr["state"],
        bool(pr.get("draft")),
        tuple(scope_labels(pr)),
    )


def current_pr(pr: dict, authorization: dict, repository: str) -> bool:
    return (
        full_sha(pr["head"]["sha"]) == authorization["pr_head_sha"]
        and pr["base"]["repo"]["full_name"] == repository
        and pr["base"]["ref"] == authorization.get("base_ref", BRANCH).removeprefix("refs/heads/")
        and bool(pr["head"].get("repo"))
        and pr["head"]["repo"]["full_name"]
        == authorization.get("head_repository", pr["head"]["repo"]["full_name"])
        and scope_labels(pr) == authorization.get("labels", [])
    )


def current_base_sha(api, base_ref: str = BRANCH) -> str:
    branch = policy.trusted_ref(base_ref).removeprefix("refs/heads/")
    return full_sha(api(f"git/ref/heads/{branch}")["object"]["sha"])


def base_is_current(base_sha: str, api, base_ref: str = BRANCH) -> bool:
    return current_base_sha(api, base_ref) == base_sha


def blocked(result: dict, decision: str, reason: str) -> dict:
    return {**result, "allowed": False, "decision": decision, "reason": reason}


def require_maintainer(actor: str, api=github_api) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_\[\]-]+", actor):
        raise ValueError("Invalid actor")
    if api(f"collaborators/{actor}/permission")["permission"] not in policy.MANUAL_RUN_PERMISSIONS:
        raise ValueError("The actor must have write/maintain/admin permission")


def resume_authorization(authorization: dict, api=github_api) -> dict:
    """Revalidate a retry without rewriting the identity of reusable build artifacts."""
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    if (
        str(authorization["run_id"]) != os.environ["GITHUB_RUN_ID"]
        or not 1 <= int(authorization["run_attempt"]) <= attempt
    ):
        raise ValueError("Authorization belongs to a different run or a future attempt")
    if authorization.get("comment_id"):
        require_maintainer(authorization["actor"], api)
    if attempt > 1:
        require_maintainer(os.environ["GITHUB_TRIGGERING_ACTOR"], api)
    return {**authorization, "run_attempt": attempt}


def pr_from_comment(event: dict, context: dict, api) -> dict:
    """Resolve a single, unedited /ci command using only trusted GitHub metadata."""
    repo = context["repository"]
    issue, comment = event["issue"], event["comment"]
    actor, number = context["actor"], issue["number"]
    if (
        context["event_name"] != "issue_comment"
        or context["ref"] != BRANCH
        or context["workflow_ref"] != f"{repo}/.github/workflows/cicd-ppu.yml@{BRANCH}"
        or context["sha"] != context.get("caller_sha", context["control_sha"])
        or event["action"] != "created"
        or event["repository"]["full_name"] != repo
        or not issue.get("pull_request")
        or not re.fullmatch(r"[1-9][0-9]{0,8}", str(number))
        or type(comment["id"]) is not int
        or comment["user"]["type"] != "User"
        or comment["user"]["login"] != actor
    ):
        raise ValueError("Invalid PPU CI comment event")
    match = re.fullmatch(
        r"/ci +(?:https://github\.com/([\w.-]+/[\w.-]+)/commit/)?([0-9a-fA-F]{40}) *",
        comment["body"],
    )
    if not match:
        raise ValueError("Use /ci <full head SHA or GitHub commit URL> on one line")
    require_maintainer(actor, api)
    live = api(f"issues/comments/{comment['id']}")
    if (
        live["issue_url"] != f"https://api.github.com/repos/{repo}/issues/{number}"
        or live["user"]["id"] != comment["user"]["id"]
        or live["body"] != comment["body"]
        or live["updated_at"] != live["created_at"]
    ):
        raise StaleSnapshot("CI comment changed; post a new /ci command")
    pr = api(f"pulls/{number}")
    if (
        pr["base"]["repo"]["full_name"] != repo
        or pr["base"]["ref"] not in policy.BRANCHES
        or pr["state"] != "open"
        or (pr["head"].get("repo") or {}).get("full_name") != repo
        or (match[1] and match[1].lower() != repo.lower())
        or full_sha(pr["head"]["sha"]) != full_sha(match[2])
    ):
        raise StaleSnapshot("Expected the current head of an open, same-repository PR")
    return {"number": number, "pull_request": pr, "comment_id": comment["id"]}


def authorize(event: dict, inputs: dict, context: dict, api=github_api, sleep=time.sleep) -> dict:
    repository = context["repository"]
    if context.get("artifact_prefix"):
        raise ValueError("Artifact namespaces are reserved for the trusted sync handoff")
    event_name, ref = context["event_name"], context["ref"]
    if event_name == "issue_comment":
        event = pr_from_comment(event, context, api)
    automatic_pr = event_name in ("issue_comment", "pull_request_target")
    base_ref = (
        f"refs/heads/{event['pull_request']['base']['ref']}"
        if automatic_pr
        else event.get("merge_group", {}).get("base_ref", ref)
    )
    if not (event_name == "push" and ref.startswith("refs/tags/v")):
        policy.trusted_ref(base_ref)
    test_kind = policy.validate_route(event_name, ref, inputs)
    functional_config = policy.functional_request(inputs) if test_kind == "functional" else {}
    if test_kind == "functional" and full_sha(context["sha"]) != full_sha(context["control_sha"]):
        raise ValueError("Functional dispatch must use the same trusted source/control commit")
    number = str(inputs.get("pr_number", ""))
    requested_sha, requested_base = inputs.get("pr_sha", ""), inputs.get("pr_base_sha", "")
    manual_pr = event_name == "workflow_dispatch" and bool(
        number or requested_sha or requested_base
    )
    result = {
        "allowed": True,
        "decision": "run",
        "reason": "Authorized; awaiting tests",
        "target_sha": full_sha(context["sha"]),
        "control_sha": full_sha(context["control_sha"]),
        "pr_head_sha": "",
        "base_sha": "",
        "pr_number": 0,
        "manual_pr": manual_pr,
        "actor": context["actor"],
        "run_id": context["run_id"],
        "run_attempt": int(context["run_attempt"]),
        "event_name": event_name,
        "base_ref": base_ref,
        "test_kind": test_kind,
    }
    if event_name == "issue_comment":
        result["comment_id"] = event["comment_id"]
    if result["run_attempt"] > 1:
        require_maintainer(context["triggering_actor"], api)
    if event_name == "workflow_dispatch":
        expected_workflow = f"{repository}/.github/workflows/cicd-ppu.yml@{ref}"
        if context["workflow_ref"] != expected_workflow:
            raise ValueError("Authorization must originate from the trusted workflow branch")
        for actor in {context["actor"], context["triggering_actor"]}:
            require_maintainer(actor, api)
        if capture_ref := functional_config.get("golden_capture_ref"):
            capture_sha = functional_config["golden_capture_sha"]
            current_main = current_base_sha(api)
            current_source = (
                current_main if capture_ref == "main" else current_base_sha(api, "refs/heads/dev")
            )
            if result["control_sha"] != current_main or capture_sha != current_source:
                raise ValueError(
                    "Golden capture requires current trusted main and source SHAs; "
                    "start a new capture if either branch has advanced"
                )
            result.update(
                target_sha=capture_sha,
                golden_capture_ref=capture_ref,
                golden_capture_sha=capture_sha,
            )
        if manual_pr:
            if bool(requested_sha) != bool(requested_base):
                raise ValueError("Provide both optional head/base SHAs, or leave both empty")
            if requested_sha:
                requested_sha, requested_base = full_sha(requested_sha), full_sha(requested_base)
    elif automatic_pr:
        expected_workflow = f"{repository}/.github/workflows/cicd-ppu.yml@{BRANCH}"
        if ref != BRANCH or context["workflow_ref"] != expected_workflow:
            raise ValueError("PR events must use the trusted default main workflow")
        number = str(event["number"])
        requested_sha, requested_base = snapshot(event["pull_request"])
    elif event_name == "merge_group":
        group = event["merge_group"]
        if (
            event.get("action") != "checks_requested"
            or group["base_ref"] != base_ref
            or event["repository"]["full_name"] != repository
            or group["head_ref"] != ref
            or not ref.startswith("refs/heads/gh-readonly-queue/")
        ):
            raise ValueError("Unsupported merge queue event")
        result.update(target_sha=full_sha(group["head_sha"]), base_sha=full_sha(group["base_sha"]))
        if result["target_sha"] != full_sha(context["sha"]):
            raise ValueError("Merge queue SHA mismatch")
    elif event_name == "push":
        if event.get("deleted") or not (ref in policy.REFS or ref.startswith("refs/tags/v")):
            raise ValueError("Unsupported push event")
    else:
        raise ValueError("Unsupported authorization event")
    if event_name in ("push", "merge_group") and ref.startswith("refs/heads/"):
        # Main pushes and merge queues pair UT with functional tests; release tags run UT only.
        result.update(
            test_kind="combined", labels=[], functional_policy=policy.event_policy(event_name)
        )

    if not (manual_pr or automatic_pr):
        return result
    if not re.fullmatch(r"[1-9][0-9]{0,8}", number):
        raise ValueError("Invalid PR number")
    pr = api(f"pulls/{number}")
    if manual_pr:
        base_ref = policy.trusted_ref(f"refs/heads/{pr['base']['ref']}")
        result["base_ref"] = base_ref
    if pr["base"]["repo"]["full_name"] != repository or pr["base"]["ref"] != base_ref.removeprefix(
        "refs/heads/"
    ):
        raise ValueError("The PR must target this repository's selected target branch")
    if not pr["head"].get("repo"):
        raise ValueError("The PR head repository does not exist")
    if manual_pr:
        if not requested_sha:
            requested_sha = full_sha(pr["head"]["sha"])
            requested_base = current_base_sha(api, base_ref)
        elif result["run_attempt"] > 1:
            requested_base = current_base_sha(api, base_ref)
        if full_sha(pr["head"]["sha"]) != requested_sha or not base_is_current(
            requested_base, api, result["base_ref"]
        ):
            raise StaleSnapshot("PR head/base changed; revalidate the full snapshot")
    else:
        original = event["pull_request"]
        if result["run_attempt"] > 1:
            # A full retry plans against the current base and scope, but must not
            # substitute a different PR head for the original event's source.
            if (
                full_sha(pr["head"]["sha"]) != requested_sha
                or pr["head"]["repo"]["full_name"] != original["head"]["repo"]["full_name"]
            ):
                raise StaleSnapshot("PR head changed; run the current PR by number")
        elif pr_identity(pr) != pr_identity(original):
            raise StaleSnapshot("PR identity or lifecycle state changed since the event")
        requested_base = current_base_sha(api, base_ref)
    labels = scope_labels(pr)
    result.update(
        pr_number=int(number),
        pr_head_sha=requested_sha,
        base_sha=requested_base,
        # Only resolve_pr can assign a verified merge commit to a PR.
        target_sha="",
        head_repository=pr["head"]["repo"]["full_name"],
        test_kind="combined",
        labels=labels,
        functional_policy=policy.event_policy("pr", labels),
    )
    if pr["state"] != "open":
        if manual_pr:
            raise ValueError("The authorized PR must be open")
        return blocked(result, "closed", "PR closed; tests not run")
    if pr.get("draft"):
        return blocked(result, "draft", "Awaiting a ready PR; tests not run")
    if (
        event_name == "pull_request_target"
        and event.get("action") == "edited"
        and "base" not in event.get("changes", {})
    ):
        return blocked(result, "ignore", "Title or body edits do not rerun tests")
    if (
        event_name == "pull_request_target"
        and event.get("action") in ("labeled", "unlabeled")
        and event.get("label", {}).get("name") not in SCOPE_LABELS
    ):
        return blocked(result, "ignore", "Labels outside the test scope do not rerun tests")
    try:
        return resolve_pr(result, pr, inputs, repository, api, sleep)
    except StaleSnapshot:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        return blocked(
            result, "preflight_error", "PR preflight failed; retry with a fresh snapshot"
        )


def resolve_pr(result: dict, pr: dict, inputs: dict, repository: str, api, sleep) -> dict:
    number = result["pr_number"]
    requested_sha, requested_base = result["pr_head_sha"], result["base_sha"]
    only_docs = cpu_only(number, pr, api)
    checked = api(f"pulls/{number}")
    if pr_identity(checked) != pr_identity(pr) or not base_is_current(
        requested_base, api, result["base_ref"]
    ):
        raise StaleSnapshot("PR snapshot changed during preflight")
    if only_docs and inputs.get("scope", "auto") == "auto" and not result["labels"]:
        return blocked(result, "cpu_only", "Docs/CI-only changes; UT and FT exempt under policy")
    if pr["head"]["repo"]["full_name"] != repository and not result["manual_pr"]:
        return blocked(
            result, "authorization_required", "Awaiting maintainer dispatch with the PR number"
        )
    for attempt in range(3):
        current = api(f"pulls/{number}")
        if pr_identity(current) != pr_identity(pr) or not base_is_current(
            requested_base, api, result["base_ref"]
        ):
            raise StaleSnapshot("PR changed while resolving the synthetic merge commit")
        if current.get("mergeable") is False:
            return blocked(result, "conflict", "PR has merge conflicts; PPU not started")
        merge = current.get("merge_commit_sha")
        if current.get("mergeable") is True and merge:
            merge = full_sha(merge)
            try:
                commit = api(f"git/commits/{merge}")
            except OSError:
                commit = {"parents": []}
            if [full_sha(p["sha"]) for p in commit["parents"]] == [requested_base, requested_sha]:
                checked = api(f"pulls/{number}")
                if (
                    pr_identity(checked) != pr_identity(pr)
                    or checked.get("merge_commit_sha") != merge
                    or not base_is_current(requested_base, api, result["base_ref"])
                ):
                    raise StaleSnapshot(
                        "PR changed during verification of the synthetic merge commit"
                    )
                result["target_sha"] = merge
                return result
        if attempt < 2:
            sleep(2)
    return blocked(
        result, "merge_unavailable", "Synthetic merge commit not ready; revalidate later"
    )


def sync_is_current(request: dict, api=github_api) -> bool:
    if (
        full_sha(api(f"git/ref/heads/{request['source_ref']}")["object"]["sha"])
        != request["target_sha"]
    ):
        return False
    if request["source_ref"].startswith("sync/upstream-main/"):
        return (
            current_base_sha(api, f"refs/heads/{request['target_branch']}") == request["base_sha"]
        )
    return True


def authorize_sync(request: dict, context: dict, api=github_api) -> dict:
    """Accept only an explicit handoff from the trusted synchronization workflow."""
    ref = context["ref"]
    if ref != BRANCH or context["event_name"] not in ("schedule", "workflow_dispatch"):
        raise ValueError("Sync handoff requires the trusted main workflow")
    expected = f"{context['repository']}/.github/workflows/copilot-upstream-sync.yml@{ref}"
    if context["workflow_ref"] != expected or full_sha(context["sha"]) != full_sha(
        context.get("caller_sha", context["control_sha"])
    ):
        raise ValueError("Sync handoff did not originate in the trusted synchronization workflow")
    if set(request) != {"target_branch", "source_ref", "base_sha", "upstream_sha", "target_sha"}:
        raise ValueError("Unexpected sync handoff fields")
    branch = request["target_branch"]
    if branch not in ("main", "dev"):
        raise ValueError("Sync target must be main or dev")
    request = dict(request)
    for key in ("base_sha", "upstream_sha", "target_sha"):
        request[key] = full_sha(request[key])
    if context.get("artifact_prefix") != f"sync-{branch}-":
        raise ValueError("Sync handoff requires an isolated artifact namespace")
    expected_source = "dev" if branch == "dev" else f"sync/upstream-main/{request['upstream_sha']}"
    if request["source_ref"] != expected_source:
        raise ValueError("Sync source is outside the permitted publication destination")
    commit = api(f"git/commits/{request['target_sha']}")
    if [full_sha(row["sha"]) for row in commit["parents"]] != [
        request["base_sha"],
        request["upstream_sha"],
    ]:
        raise ValueError("Published sync commit does not match the two-parent handoff")
    if not sync_is_current(request, api):
        raise StaleSnapshot("Published sync ref or base changed; PPU not started")
    return {
        "allowed": True,
        "decision": "run",
        "reason": "Published synchronization commit; awaiting UT and FT",
        "target_sha": request["target_sha"],
        "control_sha": full_sha(context["control_sha"]),
        "pr_head_sha": "",
        "base_sha": request["base_sha"],
        "pr_number": 0,
        "manual_pr": False,
        "base_ref": f"refs/heads/{branch}",
        "actor": context["actor"],
        "run_id": context["run_id"],
        "run_attempt": int(context["run_attempt"]),
        "event_name": "push",
        "test_kind": "combined",
        "labels": [],
        "sync_request": request,
        "functional_policy": policy.event_policy("push"),
    }


def authorize_dev(event: dict, inputs: dict, context: dict, sync_request=None, api=github_api) -> dict:
    """Bind the main caller (if any), dev control and actual source independently."""
    name = context["event_name"]
    workflow = f"{context['repository']}/.github/workflows/cicd-ppu.yml@"
    control = full_sha(context["control_sha"])
    if full_sha(context["caller_sha"]) != full_sha(context["sha"]):
        raise ValueError("Caller workflow SHA mismatch")
    if name == "merge_group":
        if event["merge_group"]["base_ref"] != DEV_REF or event["merge_group"]["base_sha"] != control:
            raise ValueError("Merge queue must use its dev base as control")
        expected = workflow + context["ref"]
    else:
        expected = workflow + DEV_REF
    if context["job_workflow_ref"] != expected:
        raise ValueError("Unexpected dev workflow ref")
    if sync_request is not None:
        if sync_request["target_branch"] != "dev" or sync_request["target_sha"] != control:
            raise ValueError("Sync handoff must point to the published dev control")
        result = authorize_sync(sync_request, context, api)
    else:
        if name in ("push", "workflow_dispatch"):
            if context["ref"] != DEV_REF or context["sha"] != control:
                raise ValueError("Direct dev runs require the dev control commit")
        elif name not in ("issue_comment", "merge_group"):
            raise ValueError("Unsupported dev trigger")
        if name != "issue_comment" and context["workflow_ref"] != expected:
            raise ValueError("Unexpected direct caller")
        result = authorize(event, inputs, context, api)
    if result["base_ref"] != DEV_REF:
        raise ValueError("Only dev targets are accepted")
    if (result["pr_number"] and result["base_sha"] != control) or not base_is_current(
        control, api, DEV_REF
    ):
        raise StaleSnapshot("Dev control changed; start a fresh run")
    result["caller_sha"] = context["caller_sha"]
    return result


def run_url(run_id: str) -> str:
    return f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"


def latest_status(sha: str, api=github_api) -> dict:
    for page in range(1, 101):
        rows = api(f"commits/{sha}/statuses?per_page=100&page={page}")
        for row in rows:
            if row["context"] == STATUS_CONTEXT:
                return row
        if len(rows) < 100:
            return {}
    raise ValueError("Status pagination limit exceeded; refusing to overwrite unknown status")


def status_description(reason: str, authorization: dict) -> str:
    suffix = (
        f" attempt={int(authorization.get('run_attempt', 1))}"
        f" base={full_sha(authorization['base_sha'])}"
    )
    return reason[: 140 - len(suffix)] + suffix


def initial_state(decision: str) -> str:
    return {
        "run": "pending",
        "cpu_only": "success",
        "draft": "pending",
        "closed": "error",
        "authorization_required": "pending",
        "merge_unavailable": "pending",
        "conflict": "failure",
        "preflight_error": "error",
    }[decision]


def valid_lifecycle(pr: dict, decision: str) -> bool:
    if decision == "closed":
        return pr["state"] == "closed"
    if decision == "draft":
        return pr["state"] == "open" and bool(pr.get("draft"))
    return pr["state"] == "open" and not pr.get("draft")


def run_is_current(authorization: dict, api, cancelled: bool = False) -> bool:
    run = api(f"actions/runs/{authorization['run_id']}")
    # GitHub can report queued while a matrix job is already executing.
    active = run["status"] in ("queued", "in_progress") and run.get("conclusion") is None
    cancelled_run = run["status"] == "completed" and run.get("conclusion") == "cancelled"
    return run["run_attempt"] == authorization.get("run_attempt", 1) and (
        active or cancelled and cancelled_run
    )


def status_owner(status: dict) -> tuple[int, int] | None:
    match = re.fullmatch(re.escape(run_url("")) + r"([0-9]+)", status.get("target_url", "") or "")
    if not match:
        return None
    attempt = re.search(r"(?:^| )attempt=([1-9][0-9]*)(?: |$)", status.get("description", ""))
    return int(match[1]), int(attempt[1]) if attempt else 1


def owns_pending(status: dict, authorization: dict) -> bool:
    return (
        status_owner(status) == (int(authorization["run_id"]), authorization.get("run_attempt", 1))
        and status.get("state") == "pending"
        and f"base={authorization['base_sha']}" in status.get("description", "").split()
    )


def owns_execution(status: dict, authorization: dict) -> bool:
    if owns_pending(status, authorization):
        return True
    owner = status_owner(status)
    # Failed-job retries retain successful upstream jobs, including pr-pending.
    # They may continue this run's previous attempt, never another run's status.
    return (
        owner is not None
        and owner[0] == int(authorization["run_id"])
        and owner[1] < authorization["run_attempt"]
        and f"base={authorization['base_sha']}" in status.get("description", "").split()
    )


def publish_status(
    authorization: dict, state: str, description: str, api=github_api, *, cancelled: bool = False
) -> str:
    number, decision = authorization["pr_number"], authorization.get("decision")
    if authorization.get("test_kind", "unit") not in ("unit", "combined"):
        return "rejected"
    if not number or decision not in (
        "run",
        "cpu_only",
        "draft",
        "closed",
        "authorization_required",
        "merge_unavailable",
        "conflict",
        "preflight_error",
    ):
        return "rejected"
    if state not in ("pending", "success", "failure", "error") or cancelled and state != "error":
        return "rejected"
    if decision != "run" and state != initial_state(decision):
        return "rejected"
    sha = full_sha(authorization["pr_head_sha"])
    pr = api(f"pulls/{number}")
    if (
        not current_pr(pr, authorization, os.environ["GITHUB_REPOSITORY"])
        or not valid_lifecycle(pr, decision)
        or not base_is_current(
            authorization["base_sha"], api, authorization.get("base_ref", BRANCH)
        )
    ):
        return "stale"
    if not run_is_current(authorization, api, cancelled):
        return "stale"
    latest = latest_status(sha, api)
    owner = status_owner(latest)
    identity = (int(authorization["run_id"]), authorization.get("run_attempt", 1))
    # A base push invalidates old PR results but does not own a PR execution.
    # A fully reauthorized retry can replace that marker for the same new base.
    revalidated_base = (
        state == "pending"
        and latest.get("state") == "pending"
        and latest.get("description")
        == f"Target branch advanced; awaiting revalidation base={authorization['base_sha']}"
    )
    if latest and (owner is None or owner > identity) and not revalidated_base:
        return "stale"
    payload = {
        "state": state,
        "context": STATUS_CONTEXT,
        "description": status_description(description, authorization),
        "target_url": run_url(authorization["run_id"]),
    }
    if all(latest.get(key) == value for key, value in payload.items()):
        return "published"
    if decision == "run" and state != "pending" and not owns_execution(latest, authorization):
        return "stale"
    if owner == identity and latest.get("state") != "pending":
        return "stale"
    if decision == "run" and state == "success":
        if (
            pr.get("merge_commit_sha") != authorization["target_sha"]
            or pr.get("mergeable") is not True
        ):
            return "stale"
        commit = api(f"git/commits/{authorization['target_sha']}")
        if [full_sha(parent["sha"]) for parent in commit["parents"]] != [
            authorization["base_sha"],
            sha,
        ]:
            return "stale"
    checked = api(f"pulls/{number}")
    if (
        pr_identity(checked) != pr_identity(pr)
        or (
            decision == "run"
            and state == "success"
            and (
                checked.get("merge_commit_sha") != authorization["target_sha"]
                or checked.get("mergeable") is not True
            )
        )
        or latest_status(sha, api) != latest
        or not run_is_current(authorization, api, cancelled)
        or not base_is_current(
            authorization["base_sha"], api, authorization.get("base_ref", BRANCH)
        )
    ):
        return "stale"
    api(f"statuses/{sha}", payload)
    return "published"


def execution_guard(authorization: dict, api=github_api) -> bool:
    if not authorization.get("allowed"):
        return False
    if not authorization["pr_number"]:
        if capture_sha := authorization.get("golden_capture_sha"):
            return (
                authorization["test_kind"] == "functional"
                and authorization["event_name"] == "workflow_dispatch"
                and authorization["base_ref"] == BRANCH
                and authorization.get("golden_capture_ref") in policy.BRANCHES
                and authorization["target_sha"] == capture_sha
                and str(authorization["run_id"]) == os.environ.get("GITHUB_RUN_ID")
                and str(authorization["run_attempt"]) == os.environ.get("GITHUB_RUN_ATTEMPT")
            )
        if authorization.get("sync_request"):
            return sync_is_current(authorization["sync_request"], api)
        if authorization.get("base_ref") == DEV_REF:
            return base_is_current(authorization["control_sha"], api, DEV_REF)
        return True
    if (
        int(os.environ["GITHUB_RUN_ID"]) != int(authorization["run_id"])
        or int(os.environ["GITHUB_RUN_ATTEMPT"]) != authorization["run_attempt"]
    ):
        return False
    pr = api(f"pulls/{authorization['pr_number']}")
    if (
        not current_pr(pr, authorization, os.environ["GITHUB_REPOSITORY"])
        or not valid_lifecycle(pr, "run")
        or not base_is_current(
            authorization["base_sha"], api, authorization.get("base_ref", BRANCH)
        )
        or not run_is_current(authorization, api)
        or not owns_execution(latest_status(authorization["pr_head_sha"], api), authorization)
        or pr.get("mergeable") is not True
        or pr.get("merge_commit_sha") != authorization["target_sha"]
    ):
        return False
    commit = api(f"git/commits/{authorization['target_sha']}")
    checked = api(f"pulls/{authorization['pr_number']}")
    return (
        [full_sha(parent["sha"]) for parent in commit["parents"]]
        == [authorization["base_sha"], authorization["pr_head_sha"]]
        and pr_identity(checked) == pr_identity(pr)
        and checked.get("merge_commit_sha") == authorization["target_sha"]
        and checked.get("mergeable") is True
        and owns_execution(latest_status(authorization["pr_head_sha"], api), authorization)
        and run_is_current(authorization, api)
        and base_is_current(authorization["base_sha"], api, authorization.get("base_ref", BRANCH))
    )


def invalidate_base(base_sha: str, api=github_api, base_ref: str = BRANCH) -> None:
    branch = policy.trusted_ref(base_ref).removeprefix("refs/heads/")
    if full_sha(api(f"git/ref/heads/{branch}")["object"]["sha"]) != base_sha:
        return
    for page in range(1, 101):
        rows = api(f"pulls?state=open&base={branch}&per_page=100&page={page}")
        for pull in rows:
            pr = api(f"pulls/{pull['number']}")
            sha, _ = snapshot(pr)
            if (
                pr["state"] != "open"
                or pr["base"]["ref"] != branch
                or pr["base"]["repo"]["full_name"] != os.environ["GITHUB_REPOSITORY"]
                or not pr["head"].get("repo")
            ):
                continue
            latest = latest_status(sha, api)
            match = re.fullmatch(
                re.escape(run_url("")) + r"([0-9]+)", latest.get("target_url", "") or ""
            )
            if not match or int(match[1]) >= int(os.environ["GITHUB_RUN_ID"]):
                continue
            # A fresh run can share a head; its base is encoded in the description.
            if base_sha in latest.get("description", ""):
                continue
            if (
                full_sha(api(f"git/ref/heads/{branch}")["object"]["sha"]) != base_sha
                or pr_identity(api(f"pulls/{pull['number']}")) != pr_identity(pr)
                or latest_status(sha, api) != latest
            ):
                continue
            api(
                f"statuses/{sha}",
                {
                    "state": "pending",
                    "context": STATUS_CONTEXT,
                    "description": f"Target branch advanced; awaiting revalidation base={base_sha}",
                    "target_url": run_url(os.environ["GITHUB_RUN_ID"]),
                },
            )
        if len(rows) < 100:
            return
    raise ValueError("Open PR pagination limit exceeded")


def preflight_summary(result: dict, inputs: dict) -> str:
    """Expose the admission decision and immutable test identity in the Actions UI."""
    rows = [("Decision", result["decision"]), ("Reason", result["reason"])]
    rows += [
        (key, result.get(key) or "—")
        for key in (
            "test_kind",
            "base_ref",
            "pr_number",
            "comment_id",
            "caller_sha",
            "control_sha",
            "target_sha",
            "pr_head_sha",
            "base_sha",
        )
    ]
    selection = (
        policy.functional_request(inputs)
        if result["test_kind"] == "functional"
        else result.get("functional_policy")
    )
    if selection:
        rows += [
            ("FT scope", selection.get("functional_scope", selection.get("scope"))),
            ("FT repeat / timeout (minutes)", f"{selection['repeat']} / {selection['timeout']}"),
            (
                "FT mode",
                selection.get(
                    "functional_mode", "lightweight" if selection["lightweight"] else "numeric"
                ),
            ),
        ]
    return "PPU preflight\n\n| Field | Value |\n|---|---|\n" + "".join(
        f"| {key} | `{value}` |\n" for key, value in rows
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("authorize", "status", "invalidate-base", "guard"))
    parser.add_argument("--output", type=Path, default=Path(".ppu-ci"))
    parser.add_argument("--state", choices=("pending", "success", "failure", "error"))
    parser.add_argument("--description", default="PPU PR check")
    parser.add_argument("--cancelled", action="store_true")
    args = parser.parse_args()
    path = args.output / "authorization.json"
    if args.mode == "invalidate-base":
        # A sync caller's GITHUB_SHA and GITHUB_REF describe main, not the publication.
        publication = resume_authorization(json.loads(path.read_text()))
        if publication["event_name"] != "push" or publication["base_ref"] != DEV_REF:
            raise ValueError("Expected a dev publication")
        invalidate_base(full_sha(publication["target_sha"]), github_api, DEV_REF)
        return
    if args.mode == "guard":
        authorization = resume_authorization(json.loads(path.read_text()), github_api)
        if not execution_guard(authorization, github_api):
            raise SystemExit(
                "PR code, base, scope or status changed; post /ci with the current head SHA"
            )
        return
    if args.mode == "status":
        authorization = resume_authorization(json.loads(path.read_text()), github_api)
        state = args.state or initial_state(authorization["decision"])
        description = args.description if args.state else authorization["reason"]
        outcome = publish_status(
            authorization, state, description, github_api, cancelled=args.cancelled
        )
        print(f"PPU status: {outcome}")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
                stream.write(f"status_result={outcome}\n")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
                stream.write(f"PPU status: {outcome} ({state}) - {description}\n")
        if outcome == "rejected":
            raise SystemExit(1)
        return
    env_keys = {
        "repository": "GITHUB_REPOSITORY",
        "event_name": "GITHUB_EVENT_NAME",
        "ref": "GITHUB_REF",
        "sha": "GITHUB_SHA",
        "control_sha": "PPU_CONTROL_SHA",
        "workflow_ref": "PPU_WORKFLOW_REF",
        "job_workflow_ref": "PPU_JOB_WORKFLOW_REF",
        "caller_sha": "PPU_CALLER_SHA",
        "actor": "GITHUB_ACTOR",
        "triggering_actor": "GITHUB_TRIGGERING_ACTOR",
        "run_id": "GITHUB_RUN_ID",
        "run_attempt": "GITHUB_RUN_ATTEMPT",
    }
    context = {key: os.environ[value] for key, value in env_keys.items()}
    context["artifact_prefix"] = os.environ.get("PPU_ARTIFACT_PREFIX", "")
    sync_request = os.environ.get("PPU_SYNC_REQUEST", "")
    inputs = json.loads(os.environ.get("PPU_INPUTS", "{}"))
    if context["event_name"] in ("pull_request_target", "workflow_run") or any(
        inputs.get(key) for key in ("pr_number", "pr_sha", "pr_base_sha")
    ):
        raise ValueError("PR tests require /ci <full head SHA>")
    result = authorize_dev(
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
        inputs,
        context,
        json.loads(sync_request) if sync_request else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            for key in (
                "allowed",
                "target_sha",
                "control_sha",
                "pr_number",
                "manual_pr",
                "decision",
                "test_kind",
            ):
                value = result[key]
                stream.write(f"{key}={str(value).lower() if isinstance(value, bool) else value}\n")
    print(json.dumps(result, ensure_ascii=False))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(preflight_summary(result, inputs))


if __name__ == "__main__":
    main()
