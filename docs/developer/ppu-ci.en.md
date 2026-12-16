# SAIL PPU CI

English | [中文](ppu-ci.cn.md)

Reuse NVIDIA recipes, UT/FT drivers, and numerical comparators. SAIL maintains
admission and test selection, the platform environment, runner/NAS integration,
M890 golden values, and result aggregation. Model tests remain in the upstream drivers.

## Flow and triggers

```mermaid
flowchart TD
    S[Existing sync workflow: publication succeeds] --> A[cicd-ppu: admission and pinned SHA]
    P[main/dev push, merge queue] --> A
    I[Writer comments /ci and the current PR head SHA] --> A
    A --> Q{Docs or CI orchestration only PR?}
    Q -->|Yes| X[Skip device tests]
    Q -->|No| C[ppu-execute: read recipes and plan]
    C --> D[CPU: asset preflight]
    D --> E[CPU: build and verify runtime bundle]
    E --> B[Stage bundle on NAS; validate on one PPU]
    B --> U[SAIL Pod: UT]
    U -->|Pass| F[SAIL Pod: upstream FT driver and comparators]
    F --> R[Aggregate results and update status]
```

- Synchronization keeps the existing candidate-PR flow for main and direct
  publication for dev. After publication, `sync_request` calls `cicd-ppu.yml`
  directly, without relying on a `GITHUB_TOKEN` push to trigger Actions.
- Ordinary pushes, synchronization, and authorized PRs without scope labels run UT quick
  and FT L0 once, with a 30-minute training budget per case. `Run tests` selects
  lightweight observation; `Run functional tests` expands numerical testing to L1.
- Documentation and orchestration-only PRs skip device tests. Image, dependency,
  execution-script, recipe, golden, and model changes still require testing.
  The automatic combined path runs UT before FT and shares the runtime bundle;
  either failure fails the combined result.
- Manual `cicd-ppu.yml` dispatch supports a single UT bucket, FT assets, or FT
  regression. Assets mode does not train; release tags currently run UT only.
  Manual diagnostics use the trusted main/dev branches.
- `ppu-control-tests.yml` runs CPU script regressions on relevant PR changes
  (including `pyproject.toml` and `uv.lock`) or manual dispatch. It is independent of Build/UT/FT and does not consume PPUs.

`ppu_policy.py` owns the shared policy. `ppu_pr_authorize.py` reads GitHub state,
pins head/base/merge SHAs, and rechecks them after queueing so that stale results
cannot apply to a newer commit.

## Requesting PPU checks on a PR

Resolve conflicts and review any automatic CPU checks before marking a same-repository
PR ready. A maintainer can then post a new top-level comment. Replace the example
with the full current head SHA.

```text
/ci 0123456789abcdef0123456789abcdef01234567
```

A commit URL also works, as in
`/ci https://github.com/flytiger-eco/Megatron-LM-for-sail/commit/<40-character SHA>`.
The commenter needs write, maintain or admin access. Each new commit needs a fresh
command. Edits, pushes to the PR branch, label changes and marking a PR ready do
not start PR device tests. Apply scope labels before commenting. Drafts and forks
do not run on devices. Manual branch diagnostics no longer accept PR numbers.

The default branch handles new `issue_comment` events. It checks the live comment,
permission and current PR head. Main handles its own PRs and delegates dev PRs
to `cicd-ppu.yml@dev` for independent authorization. The merge parents must match
the current base and head in order. Results belong to the head commit.
Deploy the reusable workflow on dev before the main comment and sync callers.
Restore the main callers first when rolling back.

## Retrying a PR

PPU Build, UT, and FT receive a 7140-minute (119-hour) cluster-task budget,
including resource queueing, startup, and execution. The outer self-hosted job
allows 7200 minutes (five days), leaving one hour for preparation and finalization.
The shared action still counts queueing against its overall deadline; these larger
budgets mitigate queue timeouts without requiring a new action interface.
Each of the six Quick UT groups receives 60 minutes (360 total). Full UT and FT
retain their existing per-case execution budgets. CPU image and cache builds allow
360 minutes, the GitHub-hosted runner limit. Five days is the self-hosted job limit.
GitHub job tokens still expire after at most 24 hours, which can cause subsequent
GitHub API checks and result uploads to fail. Longer timeouts do not extend
credential validity or guarantee successful multi-day finalization.
Manual cancellation still cleans up resources.

For transient infrastructure failures, use GitHub's **Re-run failed jobs** to reuse successful builds.
**Re-run all jobs** revalidates the PR and plans against the current target branch and scope labels.
The retrying user must have repository write access. An old run cannot overwrite a newer run;
if the PR head has changed, run the current PR instead. If a partial retry finds a changed base
or test scope, use **Re-run all jobs** to regenerate the plan.

GitHub retries use the original workflow version. After rollout, post a fresh
command for the current head to use the new workflow.

## Maintenance entry points

Scripts below are under `.github/scripts/` unless a full path is shown. Keep
adaptation limited to platform differences instead of adding a general CI framework.

| Area | Entry points |
|---|---|
| Triggers, authorization, test scope | `ppu_policy.py`, `ppu_pr_authorize.py`; UT quick list `.github/ppu-pr-tests.json` |
| UT | `ppu_ci.py`, `ppu_ci_run.sh`, `ppu_pytest_policy.py`; invoke the upstream UT driver |
| FT selection and execution | `ppu_functional.py`, `ppu_functional_runtime.py`; invoke upstream `run_ci_test.sh` |
| Platform environment | `.github/docker/Dockerfile.ppu-ci`, `ppu_ci_container.py`, `ppu_functional_environment.py` |
| Data and tokenizers | `ppu_ci_paths.py`, `ppu_functional_hf.py`, `.github/ppu-functional-tokenizers.json` |
| Results and logs | `ppu_functional_results.py`, `ppu_functional_pytest.py`, `ppu_ci_export.py` |

Set the repository variable `PPU_CI_ENABLED=true` to enable device jobs; the GitHub
environment is `ppu-ci`. Storage uses the secrets `PPU_HOST_VOLUMES`,
`PPU_CPU_RUN_ROOT`, `PPU_POD_RUN_ROOT`, `PPU_CPU_ASSETS_ROOT`, and
`PPU_POD_ASSETS_ROOT`. CPU and Pod paths must map to the same shared data.
Public artifacts contain JSON reports/metrics, original model configurations,
text logs, and required control scripts, with paths redacted. Other files,
including expanded configurations, TensorBoard data, checkpoints, and caches,
stay on NAS; no separate upload-manifest protocol is needed.

## Runtime delivery and caching

GitHub CPU runners use BuildKit and the SAIL base image to build and offline-verify
a runtime bundle bound to the target and control SHAs. A CPU runner with NAS access
verifies and stages `environment.tar.gz` once. PPU Pods use the fixed SAIL SDK image
resolved to an immutable digest, then verify and extract the shared bundle.
The preparation job validates the environment on one M890P; UT/FT workers retain
their planned device topology. Combined UT/FT runs share the same staged bundle.

The bundle restores source and compiled artifacts to `/opt/ppu-ci-source` and the
Python environment to `/opt/ppu-ci-venv`, separate from the cluster-task workspace
at `/opt/megatron-lm`. uv reads the tested revision's `pyproject.toml` and `uv.lock`,
then applies PPU pins, ABI constraints, and CI tools from
`.github/docker/ppu-dependencies.toml` before locking and installing the environment.
The virtual project retains base dependencies, the selected extras and groups,
and their included groups. Unselected inference or documentation roots do not
participate in resolution. Selected requirements still follow their branch's
upstream declarations. A conflict with the SDK fails the build. A cached older
environment cannot establish compatibility with a changed dependency set.
PyPI artifacts use the Flytiger
proxy with uv's locked hash checks. The cache includes the upstream lock and PPU
profile; uv checks installed versions against the adapted lock before testing.
Dependency installation and source compilation happen on CPU during the build,
not inside device workers.
Preparation checks dependencies and the UT tokenizer cache; each UT bucket checks
the shared runtime, data delivery, and device visibility before execution.

`Dockerfile.ppu-control` builds the CPU control image, published by Docker's
build-push action. Configure, scheduling, and aggregation jobs use its digest.
Preflight checks dependency versions, imports, launchers, and platform backends.
Upstream UT/FT validate checkpoint, Apex, and other internal API compatibility;
the adapter does not parse their method signatures or maintain implementation maps.

`.github/actions/ppu-build-cache/action.yml` selects registry BuildKit dependency
caches. PRs first read their own matching cache, then the target branch cache.
PR/candidate commits write separate caches; main/dev publication commits update
the baseline. The fingerprint includes the base-image digest, platform, and
dependency build inputs. Source-only changes still compile source while reusing
dependency layers. Caches live in SAIL GHCR. `ppu-populate-build-cache.yml` can warm
them on CPU; it is optional and has no periodic schedule.

## M890 golden values

The path is
`tests/functional_tests/test_cases/<model>/<case>/golden_values_dev_m890.json`.
Use the adjacent `model_config.yaml` by default; add `model_config_m890.yaml` only
for retained platform-parameter differences. Git versions the goldens without a
central baselines JSON or snapshot script.

`m890_model_config()` adapts launchers centrally: torchrun is the default, while
five existing FT-launcher cases retain their launcher. Historical `_2nd.json`
files retain sampling records; checkpoint-resume comparisons use the two stages
of the current run and do not establish fault-injection recovery coverage.
Lightweight observation and missing-asset skips do not count as numerical passes;
missing goldens or failed comparisons cannot silently pass.
Only upstream pytest performs numerical comparisons, including performance warmup
windows and supported metrics. The adapter records input digests and results;
aggregation checks result binding, repetitions, and execution completeness without
rerunning numerical comparison or checking out the tested source.

### Capture M890 golden candidates

Dispatch `cicd-ppu.yml` with write access on the target branch (`main` or `dev`).
Set `functional_capture_ref` to that same branch and `functional_capture_sha` to
its current full SHA. For dev, change existing commands to `--ref dev`. If the
branch advances while waiting, start a new capture on the updated SHA.

Set `test_kind=functional`, `functional_mode=regression`, `functional_repeat=1` and
`functional_scope=L0` or `all`. Batch capture selects eligible cases with existing
references on that branch. For a first capture, explicitly name an active recipe
with a supported configuration in `functional_cases=model/case`. Resume cases must
also pass step coverage and two-phase comparison.

Download `ppu-m890-goldens` and check the source branch, SHA, cases and `complete`
in `provenance.json`. Capture checks candidate integrity. Review the differences
and propose the new references in a separate PR against the source branch.

## Minimum validation

Install the dependencies declared in `ppu-control-tests.yml` in a Python 3.12 CPU
environment; no host GPU environment is needed. For adapter changes, run the
corresponding test files first and the retained regressions before merging:

```bash
python -m pytest -q -o addopts= .github/scripts/tests
```

After deployment, dispatch manual diagnostics from main or dev and select one
case at a time:

```bash
gh workflow run cicd-ppu.yml --repo flytiger-eco/Megatron-LM-for-sail --ref main \
  -f test_kind=functional -f functional_mode=assets -f functional_scope=all \
  -f functional_cases=gpt/gpt3_mcore_te_tp1_pp1_dist_optimizer_no_mmap_bin_files \
  -f functional_repeat=1 -f functional_timeout=15
```

After assets pass, change `functional_mode` to `regression` to request PPUs. This
case runs 50 steps on one eight-card worker. For one UT bucket, use
`test_kind=unit scope=full suite_family=nvidia-dev unit_bucket=tests/unit_tests/test_model_configs.py repeat=1`.
Check UT `failed=0`; for FT, check `numerical_validation=true`, `numeric_passed=1`,
and `numeric_failed=0`. CPU regressions, asset checks, and cache hits do not establish
training accuracy or performance acceptance.

The execution summary lists the target and control commits and each stage's result.
Start with the first failed stage. Skipped stages did not run. Retry only identified infrastructure
failures within the remaining case budget; do not hide numerical failures with
retries or golden changes. Keep historical debugging records in Git and Actions
rather than accumulating run logs in this maintenance guide.
