# SAIL PPU CI

English | [中文](ppu-ci.cn.md)

Reuse NVIDIA recipes, UT/FT drivers, and numerical comparators. SAIL maintains
admission and test selection, the platform environment, runner/NAS integration,
M890 golden values, and result aggregation. Model tests remain in the upstream drivers.

## Flow and triggers

```mermaid
flowchart TD
    S[Existing sync workflow: publication succeeds] --> A[cicd-ppu: admission and pinned SHA]
    P[main/dev push, PR, merge queue] --> A
    A --> Q{Docs or CI orchestration only PR?}
    Q -->|Yes| X[Skip device tests]
    Q -->|No| C[ppu-execute: read recipes and plan]
    C --> D[CPU: asset preflight]
    C --> E[CPU: build and verify runtime bundle]
    E --> B[Stage bundle on NAS; validate on one PPU]
    B --> U[SAIL Pod: UT]
    U -->|Pass| F[SAIL Pod: upstream FT driver and comparators]
    D --> F
    F --> R[Aggregate results and update status]
```

- Synchronization keeps the existing candidate-PR flow for main and direct
  publication for dev. After publication, `sync_request` calls `cicd-ppu.yml`
  directly, without relying on a `GITHUB_TOKEN` push to trigger Actions.
- Ordinary pushes, synchronization, and PRs without scope labels run UT quick
  and FT L0 once, with a 30-minute training budget per case. `Run tests` selects
  lightweight observation; `Run functional tests` expands numerical testing to L1.
- Documentation and orchestration-only PRs skip device tests. Image, dependency,
  execution-script, recipe, golden, and model changes still require testing.
  The automatic combined path runs UT before FT and shares the runtime bundle;
  either failure fails the combined result.
- Manual `cicd-ppu.yml` dispatch supports a single UT bucket, FT assets, or FT
  regression. Assets mode does not train; release tags currently run UT only.
  Manual diagnostics use the trusted main/dev branches.
- `ppu-control-tests.yml` runs CPU script regressions for relevant PR paths or
  manual dispatch. It is independent of Build/UT/FT and does not consume PPUs.

`ppu_policy.py` owns the shared policy. `ppu_pr_authorize.py` reads GitHub state,
pins head/base/merge SHAs, and rechecks them after queueing so that stale results
cannot apply to a newer commit.

Keep `ppu-pr-request.yml` on both `main` and `dev`. It signals PR changes via
`pull_request` with no checkout or token permissions. The default branch's
`cicd-ppu.yml` receives `workflow_run` events for same-repository PRs, checks the
GitHub PR association, and fetches current branches, SHAs, draft state and labels
from the API. It runs the default branch's control code and consumes no artifacts
from the notification workflow. For forks, conflicts or missing notifications,
maintainers can dispatch manually after reviewing the code and resolving conflicts.

## Retrying and manually testing a PR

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

To start a new run, select `main` under Actions → CICD Megatron-LM (PPU) → Run workflow,
enter only `pr_number`, and keep the other defaults. CI resolves the current head/base SHAs.
The optional `pr_sha` and `pr_base_sha` inputs must be supplied together when pinning the initial request.

```bash
gh workflow run cicd-ppu.yml --repo flytiger-eco/Megatron-LM-for-sail --ref main -f pr_number=123
```

GitHub retries use the original workflow version. Runs created before this fix was merged need
one fresh dispatch through the entry point above. Golden capture retries preserve the selected
source SHA; review the provenance included with the candidate artifact.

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
Ordinary dependencies follow upstream declarations. PyPI artifacts use the Flytiger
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

Locate failures by stage: authorize / configure / assets / runtime-environment /
UT / FT. Retain logs and the corresponding SHA. Retry only identified infrastructure
failures within the remaining case budget; do not hide numerical failures with
retries or golden changes. Keep historical debugging records in Git and Actions
rather than accumulating run logs in this maintenance guide.
