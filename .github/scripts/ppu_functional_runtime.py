"""Run unchanged upstream functional pipelines with isolated evidence and bounded retries."""

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

_spec = importlib.util.spec_from_file_location(
    "ppu_functional_results", Path(__file__).with_name("ppu_functional_results.py")
)
results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(results)
control = results.control


def proc_text(path: Path) -> str:
    """Read bounded /proc fields only; record permission or exit races as they are."""
    try:
        with path.open(errors="replace") as stream:
            return stream.read(16384)
    except OSError as error:
        return f"unavailable: {error}"


def process_family(root_pid: int, known: dict) -> dict:
    """Track descendants across setsid; keep session ownership to reap orphaned compiler workers."""
    table = {}
    for path in Path("/proc").glob("[0-9]*"):
        fields = proc_text(path / "stat").rsplit(")", 1)[-1].split()
        try:
            table[int(path.name)] = {
                "ppid": int(fields[1]),
                "pgid": int(fields[2]),
                "sid": int(fields[3]),
                "start": int(fields[19]),
            }
        except (ValueError, IndexError):
            continue
    sessions = {root_pid, *(row["sid"] for row in known.values())}
    selected = {
        pid: row
        for pid, row in table.items()
        if row["sid"] in sessions or (pid in known and known[pid]["start"] == row["start"])
    }
    while True:
        children = {
            pid: row
            for pid, row in table.items()
            if pid not in selected and row["ppid"] in selected
        }
        if not children:
            break
        selected.update(children)
    known.update(selected)
    return selected


def signal_family(root_pid: int, known: dict, sig: int) -> None:
    """Forward termination signals only to process groups of this
    launcher and its descendant sessions.
    """
    groups = {root_pid, *(row["pgid"] for row in process_family(root_pid, known).values())}
    for group in groups:
        if group <= 1 or group == os.getpgrp():
            raise ValueError("Refusing to signal the controller process group")
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


class ProcessRunner:
    """Forward cancellation and reap all descendant sessions so ranks or compiler
    workers cannot pollute later repeats.
    """

    def __init__(self):
        self.cancelled = False
        self.timed_out = False
        self.process = None
        self.known_processes = {}

    def cancel(self, signum, frame):
        # The signal handler only records state to avoid re-entering /proc enumeration or
        # process-spawn critical sections.
        self.cancelled = True

    def terminate(self):
        if self.process is not None:
            signal_family(self.process.pid, self.known_processes, signal.SIGTERM)

    def run(self, command, *, cwd, env, log, deadline):
        remaining = deadline - time.monotonic()
        if self.cancelled:
            return 143
        if remaining <= 0:
            self.timed_out = True
            return 124
        with log.open("a") as stream:
            self.process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.known_processes = {}
            try:
                while self.process.poll() is None:
                    process_family(self.process.pid, self.known_processes)
                    if self.cancelled or time.monotonic() >= deadline:
                        self.timed_out = not self.cancelled
                        return 143 if self.cancelled else 124
                    time.sleep(0.1)
                return 143 if self.cancelled else self.process.returncode
            finally:
                try:
                    # launcher early exits or controller errors must still
                    # reap descendants across setsid.
                    self.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    finally:
                        signal_family(self.process.pid, self.known_processes, signal.SIGKILL)
                    self.process.wait(timeout=10)
                finally:
                    self.process = None
                    self.known_processes = {}


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


@contextmanager
def repeat_environment(
    manifest: dict, root: Path, case: dict, directory: Path, attempt: int, repeat: int
) -> Iterator[dict]:
    config = control.m890_model_config(root / case["config_path"], case["name"])
    config.setdefault("ENV_VARS", {})["N_REPEAT"] = 1
    if case["observation"] == "golden_capture":
        config["ENV_VARS"]["SKIP_PYTEST"] = 1
    (directory / "model_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # Upstream consumes these through the environment; no arguments reach its eval parser.
    env = dict(os.environ)
    compiler_env = control.compiler_environment(manifest)
    config_env = config["ENV_VARS"]
    if any(
        key in config_env and str(config_env[key]) != value for key, value in compiler_env.items()
    ):
        raise ValueError("Model configuration conflicts with compiler environment policy")
    if "TORCHINDUCTOR_COMPILE_THREADS" in env or "TORCHINDUCTOR_COMPILE_THREADS" in config_env:
        raise ValueError("Functional compiler policy requires default parallel compilation")
    env.update(compiler_env)
    for key in (
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "SLURM_JOB_END_TIME",
        "SLURM_JOB_START_TIME",
        "RUN_CI_PHASE_INDEX",
        "KEY",
    ):
        env.pop(key, None)
    env.update(
        {
            "TRAINING_SCRIPT_PATH": str(root / case["training_script"]),
            "TRAINING_PARAMS_PATH": str(directory / "model_config.yaml"),
            "GOLDEN_VALUES_PATH": str(root / case["golden_path"]),
            "OUTPUT_PATH": str(directory),
            "TENSORBOARD_PATH": str(directory / "tensorboard"),
            "CHECKPOINT_SAVE_PATH": str(directory / "checkpoints"),
            "CHECKPOINT_LOAD_PATH": str(directory / "initial-checkpoints"),
            "DATA_PATH": str(control.paths.asset_root(manifest, "pod")),
            "DATA_CACHE_PATH": str(directory / "cache"),
            "HF_HOME": str(directory / "cache/huggingface"),
            "HF_HUB_CACHE": str(directory / "cache/huggingface/hub"),
            "HUGGINGFACE_HUB_CACHE": str(directory / "cache/huggingface/hub"),
            "TRANSFORMERS_CACHE": str(directory / "cache/huggingface/hub"),
            "PYTORCH_TRANSFORMERS_CACHE": str(directory / "cache/huggingface/hub"),
            "PYTORCH_PRETRAINED_BERT_CACHE": str(directory / "cache/huggingface/hub"),
            "HF_ASSETS_CACHE": str(directory / "cache/huggingface/assets"),
            "HF_MODULES_CACHE": str(directory / "cache/huggingface/modules"),
            "TORCH_HOME": str(directory / "cache/torch"),
            "CUDA_CACHE_PATH": str(directory / "cache/cuda"),
            "XDG_CACHE_HOME": str(directory / "cache/xdg"),
            "TRITON_CACHE_DIR": str(directory / "cache/triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(directory / "cache/inductor"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "RECORD_CHECKPOINTS": "false",
            "N_REPEAT": "1",
            "ENABLE_LIGHTWEIGHT_MODE": "true" if manifest["config"].get("lightweight") else "false",
            "SKIP_PYTEST": "0",
            "ALLOW_NONDETERMINISTIC_ALGO_ARG": "",
            "NUM_NODES": "1",
            "GPUS_PER_NODE": "8",
            "NODE_RANK": "0",
            "SLURM_NODEID": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29500",
            "RUN_CI_BARRIER_DIR": str(directory / "barriers"),
            "RUN_CI_BARRIER_ID": f"{attempt}-{repeat}",
            "PYTHONPATH": str(root),
            "PYTHONSAFEPATH": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTEST_PLUGINS": "ppu_functional_pytest",
            "PYTEST_ADDOPTS": "",
            "UV_PROJECT_ENVIRONMENT": sys.prefix,
            "UV_PYTHON": sys.executable,
            "UV_PYTHON_DOWNLOADS": "never",
            "UV_NO_SYNC": "1",
            "PPU_FUNCTIONAL_IDENTITY": json.dumps(manifest["identity"]),
            "PPU_FUNCTIONAL_CASE_ID": case["id"],
            "PPU_FUNCTIONAL_ATTEMPT": str(attempt),
            "PPU_FUNCTIONAL_REPEAT": str(repeat),
            "PPU_FUNCTIONAL_REPEAT_DIR": str(directory),
            "PPU_FUNCTIONAL_MANIFEST_SHA256": results.manifest_digest(manifest),
        }
    )
    for name in ("cache", "initial-checkpoints"):
        (directory / name).mkdir()
    if case["tokenizer_dependencies"]:
        cache_report = control.hf.populate(
            control.paths.asset_root(manifest, "pod"),
            Path(env["HF_HOME"]),
            case["tokenizer_dependencies"],
        )
        write_json(directory / "tokenizer-cache.json", cache_report)
    # multiprocessing creates AF_UNIX sockets under TMPDIR; NAS output paths
    # exceed the address length limit.
    # Only transient temporary files use a short per-repeat path; persistent caches, checkpoints and
    # evidence stay in the output directory.
    with tempfile.TemporaryDirectory(prefix="ppu-fn-", dir="/tmp") as temporary_directory:
        env.update({name: temporary_directory for name in ("TMPDIR", "TMP", "TEMP")})
        yield env


def run_repeat(manifest, root, case, directory, attempt, repeat, runner, deadline):
    directory.mkdir(parents=True)
    env = {}
    started = time.monotonic()
    exit_code = 1
    shell_exit_code = None
    extraction_exit_code = None
    error = ""
    try:
        with repeat_environment(manifest, root, case, directory, attempt, repeat) as env:
            command = ["bash", str(root / "tests/functional_tests/shell_test_utils/run_ci_test.sh")]
            exit_code = runner.run(
                command, cwd=root, env=env, log=directory / "driver.log", deadline=deadline
            )
            shell_exit_code = exit_code
            if exit_code == 0 and case["observation"]:
                for phase in range(1, results.phase_count(case) + 1):
                    logs = directory / "1/tensorboard"
                    if results.phase_count(case) == 2:
                        logs /= f"run_{phase}"
                    name = "observation.json" if phase == 1 else "observation_2nd.json"
                    command = [
                        sys.executable,
                        str(
                            root
                            / "tests/functional_tests/python_test_utils/get_test_results_from_tensorboard_logs.py"
                        ),
                        "--logs-dir",
                        str(logs),
                        "--train-iters",
                        str(case["effective_train_iters"]),
                        "--output-path",
                        str(directory / name),
                        "--is-normal-test",
                        "--step-size",
                        "1",
                    ]
                    extraction_env = {**env, "PYTEST_PLUGINS": ""}
                    exit_code = runner.run(
                        command,
                        cwd=root,
                        env=extraction_env,
                        log=directory / "driver.log",
                        deadline=deadline,
                    )
                    extraction_exit_code = exit_code
                    if exit_code != 0:
                        break
                if (
                    exit_code == 0
                    and case["observation"] == "golden_capture"
                    and results.phase_count(case) == 2
                ):
                    command = [
                        sys.executable,
                        "-m",
                        "pytest",
                        str(
                            root
                            / "tests/functional_tests/python_test_utils/test_pretraining_resume_checkpoint_pipeline.py"
                        ),
                        "--actual-values-first-run-path",
                        str(directory / "observation.json"),
                        "--actual-values-second-run-path",
                        str(directory / "observation_2nd.json"),
                        "--train-iters",
                        str(case["effective_train_iters"]),
                        "--model-config-path",
                        str(directory / "model_config.yaml"),
                    ]
                    if case["approximate"]:
                        command.append("--allow-nondeterministic-algo")
                    exit_code = runner.run(
                        command, cwd=root, env=env, log=directory / "driver.log", deadline=deadline
                    )
    except (OSError, ValueError) as exc:
        error = str(exc)
    finally:
        write_json(
            directory / "execution.json",
            {
                **results.identity_fields(manifest, case, attempt, repeat),
                "exit_code": exit_code,
                "shell_exit_code": shell_exit_code,
                "extraction_exit_code": extraction_exit_code,
                "cancelled": runner.cancelled,
                "timed_out": runner.timed_out,
                "duration_seconds": time.monotonic() - started,
                "runtime_config_sha256": control.sha256(directory / "model_config.yaml"),
                "launcher": case["launcher"],
                "launcher_internal_max_restarts": case["launcher_internal_max_restarts"],
                "temporary_directory": env.get("TMPDIR"),
                "compiler_environment": {key: env.get(key) for key in control.COMPILER_ENVIRONMENT},
                "error": error,
            },
        )
    try:
        if error:
            raise ValueError(error)
        if exit_code == 0:
            results.verify_runtime_config(root, case, directory)
        result = results.verify_repeat(manifest, case, directory, attempt, repeat)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        result = {"success": False, "classification": "integrity_error", "error": str(exc)}
    write_json(directory / "verification.json", result)
    return result


def run_case(
    manifest: dict, root: Path, case_id: str, directory: Path, *, runner=None, clock=time.monotonic
) -> dict:
    if (
        manifest.get("test_kind") != "functional"
        or manifest["config"]["functional_mode"] != "regression"
    ):
        raise ValueError("Training requires an explicit functional regression manifest")
    case = manifest["functional"][case_id]
    results.verify_source(manifest, root, case)
    directory.mkdir(parents=True, exist_ok=False)
    report = control.asset_report(
        manifest, control.paths.asset_root(manifest, "pod"), location="pod", case_id=case_id
    )
    control.write_asset_report(report, directory)
    if not report["ok"]:
        raise ValueError("PPU asset preflight failed; no training was started")
    runner = runner or ProcessRunner()
    started = clock()
    deadline = started + case["budget_seconds"]
    record = {
        "identity": manifest["identity"],
        "case_id": case_id,
        "manifest_sha256": results.manifest_digest(manifest),
        "attempts": 0,
        "complete": False,
        "cancelled": False,
        "timed_out": False,
        "success": False,
    }
    try:
        for attempt in range(1, case["max_attempts"] + 1):
            if runner.cancelled or clock() >= deadline:
                runner.timed_out = not runner.cancelled
                break
            record["attempts"] = attempt
            for repeat in range(1, case["repeat"] + 1):
                result = run_repeat(
                    manifest,
                    root,
                    case,
                    directory / f"attempt-{attempt}" / f"repeat-{repeat}",
                    attempt,
                    repeat,
                    runner,
                    deadline,
                )
                if not result["success"]:
                    break
            if result["success"]:
                record["success"] = True
                break
            if result["classification"] != "infrastructure_retryable":
                break
        record["complete"] = True
    finally:
        record.update(
            duration_seconds=clock() - started,
            cancelled=runner.cancelled,
            timed_out=runner.timed_out,
        )
        if (
            record["duration_seconds"] > case["budget_seconds"]
            or runner.cancelled
            or runner.timed_out
        ):
            record["success"] = False
        write_json(directory / "case-run.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = control.load_manifest(args.manifest)
    for key in ("target_sha", "control_sha"):
        if manifest["identity"][key] != os.environ[f"PPU_{key.upper()}"]:
            raise ValueError(f"Runtime identity mismatch: {key}")
    control.paths.root("PPU_POD_ASSETS_ROOT")
    runner = ProcessRunner()
    signal.signal(signal.SIGTERM, runner.cancel)
    signal.signal(signal.SIGINT, runner.cancel)
    record = run_case(
        manifest, args.root.resolve(), args.case_id, args.output.resolve(), runner=runner
    )
    raise SystemExit(0 if record["success"] else 1)


if __name__ == "__main__":
    main()
