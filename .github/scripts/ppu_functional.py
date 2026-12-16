"""Trusted functional selection, baseline validation and read-only asset preflight."""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
from pathlib import Path

BRANCH = "refs/heads/main"
BASELINES = Path("tests/functional_tests/test_cases")
PLATFORM = "m890"
# Keep the previously validated M890 launch behavior while sharing NVIDIA model configs.
# These five cases already used FT; the other M890 cases use the upstream torchrun default.
FT_LAUNCHER_CASES = {
    "gpt/gpt3_mcore_te_tp2_pp1_resume_torch_dist_multi_dist_optimizer_instances",
    "gpt/gpt3_mcore_te_tp4_pp1_resume_torch_dist_dist_optimizer_overlap_grad_reduce_param_gather",
    "moe/gpt3_mcore_te_tp1_pp2_resume_torch_dist_reshard_2x1x4_te_8experts2parallel_dist_optimizer",
    "moe/gpt3_mcore_te_tp2_pp1_resume_torch_dist_te_8experts2parallel_multi_dist_optimizer_instances",
    "moe/gpt3_moe_mcore_te_tp4_ep2_etp2_pp2_resume_torch_dist_dist_optimizer",
}
MODEL_CONFIG_OVERRIDES = {
    "gpt/gpt3_mcore_te_tp2_pp1_modelopt_distill_resume": "model_config_m890.yaml"
}
POD_ASSETS = "ppu://assets/pod"
CPU_ASSETS = "ppu://assets/cpu"
IMAGE = "pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.0-2.13.0-ubuntu24.04-cuda13.0-py312-20261001"
FUNCTIONAL_MANIFEST = "functional-manifest.json"
# Python 3.12.3 may inherit a locked shutdown lock when it forks again
# after the compile pool quiesces.
# Only disable pool quiescing and keep default parallel compilation; see pytorch/pytorch#200848.
COMPILER_ENVIRONMENT = {"TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL": "0"}
# dev retains these references after removing the H100 BERT recipe. Still validate
# every file and automatically use the recipe again if it returns.
RETIRED_REFERENCES = {
    "bert/bert_mcore_tp1_pp2",
    "bert/bert_mcore_tp1_pp4_vp2",
    "bert/bert_mcore_tp2_pp2",
    "bert/bert_mcore_tp2_pp2_local_spec",
    "bert/bert_mcore_tp2_pp2_resume_torch_dist",
    "bert/bert_mcore_tp2_pp2_resume_torch_dist_local_spec",
    "bert/bert_mcore_tp4_pp1",
}
SKIPPED_CASES = {
    "gpt/gpt3_mcore_te_tp2_pp1_modelopt_distill_resume": "teacher_checkpoint_unavailable",
    # Temporarily isolate the numerically unstable weekly FP8 case; keep its recipe and golden until
    # independent sampling accepts it.
    "gpt/gpt3_weekly_mcore_tp4_cp2_current_scaling_native_fp8_tp_sp_cp_tp_overlap": (
        "weekly_fp8_numerical_instability_temporarily_skipped"
    ),
}
ENTRYPOINTS = {
    "bert": "examples/bert/pretrain_bert.py",
    "t5": "examples/t5/pretrain_t5.py",
    "gpt": "pretrain_gpt.py",
    "moe": "pretrain_gpt.py",
    "mamba": "pretrain_hybrid.py",
    "flextron": "megatron/elastification/pretrain_hybrid_flex.py",
    "multimodal-llava": "pretrain_vlm.py",
    "qwen35-vl": "examples/multimodal_dev/pretrain_multimodal.py",
}
OUTPUT_VARIABLES = {
    "CHECKPOINT_SAVE_PATH",
    "CHECKPOINT_LOAD_PATH",
    "TENSORBOARD_PATH",
    "DATA_CACHE_PATH",
    "OUTPUT_PATH",
}
INPUT_ARGUMENTS = {
    "--data-path": "prefix",
    "--train-data-path": "prefix",
    "--valid-data-path": "prefix",
    "--test-data-path": "prefix",
    "--vocab-file": "file",
    "--merge-file": "file",
    "--tokenizer-model": "file",
    "--export-kd-teacher-load": "directory",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


policy = module_from_path("ppu_policy", Path(__file__).with_name("ppu_policy.py"))

# Compatibility exports used by planners and callers; the policy has one owner.
TIERS = policy.FUNCTIONAL_TIERS
SCOPE_LABELS = policy.SCOPE_LABELS
EVENT_POLICIES = policy.FUNCTIONAL_EVENT_POLICIES
DEFAULTS = policy.FUNCTIONAL_DEFAULTS
positive = policy.positive
validate_route = policy.validate_route
event_policy = policy.event_policy
functional_request = policy.functional_request

hf = module_from_path("ppu_functional_hf", Path(__file__).with_name("ppu_functional_hf.py"))
paths = module_from_path("ppu_functional_paths", Path(__file__).with_name("ppu_ci_paths.py"))


def enabled(value) -> bool:
    return str(value).lower() in ("true", "1")


def authorization_trigger(authorization: dict) -> str:
    event = authorization.get("event_name")
    if event == "workflow_dispatch" and authorization.get("base_ref") == policy.VALIDATION_REF:
        return "push"
    if event in ("push", "merge_group"):
        return event
    if authorization.get("pr_number") and event in (
        "workflow_run", "pull_request_target", "workflow_dispatch"
    ):
        return "pr"
    raise ValueError("Combined functional runs require a main push, merge queue, or PR trigger")


def functional_label(config: dict) -> str:
    kind = "lightweight" if config["lightweight"] else "numeric"
    return f"functional {config['scope']} {kind} x{config['repeat']}"


def select_config(inputs: dict, policy: dict | None = None) -> dict:
    if policy is not None:
        if inputs:
            raise ValueError("Automatic functional policies do not accept manual inputs")
        return {
            **select_config({"functional_mode": "regression"}),
            "scope": policy["functional_scope"],
            "requested_cases": policy.get("requested_cases", ["all"]),
            "cadence": policy["cadence"],
            "lightweight": policy["lightweight"],
            "repeat": positive(policy["repeat"], "functional_repeat", 10),
            "timeout": positive(policy["timeout"], "functional_timeout", 1380),
            "trigger_kind": policy["trigger"],
        }
    config = functional_request(inputs)
    return {
        **config,
        "image": IMAGE,
        "data_path": POD_ASSETS,
        "cpu_data_path": CPU_ASSETS,
        **(
            {"compiler_environment": dict(COMPILER_ENVIRONMENT)}
            if config["functional_mode"] == "regression"
            else {}
        ),
    }


def compiler_environment(manifest: dict) -> dict:
    """Require the compiler adaptation bound into every regression plan."""
    config = manifest["config"]
    if (
        manifest.get("test_kind") != "functional"
        or config.get("functional_mode") != "regression"
        or config.get("compiler_environment") != COMPILER_ENVIRONMENT
    ):
        raise ValueError("Invalid functional compiler environment policy")
    return dict(COMPILER_ENVIRONMENT)


def safe_file(root: Path, relative: str | Path) -> Path:
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe source file: {relative}")
    return path


def load_recipes(control: Path) -> list:
    import yaml

    parser = module_from_path(
        "ppu_functional_recipe_parser", control / "tests/test_utils/python_scripts/recipe_parser.py"
    )
    rows = []
    recipes_dir = control / "tests/test_utils/recipes"
    recipe_paths = (
        (path, platform)
        for directory, platform in (("h100", "dgx_h100"), ("m890", PLATFORM))
        for path in sorted((recipes_dir / directory).glob("*.yaml"))
    )
    for path, platform in recipe_paths:
        recipe = yaml.safe_load(path.read_text())
        if recipe.get("format_version") != 1 or recipe.get("type") != "basic":
            raise ValueError(f"Unsupported recipe: {path.name}")
        if "tests/functional_tests/shell_test_utils/run_ci_test.sh" not in recipe.get(
            "spec", {}
        ).get("script", ""):
            continue
        for product in recipe.get("products", []):
            if len(product.get("test_case", [])) != 1 or not product.get("products"):
                raise ValueError(f"Recipe requires explicit products adaptation: {path.name}")
        for row in parser.filter_by_environment(parser.load_and_flatten(str(path)), "dev"):
            spec = dict(row.spec)
            if spec.get("platforms") != platform:
                continue
            spec["recipe_path"] = path.relative_to(control).as_posix()
            spec["recipe_sha256"] = sha256(path)
            rows.append(spec)
    return rows


def input_assets(config: dict) -> list:
    """Resolve known path variables only; never execute BEFORE_SCRIPT or shell text."""
    requirements = {}
    for section, arguments in config.items():
        if not re.fullmatch(r"MODEL_ARGS(?:_\d+)?", section):
            continue
        if not isinstance(arguments, dict):
            raise ValueError(f"{section} must be a mapping")
        for argument, value in arguments.items():
            if not isinstance(value, str):
                continue
            variables = set(
                re.findall(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))", value)
            )
            variables = {left or right for left, right in variables}
            if variables - OUTPUT_VARIABLES - {"DATA_PATH"}:
                raise ValueError(f"Unresolved asset variable in {section}.{argument}: {value}")
            if argument not in INPUT_ARGUMENTS:
                if "DATA_PATH" in variables:
                    raise ValueError(f"Unknown asset argument: {section}.{argument}")
                continue
            if argument.endswith("data-path") and enabled(arguments.get("--mock-data", False)):
                continue
            values = shlex.split(value)
            for token in values:
                if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token):
                    continue
                match = re.fullmatch(r"\$(?:\{DATA_PATH\}|DATA_PATH)/([A-Za-z0-9_./-]+)", token)
                if not match or ".." in Path(match[1]).parts:
                    raise ValueError(
                        f"Asset requires explicit path mapping: {section}.{argument}={token}"
                    )
                relative = match[1]
                kind = INPUT_ARGUMENTS[argument]
                for suffix in ((".bin", ".idx") if kind == "prefix" else ("",)):
                    key = (relative + suffix, "file" if kind == "prefix" else kind)
                    requirements.setdefault(key, set()).add(f"{section}.{argument}")
    return [
        {"relative_path": path, "kind": kind, "purposes": sorted(purposes)}
        for (path, kind), purposes in sorted(requirements.items())
    ]


def tokenizer_dependencies(root: Path, config: dict, entrypoint: str) -> list:
    """Statically read the original entry-point defaults and HF repository names; never import the
    training stack or probe/download caches.
    """
    sections = ["MODEL_ARGS"]
    if config["TEST_TYPE"] == "ckpt-resume" and "MODEL_ARGS_2" in config:
        sections.append("MODEL_ARGS_2")
    null_tokenizers = ("NullTokenizer", "NullMultimodalTokenizer")
    if all(config[section].get("--tokenizer-type") in null_tokenizers for section in sections):
        return []

    defaults = []
    for node in ast.walk(ast.parse(safe_file(root, entrypoint).read_text())):
        if isinstance(node, ast.keyword) and node.arg == "args_defaults":
            value = ast.literal_eval(node.value)
            if isinstance(value, dict) and "tokenizer_type" in value:
                defaults.append(value["tokenizer_type"])
    if len(set(defaults)) != 1:
        raise ValueError(f"Ambiguous original tokenizer default: {entrypoint}")
    source = "megatron/core/tokenizers/text/libraries/megatron_hf_tokenizer.py"
    maps = []
    for node in ast.parse(safe_file(root, source).read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MEGATRON_CONFIG_MAP"
            for target in node.targets
        ):
            maps.append(ast.literal_eval(node.value))
    if len(maps) != 1 or not isinstance(maps[0], dict):
        raise ValueError("Unable to read original Megatron tokenizer repository mapping")
    requirements = []
    for section in sections:
        arguments = config[section]
        kind = arguments.get("--tokenizer-type", defaults[0])
        if kind in null_tokenizers:
            continue
        if kind not in maps[0]:
            raise ValueError(f"Tokenizer assets require explicit adaptation: {section}/{kind}")
        # With vocab/merges provided, the original implementation still calls
        # AutoTokenizer.from_pretrained(repository).
        # Fixed sources come from a separate lock file in trusted control; an explicit vocab
        # does not mean the cache is ready.
        requirements.append(
            {
                "section": section,
                "tokenizer_type": kind,
                "repository": maps[0][kind]["tokenizer_name"],
                "purpose": f"{section}.--tokenizer-type (original AutoTokenizer metadata)",
                "status": "source_mapping_required",
            }
        )
    return requirements


def read_metrics(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate golden key: {key}")
            result[key] = value
        return result

    content = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(content, dict) or not content:
        raise ValueError(f"Empty or malformed golden: {path}")
    result = {}
    for name, metric in content.items():
        if (
            not isinstance(metric, dict)
            or not isinstance(metric.get("values"), dict)
            or not metric["values"]
        ):
            raise ValueError(f"Invalid metric structure: {path}/{name}")
        start = positive(metric.get("start_step"), "start_step", 10**9)
        end = positive(metric.get("end_step"), "end_step", 10**9)
        interval = positive(metric.get("step_interval"), "step_interval", 10**9)
        precision = metric.get("value_precision", "rounded_5_decimal_places")
        if precision not in ("rounded_5_decimal_places", "full") or start > end:
            raise ValueError(f"Invalid metric metadata: {path}/{name}")
        values = {}
        for key, value in metric["values"].items():
            step = positive(key, "metric step", 10**9)
            if not start <= step <= end or type(value) not in (float, int, str):
                raise ValueError(f"Invalid sample: {path}/{name}/{key}")
            if isinstance(value, str) and value.lower() not in ("nan", "inf", "-inf"):
                raise ValueError(f"Invalid sample value: {path}/{name}/{key}")
            values[step] = value
        grid = {start} | {step for step in range(start + 1, end + 1) if step % interval == 0}
        if set(values) != grid:
            raise ValueError(
                f"Metric sampling grid has missing or unexpected points: {path}/{name}"
            )
        result[name] = {
            "start_step": start,
            "end_step": end,
            "step_interval": interval,
            "value_precision": precision,
            "values": values,
        }
    return result


def finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def model_config_path(name: str) -> Path:
    return BASELINES / name / MODEL_CONFIG_OVERRIDES.get(name, "model_config.yaml")


def m890_model_config(path: Path, name: str) -> dict:
    """Apply only the M890 launcher policy to a checked-in model configuration."""
    import yaml

    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("MODEL_ARGS"), dict):
        raise ValueError(f"Invalid M890 model configuration: {name}")
    if config.get("LAUNCHER", "torchrun") not in ("torchrun", "ft_launcher"):
        raise ValueError(f"Unsupported launcher: {name}/{config['LAUNCHER']}")
    if name in FT_LAUNCHER_CASES:
        config["LAUNCHER"] = "ft_launcher"
    else:
        config.pop("LAUNCHER", None)
    return config


def baseline_inventory(root: Path) -> list[str]:
    """Discover M890 goldens in the upstream case tree; Git owns their revisions."""
    files = set()
    primary = f"golden_values_dev_{PLATFORM}.json"
    secondary = f"golden_values_dev_{PLATFORM}_2nd.json"
    for path in sorted((root / BASELINES).glob(f"*/*/golden_values_dev_{PLATFORM}*.json")):
        relative = path.relative_to(root)
        if path.name not in (primary, secondary):
            raise ValueError(f"Unexpected M890 golden filename: {relative}")
        read_metrics(safe_file(root, relative))
        name = path.parent.relative_to(root / BASELINES).as_posix()
        # A secondary golden is provenance only; it cannot replace the numeric reference.
        safe_file(root, BASELINES / name / primary)
        config = safe_file(root, model_config_path(name))
        files.update(
            (
                relative.relative_to(BASELINES).as_posix(),
                config.relative_to(root / BASELINES).as_posix(),
            )
        )
    if not files:
        raise ValueError("M890 baseline inventory is empty")
    return sorted(files)


def describe_case(root: Path, name: str, specs: list, config: dict) -> dict:
    model, case = name.split("/")
    normalized = []
    for spec in specs:
        normalized.append(
            {key: value for key, value in spec.items() if key not in ("scope", "cadence")}
        )
    if any(row != normalized[0] for row in normalized[1:]):
        raise ValueError(f"Conflicting recipes for {name}/dev")
    spec = specs[0]
    entries = re.findall(r'TRAINING_SCRIPT_PATH=([^\s"\']+)', spec.get("script", ""))
    if len(entries) != 1 or entries[0] != ENTRYPOINTS.get(Path(spec["recipe_path"]).stem):
        raise ValueError(f"Training entrypoint requires explicit adaptation: {name}: {entries}")
    safe_file(root, entries[0])
    directory = BASELINES / name
    path = safe_file(root, model_config_path(name))
    model_config = m890_model_config(path, name)
    test_type = model_config.get("TEST_TYPE")
    if (
        test_type not in ("regular", "ckpt-resume")
        or model_config.get("MODE", "pretraining") != "pretraining"
    ):
        raise ValueError(f"Unsupported PPU test type: {name}/{test_type}")
    if model_config.get("TEST_EVALUATION", "pass") != "pass":
        raise ValueError(f"Expected failures cannot count as PPU regression: {name}")
    env = model_config.get("ENV_VARS", {})
    lightweight = config.get("lightweight", False) or enabled(
        env.get("ENABLE_LIGHTWEIGHT_MODE", False)
    )
    skip = enabled(env.get("SKIP_PYTEST", False))
    capture = bool(config.get("golden_capture_sha"))
    if capture and (lightweight or skip):
        raise ValueError(f"Golden capture requires a full numeric case: {name}")
    observation = (
        "golden_capture"
        if capture
        else "lightweight" if lightweight else "SKIP_PYTEST" if skip else ""
    )
    repeat = 1 if observation else config["repeat"]
    if "N_REPEAT" in env and int(env["N_REPEAT"]) != repeat:
        raise ValueError(f"PPU configuration overrides required repeats: {name}")
    iters = positive(model_config["MODEL_ARGS"].get("--train-iters"), "train-iters", 10**9)
    metrics = model_config.get("METRICS", ["lm loss", "num-zeros"])
    if not isinstance(metrics, list) or not metrics or len(set(metrics)) != len(metrics):
        raise ValueError(f"Invalid metric selection: {name}")
    golden_path = directory / f"golden_values_dev_{PLATFORM}.json"
    golden_file = None if capture else safe_file(root, golden_path)
    golden = read_metrics(golden_file) if golden_file else {}
    if not observation and set(metrics) - golden.keys():
        raise ValueError(f"Required metrics missing from golden: {name}")
    if not observation and any(
        golden[metric]["end_step"] < iters for metric in metrics if metric != "iteration-time"
    ):
        raise ValueError(f"Golden ends before configured training completes: {name}")
    second = root / directory / f"golden_values_dev_{PLATFORM}_2nd.json"
    if not capture and second.exists():
        read_metrics(safe_file(root, second.relative_to(root)))
    seconds = positive(
        spec.get("time_limit_override", config["timeout"] * 60),
        "functional budget seconds",
        1380 * 60,
    )
    launcher = model_config.get("LAUNCHER", "torchrun")
    if launcher not in ("torchrun", "ft_launcher"):
        raise ValueError(f"Unsupported launcher: {name}/{launcher}")
    return {
        "name": name,
        "model": model,
        "case": case,
        "environment": "dev",
        "platform": PLATFORM,
        "cards": 8,
        "upstream_nodes": spec.get("nodes"),
        "upstream_gpus": spec.get("gpus"),
        "recipe_path": spec["recipe_path"],
        # Capture selects from main; the pinned source checkout supplies the executable and config.
        "recipe_sha256": None if capture else sha256(safe_file(root, spec["recipe_path"])),
        "scopes": sorted({row["scope"] for row in specs}),
        "cadence": sorted({cadence for row in specs for cadence in row["cadence"]}),
        "training_script": entries[0],
        "training_script_sha256": sha256(root / entries[0]),
        "config_path": path.relative_to(root).as_posix(),
        "config_sha256": sha256(path),
        "golden_path": golden_path.as_posix(),
        "golden_sha256": sha256(golden_file) if golden_file else None,
        "second_golden_path": (
            second.relative_to(root).as_posix() if not capture and second.exists() else None
        ),
        "second_golden_sha256": sha256(second) if not capture and second.exists() else None,
        "second_golden_role": "provenance_only_not_resume_reference",
        "test_type": test_type,
        "train_iters": iters,
        "effective_train_iters": 4 if lightweight else iters,
        "repeat": repeat,
        "requested_repeat": config["repeat"],
        "observation": observation,
        "metrics": metrics,
        "approximate": enabled(env.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO", 0))
        or enabled(env.get("NON_DETERMINSTIC_RESULTS", 0)),
        "launcher": launcher,
        "launcher_internal_max_restarts": 3 if launcher == "ft_launcher" else 0,
        "tokenizer_dependencies": tokenizer_dependencies(root, model_config, entries[0]),
        "budget_seconds": seconds,
        "action_minutes": 7140,
        "job_minutes": 7200,
        "max_attempts": 3,
        "assets": input_assets(model_config),
    }


def catalogue(root: Path, control: Path, config: dict) -> dict:
    capture = bool(config.get("golden_capture_sha"))
    reference = control if capture else root
    files = baseline_inventory(reference)
    names = sorted({str(Path(path).parent) for path in files})
    rows = load_recipes(control)
    tokenizer_sources = hf.load_sources(control)
    by_name = {}
    for row in rows:
        by_name.setdefault(f"{row.get('model')}/{row.get('test_case')}", []).append(row)
    unknown = set(names) - by_name.keys() - RETIRED_REFERENCES
    if unknown:
        raise ValueError(f"PPU goldens have no DEV recipe match: {sorted(unknown)}")
    selected, disabled, ignored, outside, skipped = {}, [], [], [], []
    requested = config["requested_cases"]
    if requested != ["all"] and set(requested) - by_name.keys():
        raise ValueError(f"Unknown requested cases: {sorted(set(requested) - by_name.keys())}")
    # GitLab's `mr` scope is not an L-tier alias; it is selected only when explicitly requested.
    tiers = ("mr",) if config["scope"] == "mr" else TIERS
    cadence = config.get("cadence", "bypass")
    for name, specs in sorted(by_name.items()):
        active = [row for row in specs if row.get("scope") in tiers]
        eligible = (
            active
            if config["scope"] == "all"
            else [row for row in active if row["scope"] == config["scope"]]
        )
        if cadence != "bypass":
            eligible = [row for row in eligible if cadence in row["cadence"]]
        if not active:
            scopes = sorted({row.get("scope", "") for row in specs})
            if any("broken" in scope or "disabled" in scope for scope in scopes):
                disabled.append({"name": name, "scopes": scopes, "reason": "upstream_disabled"})
            else:
                outside.append(name)
            continue
        if not eligible:
            outside.append(name)
            continue
        has_config = (root / model_config_path(name)).is_file()
        has_golden = (reference / BASELINES / name / f"golden_values_dev_{PLATFORM}.json").is_file()
        if not has_golden:
            if (requested == ["all"] or name in requested) and (
                control / BASELINES / name / f"golden_values_dev_{PLATFORM}.json"
            ).is_file():
                raise ValueError(f"Selected M890 golden is missing from the target: {name}")
            ignored.append({"name": name, "reason": "missing_PPU_golden"})
            continue
        if not has_config and not (capture and name in SKIPPED_CASES):
            raise ValueError(f"PPU golden has no configuration: {name}")
        if requested != ["all"] and name not in requested:
            continue
        if name in SKIPPED_CASES:
            skipped.append(
                {
                    "name": name,
                    "scopes": sorted({row["scope"] for row in eligible}),
                    "reason": SKIPPED_CASES[name],
                }
            )
            continue
        row = describe_case(root, name, eligible, config)
        for dependency in row["tokenizer_dependencies"]:
            source = tokenizer_sources.get(dependency["repository"])
            if source:
                dependency.update(source=source, status="fixed_source")
        fixed = [item for item in row["tokenizer_dependencies"] if item.get("source")]
        row["assets"].extend(hf.asset_requirements(fixed))
        row["id"] = f"functional-{len(selected):03d}"
        selected[row["id"]] = row
    if requested != ["all"]:
        unavailable = set(requested) & (set(outside) | {row["name"] for row in disabled})
        if unavailable:
            raise ValueError(
                f"Requested cases outside active selected scope: {sorted(unavailable)}"
            )
    if not selected and skipped:
        raise ValueError(f"No runnable functional cases; explicitly skipped: {skipped}")
    if not selected or len(selected) > 256:
        raise ValueError("Functional execution set must contain 1..256 cases with PPU goldens")
    return {
        "functional": selected,
        "coverage": {
            "ignored_missing_golden": ignored,
            "upstream_disabled": disabled,
            "skipped_by_policy": skipped,
            "outside_scope": outside,
            "baseline_configs": len(names),
            "baseline_files": len(files),
            "baseline_not_selected": [
                {
                    "name": name,
                    "scopes": sorted({row["scope"] for row in by_name.get(name, [])}),
                    "reason": "retired_recipe" if name not in by_name else SKIPPED_CASES.get(
                        name,
                        (
                            "upstream_disabled"
                            if name in {row["name"] for row in disabled}
                            else "outside_requested_scope_or_cases"
                        ),
                    ),
                }
                for name in names
                if name not in {row["name"] for row in selected.values()}
            ],
        },
        "tokenizer_lock_sha256": sha256(control / hf.LOCK) if tokenizer_sources else None,
    }


def emit(key: str, value) -> None:
    if not isinstance(value, str):
        value = json.dumps(value, separators=(",", ":"))
    print(f"{key}={value}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            stream.write(f"{key}={value}\n")


def build_manifest(root: Path, control: Path, config: dict, identity: dict) -> dict:
    for key in ("target_sha", "control_sha"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(identity.get(key, ""))):
            raise ValueError(f"Invalid functional identity: {key}")
    if config.get("golden_capture_sha") not in (None, identity["target_sha"]):
        raise ValueError("Golden capture target differs from the authorized source SHA")
    positive(identity.get("run_id"), "run_id", 10**18)
    positive(identity.get("run_attempt"), "run_attempt", 10**9)
    manifest = {
        "schema_version": 2,
        "test_kind": "functional",
        "config": config,
        "identity": identity,
        **catalogue(root, control, config),
    }
    protected = [
        "tests/test_utils/python_scripts/recipe_parser.py",
        "megatron/core/tokenizers/utils/build_tokenizer.py",
        "megatron/core/tokenizers/text/libraries/megatron_hf_tokenizer.py",
        "megatron/core/tokenizers/text/libraries/huggingface_tokenizer.py",
    ]
    protected += [
        f"tests/functional_tests/shell_test_utils/{name}"
        for name in ("run_ci_test.sh", "_run_training.sh")
    ]
    protected += [
        f"tests/functional_tests/python_test_utils/{name}"
        for name in (
            "common.py",
            "conftest.py",
            "get_test_results_from_tensorboard_logs.py",
            "test_pretraining_regular_pipeline.py",
            "test_pretraining_resume_checkpoint_pipeline.py",
        )
    ]
    recipes = sorted({case["recipe_path"] for case in manifest["functional"].values()})
    source_files = protected if config.get("golden_capture_sha") else protected + recipes
    manifest["source_files"] = {name: sha256(safe_file(root, name)) for name in source_files}
    manifest["control_files"] = {
        name: sha256(safe_file(control, name)) for name in protected + recipes
    }
    return manifest


def emit_matrix(manifest: dict) -> None:
    emit(
        "functional_matrix",
        {
            "include": [
                {key: row[key] for key in ("id", "name", "cards", "action_minutes", "job_minutes")}
                for row in manifest["functional"].values()
            ]
        },
    )


def generate(root: Path, control: Path, config: dict, identity: dict, output: Path) -> dict:
    manifest = build_manifest(root, control, config, identity)
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for key in (
        "build",
        "unit_test",
        "scope",
        "threshold_percent",
        "suite_family",
        "test_kind",
        "functional_mode",
    ):
        emit(key, config[key])
    emit("config", config)
    emit("unit_matrix", {"include": [{"id": "unused"}]})
    emit_matrix(manifest)
    return manifest


def combine(root: Path, control: Path, output: Path) -> dict:
    """Attach an automatic functional plan to the UT manifest; both share one Build."""
    authorization = json.loads((output / "authorization.json").read_text())
    if authorization.get("allowed") is not True or authorization.get("test_kind") != "combined":
        raise ValueError("Combined functional configuration requires an authorized combined run")
    trigger, labels = authorization_trigger(authorization), authorization.get("labels", [])
    policy = event_policy(trigger, labels)
    if (
        policy is None
        or authorization.get("functional_policy") != policy
        or (trigger != "pr" and labels)
    ):
        raise ValueError("Authorized functional policy does not match the trusted trigger policy")
    top = json.loads((output / "manifest.json").read_text())
    if (
        top.get("schema_version") != 3
        or "test_kind" in top
        or top["config"].get("build") is not True
    ):
        raise ValueError("Combined runs require a UT manifest with a shared Build")
    identity = {
        key: authorization[key] for key in ("target_sha", "control_sha", "run_id", "run_attempt")
    }
    if any(top["identity"].get(key) != identity[key] for key in ("target_sha", "control_sha")):
        raise ValueError("UT and functional plans have different commit identities")
    top["identity"].update({key: identity[key] for key in ("run_id", "run_attempt")})
    config = select_config({}, policy)
    content = json.dumps(build_manifest(root, control, config, identity), indent=2) + "\n"
    (output / FUNCTIONAL_MANIFEST).write_text(content)
    top.update(
        schema_version=4,
        test_kind="combined",
        functional_plan={
            "path": FUNCTIONAL_MANIFEST,
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
        },
    )
    (output / "manifest.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    manifest = load_manifest(output / "manifest.json")
    emit("test_kind", "combined")
    emit("functional_mode", "regression")
    emit("functional_label", functional_label(config))
    emit_matrix(manifest)
    return manifest


def load_manifest(path: Path) -> dict:
    """Return the functional plan of a functional or combined manifest after verification."""
    manifest = json.loads(path.read_text())
    if manifest.get("test_kind") == "functional":
        paths.require_current(manifest)
        return manifest
    plan = manifest.get("functional_plan")
    if (
        manifest.get("schema_version") != 4
        or manifest.get("test_kind") != "combined"
        or not isinstance(plan, dict)
        or set(plan) != {"path", "sha256"}
        or plan["path"] != FUNCTIONAL_MANIFEST
    ):
        raise ValueError("Manifest does not contain a trusted functional plan")
    sidecar = path.with_name(FUNCTIONAL_MANIFEST)
    if sidecar.is_symlink() or not sidecar.is_file():
        raise ValueError("Functional plan is missing or not a regular file")
    content = sidecar.read_bytes()
    if hashlib.sha256(content).hexdigest() != plan["sha256"]:
        raise ValueError("Functional plan does not match the combined manifest digest")
    functional = json.loads(content)
    if functional.get("test_kind") != "functional":
        raise ValueError("Invalid functional plan structure")
    paths.require_current(functional)
    for key in ("target_sha", "control_sha", "run_id", "run_attempt"):
        if functional["identity"][key] != manifest["identity"].get(key):
            raise ValueError(f"Functional plan identity mismatch: {key}")
    return functional


def check_asset(root: Path, requirement: dict) -> dict:
    path = root / requirement["relative_path"]
    result = {
        **requirement,
        "checked_path": str(path),
        "exists": False,
        "readable": False,
        "size": None,
        "ok": False,
        "reason": "",
    }
    try:
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Asset path escapes the configured root")
        stat = path.stat()
        result.update(exists=True, readable=os.access(path, os.R_OK), size=stat.st_size)
        if not result["readable"]:
            raise ValueError("Asset is not readable")
        if requirement["kind"] == "directory":
            if not path.is_dir() or not os.access(path, os.X_OK):
                raise ValueError("Asset is not an accessible directory")
            if next(path.iterdir(), None) is None:
                raise ValueError("Asset directory is empty")
        elif not path.is_file() or stat.st_size == 0:
            raise ValueError("Asset is not a nonempty regular file")
        if requirement.get("tokenizer_cache"):
            content = hf.checked_bytes(
                root,
                requirement["relative_path"],
                {"size": requirement["expected_size"], "sha256": requirement["expected_sha256"]},
            )
            result["sha256"] = hf.digest(content)
        result["ok"] = True
    except (OSError, ValueError) as exc:
        result["reason"] = str(exc)
    return result


def validate_tokenizer_assets(case: dict) -> list:
    fixed = [item for item in case["tokenizer_dependencies"] if item.get("source")]
    expected = hf.asset_requirements(fixed)
    actual = [item for item in case["assets"] if item.get("tokenizer_cache")]
    if actual != expected:
        raise ValueError("Tokenizer asset requirements differ from the fixed source lock")
    return expected


def asset_report(
    manifest: dict, root: Path, *, location: str = "cpu", case_id: str | None = None
) -> dict:
    rows = manifest["functional"]
    if case_id:
        rows = {case_id: rows[case_id]}
    for case in rows.values():
        validate_tokenizer_assets(case)
    root_check = check_asset(
        root, {"relative_path": ".", "kind": "directory", "purposes": ["asset_root"]}
    )
    cases = [
        {
            "id": key,
            "name": case["name"],
            "observation": case["observation"],
            "assets": [check_asset(root, requirement) for requirement in case["assets"]],
            "unresolved_dependencies": [
                {
                    **requirement,
                    "relative_path": None,
                    "checked_path": None,
                    "exists": None,
                    "readable": None,
                    "size": None,
                    "ok": False,
                    "reason": (
                        "HF tokenizer fixed-revision source lock is not provisioned; the isolated "
                        "offline cache cannot be populated. No files were guessed or downloaded."
                    ),
                }
                for requirement in case["tokenizer_dependencies"]
                if requirement.get("status") != "fixed_source" or not requirement.get("source")
            ],
        }
        for key, case in rows.items()
    ]
    ok = root_check["ok"] and all(
        not case["unresolved_dependencies"] and all(asset["ok"] for asset in case["assets"])
        for case in cases
    )
    return {
        "schema_version": 2,
        "identity": manifest["identity"],
        "location": location,
        "root": root_check,
        "pod_data_path": manifest["config"]["data_path"],
        "cases": cases,
        "coverage": manifest["coverage"],
        "ok": ok,
        "numerical_validation": False,
        "result": (
            "assets_ready"
            if ok
            else (
                "cpu_preflight_unreachable"
                if location == "cpu" and not root_check["ok"]
                else (
                    "asset_source_mapping_required"
                    if any(case["unresolved_dependencies"] for case in cases)
                    else "asset_layout_error"
                )
            )
        ),
    }


def public_asset_report(report: dict) -> dict:
    """Publish checked facts without disclosing the physical asset root."""
    root = report["root"]["checked_path"]
    reference = paths.LOGICAL[report["location"]]

    def convert(value):
        if isinstance(value, str):
            return paths.redact(value.replace(root, reference))
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        return value

    return convert(report)


def write_asset_report(report: dict, output: Path) -> None:
    report = public_asset_report(report)
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets-report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "## PPU functional asset preflight",
        f"Result: {report['result']}. Numerical tests were not executed.",
        f"Checked root: `{report['root']['checked_path']}`",
        f"Root error: {report['root']['reason'] or 'none'}",
        f"Selected cases: {len(report['cases'])}; observations: {sum(bool(case['observation']) for case in report['cases'])}.",
        f"Ignored without PPU golden: {len(report['coverage']['ignored_missing_golden'])}; upstream disabled: {len(report['coverage']['upstream_disabled'])}.",
        "| Case | Purpose | Expected relative path | Checked path | Exists | Readable | Bytes | Result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case in report["cases"]:
        if not case["assets"] and not case["unresolved_dependencies"]:
            lines.append(
                f"| {case['name']} | mock data; no input assets | — | — | — | — | — | ready |"
            )
        for asset in case["assets"]:
            lines.append(
                f"| {case['name']} | {', '.join(asset['purposes'])} | {asset['relative_path']} | {asset['checked_path']} | {asset['exists']} | {asset['readable']} | {asset['size']} | {'ready' if asset['ok'] else asset['reason']} |"
            )
        for dependency in case["unresolved_dependencies"]:
            lines.append(
                f"| {case['name']} | {dependency['purpose']}: {dependency['repository']} | unconfirmed | not checked | unknown | unknown | — | {dependency['reason']} |"
            )
    lines.append("")
    lines.extend(
        f"- Skipped by policy: `{case['name']}` ({case['reason']}); not executed or counted as passed."
        for case in report["coverage"].get("skipped_by_policy", [])
    )
    lines.extend(
        f"- Observation only: `{case['name']}` ({case['observation']}); excluded from the numerical pass rate."
        for case in report["cases"]
        if case["observation"]
    )
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "result": report["result"],
                "cases": len(report["cases"]),
                "skipped_by_policy": len(report["coverage"].get("skipped_by_policy", [])),
                "numerical_validation": False,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("configure", "assets", "combine"))
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("PPU_SOURCE_ROOT", Path(__file__).resolve().parents[2])),
    )
    parser.add_argument(
        "--control",
        type=Path,
        default=Path(os.environ.get("PPU_CONTROL_ROOT", Path(__file__).resolve().parents[2])),
    )
    parser.add_argument("--output", type=Path, default=Path(".ppu-ci"))
    parser.add_argument("--location", choices=("cpu", "pod"), default="cpu")
    parser.add_argument("--case-id")
    args = parser.parse_args()
    if args.command == "combine":
        combine(args.root, args.control, args.output)
        return
    if args.command == "assets":
        manifest = load_manifest(args.output / "manifest.json")
        trusted_root = paths.asset_root(manifest, args.location)
        report = asset_report(manifest, trusted_root, location=args.location, case_id=args.case_id)
        write_asset_report(report, args.output)
        raise SystemExit(0 if report["ok"] else 1)
    inputs = json.loads(os.environ.get("PPU_INPUTS", "{}"))
    config = select_config(inputs)
    validate_route(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"], inputs)
    authorization = json.loads((args.output / "authorization.json").read_text())
    if not authorization["allowed"] or authorization["pr_number"] or authorization["manual_pr"]:
        raise ValueError("Functional configuration requires authorized non-PR dispatch")
    identity = {
        key: authorization[key] for key in ("target_sha", "control_sha", "run_id", "run_attempt")
    }
    if any(
        config.get(key) != authorization.get(key)
        for key in ("golden_capture_ref", "golden_capture_sha")
    ):
        raise ValueError("Golden capture request differs from its authorization")
    generate(args.root, args.control, config, identity, args.output)


if __name__ == "__main__":
    main()
