"""Inspect the dev plan on a hosted CPU runner, without reading the asset store."""

import ast
import tempfile
import tomllib
from contextlib import redirect_stdout
from pathlib import Path

import ppu_ci as ci
import ppu_functional as ft
from packaging.requirements import Requirement


def preview():
    root = ci.ROOT
    profile = tomllib.loads((root / ".github/docker/ppu-dependencies.toml").read_text())
    lock = tomllib.loads((root / "uv.lock").read_text())
    project = tomllib.loads((root / "pyproject.toml").read_text())
    packages = {p["name"]: p["version"] for p in lock["package"] if "version" in p}
    print("## Dev PPU plan (CPU preview)")
    for name in ("multi-storage-client", "filelock"):
        version = packages[name]
        requirements = (
            project["project"]["optional-dependencies"]["dev"] + profile["ci"]["constraints"]
        )
        for requirement in map(Requirement, requirements):
            if requirement.name == name and version not in requirement.specifier:
                raise ValueError(f"{name} {version} conflicts with {requirement}")
        print(f"- Upstream lock contains {name} {version}")
    print("- The runtime build resolves the adapted lock and checks the installed packages.")

    config = ci.select_config({"ref": "refs/heads/dev"}, "workflow_dispatch", {"scope": "quick"})
    with tempfile.TemporaryDirectory() as directory, redirect_stdout(None):
        manifest = ci.generate(config, Path(directory))
    print("### Quick UT")
    for group in manifest["unit"].values():
        for selector in group["args"]:
            filename, *names = selector.split("::")
            node = ast.parse((root / filename).read_text())
            for name in names:
                node = next((n for n in node.body if getattr(n, "name", None) == name), None)
                if node is None:
                    raise ValueError(f"Missing Quick selector in dev: {selector}")
        print(f"- {group['id']} selector count is {len(group['source_buckets'])}")
    print("### Numeric L0")
    plan = ft.catalogue(root, root, ft.select_config({}, ft.event_policy("push")))
    for case in plan["functional"].values():
        if case["observation"] or not case["golden_sha256"]:
            raise ValueError(f"Expected numerical comparison for {case['name']}")
        print(f"- {case['name']} ({case['train_iters']} steps, {', '.join(case['metrics'])})")
    assets = {a["relative_path"] for c in plan["functional"].values() for a in c["assets"]}
    print("### Required files (availability checked separately)")
    for path in sorted(assets):
        print(f"- {path}")
    print("### No M890 reference for L0")
    for missing in plan["coverage"]["ignored_missing_golden"]:
        print(f"- {missing['name']}")
    print("### Retired references")
    for row in plan["coverage"]["baseline_not_selected"]:
        if row["reason"] == "retired_recipe":
            print(f"- {row['name']}")


if __name__ == "__main__":
    preview()
