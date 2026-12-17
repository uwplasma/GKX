"""Release, manifest, coverage, and artifact hygiene gates."""

from __future__ import annotations
import re
import tomllib
from collections.abc import Callable
from pathlib import Path
import pytest

from support.paths import load_release_tool
import json


def test_landau_damping_png_uses_bounded_palette() -> None:
    from PIL import Image

    static = Path(__file__).parents[2] / "docs" / "_static"
    with Image.open(static / "landau_damping_validation.png") as image:
        assert image.mode == "P"
        assert len(image.getcolors() or []) <= 256


# ---- test_check_release_readiness.py ----


import hashlib
import subprocess
import sys
import textwrap

import yaml

from scripts.checks.check_release_readiness import (
    ReleaseVersionError,
    default_tag_from_github_env,
    fetch_pypi_versions,
    normalize_tag,
    read_project_version,
    read_source_version,
    validate_release_version,
)


def _write_version_files(
    root: Path, *, project: str = "1.2.3", source: str = "1.2.3"
) -> None:
    (root / "src" / "gkx").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        textwrap.dedent(
            f"""
            [project]
            name = "gkx"
            version = "{project}"
            """
        ).strip(),
        encoding="utf-8",
    )
    (root / "src" / "gkx" / "_version.py").write_text(
        f'__version__ = "{source}"\n',
        encoding="utf-8",
    )


def test_release_version_accepts_matching_project_source_and_tag(
    tmp_path: Path,
) -> None:
    _write_version_files(tmp_path, project="2.0.1", source="2.0.1")

    report = validate_release_version(
        root=tmp_path,
        tag="refs/tags/v2.0.1",
        require_tag=True,
        pypi_versions={"1.5.0", "2.0.0"},
    )

    assert report["project_version"] == "2.0.1"
    assert report["source_version"] == "2.0.1"
    assert report["tag"] == "v2.0.1"
    assert report["checked_pypi"] is True


@pytest.mark.parametrize(
    ("source", "kwargs", "match"),
    [
        ("2.0.0", {}, "_version.py"),
        ("2.0.1", {"tag": "v2.0.0", "require_tag": True}, "expected 'v2.0.1'"),
        ("2.0.1", {"tag": None, "require_tag": True}, "requires a tag"),
        (
            "2.0.1",
            {"tag": "v2.0.1", "require_tag": True, "pypi_versions": {"2.0.1"}},
            "already exists on PyPI",
        ),
    ],
    ids=["source-mismatch", "wrong-tag", "missing-tag", "duplicate-pypi-version"],
)
def test_release_version_rejects_inconsistent_releases(
    tmp_path: Path, source: str, kwargs: dict, match: str
) -> None:
    _write_version_files(tmp_path, project="2.0.1", source=source)

    with pytest.raises(ReleaseVersionError, match=match):
        validate_release_version(root=tmp_path, **kwargs)


@pytest.mark.parametrize("status", [404, 503])
def test_fetch_pypi_versions_treats_only_404_as_unpublished(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """A never-published project answers 404 and must not fail the first release;
    real PyPI outages must not be mistaken for an unpublished project."""

    import urllib.error
    import urllib.request

    def raise_http_error(url: str, timeout: float = 0.0) -> None:
        raise urllib.error.HTTPError(url, status, "error", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", raise_http_error)

    if status == 404:
        assert fetch_pypi_versions("gkx") == set()
    else:
        with pytest.raises(urllib.error.HTTPError):
            fetch_pypi_versions("gkx")


def test_release_version_readers_and_tag_normalization(tmp_path: Path) -> None:
    _write_version_files(tmp_path, project="3.4.5", source="3.4.5")

    assert read_project_version(tmp_path) == "3.4.5"
    assert read_source_version(tmp_path) == "3.4.5"
    assert normalize_tag("refs/tags/v3.4.5") == "v3.4.5"
    assert normalize_tag("") is None


def test_default_tag_from_github_env_ignores_branch_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")

    assert default_tag_from_github_env() is None

    monkeypatch.setenv("GITHUB_REF_NAME", "v2.0.1")
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")

    assert default_tag_from_github_env() == "v2.0.1"


def test_ci_wide_coverage_matrix_matches_the_shard_count() -> None:
    """Keep the CI matrix, the shard runner and the combine step in step."""

    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text())
    wide_job = workflow["jobs"]["wide-coverage-shards"]
    wide_shards = wide_job["strategy"]["matrix"]["shard"]
    shard_count = len(wide_shards)
    assert wide_shards == list(range(1, shard_count + 1))
    groups = wide_job["strategy"]["matrix"]["include"]
    assert sorted(group["shard"] for group in groups) == wide_shards
    assert all(group["tests"].strip() for group in groups)
    # The last group runs ``tests`` minus what the others name: the two lists
    # must be the same set, or a test runs twice or in no group.
    *named_groups, rest = sorted(groups, key=lambda group: group["shard"])
    named = {
        token
        for group in named_groups
        for token in group["tests"].split()
        if not token.startswith("--")
    }
    rest_tokens = rest["tests"].split()
    ignored = {t.removeprefix("--ignore=") for t in rest_tokens if t.startswith("--")}
    assert [t for t in rest_tokens if not t.startswith("--")] == ["tests"]
    assert ignored == named
    assert all((root / path).exists() for path in named)

    shard_step = next(
        step
        for step in wide_job["steps"]
        if "Wide package coverage" in step.get("name", "")
    )
    combine_step = next(
        step
        for step in workflow["jobs"]["wide-coverage"]["steps"]
        if step.get("name") == "Combine wide package coverage"
    )
    assert f"/{shard_count}" in shard_step["name"]
    assert "matrix.tests" in shard_step["run"]
    assert f"--shards {shard_count}" in combine_step["run"]


def test_release_surface_floor_reads_the_combined_wide_coverage() -> None:
    """The per-file floor uses the whole suite's data, not a rerun of five files."""

    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text())
    assert "fast-coverage" not in workflow["jobs"]
    assert "fast-coverage" not in workflow["jobs"]["ci-required"]["needs"]
    step = next(
        step
        for step in workflow["jobs"]["wide-coverage"]["steps"]
        if step.get("name") == "Release-surface coverage (>=95% of lines)"
    )
    assert 'ET.parse("coverage-wide.xml")' in step["run"]
    for name in (
        "cli.py",
        "plotting.py",
        "workflows/runtime/artifacts.py",
        "analysis.py",
    ):
        assert f'"{name}": 95.0' in step["run"]


def _release_artifact_manifest(
    tmp_path: Path, *, sha: str, size: int, action: str = "move_to_release"
) -> Path:
    release_fields = (
        '\nrelease_tag = "v-test"\nrelease_url = "https://example.test/download/panel.png"'
        if action == "move_to_release"
        else ""
    )
    manifest = tmp_path / "release_artifacts.toml"
    manifest.write_text(
        textwrap.dedent(
            f"""
            [policy]
            release_series = "test"
            default_destination = "GitHub Releases"
            status = "planned"

            [[artifacts]]
            path = "panel.png"
            size_bytes = {size}
            sha256 = "{sha}"
            action = "{action}"
            artifact_type = "panel"
            release_asset_name = "panel.png"
            reason = "test panel"
            preview_strategy = "test preview"
            replay_command = "python make_panel.py"
            {release_fields}
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return manifest


def test_repository_hygiene_import_does_not_require_pillow() -> None:
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "checks"
        / "check_repository_size_manifest.py"
    )
    code = """
import importlib.abc
import runpy
import sys

class BlockPillow(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PIL" or fullname.startswith("PIL."):
            raise ModuleNotFoundError("Pillow intentionally unavailable")
        return None

sys.meta_path.insert(0, BlockPillow())
runpy.run_path(sys.argv[1], run_name="repository_hygiene_import_test")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _artifact_manifest_report(
    tmp_path: Path,
    payload: bytes,
    *,
    on_disk: bytes | None,
    action: str = "move_to_release",
    sha: str | None = None,
    drop_release_fields: bool = False,
) -> dict:
    mod = load_release_tool("check_repository_size_manifest")
    if on_disk is not None:
        (tmp_path / "panel.png").write_bytes(on_disk)
    manifest = _release_artifact_manifest(
        tmp_path,
        sha=sha or hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        action=action,
    )
    if drop_release_fields:
        lines = manifest.read_text(encoding="utf-8").splitlines()
        kept = [ln for ln in lines if not ln.startswith(("release_tag", "release_url"))]
        manifest.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return mod.check_release_artifact_manifest(root=tmp_path, manifest=manifest)


def test_release_artifact_manifest_validates_size_and_sha(tmp_path: Path) -> None:
    report = _artifact_manifest_report(tmp_path, b"panel", on_disk=b"panel")
    assert report["passed"] is True
    assert report["move_to_release_bytes"] == len(b"panel")


def test_release_artifact_manifest_accepts_kept_preview_action(tmp_path: Path) -> None:
    report = _artifact_manifest_report(
        tmp_path, b"preview", on_disk=b"preview", action="keep_preview_in_repo"
    )
    assert report["passed"] is True
    assert report["move_to_release_bytes"] == 0
    assert report["artifacts"][0]["action"] == "keep_preview_in_repo"


def test_release_artifact_manifest_accepts_missing_regenerable_artifact(
    tmp_path: Path,
) -> None:
    report = _artifact_manifest_report(
        tmp_path, b"preview", on_disk=None, action="regenerate_on_demand"
    )
    assert report["passed"] is True
    assert report["artifacts"][0]["exists"] is False
    assert report["artifacts"][0]["replay_command"] == "python make_panel.py"


@pytest.mark.parametrize(
    ("kwargs", "failure"),
    [
        (
            dict(
                payload=b"preview",
                on_disk=b"previewchanged",
                action="regenerate_on_demand",
            ),
            "size",
        ),
        (dict(payload=b"panel", on_disk=b"panel", sha="0" * 64), "sha256"),
        (
            dict(payload=b"panel", on_disk=None, drop_release_fields=True),
            "does not exist",
        ),
    ],
    ids=["present-regenerable-size", "sha-mismatch", "missing-moved-asset-url"],
)
def test_release_artifact_manifest_reports_failures(
    tmp_path: Path, kwargs: dict, failure: str
) -> None:
    payload = kwargs.pop("payload")
    report = _artifact_manifest_report(tmp_path, payload, **kwargs)
    assert report["passed"] is False
    assert any(failure in item for item in report["failures"])


def test_release_artifact_manifest_accepts_uploaded_release_asset(
    tmp_path: Path,
) -> None:
    report = _artifact_manifest_report(tmp_path, b"panel", on_disk=None)
    assert report["passed"] is True
    assert report["move_to_release_bytes"] == len(b"panel")
    row = report["artifacts"][0]
    assert row["exists"] is False
    assert row["release_tag"] == "v-test"
    assert row["release_url"].endswith("/panel.png")


def _init_size_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "small.txt").write_text("small\n", encoding="utf-8")
    (tmp_path / "large.bin").write_bytes(b"0" * 64)
    subprocess.run(["git", "add", "small.txt", "large.bin"], cwd=tmp_path, check=True)


_SIZE_POLICY = (
    "[policy]\nmax_tracked_total_bytes = 1000\nmax_unlisted_tracked_file_bytes = 32\n"
)
_ALLOWED_LARGE = (
    '\n[[allowed_large_files]]\npath = "large.bin"\nmax_bytes = 128\n'
    'reason = "test fixture"\n'
)


@pytest.mark.parametrize("allowed", [True, False], ids=["allowed", "unlisted"])
def test_repository_size_manifest_gates_large_files(
    tmp_path: Path, allowed: bool
) -> None:
    mod = load_release_tool("check_repository_size_manifest")
    _init_size_repo(tmp_path)
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        _SIZE_POLICY + (_ALLOWED_LARGE if allowed else ""), encoding="utf-8"
    )

    report = mod.check_repository_size_manifest(root=tmp_path, manifest=manifest)

    assert report["passed"] is allowed
    if allowed:
        assert report["unlisted_large_files"] == []
    else:
        assert report["unlisted_large_files"] == [{"path": "large.bin", "bytes": 64}]
        assert any("large.bin" in failure for failure in report["failures"])


def test_private_reference_scan_flags_machine_paths_and_ai_mentions(
    tmp_path: Path,
) -> None:
    mod = load_release_tool("check_repository_size_manifest")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    # Built from fragments so this test file is not itself a hit.
    leaks = {
        "path.txt": "run from /" + "Users/someone/work\n",
        "tmp.txt": "scratch at /private" + "/tmp/job\n",
        "trailer.txt": "Co-Auth" + "ored-By: Cla" + "ude <x@example.org>\n",
        "banner.md": "Generated " + "with [Tool](https://example.org)\n",
        "tool.md": "written with Chat" + "G" + "PT, Gem" + "ini and Open" + "AI\n",
        "prose.md": "A ro" + "bust solver, not " + "just fast\n" + "dash \u2014 here\n",
        "ok.txt": "cache in ~/.cache and /tmp/x and /home/runner/work\n"
        "an agent moves the cursor; the list is generated with numpy\n",
    }
    for name, text in leaks.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)

    hits = mod.find_private_references(tmp_path)

    assert sorted(hits) == [
        "banner.md:1: tool attribution",
        "path.txt:1: machine path",
        "prose.md:1: stock prose",
        "prose.md:2: stock prose",
        "tmp.txt:1: machine path",
        "tool.md:1: tool attribution",
        "trailer.txt:1: tool attribution",
    ]
    assert mod.find_private_references(REPO_ROOT) == []


def test_repository_size_report_separates_tracked_and_local_roots(
    tmp_path: Path,
) -> None:
    mod = load_release_tool("check_repository_size_manifest")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "_static").mkdir(parents=True)
    (tmp_path / "tools_out").mkdir()
    (tmp_path / "src" / "small.py").write_text("print('x')\n", encoding="utf-8")
    (tmp_path / "docs" / "_static" / "panel.png").write_bytes(b"0" * 128)
    (tmp_path / "tools_out" / "scratch.nc").write_bytes(b"1" * 256)
    subprocess.run(
        ["git", "add", "src/small.py", "docs/_static/panel.png"],
        cwd=tmp_path,
        check=True,
    )

    report = mod.build_repository_size_report(tmp_path, top_n=1)

    assert report["kind"] == "repository_size_audit"
    assert report["tracked_file_count"] == 2
    assert report["largest_tracked_files"][0]["path"] == "docs/_static/panel.png"
    assert report["tracked_by_category"]["docs/_static"] == 128
    local = {row["path"]: row for row in report["local_artifact_roots"]}
    assert local["tools_out"]["bytes"] == 256


from support.paths import REPO_ROOT

from scripts.checks.check_package_architecture_manifest import (
    validate_architecture_policy,
)


ROOT = REPO_ROOT
LARGE_MODULE_DIRECT_ROW_MIN_SOURCE_LINES = 2_000
PUBLIC_PACKAGE_API_INIT_EXCEPTIONS = {
    "gkx.geometry",
    "gkx.operators",
    "gkx.operators.linear",
}


def _load_validation_coverage_tool():
    return load_release_tool("check_validation_coverage_manifest")


def _architecture_manifest(*, allowed: list[str]) -> dict[str, object]:
    return {
        "metadata": {
            "schema_version": 1,
            "title": "test architecture policy",
            "layout_authority": "plan.md",
            "status": "active",
        },
        "root_prefix_policy": {
            "blocked_prefixes": ["runtime_", "nonlinear_"],
            "allowed_root_prefix_modules": allowed,
        },
        "package_policy": {
            "required_domain_packages": ["gkx.operators"],
            "required_docs": ["plan.md"],
        },
    }


def _architecture_manifest_with_counts(
    policy: str, *, count_path: str, baseline: int, target: int
) -> dict[str, object]:
    """A manifest with a ``topology_policy`` or ``line_budget_policy`` count row."""

    data = _architecture_manifest(allowed=[])
    name, description = {
        "topology_policy": ("test_python_files", "test topology policy"),
        "line_budget_policy": ("test_python_lines", "test aggregate line budget"),
    }[policy]
    data[policy] = {
        "mode": "no_regression_until_target",
        "description": description,
        "counts": [
            {
                "name": name,
                "path": count_path,
                "pattern": "*.py",
                "recursive": True,
                "baseline": baseline,
                "target": target,
            }
        ],
    }
    return data


def _arch_tree(tmp_path: Path, files: dict[str, str]) -> tuple[Path, Path]:
    """Source root with the required domain package plus ``files``; and a count root."""

    source_root = tmp_path / "gkx"
    (source_root / "operators").mkdir(parents=True)
    (source_root / "operators" / "__init__.py").write_text("", encoding="utf-8")
    count_root = tmp_path / "counted"
    count_root.mkdir()
    for relative, text in files.items():
        (tmp_path / relative).write_text(text, encoding="utf-8")
    return source_root, count_root


def _validate_arch(manifest, source_root: Path, **kwargs):
    return validate_architecture_policy(
        manifest, source_root=source_root, check_paths=False, **kwargs
    )


def _architecture_manifest_with_complexity(
    *, baseline: int, target: int
) -> dict[str, object]:
    data = _architecture_manifest(allowed=[])
    data["complexity_policy"] = {
        "mode": "no_regression_until_target",
        "description": "test complexity policy",
        "default_max_lines": 3,
        "public_facade_max_lines": 2,
        "public_facades": ["facade.py"],
        "exceptions": [
            {
                "path": "facade.py",
                "baseline_lines": baseline,
                "target_lines": target,
                "reason": "test facade migration",
            }
        ],
    }
    return data


def _performance_manifest_text(
    *, tool: str, artifact: str, status: str = "active"
) -> str:
    return f"""
[metadata]
schema_version = 1

[[lanes]]
name = "lane"
owner = "owner"
status = "{status}"
priority = "high"
platforms = ["cpu"]
cases = ["case"]
profiling_tools = ["{tool}"]
metrics = ["runtime_s"]
artifact_paths = ["{artifact}"]
bottleneck_hypotheses = ["hypothesis"]
optimization_actions = ["action"]
gates = ["gate"]
"""


def _write_package(tmp_path: Path, *modules: str) -> None:
    package = tmp_path / "src" / "gkx"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("# package\n", encoding="utf-8")
    for module in modules:
        module_path = tmp_path / "src" / Path(*module.split(".")).with_suffix(".py")
        module_path.parent.mkdir(parents=True, exist_ok=True)
        module_path.write_text("# source\n", encoding="utf-8")


def _write_fast_inputs(tmp_path: Path) -> None:
    test = tmp_path / "tests" / "test_runtime.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text("def test_placeholder():\n    assert True\n", encoding="utf-8")
    artifact = tmp_path / "docs" / "_static" / "gate.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("{}\n", encoding="utf-8")


def _coverage_row(module: str, owned_modules: list[str] | None = None) -> str:
    owned = ""
    if owned_modules is not None:
        body = "\n".join(f'  "{owned_module}",' for owned_module in owned_modules)
        owned = f"owned_modules = [\n{body}\n]\n"
    return f"""
[[modules]]
module = "{module}"
path = "src/{module.replace(".", "/")}.py"
{owned}owner_lane = "runtime lane"
status = "active"
coverage_priority = "high"
coverage_target_percent = 95.0
fast_tests = ["tests/test_runtime.py"]
artifact_paths = ["docs/_static/gate.json"]
"""


def _coverage_manifest(*rows: str) -> str:
    return """
[metadata]
package_coverage_target_percent = 95.0

[coverage_inventory]
require_all_package_modules_owned = true
excluded_modules = ["gkx.__init__"]
""" + "".join(rows)


def _validate_tmp_coverage_manifest(tmp_path: Path, manifest_text: str):
    mod = _load_validation_coverage_tool()
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(manifest_text, encoding="utf-8")
    old_root = mod.REPO_ROOT
    try:
        mod.REPO_ROOT = tmp_path
        return mod.validate_manifest(mod.load_manifest(manifest))
    finally:
        mod.REPO_ROOT = old_root


def _repository_manifest_sets() -> tuple[set[str], set[str], set[str]]:
    mod = _load_validation_coverage_tool()
    data = mod.load_manifest()
    summary = mod.validate_manifest(data)
    direct_modules = {row["module"] for row in summary["rows"]}
    owned_modules = {
        owned_module
        for modules in summary["owned_modules_by_owner"].values()
        for owned_module in modules
    }
    excluded_modules = set(data["coverage_inventory"]["excluded_modules"])
    return direct_modules, owned_modules, excluded_modules


def _documented_public_api_modules() -> set[str]:
    api_reference = (ROOT / "docs" / "api.rst").read_text(encoding="utf-8")
    return set(
        re.findall(
            r"^\.\. automodule:: (gkx(?:\.[A-Za-z_]\w*)*)\s*$",
            api_reference,
            flags=re.MULTILINE,
        )
    )


def _manifest_candidates_for_api_module(module: str) -> set[str]:
    source_base = ROOT / "src" / Path(*module.split("."))
    candidates: set[str] = set()
    if source_base.with_suffix(".py").exists():
        candidates.add(module)
    if (source_base / "__init__.py").exists():
        candidates.add(f"{module}.__init__")
    return candidates


def _source_module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)


def _source_line_count(path: Path) -> int:
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def test_validate_architecture_policy_accepts_manifested_root_facade(tmp_path):
    source_root, _ = _arch_tree(tmp_path, {"gkx/nonlinear_removed_helper.py": ""})

    summary = _validate_arch(
        _architecture_manifest(allowed=["gkx.nonlinear_removed_helper"]), source_root
    )

    assert summary["n_current_root_prefix_modules"] == 1
    assert summary["n_allowed_root_prefix_modules"] == 1


@pytest.mark.parametrize(
    ("files", "allowed", "match"),
    [
        ({"gkx/runtime_extra.py": ""}, [], "root-level prefix modules"),
        ({}, ["gkx.nonlinear_removed_helper"], "allowlist contains modules"),
    ],
    ids=["new-root-prefix-module", "stale-allowlist"],
)
def test_validate_architecture_policy_rejects_root_prefix_drift(
    tmp_path, files, allowed, match
):
    source_root, _ = _arch_tree(tmp_path, files)

    with pytest.raises(ValueError, match=match):
        _validate_arch(_architecture_manifest(allowed=allowed), source_root)


def _three_counted_modules() -> dict[str, str]:
    return {f"counted/module_{index}.py": "" for index in range(3)}


def test_validate_architecture_policy_reports_topology_gap(tmp_path):
    source_root, count_root = _arch_tree(tmp_path, _three_counted_modules())

    summary = _validate_arch(
        _architecture_manifest_with_counts(
            "topology_policy", count_path=str(count_root), baseline=5, target=2
        ),
        source_root,
    )

    row = summary["topology_counts"][0]
    assert (row["count"], row["baseline"], row["target"]) == (3, 5, 2)
    assert row["remaining_to_target"] == 1
    assert row["target_met"] is False
    assert summary["topology_targets_met"] is False


@pytest.mark.parametrize(
    ("policy", "files", "match"),
    [
        ("topology_policy", _three_counted_modules(), "above baseline"),
        ("line_budget_policy", {"counted/a.py": "a\nb\nc\n"}, "line count regressed"),
    ],
)
def test_validate_architecture_policy_rejects_count_regression(
    tmp_path, policy, files, match
):
    source_root, count_root = _arch_tree(tmp_path, files)

    with pytest.raises(ValueError, match=match):
        _validate_arch(
            _architecture_manifest_with_counts(
                policy, count_path=str(count_root), baseline=2, target=1
            ),
            source_root,
        )


def test_validate_architecture_policy_can_require_topology_targets(tmp_path):
    files = {f"counted/module_{index}.py": "" for index in range(2)}
    source_root, count_root = _arch_tree(tmp_path, files)

    def manifest(target: int):
        return _architecture_manifest_with_counts(
            "topology_policy", count_path=str(count_root), baseline=3, target=target
        )

    with pytest.raises(ValueError, match="target not met"):
        _validate_arch(manifest(1), source_root, require_topology_targets=True)

    summary = _validate_arch(manifest(2), source_root, require_topology_targets=True)
    assert summary["topology_targets_met"] is True


def test_validate_architecture_policy_tracks_aggregate_line_budget(tmp_path):
    source_root, count_root = _arch_tree(
        tmp_path, {"counted/a.py": "a\nb\n", "counted/b.py": "c\n"}
    )
    manifest = _architecture_manifest_with_counts(
        "line_budget_policy", count_path=str(count_root), baseline=5, target=2
    )

    summary = _validate_arch(manifest, source_root)

    row = summary["line_budget_counts"][0]
    assert (row["files"], row["lines"]) == (2, 3)
    assert row["remaining_to_target"] == 1
    assert summary["line_budget_targets_met"] is False

    with pytest.raises(ValueError, match="line-budget target not met"):
        _validate_arch(manifest, source_root, require_line_targets=True)


def test_validate_architecture_policy_tracks_complexity_exceptions(tmp_path):
    source_root, _ = _arch_tree(tmp_path, {"gkx/facade.py": "a\nb\nc\nd\n"})
    manifest = _architecture_manifest_with_complexity(baseline=5, target=2)

    summary = _validate_arch(manifest, source_root)

    row = summary["complexity_exceptions"][0]
    assert row["path"] == "facade.py"
    assert row["lines"] == 4
    assert row["remaining_to_target"] == 2
    assert summary["complexity_targets_met"] is False

    with pytest.raises(ValueError, match="complexity target not met"):
        _validate_arch(manifest, source_root, require_complexity_targets=True)


def test_validate_architecture_policy_rejects_unowned_complexity_growth(tmp_path):
    source_root, _ = _arch_tree(
        tmp_path, {"gkx/facade.py": "a\nb\nc\n", "gkx/new_hotspot.py": "a\nb\nc\nd\n"}
    )

    with pytest.raises(ValueError, match="without reviewed exceptions"):
        _validate_arch(
            _architecture_manifest_with_complexity(baseline=5, target=2), source_root
        )


def test_package_architecture_inventory_classifies_repository_areas() -> None:
    mod = load_release_tool("check_package_architecture_manifest")

    role, action, notes = mod._role_and_action(
        Path("src/gkx/operators/nonlinear/rhs.py")
    )
    tool_role, tool_action, tool_notes = mod._role_and_action(
        Path("scripts/artifacts/build_linear_validation_artifacts.py")
    )
    summary = mod._summary(
        [
            mod.InventoryRow(
                path="src/gkx/operators/nonlinear/rhs.py",
                area="src/gkx/operators",
                role=role,
                action=action,
                suffix=".py",
                bytes=12,
                lines=1,
                notes=notes,
            ),
            mod.InventoryRow(
                path="scripts/artifacts/build_linear_validation_artifacts.py",
                area="scripts/artifacts",
                role=tool_role,
                action=tool_action,
                suffix=".py",
                bytes=8,
                lines=1,
                notes=tool_notes,
            ),
        ]
    )

    assert role == "promoted library code"
    assert action == "merge-to-2.0-domain"
    assert "target=gkx.model" in notes
    assert tool_role == "artifact builder"
    assert tool_action == "keep-or-merge"
    assert summary["merge-to-2.0-domain"] == {"files": 1, "bytes": 12}
    assert summary["keep-or-merge"] == {"files": 1, "bytes": 8}


def test_benchmark_capability_matrix_is_complete_and_fail_closed() -> None:
    with (ROOT / "benchmarks" / "capability_matrix.toml").open("rb") as stream:
        payload = tomllib.load(stream)

    metadata = payload["metadata"]
    rows = payload["capabilities"]
    by_id = {row["id"]: row for row in rows}
    allowed_statuses = {
        "validated",
        "validated_scoped",
        "validated_limited_model",
        "planned",
        "planned_research_lane",
        "blocked",
        "not_shipped",
    }

    assert metadata["comparison_code"] == "GX"
    assert metadata["comparison_revision"]
    assert metadata["comparison_source_fingerprint"].startswith("sha256:")
    assert len(by_id) == len(rows) >= 15
    assert {row["status"] for row in rows} <= allowed_statuses
    assert all(row["gkx_owner"] and row["evidence"] for row in rows)
    for capability, status in (
        ("nonlinear_multi_device_domain_decomposition", "blocked"),
        (
            "conserving_lenard_bernstein_dougherty_like_collisions",
            "validated_limited_model",
        ),
        ("linearized_sugama_or_coulomb_collisions", "validated_scoped"),
        ("species_hermite_multi_device_decomposition", "planned"),
        ("equilibrium_exb_flow_shear", "planned_research_lane"),
        ("specialized_reduced_equation_sets", "not_shipped"),
    ):
        assert by_id[capability]["status"] == status, capability
    assert (
        by_id["jax_autodiff_and_implicit_gradients"]["group"]
        == "differentiable_extension"
    )

    required = payload["matched_comparison_contract"]["required_fields"]
    assert len(required) == len(set(required)) >= 10
    assert "fit_or_transport_window" in required
    assert len(payload["matched_comparison_contract"]["fail_closed_rules"]) >= 3


def _touch(root: Path, *relatives: str) -> None:
    for relative in relatives:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "# placeholder\n"
        if path.suffix == ".json":
            text = "{}\n"
        elif path.name.startswith("test_"):
            text = "def test_placeholder():\n    assert True\n"
        path.write_text(text, encoding="utf-8")


def test_documented_public_api_modules_have_manifest_tracking() -> None:
    direct_modules, owned_modules, excluded_modules = _repository_manifest_sets()
    tracked_modules = direct_modules | owned_modules | excluded_modules
    public_modules = _documented_public_api_modules()

    missing_source = sorted(
        module
        for module in public_modules
        if not _manifest_candidates_for_api_module(module)
    )
    missing_manifest = {
        module: sorted(candidates)
        for module in sorted(public_modules)
        if (candidates := _manifest_candidates_for_api_module(module))
        and candidates.isdisjoint(tracked_modules)
    }
    excluded_package_api = {
        module
        for module in public_modules
        if f"{module}.__init__" in _manifest_candidates_for_api_module(module)
        and f"{module}.__init__" in excluded_modules
    }

    assert not missing_source
    assert not missing_manifest
    assert excluded_package_api <= PUBLIC_PACKAGE_API_INIT_EXCEPTIONS


def test_large_modules_have_direct_manifest_rows() -> None:
    direct_modules, _, _ = _repository_manifest_sets()
    large_modules_without_direct_rows: dict[str, int] = {}
    for path in (ROOT / "src" / "gkx").rglob("*.py"):
        if path.name == "__init__.py":
            continue
        source_lines = _source_line_count(path)
        module = _source_module_name(path)
        if (
            source_lines >= LARGE_MODULE_DIRECT_ROW_MIN_SOURCE_LINES
            and module not in direct_modules
        ):
            large_modules_without_direct_rows[module] = source_lines

    assert not large_modules_without_direct_rows


def test_manifest_accepts_owned_refactor_modules(tmp_path: Path) -> None:
    _write_package(tmp_path, "gkx.runtime", "gkx.config")
    _write_fast_inputs(tmp_path)

    summary = _validate_tmp_coverage_manifest(
        tmp_path,
        _coverage_manifest(_coverage_row("gkx.runtime", owned_modules=["gkx.config"])),
    )

    assert summary["n_direct_modules"] == 1
    assert summary["n_owned_modules"] == 1
    assert summary["n_excluded_modules"] == 1
    assert summary["owned_modules_by_owner"]["gkx.runtime"] == ["gkx.config"]


@pytest.mark.parametrize(
    ("modules", "rows", "match"),
    [
        pytest.param(
            ("gkx.runtime", "gkx.config"),
            (("gkx.runtime", None),),
            "package modules lack coverage ownership",
            id="unowned-package-modules",
        ),
        pytest.param(
            ("gkx.runtime", "gkx.linear", "gkx.config"),
            (("gkx.runtime", ["gkx.config"]), ("gkx.linear", ["gkx.config"])),
            "duplicate coverage ownership",
            id="duplicate-owned-modules",
        ),
        pytest.param(
            ("gkx.runtime", "gkx.linear"),
            (("gkx.runtime", ["gkx.linear"]), ("gkx.linear", None)),
            "direct manifest rows must not be listed as owned modules",
            id="direct-row-listed-as-owned",
        ),
    ],
)
def test_manifest_rejects_inconsistent_ownership(
    tmp_path: Path, modules: tuple, rows: tuple, match: str
) -> None:
    _write_package(tmp_path, *modules)
    _write_fast_inputs(tmp_path)

    manifest = _coverage_manifest(
        *(_coverage_row(module, owned_modules=owned) for module, owned in rows)
    )
    with pytest.raises(ValueError, match=match):
        _validate_tmp_coverage_manifest(tmp_path, manifest)


# ---- test_release_scope_docs.py ----


ROOT = Path(__file__).resolve().parents[2]


def _compact(path: str) -> str:
    return " ".join((ROOT / path).read_text(encoding="utf-8").split())


def test_distribution_metadata_includes_third_party_provenance() -> None:
    """Ship the GX notice with every wheel/sdist containing its descendants."""

    import tomllib

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["license-files"] == ["LICENSE"]

    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2011-2023 Noah R. Mandell" in license_text
    assert "https://bitbucket.org/gyrokinetics/gx" in license_text


CLAIM_SCOPE_PAGES = (
    "docs/release_scope.rst",
    "docs/validation.rst",
    "README.md",
    "docs/performance.rst",
    "docs/parallelization.rst",
    "docs/examples.rst",
)

FORBIDDEN_PHRASES = (
    "is a runtime/TOML absolute-flux predictor",
    "promotes a runtime/TOML absolute-flux predictor",
    "runtime/TOML absolute-flux predictor is accepted",
    "universal nonlinear transport model is promoted",
    "W7-X TEM / kinetic-electron validation is closed",
    "W7-X zonal long-window recurrence/damping closure is closed",
    "production nonlinear heat-flux stellarator optimization is release-ready",
    "nonlinear production optimization is release-ready",
    "optimized-equilibrium nonlinear heat-flux validation is closed",
    "selected QA optimized-equilibrium audit is the current scoped exception",
    "Production nonlinear optimization is promoted only for the selected optimized-equilibrium audit",
    "production guard now promotes",
    "production parallelization path for linear scans, quasilinear studies, sensitivity sweeps, and UQ ensembles",
    "production parallelization path for linear scans, quasilinear studies, sensitivity sweeps",
    "current production-parallelization identity artifact",
    "production nonlinear sharding speedup",
    "production nonlinear domain-decomposition speedup claim is closed",
    "broad multi-GPU nonlinear speedup claim",
)

COMPARISON_CODE_PATTERN = re.compile(
    r"\bGX\b|\bgx\b|gx_|_gx|GX-reference|comparison-code"
)
# The gate keeps the comparison code out of the physics, not out of the two
# files that exist to read its output. ``gkx plot`` accepts a bundle written
# by another code so a cross-code comparison is one command rather than a
# bespoke script, and a reader cannot describe what it parses without naming
# it. Confining that to a reader plus the registry that selects it is the
# point: the figure code never learns which codes exist, and naming one
# anywhere else is still a violation.
COMPARISON_ALLOWED_SOURCE_PREFIXES: tuple[Path, ...] = (
    Path("src/gkx/artifacts/foreign_output.py"),
    Path("src/gkx/artifacts/foreign_output.py"),
)


def test_readme_python_quickstart_imports_exist() -> None:
    """Keep the concise README example on the installed public import surface."""

    from gkx.config import CycloneBaseCase
    from gkx.operators.linear.params import LinearParams
    from gkx.solvers.time_runners import integrate_linear_from_config
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry import SAlphaGeometry

    for name in (
        CycloneBaseCase,
        LinearParams,
        integrate_linear_from_config,
        build_spectral_grid,
        SAlphaGeometry,
    ):
        assert name is not None


def _deck_defaults() -> dict[str, dict[str, object]]:
    """Every table a deck accepts -> {key: default}; ``None`` marks an unset default."""

    import dataclasses
    import inspect

    from gkx.config import RuntimeConfig
    from gkx.workflows.linear import run_runtime_linear
    from gkx.workflows.runtime import toml as deck_loader
    from gkx.config import FIT_KEYS

    cfg = RuntimeConfig()
    tables: dict[str, dict[str, object]] = {}
    for field in dataclasses.fields(cfg):
        if field.name in ("source_dir", "fit"):  # loader-set; [fit] is filled below
            continue
        table = cfg.species[0] if field.name == "species" else getattr(cfg, field.name)
        tables[field.name] = {
            f.name: getattr(table, f.name, None) for f in dataclasses.fields(table)
        }
    tables["run"] |= dict.fromkeys(deck_loader.RUNTIME_RUN_KEYS)
    tables["scan"] = dict.fromkeys(deck_loader.RUNTIME_SCAN_KEYS)
    params = inspect.signature(run_runtime_linear).parameters
    tables["fit"] = {k: params[k].default for k in FIT_KEYS}
    assert set(tables) == set(deck_loader.RUNTIME_TOML_SECTIONS)
    return tables


def test_inputs_reference_documents_exactly_the_deck_keys() -> None:
    """docs/inputs.rst lists every key a deck accepts, with its default, and no other."""

    import csv

    text = (ROOT / "docs" / "inputs.rst").read_text(encoding="utf-8")
    body = text.split("Parameter reference\n-", 1)[1].split("\nRuntime sections\n-", 1)[
        0
    ]
    parts = re.split(r"\n``\[+(\w+)\]+``\n\^+\n", "\n" + body)
    documented = {
        name: {
            row[0].strip("`"): row[2].strip("`")
            for row in csv.reader(
                line.strip() for line in block.splitlines() if line.startswith('   "')
            )
        }
        for name, block in zip(parts[1::2], parts[2::2])
    }
    defaults = _deck_defaults()
    assert {n: set(rows) for n, rows in documented.items()} == {
        n: set(keys) for n, keys in defaults.items()
    }
    for name, rows in documented.items():
        for key, cell in rows.items():
            if cell == "required":
                continue
            try:
                value = cell if cell == "unset" else tomllib.loads(f"v = {cell}")["v"]
            except tomllib.TOMLDecodeError:
                continue  # a described default such as "rk4, auto if nonlinear"
            expected = defaults[name][key]
            if cell == "unset":
                expected, value = expected is None, True
            elif isinstance(expected, tuple):
                expected = list(expected)
            assert value == expected, f"[{name}] {key}: documented {cell}"


@pytest.mark.parametrize(
    "deck",
    sorted((ROOT / "examples" / "reference_inputs").glob("*.toml")),
    ids=lambda p: p.stem,
)
def test_reference_decks_set_every_key_at_its_default(deck: Path) -> None:
    """A reference deck names each key; only lines marked ``case:`` leave the default."""

    from gkx.workflows.runtime.toml import load_runtime_from_toml

    cfg, data = load_runtime_from_toml(deck)
    cfg.validate()
    defaults = _deck_defaults()
    section, entry = "", -1
    cased: set[tuple[str, int, str]] = set()
    unset: dict[tuple[str, int], set[str]] = {}
    for line in deck.read_text(encoding="utf-8").splitlines():
        if head := re.match(r"\[\[?(\w+)\]\]?$", line):
            section = head[1]
            entry = entry + 1 if section == "species" else 0
        elif found := re.match(r"# (\w+) = \(unset\)", line):
            unset.setdefault((section, entry), set()).add(found[1])
        elif found := re.match(r"(\w+) = .*# case:", line):
            cased.add((section, entry, found[1]))
    for name in data:
        for index, table in enumerate(
            data[name] if name == "species" else [data[name]]
        ):
            known = defaults[name]
            assert set(table) | unset.get((name, index), set()) == set(known)
            if name in ("run", "fit"):
                continue
            for key, value in table.items():
                default = known[key]
                differs = value != (
                    list(default) if isinstance(default, tuple) else default
                )
                assert differs == ((name, index, key) in cased), f"[{name}] {key}"
    assert {"grid", "time", "geometry", "physics", "collisions", "terms"} <= set(data)


def test_a_pinned_end_damping_rate_says_why() -> None:
    """Decks and examples leave ``damp_ends_rate`` to the default rule or comment the pin."""

    pinned = re.compile(r"\s*damp_ends_rate\s*=")
    bare: list[str] = []
    for base, pattern in (
        ("examples", "*.toml"),
        ("examples", "*.py"),
        ("benchmarks", "*.toml"),
        ("tools/comparison/fixtures", "*.toml"),
    ):
        for path in sorted((ROOT / base).rglob(pattern)):
            lines = path.read_text(encoding="utf-8").splitlines()
            bare.extend(
                f"{path.relative_to(ROOT)}:{number + 1}"
                for number, line in enumerate(lines)
                if pinned.match(line)
                and "#" not in line
                and not (number and lines[number - 1].lstrip().startswith("#"))
            )
    assert not bare, bare


def test_claim_scope_pages_avoid_promoted_unscoped_claims() -> None:
    violations: list[str] = []
    for path in CLAIM_SCOPE_PAGES:
        text = _compact(path)
        violations.extend(
            f"{path}: {phrase}" for phrase in FORBIDDEN_PHRASES if phrase in text
        )

    assert not violations


def test_core_source_avoids_comparison_code_terminology_outside_benchmarks() -> None:
    violations: list[str] = []
    source_root = ROOT / "src" / "gkx"
    for path in source_root.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if any(
            rel.is_relative_to(prefix) for prefix in COMPARISON_ALLOWED_SOURCE_PREFIXES
        ):
            continue
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if COMPARISON_CODE_PATTERN.search(line):
                violations.append(f"{rel}:{line_no}: {line.strip()}")

    assert not violations


# ---- test_run_test_gates.py fast ----


from scripts.checks import run_test_gates


def _run_one_test_file(monkeypatch, tmp_path: Path, fake_run, **kwargs):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_ok(): assert True\n", encoding="utf-8")
    monkeypatch.setattr(run_test_gates.subprocess, "run", fake_run)
    kwargs.setdefault("per_file_timeout_s", 1.0)
    code, results = run_test_gates.run_tests(
        [test_file], total_timeout_s=30.0, **kwargs
    )
    return test_file, code, results[0][1]


def test_run_tests_uses_bounded_pytest_invocations(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[list[str], float]] = []

    def _fake_run(cmd, *, cwd, check, timeout):
        del cwd, check
        calls.append((list(cmd), float(timeout)))

    test_file, code, status = _run_one_test_file(
        monkeypatch,
        tmp_path,
        _fake_run,
        per_file_timeout_s=12.0,
        pytest_args=["-k", "sample"],
    )

    assert (code, status) == (0, "ok")
    assert calls[0][0][0:4] == [run_test_gates.sys.executable, "-m", "pytest", "-q"]
    assert calls[0][0][-3:] == ["-k", "sample", str(test_file)]
    assert calls[0][1] <= 12.0


def _raise_timeout(cmd, *, cwd, check, timeout):
    raise subprocess.TimeoutExpired(cmd, timeout)


def _raise_no_tests_collected(cmd, *, cwd, check, timeout):
    raise subprocess.CalledProcessError(5, cmd)


@pytest.mark.parametrize(
    ("fake_run", "expected"),
    [
        (_raise_timeout, (124, "timeout")),
        (_raise_no_tests_collected, (0, "skipped(no_tests_collected)")),
    ],
    ids=["timeout", "no-tests-collected"],
)
def test_run_tests_maps_pytest_outcomes(
    monkeypatch, tmp_path: Path, fake_run, expected
) -> None:
    _test_file, code, status = _run_one_test_file(monkeypatch, tmp_path, fake_run)
    assert (code, status) == expected


def test_run_tests_marks_remaining_files_after_total_timeout(
    monkeypatch, tmp_path: Path
) -> None:
    files = [tmp_path / "test_one.py", tmp_path / "test_two.py"]
    for path in files:
        path.write_text("def test_ok(): assert True\n", encoding="utf-8")
    monotonic_values = iter([0.0, 0.0, 0.1, 0.1, 0.2, 2.0])

    def _fake_monotonic() -> float:
        return next(monotonic_values)

    def _fake_run(cmd, *, cwd, check, timeout):
        del cmd, cwd, check, timeout

    monkeypatch.setattr(run_test_gates.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(run_test_gates.subprocess, "run", _fake_run)
    code, results = run_test_gates.run_tests(
        files,
        per_file_timeout_s=10.0,
        total_timeout_s=1.0,
    )

    assert code == 124
    assert results[0][1] == "ok"
    assert results[1][1] == "not_run(total_timeout)"


# ---- test_run_test_gates.py wide-coverage ----


from scripts.checks.run_test_gates import (
    DEFAULT_TEST_SECONDS,
    REPO_ROOT,
    WIDE_COVERAGE_LOGICAL_CPU_DEVICES,
    WIDE_COVERAGE_NODE_CHUNKS,
    WIDE_COVERAGE_SECONDS,
    build_coverage_shard_report,
    _resolve_test_dir,
    discover_test_files,
    split_contiguous,
    validate_coverage_shard_report,
    split_shards,
    unit_seconds,
    wide_coverage_environment,
    wide_coverage_shard_batches,
    write_json,
)


def test_split_shards_is_round_robin_and_complete() -> None:
    files = [Path(f"tests/test_{idx}.py") for idx in range(7)]
    shards = split_shards(files, 3)

    by_shard = [[path for path, _, _ in shard] for shard in shards]
    assert by_shard == [files[idx::3] for idx in range(3)]


def test_split_shards_covers_every_test_once_and_balances_measured_cost() -> None:
    files = discover_test_files()
    shards = split_shards(files, 12)
    units = [unit for shard in shards for unit in shard]

    # Every file appears, every chunk of a split owner appears exactly once.
    assert sorted({path for path, _, _ in units}) == files
    for path in files:
        count = WIDE_COVERAGE_NODE_CHUNKS.get(path.name, 1)
        assert sorted(idx for p, idx, _ in units if p == path) == list(range(count))
    # Longest-first packing: no shard exceeds the ideal share by more than
    # its single most expensive unit.
    loads = [sum(unit_seconds(unit) for unit in shard) for shard in shards]
    ideal = sum(loads) / len(loads)
    for shard, load in zip(shards, loads):
        assert load <= ideal + max(unit_seconds(unit) for unit in shard)


def test_measured_costs_name_real_test_files() -> None:
    names = {path.name for path in discover_test_files()}
    for table in (
        WIDE_COVERAGE_SECONDS,
        WIDE_COVERAGE_NODE_CHUNKS,
        WIDE_COVERAGE_LOGICAL_CPU_DEVICES,
    ):
        assert set(table) <= names
    assert DEFAULT_TEST_SECONDS > 0


def test_split_shards_rejects_nonpositive_count() -> None:
    with pytest.raises(ValueError, match="nshards"):
        split_shards([Path("tests/test_a.py")], 0)


def test_split_contiguous_is_complete_balanced_and_bounded() -> None:
    items = [f"test_{idx}" for idx in range(7)]

    chunks = split_contiguous(items, 3)

    assert chunks == [items[:3], items[3:5], items[5:]]
    assert [item for chunk in chunks for item in chunk] == items
    assert split_contiguous(items[:2], 4) == [[items[0]], [items[1]]]
    assert split_contiguous([], 2) == []
    with pytest.raises(ValueError, match="nchunks"):
        split_contiguous(items, 0)


def test_wide_coverage_parallel_owner_requests_four_logical_cpu_devices(
    monkeypatch,
) -> None:
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_enable_fast_math=false")
    env = wide_coverage_environment(
        [(Path("tests/unit/parallel/test_parallel_linear_velocity.py"), 0, 1)]
    )

    assert env is not None
    assert env["JAX_PLATFORMS"] == "cpu"
    assert "--xla_force_host_platform_device_count=4" in env["XLA_FLAGS"]
    assert "--xla_cpu_enable_fast_math=false" in env["XLA_FLAGS"]
    assert wide_coverage_environment([(Path("tests/test_light.py"), 0, 1)]) is None


def test_wide_coverage_logical_cpu_owners_run_whole_not_by_test_name() -> None:
    """Device-gated owners must run entire, not as a chosen subset.

    Selecting part of such a file leaves every unselected device gate unrun
    while the shard still reports success, so a device-count regression stays
    invisible. Node chunking selects by node ID and is also wrong here for a
    second reason: these tests share one JAX compilation cache, so separate
    processes re-pay the compiles the single command pays once.
    """

    for name in WIDE_COVERAGE_LOGICAL_CPU_DEVICES:
        assert name not in WIDE_COVERAGE_NODE_CHUNKS


def test_wide_coverage_shard_batches_cover_every_target_once(monkeypatch) -> None:
    plain = [
        (REPO_ROOT / "tests/test_a.py", 0, 1),
        (REPO_ROOT / "tests/test_b.py", 0, 1),
    ]

    assert wide_coverage_shard_batches(plain, pytest_args=[]) == [
        ["tests/test_a.py", "tests/test_b.py"]
    ]

    owner = REPO_ROOT / "tests/unit/nonlinear/test_nonlinear.py"
    nodeids = [f"{owner}::test_{idx}" for idx in range(13)]
    monkeypatch.setattr(
        "scripts.checks.run_test_gates.collect_pytest_nodeids",
        lambda path, pytest_args: nodeids,
    )
    batches = [
        batch
        for idx in range(3)
        for batch in wide_coverage_shard_batches([(owner, idx, 3)], pytest_args=[])
    ]
    assert [nodeid for batch in batches for nodeid in batch] == nodeids
    mixed = wide_coverage_shard_batches([plain[0], (owner, 2, 3)], pytest_args=[])
    assert mixed == [["tests/test_a.py"], nodeids[9:]]


def test_discover_test_files_returns_sorted_recursive_tests(tmp_path: Path) -> None:
    (tmp_path / "test_b.py").write_text("", encoding="utf-8")
    (tmp_path / "test_a.py").write_text("", encoding="utf-8")
    (tmp_path / "helper.py").write_text("", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "test_nested.py").write_text("", encoding="utf-8")

    assert [path.relative_to(tmp_path) for path in discover_test_files(tmp_path)] == [
        Path("nested/test_nested.py"),
        Path("test_a.py"),
        Path("test_b.py"),
    ]


def test_wide_coverage_relative_test_dir_resolves_under_repository_root() -> None:
    resolved = _resolve_test_dir(Path("tests"))

    assert resolved.is_absolute()
    assert resolved.name == "tests"
    assert discover_test_files(Path("tests"))


def test_coverage_shard_report_tracks_labeled_data(tmp_path: Path) -> None:
    (tmp_path / ".coverage.shard-1.0").write_text("data", encoding="utf-8")
    (tmp_path / ".coverage.shard-2.0").write_text("data", encoding="utf-8")
    (tmp_path / ".coverage.local").write_text("data", encoding="utf-8")

    report = build_coverage_shard_report(tmp_path, 3)

    assert report["coverage_data_file_count"] == 3
    assert report["labeled_shards"] == {
        "1": [".coverage.shard-1.0"],
        "2": [".coverage.shard-2.0"],
    }
    assert report["unlabeled_coverage_data_files"] == [".coverage.local"]
    assert report["missing_labeled_shards"] == [3]
    failures = validate_coverage_shard_report(report, require_labeled_shards=True)
    assert "missing labeled coverage data for shards: [3]" in failures


def test_coverage_shard_report_rejects_empty_and_out_of_range_data(
    tmp_path: Path,
) -> None:
    (tmp_path / ".coverage.shard-1.0").write_text("data", encoding="utf-8")
    (tmp_path / ".coverage.shard-4.0").write_text("data", encoding="utf-8")
    (tmp_path / "EMPTY_SHARD_2").write_text("empty shard\n", encoding="utf-8")

    report = build_coverage_shard_report(tmp_path, 3)
    failures = validate_coverage_shard_report(report, require_labeled_shards=True)

    assert "empty shard markers found: ['EMPTY_SHARD_2']" in failures
    assert (
        "out-of-range labeled coverage data files found: ['.coverage.shard-4.0']"
        in failures
    )
    assert "missing labeled coverage data for shards: [2, 3]" in failures


def test_coverage_shard_report_requires_some_coverage_data(tmp_path: Path) -> None:
    report = build_coverage_shard_report(tmp_path, 2)

    assert validate_coverage_shard_report(report, require_labeled_shards=False) == [
        "no coverage.py data files were found"
    ]


def test_write_json_creates_parent_directory(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "manifest.json"

    write_json(out, {"b": 2, "a": 1})

    assert out.read_text(encoding="utf-8").splitlines() == [
        "{",
        '  "a": 1,',
        '  "b": 2',
        "}",
    ]


# ---- test_validation_coverage_manifest.py ----


def _load_validation_tool_module():
    return load_release_tool("check_validation_coverage_manifest")


def _manifest_text(
    *,
    source: str,
    test: str,
    artifact: str,
    module: str = "gkx.runtime",
    status: str = "active",
) -> str:
    return f"""
[metadata]
package_coverage_target_percent = 95.0

[coverage_inventory]
require_all_package_modules_owned = true
excluded_modules = ["gkx.__init__"]

[[modules]]
module = "{module}"
path = "{source}"
owner_lane = "runtime lane"
status = "{status}"
coverage_priority = "high"
coverage_target_percent = 95.0
fast_tests = ["{test}"]
artifact_paths = ["{artifact}"]
"""


def _write_minimal_package(tmp_path: Path, *modules: str) -> None:
    package = tmp_path / "src" / "gkx"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("# package\n")
    for module in modules:
        assert module.startswith("gkx.")
        module_path = tmp_path / "src" / Path(*module.split(".")).with_suffix(".py")
        module_path.parent.mkdir(parents=True, exist_ok=True)
        module_path.write_text("# source\n")


def test_repository_validation_manifest_is_well_formed() -> None:
    mod = _load_validation_tool_module()
    summary = mod.validate_manifest(mod.load_manifest())

    assert summary["package_coverage_target_percent"] == 95.0
    assert summary["n_modules"] >= 10
    assert summary["n_package_modules"] == (
        summary["n_direct_modules"]
        + summary["n_owned_modules"]
        + summary["n_excluded_modules"]
    )
    rows = {row["module"]: row for row in summary["rows"]}
    assert rows["gkx.runtime"]["n_owned_modules"] >= 5
    assert rows["gkx.objectives.autodiff_validation"]["coverage_target_percent"] == 98.0
    for module in (
        "gkx.terms.assembly",
        "gkx.operators.linear.cache_builder",
        "gkx.solvers.linear.parallel",
        "gkx.operators.nonlinear.rhs",
        "gkx.operators.nonlinear.diagnostic_state",
        "gkx.solvers.nonlinear.explicit",
        "gkx.solvers.nonlinear.imex",
    ):
        assert rows[module]["coverage_target_percent"] == 95.0, module
    assert rows["gkx.operators.linear.cache_builder"]["n_owned_modules"] == 2
    assert rows["gkx.operators.linear.linked"]["n_owned_modules"] == 0
    assert "gkx.solvers.nonlinear.diagnostics" in summary["high_priority_open"]


def test_validation_manifest_main_writes_summary_json(tmp_path: Path) -> None:
    mod = _load_validation_tool_module()
    out_json = tmp_path / "summary.json"

    assert mod.main(["--out-json", str(out_json)]) == 0

    payload = json.loads(out_json.read_text())
    assert payload["n_modules"] >= 10
    assert payload["package_coverage_target_percent"] == 95.0


_FAST_TEST = "tests/test_runtime.py"
_GATE_JSON = "docs/_static/gate.json"


def _validation_tree(
    tmp_path: Path,
    monkeypatch,
    *,
    files=(_FAST_TEST, _GATE_JSON),
    dirs=(),
    text=None,
    modules=("gkx.runtime",),
    **manifest,
):
    """A tmp repository root with ``files`` and a one-module validation manifest."""

    mod = _load_validation_tool_module()
    _write_minimal_package(tmp_path, *modules)
    _touch(tmp_path, *files)
    for directory in dirs:
        (tmp_path / directory).mkdir(parents=True)
    path = tmp_path / "manifest.toml"
    fields_ = dict(source="src/gkx/runtime.py", test=_FAST_TEST, artifact=_GATE_JSON)
    fields_.update(manifest)
    path.write_text(text or _manifest_text(**fields_))
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    return mod, mod.load_manifest(path)


def _coverage_xml(tmp_path: Path, rate: str, *classes: tuple[str, str]) -> Path:
    rows = "".join(
        f'<class filename="{name}" line-rate="{line_rate}" />'
        for name, line_rate in classes
    )
    path = tmp_path / "coverage.xml"
    path.write_text(
        f'<coverage line-rate="{rate}"><packages><package name="gkx"><classes>'
        f"{rows}</classes></package></packages></coverage>"
    )
    return path


@pytest.mark.parametrize(
    ("tree", "match"),
    [
        pytest.param(
            dict(files=(_GATE_JSON,), test="tests/missing.py"),
            "fast test does not exist",
            id="missing-fast-test",
        ),
        pytest.param(dict(status="halfway"), "invalid status", id="invalid-status"),
        pytest.param(
            dict(
                text=_coverage_manifest(
                    _coverage_row(
                        "gkx.runtime", owned_modules=["gkx.config", "gkx.config"]
                    )
                ),
                modules=("gkx.runtime", "gkx.config"),
            ),
            "owned_modules contains duplicate entries",
            id="duplicate-list-entries",
        ),
        pytest.param(
            dict(
                files=(_GATE_JSON,),
                dirs=("tests/runtime_cases",),
                test="tests/runtime_cases",
            ),
            "fast test must be a file",
            id="directory-fast-test",
        ),
        pytest.param(
            dict(files=(_FAST_TEST,), artifact="benchmarks/results/gate.json"),
            "artifact path does not exist",
            id="missing-machine-readable-evidence",
        ),
        pytest.param(
            dict(
                files=("tests/runtime_cases.py", _GATE_JSON),
                test="tests/runtime_cases.py",
            ),
            r"tests/\*\*/test_\*\.py",
            id="non-pytest-fast-test-name",
        ),
    ],
)
def test_validation_manifest_rejects_bad_rows(
    tmp_path: Path, monkeypatch, tree: dict, match: str
) -> None:
    mod, data = _validation_tree(tmp_path, monkeypatch, **tree)
    with pytest.raises(ValueError, match=match):
        mod.validate_manifest(data)


def test_validation_manifest_accepts_nested_fast_test_seen_by_wide_gate(
    tmp_path: Path, monkeypatch
) -> None:
    nested = "tests/runtime/test_runtime.py"
    mod, data = _validation_tree(
        tmp_path, monkeypatch, files=(nested, _GATE_JSON), test=nested
    )
    assert mod.validate_manifest(data)["n_modules"] == 1


def test_validation_manifest_reports_missing_render_without_requiring_it(
    tmp_path: Path, monkeypatch
) -> None:
    mod, data = _validation_tree(
        tmp_path, monkeypatch, files=(_FAST_TEST,), artifact="docs/_static/gate.png"
    )
    row = mod.validate_manifest(data)["rows"][0]
    assert row["n_required_artifacts"] == 0
    assert row["n_missing_rendered_artifacts"] == 1


def test_validation_manifest_attaches_measured_package_coverage(
    tmp_path: Path, monkeypatch
) -> None:
    mod, data = _validation_tree(tmp_path, monkeypatch)
    coverage_xml = _coverage_xml(tmp_path, "0.96", ("src/gkx/runtime.py", "0.97"))

    summary = mod.validate_manifest(
        data, coverage_xml=coverage_xml, enforce_package_coverage=True
    )

    measured = summary["coverage_xml_summary"]
    assert measured["package_coverage_passed"] is True
    assert measured["package_coverage_percent"] == pytest.approx(96.0)
    assert measured["n_modules_below_target"] == 0
    assert measured["module_rows"][0]["coverage_percent"] == pytest.approx(97.0)


@pytest.mark.parametrize(
    ("rate", "classes", "enforce", "match"),
    [
        (
            "0.96",
            (("src/gkx/runtime.py", "0.97"), ("gkx/runtime.py", "0.50")),
            False,
            "duplicate coverage entry for gkx.runtime",
        ),
        (
            "0.949",
            (("gkx/runtime.py", "1.0"),),
            True,
            "package coverage below manifest target",
        ),
    ],
    ids=["duplicate-module-entries", "package-below-target"],
)
def test_validation_manifest_rejects_bad_coverage_xml(
    tmp_path: Path, monkeypatch, rate, classes, enforce, match
) -> None:
    mod, data = _validation_tree(tmp_path, monkeypatch)
    coverage_xml = _coverage_xml(tmp_path, rate, *classes)
    kwargs = {"enforce_package_coverage": True} if enforce else {}

    with pytest.raises(ValueError, match=match):
        mod.validate_manifest(data, coverage_xml=coverage_xml, **kwargs)


# ---- interpreter-floor portability gates ----

"""Tests that the declared ``requires-python`` floor is actually reachable.

``tomllib`` is standard library only from Python 3.11, so a bare ``import
tomllib`` makes the importing module uncollectable on the declared 3.10 floor,
where ``tomli`` is the same parser. The ``python-floor`` CI job runs 3.10 and
this gate keeps the guarded form the only one outside the tests.
"""

import os

FLOOR_REPO_ROOT = Path(__file__).resolve().parents[2]
# Gates the repo-hygiene job runs before anything is pip-installed.
UNINSTALLED_RELEASE_GATES = (
    "scripts/check.py size",
    "scripts/check.py architecture",
    "scripts/check.py readiness",
    "scripts/check.py validation-coverage",
)


def _tracked_python_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=FLOOR_REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    return [line for line in proc.stdout.splitlines() if line]


def _uninstalled_run(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the way repo-hygiene does: no installed gkx distribution.

    From 3.11 that is exactly ``-S``, which drops site-packages entirely and so
    proves the gate reaches the shim through ``src`` and needs nothing but the
    standard library. On 3.10 the shim legitimately needs ``tomli`` -- the
    dependency pyproject declares under ``python_version < '3.11'`` -- and that
    lives in site-packages, so ``-S`` there would assert something false.
    """

    flags = ["-S"] if sys.version_info >= (3, 11) else []
    return subprocess.run(
        [sys.executable, *flags, *args],
        cwd=FLOOR_REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
        env={"PATH": os.environ.get("PATH", "")},
    )


def test_tomli_backport_only_behind_the_tomllib_guard() -> None:
    """`import tomli` may appear only as the fallback of a `tomllib` import.

    `tomllib` is stdlib from 3.11 and `tomli` is declared for `python_version <
    '3.11'`, so the sanctioned form is `try: import tomllib` / `except
    ModuleNotFoundError: import tomli as tomllib`. A bare `import tomli` would
    make 3.11+ depend on the backport; a bare `import tomllib` outside the
    tests, whose conftest aliases it, would break 3.10.
    """

    offenders: dict[str, list[int]] = {}
    for relative in _tracked_python_files():
        lines = (FLOOR_REPO_ROOT / relative).read_text(encoding="utf-8").splitlines()
        hits = []
        for number, line in enumerate(lines, start=1):
            statement = line.split("#")[0].strip().split(" as ")[0]
            before = lines[number - 2].split("#")[0].strip() if number > 1 else ""
            if statement == "import tomli" and before != "except ModuleNotFoundError:":
                hits.append(number)
            if (
                statement == "import tomllib"
                and not relative.startswith("tests/")
                and before != "try:"
            ):
                hits.append(number)
        if hits:
            offenders[relative] = hits

    assert not offenders, (
        "TOML imports outside the try/except-ModuleNotFoundError guard; the floor "
        f"is 3.10, where tomllib does not exist: {offenders}"
    )


@pytest.mark.parametrize("relative", UNINSTALLED_RELEASE_GATES)
def test_repo_hygiene_gates_run_without_an_install(relative: str) -> None:
    """repo-hygiene runs these before any ``pip install``; keep that working."""

    proc = _uninstalled_run([*relative.split(), "--help"])
    assert proc.returncode == 0, proc.stderr


# ---- traced-constant hygiene gate ----


def _cached_factories_building_device_arrays(root: Path) -> list[str]:
    """Report ``lru_cache``d functions that build a ``jnp`` array in their body.

    A cached factory hands one object to every caller. An array built with
    ``jnp`` while filling that cache belongs to whichever trace happened to be
    active first, so the next trace that reuses the key gets a constant from a
    scope that has closed -- an ``UnexpectedTracerError`` with no line of its
    own to blame. This is the shape that hid under the compressed real-FFT
    projector until #61 made its index array host data.

    Arrays built inside a closure the factory *returns* are fine: those are
    constructed once per call of the closure, in the caller's own trace. The
    walk therefore stops at nested ``def``/``lambda`` bodies, which is what
    keeps the gate quiet enough to be worth having.
    """

    import ast

    def is_cache_decorator(node: ast.AST) -> bool:
        target = node.func if isinstance(node, ast.Call) else node
        if isinstance(target, ast.Attribute):
            return target.attr in {"lru_cache", "cache"}
        return isinstance(target, ast.Name) and target.id in {"lru_cache", "cache"}

    def own_body(fn: ast.AST):
        stack = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            yield node
            stack.extend(ast.iter_child_nodes(node))

    findings: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(is_cache_decorator(d) for d in fn.decorator_list):
                continue
            for node in own_body(fn):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "jnp"
                ):
                    findings.append(
                        f"{path.name}:{node.lineno} {fn.name} materializes "
                        f"jnp.{node.attr} while filling its cache"
                    )
    return findings


def test_no_cached_factory_materializes_a_device_array() -> None:
    """No cached factory leaks one trace's device constant into the next."""

    findings = _cached_factories_building_device_arrays(REPO_ROOT / "src" / "gkx")
    assert not findings, "\n".join(findings)


def test_cached_factory_gate_sees_the_shape_it_is_written_for(tmp_path) -> None:
    """The gate flags the escaping constant and spares the returned closure.

    A gate nobody can make fail is not a gate; a gate that fires on every
    cached factory mentioning ``jnp`` anywhere would be switched off within a
    week. Run the real scanner over both forms side by side so neither half of
    that claim can rot.
    """

    (tmp_path / "probe.py").write_text(
        "from functools import lru_cache\n"
        "import jax.numpy as jnp\n"
        "\n"
        "@lru_cache(maxsize=4)\n"
        "def escaping(n):\n"
        "    index = jnp.arange(n)\n"
        "    return lambda state: state[..., index]\n"
        "\n"
        "@lru_cache(maxsize=4)\n"
        "def contained(n):\n"
        "    def project(state):\n"
        "        return state + jnp.arange(n)\n"
        "    return project\n"
        "\n"
        "def uncached(n):\n"
        "    return jnp.arange(n)\n",
        encoding="utf-8",
    )
    findings = _cached_factories_building_device_arrays(tmp_path)
    assert len(findings) == 1, findings
    assert "escaping materializes jnp.arange" in findings[0]


# ---- [time] run_to audit for shipped nonlinear configs ----

"""Every shipped deck that reaches the nonlinear runtime declares its horizon.

``[time] run_to`` defaults to ``"saturation"``: a diagnosed nonlinear run ends
when its post-spin-up heat-flux window converges, with ``t_max`` only as a hard
cap. That default arrived after most of these decks were written, and it is not
neutral for a deck whose heat flux is not the observable -- a zero-gradient
zonal-response benchmark was silently truncated at ``t = 7.66`` of a requested
60, reporting ``gamma = NaN``, because a flux that never leaves zero satisfies
every convergence test built on it.

The tables below are the audit. A deck is either in ``_RUN_TO_REQUIRED``, and
must then carry that ``run_to`` in its own ``[time]`` block, or in
``_RUN_TO_DEFAULT_CLEARED``, whose value records the measured first-chunk stop
decision that cleared it. The gate's real work is the completeness check: a new
deck reaching the nonlinear runtime fails here until somebody measures it,
which is the step that was skipped when the default changed.

Measurement protocol for the cleared decks: run the deck's own configuration
through ``run_runtime_nonlinear`` for its first saturation chunk -- 128 steps or
the deck's whole budget, whichever is smaller, one diagnostic sample per step,
which is what ``_run_chunked_diagnostics`` does -- and evaluate
``assess_saturation`` on the resulting trace. That reproduces the first
decision the chunk loop would make, which is where a premature stop lands.
"""

from support.paths import REPO_ROOT as RUN_TO_REPO_ROOT

# Decks that must pin run_to themselves, and the value they must pin.
_RUN_TO_REQUIRED = {
    "benchmarks/cases/miller_zonal_response.toml": "t_max",
    "benchmarks/cases/w7x_zonal_response_vmec.toml": "t_max",
    "benchmarks/cases/secondary_slab.toml": "t_max",
    # Gallery tutorial decks: a fixed short horizon, never saturated.
    "examples/03_nonlinear_tokamak/case.toml": "t_max",
    "examples/04_nonlinear_stellarator/case.toml": "t_max",
    "examples/05_kinetic_electrons/case.toml": "t_max",
    "examples/05_kinetic_electrons/case_stellarator.toml": "t_max",
    # Fixed horizon: the heat flux is averaged over t = 200-400 by the reader.
    "examples/15_mirror/case_nonlinear.toml": "t_max",
    # Fixed horizon for the docs' t = 300-400 window; the flux is not a reference value.
    "benchmarks/cases/open_mirror_nonlinear.toml": "t_max",
    # Published benchmarks averaged over the paper's window (docs/validation.rst).
    "benchmarks/cases/etg_nonlinear.toml": "t_max",
    "benchmarks/cases/w7x_test5_nonlinear.toml": "t_max",
}

# Decks cleared to run under the default, with the measurement that cleared
# them: the first-chunk stop decision, and the gate that refused it.
_RUN_TO_DEFAULT_CLEARED: dict[str, str] = {
    # QA wout, 96x96x48, (6, 12), A4000 float32, sampled every a/v_t: too_short
    # until 300, then intermittent; saturated at 481 with Q = 5.36 +- 0.16
    # against 5.38 over 56..600 (docs/guidance.rst, Turbulence defaults).
    "examples/common_input.toml": "first chunk refused as too_short and saturated at t = 481",
}

# Decks that reach the nonlinear runtime and have NOT been measured yet. This
# is debt, not clearance: the audit that produced the tables above was stopped
# partway, and every deck here is a turbulence case where saturation stopping
# is the intended behaviour, so the open question is only whether it fires
# early. Naming them keeps the completeness check doing its real work -- a
# deck that appears from now on still fails until somebody measures it -- while
# not claiming measurements nobody took. Empty this by moving each entry into
# _RUN_TO_DEFAULT_CLEARED with its first-chunk stop decision.
_RUN_TO_AUDIT_PENDING = {
    "benchmarks/cases/circular_vmec_nonlinear.toml",
    "examples/03_nonlinear_tokamak/case_full.toml",
    "benchmarks/cases/cyclone_nonlinear_miller.toml",
    "benchmarks/cases/cyclone_nonlinear_short.toml",
    "benchmarks/cases/cyclone_nonlinear_t400.toml",
    "benchmarks/cases/kbm_nonlinear.toml",
    "benchmarks/cases/kbm_nonlinear_seed.toml",
    "benchmarks/cases/kbm_nonlinear_short.toml",
    "benchmarks/cases/kbm_nonlinear_t100.toml",
    "benchmarks/cases/kbm_nonlinear_t100_nx4ny8_dt9e4.toml",
    "examples/04_nonlinear_stellarator/case_full.toml",
    "benchmarks/cases/w7x_nonlinear_imported_geometry.toml",
    "benchmarks/cases/w7x_nonlinear_vmec_geometry.toml",
    # Reference decks at the defaults: the Cyclone turbulence case, unmeasured.
    "examples/reference_inputs/nonlinear.toml",
    "examples/reference_inputs/kinetic_electrons_em.toml",
}

# Decks that ship as linear but are promoted into the nonlinear runtime by a
# shipped driver, so their [time] block still sets a nonlinear stop policy.
_RUN_TO_PROMOTED = {
    "benchmarks/cases/secondary_slab.toml": (
        "scripts/benchmarks/secondary_slab_workflow.py, via build_secondary_stage2_config"
    ),
}

# Files under the audited roots that are not GKX runtime decks at all. Listed
# rather than skipped: a deck that stops parsing would otherwise leave the
# audit silently by the same door.
_NOT_A_GKX_RUNTIME_DECK = {
    "benchmarks/cases/reference_hsx_nonlinear_adiabatic_electrons.toml": (
        "reference-code input deck, [Dimensions]/[Physics] tables, not a GKX runtime TOML"
    ),
    "benchmarks/capability_matrix.toml": (
        "capability registry ([metadata]/[capabilities] tables), not a runtime deck"
    ),
}


def _shipped_toml_paths() -> list[str]:
    """Repo-relative paths of every TOML under the audited roots."""

    paths: list[str] = []
    for root in ("benchmarks", "examples"):
        for path in sorted((RUN_TO_REPO_ROOT / root).rglob("*.toml")):
            paths.append(str(path.relative_to(RUN_TO_REPO_ROOT)))
    return paths


def _decks_reaching_the_nonlinear_runtime() -> tuple[set[str], set[str]]:
    """Split the shipped decks into (reaches nonlinear runtime, unparseable).

    A deck reaches the nonlinear runtime when it turns the nonlinear term on or
    when it is not a linear run -- the second half is what catches the
    initial-value relaxation benchmarks, which carry ``nonlinear = false`` and
    still go through ``run_runtime_nonlinear`` because that is the only route
    with streamed diagnostics. Decks a shipped driver promotes are added by
    name, since nothing in their own contents says so.
    """

    from gkx.workflows.runtime.toml import load_runtime_from_toml

    reaches: set[str] = set()
    unparseable: set[str] = set()
    for relative in _shipped_toml_paths():
        try:
            cfg, _raw = load_runtime_from_toml(RUN_TO_REPO_ROOT / relative)
        except Exception:
            unparseable.add(relative)
            continue
        if bool(cfg.physics.nonlinear) or not bool(cfg.physics.linear):
            reaches.add(relative)
    return reaches | set(_RUN_TO_PROMOTED), unparseable


def _deck_run_to(relative: str) -> str | None:
    """The ``[time] run_to`` the deck itself carries, or None if it leaves it."""

    import tomllib

    data = tomllib.loads((RUN_TO_REPO_ROOT / relative).read_text(encoding="utf-8"))
    value = data.get("time", {}).get("run_to")
    return None if value is None else str(value).strip().lower()


def test_deck_step_caps_span_t_max() -> None:
    """A deck's ``[run] steps`` (``gkx run`` only) times its step cap equals ``t_max``."""

    from gkx.workflows.runtime.toml import load_runtime_from_toml

    for relative in sorted(set(_shipped_toml_paths()) - set(_NOT_A_GKX_RUNTIME_DECK)):
        cfg, raw = load_runtime_from_toml(RUN_TO_REPO_ROOT / relative)
        if "steps" not in raw.get("run", {}):
            continue
        fixed = cfg.time.fixed_dt or cfg.time.dt_max is None
        step = cfg.time.dt if fixed else cfg.time.dt_max
        assert raw["run"]["steps"] * step == pytest.approx(cfg.time.t_max), relative


def test_every_shipped_nonlinear_deck_is_covered_by_the_run_to_audit() -> None:
    """No deck reaches the nonlinear runtime without an audited stop policy."""

    reaches, unparseable = _decks_reaching_the_nonlinear_runtime()
    audited = (
        set(_RUN_TO_REQUIRED) | set(_RUN_TO_DEFAULT_CLEARED) | _RUN_TO_AUDIT_PENDING
    )

    assert unparseable == set(_NOT_A_GKX_RUNTIME_DECK), (
        "a shipped TOML changed parseability; audit it or record why it is not "
        f"a GKX runtime deck: {sorted(unparseable ^ set(_NOT_A_GKX_RUNTIME_DECK))}"
    )
    assert reaches - audited == set(), (
        "these decks reach the nonlinear runtime and are not in the run_to "
        "audit. Measure the first-chunk saturation decision (see this module's "
        "protocol) and add them to _RUN_TO_REQUIRED or "
        f"_RUN_TO_DEFAULT_CLEARED: {sorted(reaches - audited)}"
    )
    assert audited - reaches == set(), (
        "these decks are audited but no longer reach the nonlinear runtime; "
        f"drop them from the audit: {sorted(audited - reaches)}"
    )


def test_decks_that_must_pin_run_to_pin_it_in_their_own_time_block() -> None:
    """A required stop policy has to be in the deck, not in a caller."""

    for relative, expected in sorted(_RUN_TO_REQUIRED.items()):
        assert _deck_run_to(relative) == expected, (
            f'{relative} must set [time] run_to = "{expected}"; its heat flux '
            "is not the observable it exists to produce, so the default "
            "saturation stop would end it on a quantity nobody asked for"
        )


def test_decks_cleared_for_the_default_carry_their_measurement() -> None:
    """A deck cleared to run under the default records what cleared it.

    The evidence has to name the gate that refused the first-chunk stop, in the
    vocabulary ``assess_saturation`` reports, so that "measured, looked
    fine" cannot pass for a measurement.
    """

    refusal_gates = {
        "too_short",
        "growing",
        "quiescent",
        "drifting",
        "intermittent",
        "unconfirmed",
    }
    for relative, evidence in sorted(_RUN_TO_DEFAULT_CLEARED.items()):
        assert _deck_run_to(relative) is None, (
            f"{relative} now pins run_to; move it to _RUN_TO_REQUIRED"
        )
        named = refusal_gates.intersection(evidence.split())
        assert named, (
            f"{relative} is cleared without naming the gate that refused its "
            f"first-chunk stop; one of {sorted(refusal_gates)} must appear"
        )


# ---- explicit CFL margin audit for shipped fixed_dt nonlinear decks ----

"""Every fixed-step deck reaching the nonlinear runtime records its CFL margin.

``fixed_dt = true`` means nothing reduces the step at run time: the nonlinear
policy builder short-circuits before the CFL bound is even computed, so the
deck's dt is checked against its own geometry by nobody. Two shipped decks were
over their bound when this audit was written. The W7-X zonal benchmark ran at
1.60x and produced 404 NaN samples of a 512-sample trace without raising; the
ETG nonlinear example runs at 2.77x and goes non-finite at t=0.021 of 0.5.

This is a completeness gate, not a recomputation. CI cannot recompute these
numbers: the bound needs the deck's equilibrium, ``*.nc`` is gitignored, and no
wout exists in a clean checkout. So the tables below record measurements a
human took, exactly as ``_RUN_TO_DEFAULT_CLEARED`` records a stop decision, and
the gate's real work is that a new fixed_dt deck fails here until somebody
measures it.

Measurement protocol: the number is the ratio the runtime itself reports, so the
table cannot drift from it. Build the deck's context through
``gkx.workflows.nonlinear._prepare_context`` (which applies the deck's
``[run]`` ``Nl``/``Nm`` and the per-species moment fallback, so a kinetic-electron
deck is measured at the moment count it runs, not the one its ``[run]`` block
names) and take ``_nonlinear_cfl_margin(cfg, ctx, Nl=Nl, Nm=Nm)[1]``, the second
element of its result: dt / bound, with the bound taken from
``resolve_nonlinear_cfl_fac`` (the deck's own ``cfl_fac`` when it sets one),
``cfl`` and the no-diamagnetic-drive frequency sum. This is the "CFL margin"
line the run prints and the value ``FIXED_DT_CFL_WARN_RATIO`` is compared with.
Use the dt that actually runs: for a driver-promoted deck that is the promoted
value, not the deck's own. An earlier version of this table was measured with
``resolve_cfl_fac``, the ``[run]`` moment counts and the method default in place
of the deck's ``cfl_fac``; it disagreed with the runtime by up to 2.8x.
"""

# Measured dt / CFL-bound for each fixed_dt deck reaching the nonlinear runtime.
_CFL_MARGIN_MEASURED: dict[str, float] = {
    "benchmarks/cases/miller_zonal_response.toml": 0.46,
    "benchmarks/cases/w7x_zonal_response_vmec.toml": 0.82,
    # Promoted: build_secondary_stage2_config replaces the deck's dt = 0.05 with
    # dt = 0.01 before the nonlinear stage, so the deck's own dt is the linear
    # seed stage's (0.65x the linear bound) and is not what this audit is about.
    "benchmarks/cases/secondary_slab.toml": 0.13,
    "benchmarks/cases/cyclone_nonlinear_short.toml": 2.29,
    "benchmarks/cases/kbm_nonlinear.toml": 0.60,  # electrons (4, 48); 0.19 at (4, 8)
    "benchmarks/cases/kbm_nonlinear_seed.toml": 0.60,
    "benchmarks/cases/kbm_nonlinear_short.toml": 0.60,
    "benchmarks/cases/kbm_nonlinear_t100.toml": 2.54,
    "benchmarks/cases/kbm_nonlinear_t100_nx4ny8_dt9e4.toml": 1.84,
}

# Decks over FIXED_DT_CFL_WARN_RATIO that ship anyway, and what each one was
# measured to do. This is debt, not clearance: empty it by fixing the deck, not
# by moving the number. A deck may only sit here with evidence that somebody
# ran it and saw what happens. None of these three failed in the runs below
# (offline CPU, float64, 2026-11-30); the first is the whole deck, the other two
# are a short prefix, so the 100-time-unit horizon of those two is not cleared.
_CFL_MARGIN_OVER_BOUND: dict[str, str] = {
    "benchmarks/cases/cyclone_nonlinear_short.toml": (
        "2.29x; the whole run (100 steps, t = 5) stays finite, Wg 1.5e-4 to 4.1e-4"
    ),
    "benchmarks/cases/kbm_nonlinear_t100.toml": (
        "2.54x; first 600 steps (t = 0.74 of 100) finite, Wg bounded below 1.7e-16"
    ),
    "benchmarks/cases/kbm_nonlinear_t100_nx4ny8_dt9e4.toml": (
        "1.84x; first 3000 steps (t = 2.7 of 100) finite, Wg bounded below 1.7e-16"
    ),
}

# Decks reaching the nonlinear runtime that do not need a recorded margin,
# and why. Adaptive runs recompute dt against this same bound every step, so
# their configured dt is a starting guess and being over it means nothing.
_CFL_MARGIN_NOT_APPLICABLE: dict[str, str] = dict.fromkeys(
    (
        "examples/common_input.toml",
        "examples/03_nonlinear_tokamak/case.toml",
        "examples/04_nonlinear_stellarator/case.toml",
        "examples/05_kinetic_electrons/case.toml",
        "examples/05_kinetic_electrons/case_stellarator.toml",
        "examples/15_mirror/case_nonlinear.toml",
        "benchmarks/cases/open_mirror_nonlinear.toml",
        "benchmarks/cases/circular_vmec_nonlinear.toml",
        "benchmarks/cases/etg_nonlinear.toml",
        "examples/03_nonlinear_tokamak/case_full.toml",
        "benchmarks/cases/cyclone_nonlinear_miller.toml",
        "benchmarks/cases/cyclone_nonlinear_t400.toml",
        "examples/04_nonlinear_stellarator/case_full.toml",
        "benchmarks/cases/w7x_nonlinear_imported_geometry.toml",
        "benchmarks/cases/w7x_nonlinear_vmec_geometry.toml",
        "benchmarks/cases/w7x_test5_nonlinear.toml",
        "examples/reference_inputs/nonlinear.toml",
        "examples/reference_inputs/kinetic_electrons_em.toml",
    ),
    "fixed_dt = false: adaptive dt",
)


def _deck_uses_fixed_dt(relative: str) -> bool:
    """Whether the loaded deck integrates at a fixed step.

    Read from the loaded config, not the raw TOML: ``fixed_dt`` defaults to
    True, so a deck that says nothing is a fixed-step deck and has to be in
    the audit.
    """

    from gkx.workflows.runtime.toml import load_runtime_from_toml

    cfg, _raw = load_runtime_from_toml(RUN_TO_REPO_ROOT / relative)
    return bool(cfg.time.fixed_dt)


def _cfl_audit_problems(
    reaches: set[str],
    measured: dict[str, float],
    not_applicable: dict[str, str],
    over_bound: dict[str, str],
    *,
    fixed_dt: Callable[[str], bool],
    warn_ratio: float,
) -> list[str]:
    """Everything wrong with the CFL margin tables, one message per problem."""

    problems = []
    audited = set(measured) | set(not_applicable)
    if reaches - audited:
        problems.append(
            "these decks reach the nonlinear runtime and have no recorded CFL "
            "margin. Measure dt / bound (see this module's protocol) and add them "
            f"to _CFL_MARGIN_MEASURED: {sorted(reaches - audited)}"
        )
    if audited - reaches:
        problems.append(
            "these decks carry a CFL margin but no longer reach the nonlinear "
            f"runtime; drop them from the audit: {sorted(audited - reaches)}"
        )
    for relative in sorted(measured):
        if not fixed_dt(relative):
            problems.append(
                f"{relative} records a fixed-step CFL margin but sets "
                "fixed_dt = false; the adaptive step recomputes the bound every "
                "step, so move it to _CFL_MARGIN_NOT_APPLICABLE"
            )
    for relative, margin in sorted(measured.items()):
        if margin <= warn_ratio:
            if relative in over_bound:
                problems.append(
                    f"{relative} is recorded at {margin}x, under the "
                    f"{warn_ratio}x warn ratio, but is still listed as "
                    "over the bound; drop it from _CFL_MARGIN_OVER_BOUND"
                )
        elif relative not in over_bound:
            problems.append(
                f"{relative} runs at {margin}x its explicit CFL bound "
                "with fixed_dt = true. Nothing reduces the step, so the trajectory "
                "is expected to overflow. Reduce dt below the bound, or -- if it "
                "ships broken on purpose -- record in _CFL_MARGIN_OVER_BOUND what "
                "running it actually produces"
            )
    for relative in sorted(set(over_bound) - set(measured)):
        problems.append(
            f"{relative} is listed in _CFL_MARGIN_OVER_BOUND but has no recorded margin"
        )
    return problems


def test_every_fixed_dt_nonlinear_deck_records_a_cfl_margin() -> None:
    """No fixed-step deck reaches the nonlinear runtime unmeasured."""

    from gkx.solvers.time_explicit import FIXED_DT_CFL_WARN_RATIO

    reaches, _unparseable = _decks_reaching_the_nonlinear_runtime()
    assert (
        _cfl_audit_problems(
            reaches,
            _CFL_MARGIN_MEASURED,
            _CFL_MARGIN_NOT_APPLICABLE,
            _CFL_MARGIN_OVER_BOUND,
            fixed_dt=_deck_uses_fixed_dt,
            warn_ratio=FIXED_DT_CFL_WARN_RATIO,
        )
        == []
    )


def test_recorded_cfl_margins_are_under_the_warn_ratio() -> None:
    """A deck over its CFL bound is a bug, and has to be named as one.

    This is the check that was missing. Both decks that shipped over their
    bound would have failed here on the commit that introduced them. The same
    function checks the tables of the test above; this one keeps the name.
    """

    from gkx.solvers.time_explicit import FIXED_DT_CFL_WARN_RATIO

    over = {
        relative
        for relative, margin in _CFL_MARGIN_MEASURED.items()
        if margin > FIXED_DT_CFL_WARN_RATIO
    }
    assert over == set(_CFL_MARGIN_OVER_BOUND)


@pytest.mark.parametrize(
    ("measured", "reaches", "over", "fixed", "expect"),
    [
        ({"a": 0.5}, {"a"}, {}, True, None),
        # A new deck with no entry: the message says what to do.
        ({}, {"a"}, {}, True, "Measure dt / bound"),
        # An entry for a deck that no longer exists.
        ({"a": 0.5}, set(), {}, True, "drop them from the audit"),
        # An adaptive deck does not belong in the fixed-step table.
        ({"a": 0.5}, {"a"}, {}, False, "move it to _CFL_MARGIN_NOT_APPLICABLE"),
        # Over the warn ratio and not listed: fail; exactly at the ratio: pass.
        ({"a": 1.51}, {"a"}, {}, True, "Reduce dt below the bound"),
        ({"a": 1.5}, {"a"}, {}, True, None),
        ({"a": 1.51}, {"a"}, {"a": "ran"}, True, None),
        # Listed as debt but no longer over the ratio: drop it.
        ({"a": 1.5}, {"a"}, {"a": "ran"}, True, "drop it from _CFL_MARGIN_OVER_BOUND"),
        ({"a": 0.5}, {"a"}, {"b": "ran"}, True, "has no recorded margin"),
    ],
)
def test_cfl_audit_tables_fail_with_a_message_that_says_what_to_do(
    measured, reaches, over, fixed, expect
) -> None:
    problems = _cfl_audit_problems(
        reaches,
        measured,
        {},
        over,
        fixed_dt=lambda _relative: fixed,
        warn_ratio=1.5,
    )
    if expect is None:
        assert problems == []
    else:
        assert len(problems) == 1 and expect in problems[0]


# The recorded margins of decks that need no equilibrium file, recomputed from the
# runtime's own function. A deck whose dt is replaced by a driver before the run
# is measured at the replaced dt (the same as the table's comment says).
_CFL_MARGIN_RECOMPUTED_DT: dict[str, float | None] = {
    "benchmarks/cases/miller_zonal_response.toml": None,
    "benchmarks/cases/secondary_slab.toml": 0.01,
    "benchmarks/cases/cyclone_nonlinear_short.toml": None,
    "benchmarks/cases/kbm_nonlinear.toml": None,
    "benchmarks/cases/kbm_nonlinear_t100.toml": None,
    "benchmarks/cases/kbm_nonlinear_t100_nx4ny8_dt9e4.toml": None,
}


@pytest.mark.parametrize("relative", sorted(_CFL_MARGIN_RECOMPUTED_DT))
def test_recorded_cfl_margin_equals_the_runtime_margin(
    relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table holds the number the run prints, to its two recorded decimals.

    Decks that need an equilibrium file (the W7-X zonal benchmark) stay
    hand-recorded: a clean checkout has no wout. The other decks build their
    context in well under a second. A drift larger than the rounding of the
    recorded value (0.005) fails, whatever moved it: the deck, the moment-count
    fallback, the CFL factor or the end absorber.
    """

    import gkx.workflows.nonlinear as workflow
    from gkx.workflows.runtime.startup import _resolve_runtime_hl_dims
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    cfg, _raw = load_runtime_from_toml(RUN_TO_REPO_ROOT / relative)
    cfg, nl, nm = _resolve_runtime_hl_dims(cfg, Nl=None, Nm=None, nonlinear=True)
    seen: list[float] = []

    def record(cfg, ctx, *, Nl, Nm, status):
        margin = workflow._nonlinear_cfl_margin(cfg, ctx, Nl=Nl, Nm=Nm)
        assert margin is not None
        seen.append(margin[1])

    monkeypatch.setattr(workflow, "_report_nonlinear_cfl_margin", record)
    workflow._prepare_context(
        cfg,
        ky_target=cfg.run.ky or 0.3,
        kx_target=cfg.run.kx,
        Nl=nl,
        Nm=nm,
        dt=_CFL_MARGIN_RECOMPUTED_DT[relative],
        steps=1,
        status=lambda _message: None,
    )
    assert seen == [pytest.approx(_CFL_MARGIN_MEASURED[relative], abs=0.0051)]


def test_the_cfl_warn_ratio_sits_between_the_measured_good_and_bad_decks() -> None:
    """The threshold is a measurement, not a preference.

    1.33x runs clean for 500 steps; 1.60x produced the W7-X zonal NaN trace.
    A threshold outside that gap either misses a known failure or fires on a
    deck known to be fine, so moving it needs new measurements, not an edit.
    Both numbers were taken with the earlier ``resolve_cfl_fac`` protocol, not
    the runtime's ratio the threshold is compared with; the runtime reports the
    1.33x deck (cyclone_nonlinear_short) as 2.29x and it still runs clean, so
    the gap has to be re-measured in the runtime's convention before it is
    relied on.
    """

    from gkx.solvers.time_explicit import FIXED_DT_CFL_WARN_RATIO

    assert 1.33 < FIXED_DT_CFL_WARN_RATIO < 1.60


def test_run_to_audit_discovery_sees_a_deck_that_only_the_flags_reveal() -> None:
    """The classifier catches the relaxation shape as well as nonlinear = true.

    The zonal-response benchmarks are the reason this gate exists and they ship
    ``nonlinear = false``. A classifier keyed on that flag alone would have
    passed every one of them.
    """

    reaches, _ = _decks_reaching_the_nonlinear_runtime()

    assert "benchmarks/cases/miller_zonal_response.toml" in reaches
    assert "benchmarks/cases/w7x_zonal_response_vmec.toml" in reaches
    # Promoted by a driver: nothing in the deck itself says nonlinear.
    assert "benchmarks/cases/secondary_slab.toml" in reaches
    # A genuinely linear deck stays out, or the audit becomes noise.
    assert "examples/01_linear_tokamak/case_full.toml" not in reaches
    assert "benchmarks/cases/collisional_zonal_response.toml" not in reaches


# ---- every shipped deck loads through the public API ----------------------
#
# The CLI never calls ``RuntimeConfig.validate``; the Python facade does. So a
# deck could run fine under ``gkx run`` and raise under
# ``gkx.load``, and five shipped decks did -- including
# ``runtime_cyclone_nonlinear.toml``, which the README advertises as the
# nonlinear example. They set ``nonlinear = true`` and left ``linear`` at its
# default of true, which validate rejects as a contradiction. Adding
# ``linear = false`` changed no output: the nonlinear runtime never read the
# flag, and the diagnostics of a five-step run are bit-identical across the
# change. The bug was that the two entry points disagreed about what a valid
# case is, and nothing checked the one the README sends people to.

# A deck may be exempt only with a reason, and the reason is checked below.
_DECKS_NOT_LOADABLE_AS_CASES: dict[str, str] = {
    "examples/common_input.toml": (
        "key-by-key reference template, not a runnable case: its geometry.model "
        "is 'vmec' and the file's own comment says vmec_file is injected by the "
        "CLI from the wout positional, so it cannot validate standalone"
    ),
    "benchmarks/cases/reference_hsx_nonlinear_adiabatic_electrons.toml": (
        "a GX input file, not a GKX deck: it carries GX's [Dimensions], "
        "[Domain] and nonlinear_mode keys and GX's array-style [species] "
        "table. It is kept for provenance of the HSX comparison and is not "
        "loadable by gkx.load; see plan.md 0.3.4 on the HSX row"
    ),
    "benchmarks/capability_matrix.toml": (
        "capability registry ([metadata]/[capabilities] tables), which the loader now refuses as unknown sections instead of reading as an empty deck"
    ),
}


def _shipped_decks() -> list[str]:
    root = RUN_TO_REPO_ROOT
    found: list[str] = []
    for base in ("examples", "benchmarks"):
        for path in sorted((root / base).rglob("*.toml")):
            found.append(str(path.relative_to(root)))
    return found


def test_every_shipped_deck_loads_and_validates_through_the_public_api() -> None:
    import gkx

    failures: list[str] = []
    for relative in _shipped_decks():
        if relative in _DECKS_NOT_LOADABLE_AS_CASES:
            continue
        try:
            gkx.load(RUN_TO_REPO_ROOT / relative).validate()
        except Exception as error:  # noqa: BLE001 - the message is the evidence
            failures.append(f"{relative}: {type(error).__name__}: {error}")

    assert not failures, (
        "shipped decks that the CLI accepts but the public API rejects:\n"
        + "\n".join(failures)
        + "\n\nA deck under examples/ or benchmarks/ is something a reader is "
        "invited to run. If it cannot be loaded as a case, either fix it or add "
        "it to _DECKS_NOT_LOADABLE_AS_CASES with the reason."
    )


def _ky_request_problem(rows, target: float) -> str | None:
    """Why a nonzero ``|k_y|`` request on these ``|k_y|`` rows (zonal row included)
    does not name one row: beyond the last, or equidistant from two."""
    import numpy as np

    rows = np.unique(np.abs(np.asarray(rows, float)))
    if target > rows.max() * (1 + 1e-6):
        return f"k_y {target} is beyond the grid (last row {rows.max():.6g})"
    first, second = np.sort(np.abs(rows - target))[:2]
    return (
        f"k_y {target} is equidistant from two rows"
        if second - first <= 1e-6 * rows.max()
        else None
    )


def test_ky_request_problems_include_the_zonal_row_and_the_grid_end() -> None:
    import numpy as np

    rows = np.arange(5) * 0.2
    assert "equidistant" in _ky_request_problem(rows, 0.1)  # zonal row vs 0.2
    assert "equidistant" in _ky_request_problem(rows, 0.3)
    assert "beyond" in _ky_request_problem(rows, 0.9)
    assert (
        _ky_request_problem(rows, 0.4) is None
        and _ky_request_problem(rows, 0.25) is None
    )


def test_no_shipped_deck_asks_for_a_ky_halfway_between_two_grid_rows() -> None:
    """A tie in the nearest-row pick is broken by round-off, so the precision chose
    the mode: example 02 (default k_y 0.3, rows 0.2 apart) ran k_y 0.4 in float64
    and 0.2 in float32. ``select_ky_index`` ranks the magnitude error first, so the
    zonal row takes part in the tie. A linear request beyond the grid is refused at
    run time; a nonlinear one silently took the last dealiased row, so nonlinear
    decks are held to the dealiased rows, ``(Ny - 1) // 3`` and below."""
    import gkx
    import numpy as np
    from gkx.core_grid import build_spectral_grid

    bad: list[str] = []
    for relative in _shipped_decks():
        if relative in _DECKS_NOT_LOADABLE_AS_CASES:
            continue
        case = gkx.load(RUN_TO_REPO_ROOT / relative)
        target = (
            0.3 if case.run.ky is None else abs(float(case.run.ky))
        )  # runtime default
        if target == 0.0:  # the zonal row, picked exactly
            continue
        rows = np.abs(np.asarray(build_spectral_grid(case.grid).ky, float))
        if case.physics.nonlinear:
            rows = rows[: (int(case.grid.Ny) - 1) // 3 + 1]
        if rows.size > 1 and (why := _ky_request_problem(rows, target)):
            bad.append(f"{relative}: {why}")
    assert not bad, "set [run] ky to a grid row:\n" + "\n".join(bad)


# Loading a deck is not the same as being able to prepare one. ``gkx.prepare``
# compiles a scan of a fixed length, so it refuses a deck whose ``[time] run_to``
# is ``"saturation"`` -- the length is decided while that run is going. That
# refusal is correct, but every shipped nonlinear deck sets saturation stopping,
# so on main ``gkx.prepare`` had no working example anywhere in the tree while
# the README advertised preparing a nonlinear case for reuse. The escape,
# ``gkx.prepare(case, steps=N)``, works and nothing said so.
#
# This records which decks prepare as written and why the rest do not, so the
# answer is a checked fact rather than something rediscovered by accident.

_DECKS_NOT_PREPARABLE: dict[str, str] = {}


def _prepare_failure(relative: str) -> str | None:
    """Return a short reason ``gkx.prepare`` refuses this deck, or None."""

    import gkx

    try:
        case = gkx.load(RUN_TO_REPO_ROOT / relative)
    except Exception as error:  # noqa: BLE001
        return f"load: {type(error).__name__}"
    try:
        gkx.prepare(case)
    except Exception as error:  # noqa: BLE001
        text = str(error)
        if "cannot stop early at saturation" in text:
            return "saturation"
        if isinstance(error, FileNotFoundError):
            return "missing geometry file"
        if (
            "set fixed_dt = true" in text
        ):  # the default imex-ark3 of low-beta kinetic electrons
            return "adaptive imex"
        return f"{type(error).__name__}"
    return None


def test_a_saturation_deck_can_still_be_prepared_with_an_explicit_length() -> None:
    """The refusal must name a way out, and that way out must work."""

    import gkx

    relative = "benchmarks/cases/kbm_nonlinear_short.toml"
    case = gkx.load(RUN_TO_REPO_ROOT / relative)
    assert str(case.time.run_to).strip().lower() == "saturation", (
        "this fixture is chosen because it stops at saturation"
    )

    with pytest.raises(ValueError) as raised:
        gkx.prepare(case)

    message = str(raised.value)
    assert "steps=" in message, (
        "the refusal must name the explicit-length escape; without it "
        "gkx.prepare has no working nonlinear example in the tree"
    )
    assert 'run_to = "t_max"' in message, "the refusal must name the deck-side escape"

    # And the escape it names actually works.
    assert gkx.prepare(case, steps=2) is not None


@pytest.mark.slow
def test_prepare_refusals_are_only_the_known_kinds() -> None:
    """No shipped deck may fail ``prepare`` for a reason nobody has looked at."""

    known = {"saturation", "missing geometry file", "adaptive imex"}
    surprises: list[str] = []
    for relative in _shipped_decks():
        if relative in _DECKS_NOT_LOADABLE_AS_CASES:
            continue
        reason = _prepare_failure(relative)
        if reason is not None and reason not in known:
            surprises.append(f"{relative}: {reason}")

    assert not surprises, (
        "shipped decks fail gkx.prepare for reasons outside the understood "
        "kinds -- a deck that stops at saturation, which prepare refuses by "
        "design and now explains, a deck whose geometry file is not tracked, "
        "and a low-beta kinetic-electron deck whose default adaptive imex-ark3 "
        "needs a fixed step to prepare:\n" + "\n".join(surprises)
    )


def test_deck_exemptions_are_real_and_explained() -> None:
    """An exemption may not outlive the file, and may not be silent."""

    problems: list[str] = []
    for relative, reason in _DECKS_NOT_LOADABLE_AS_CASES.items():
        if not (RUN_TO_REPO_ROOT / relative).is_file():
            problems.append(f"{relative}: exempted but no longer exists")
        if len(reason.split()) < 8:
            problems.append(f"{relative}: exemption reason is too thin to audit")
    assert not problems, "\n".join(problems)


# Release gates inspect current executable contracts rather than saved scores.
def test_release_readiness_reports_current_source_without_campaign_outputs() -> None:
    from scripts.checks.check_release_readiness import check_release_readiness

    report = check_release_readiness(REPO_ROOT)
    assert report["passed"] is True
    assert report["project"]["version"] == read_source_version(REPO_ROOT)
    text = json.dumps(report)
    assert str(REPO_ROOT) not in text
    assert "completion_percent" not in text


@pytest.mark.parametrize(
    ("relative", "contract"),
    [
        (".github/workflows/ci.yml", "--fail-under 95"),
        (".github/workflows/ci.yml", "--enforce-package-coverage"),
        (".github/workflows/release.yml", "--check-pypi"),
        (".github/workflows/release.yml", "--require-tag"),
        (".github/workflows/release.yml", "twine check dist/*"),
    ],
)
def test_release_readiness_rejects_removed_executable_contract(
    tmp_path: Path, relative: str, contract: str
) -> None:
    import shutil
    from scripts.checks.check_release_readiness import (
        ReleaseReadinessError,
        check_release_readiness,
    )

    for source in (
        "pyproject.toml",
        "src/gkx/_version.py",
        "README.md",
        "LICENSE",
        "tools/validation_coverage_manifest.toml",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
    ):
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / source, target)
    target = tmp_path / relative
    target.write_text(target.read_text().replace(contract, "removed"))
    with pytest.raises(ReleaseReadinessError, match="missing contracts"):
        check_release_readiness(tmp_path)
