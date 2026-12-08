#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate .buildkite YAML against the official Buildkite schema.

Test pipelines (test-ready.yml, etc.) use Omni-only keys such as
``mirror_hardwares`` and ``source_file_dependencies``. Those are expanded or
stripped the same way ``upload_pipeline.py`` does before upload, then the
rendered YAML is checked with check-jsonschema.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".buildkite" / "common" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from runtime_shard import _VALUE_OPTIONS  # noqa: E402
from upload_pipeline import _render_test_pipeline  # noqa: E402

SKIP_FILES = {
    ".buildkite/common/ci_mirror_hardwares.yml",
    ".buildkite/common/ci_source_file_dependencies.yml",
    ".buildkite/npu/pipeline-npu-a3.yml",
}

# AMD pipelines are uploaded by a different path and use list-valued
# mirror_hardwares plus agent_pool/grade, which CUDA's expander rejects.
AMD_STRIP_KEYS = frozenset({"mirror_hardwares", "agent_pool", "grade", "source_file_dependencies"})


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def _strip_keys(obj: Any, keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(item, keys) for item in obj]
    return obj


def _simple_command(command: str) -> list[str] | None:
    command = command.strip()
    if "\n" in command:
        return None
    shell = shlex.shlex(command, posix=True, punctuation_chars=True)
    shell.whitespace_split = True
    try:
        args = list(shell)
    except ValueError:
        return None
    if any(set(arg) <= set(shell.punctuation_chars) for arg in args if arg):
        return None
    return args


def _pytest_paths(args: list[str]) -> Iterator[str]:
    remaining = iter(args)
    for arg in remaining:
        if arg == "--":
            yield from (target.split("::", 1)[0] for target in remaining)
            return
        if arg in _VALUE_OPTIONS:
            next(remaining, None)
        elif not arg.startswith("-"):
            yield arg.split("::", 1)[0]
        elif "=" not in arg and not (not arg.startswith("--") and set(arg[1:]) <= set("svqx")):
            return


def _command_paths(args: list[str]) -> Iterator[str]:
    if args[:3] in (["python", "-m", "pytest"], ["python3", "-m", "pytest"]):
        args = args[2:]
    if not args:
        return
    if args[0] == "pytest":
        yield from (path for path in _pytest_paths(args[1:]) if path.removeprefix("./").split("/")[0] == "tests")
    elif len(args) > 1 and args[0] in {"bash", "sh", "python", "python3"}:
        script = args[1].removeprefix("./")
        if script.startswith((".buildkite/", "tools/", "tests/")) and script.endswith((".py", ".sh")):
            yield script


def _check_command_paths(steps: Any) -> None:
    if not isinstance(steps, list):
        return
    for step in steps:
        if not isinstance(step, dict):
            continue
        _check_command_paths(step.get("steps"))
        if step.get("plugins"):
            continue
        commands = step.get("commands", step.get("command", []))
        if isinstance(commands, str):
            commands = [commands]
        if not isinstance(commands, list) or not all(isinstance(command, str) for command in commands):
            continue
        for command in commands:
            args = _simple_command(command)
            if args == [] or (args and args[0] == "export"):
                continue
            if args is not None:
                for path in _command_paths(args):
                    if not any(char in path for char in "$*?[`{}~") and not (ROOT / path).exists():
                        label = step.get("key") or step.get("label") or "<unnamed>"
                        raise ValueError(f"{label}: command path not found: {path}")
            break


def _prepare_pipeline(path: Path) -> dict[str, Any]:
    rel = _normalize(str(path.relative_to(ROOT) if path.is_absolute() else path))
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{rel}: expected a mapping (pipeline YAML), got {type(doc).__name__}")

    _check_command_paths(doc.get("steps"))
    if "/amd/" in f"/{rel}":
        return _strip_keys(doc, AMD_STRIP_KEYS)

    # Rendering plans automatic shards. Skip the history download and the
    # timings/file-shards files; this hook only checks the rendered YAML.
    os.environ["VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD"] = "1"
    os.environ["VLLM_OMNI_SKIP_SHARD_FILE_WRITE"] = "1"
    return _render_test_pipeline(doc, changed_files=None)


def _validate(path: Path, doc: dict[str, Any]) -> int:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yml",
        encoding="utf-8",
        delete=False,
    ) as handle:
        yaml.safe_dump(doc, handle, sort_keys=False)
        tmp = Path(handle.name)

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "check_jsonschema",
                "--builtin-schema",
                "vendor.buildkite",
                str(tmp),
            ],
            capture_output=True,
            text=True,
        )
    finally:
        tmp.unlink(missing_ok=True)

    if result.returncode == 0:
        return 0

    rel = _normalize(str(path))
    sys.stderr.write(f"{rel}: Buildkite schema validation failed\n")
    sys.stderr.write(result.stdout or "")
    sys.stderr.write(result.stderr or "")
    return 1


def main(argv: list[str]) -> int:
    rc = 0
    for raw in argv:
        path = Path(raw)
        rel = _normalize(str(path))
        if rel in SKIP_FILES:
            continue
        if not path.is_file():
            path = ROOT / path
        try:
            doc = _prepare_pipeline(path)
        except Exception as exc:  # noqa: BLE001 - surface expander errors as hook failures
            sys.stderr.write(f"{rel}: {exc}\n")
            rc = 1
            continue
        rc |= _validate(path, doc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
