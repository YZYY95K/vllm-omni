# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import yaml

from tools.pre_commit import check_buildkite

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _check_commands(tmp_path, monkeypatch, commands):
    pipeline = tmp_path / ".buildkite/cuda/test-ready.yml"
    pipeline.parent.mkdir(parents=True)
    pipeline.write_text(
        yaml.safe_dump({"steps": [{"group": "Smoke", "steps": [{"label": "Checks", "commands": commands}]}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(check_buildkite, "ROOT", tmp_path)
    monkeypatch.setattr(check_buildkite, "_validate", lambda path, doc: 0)
    return check_buildkite.main([str(pipeline)])


@pytest.mark.parametrize(
    ("command", "path"),
    [
        ("pytest -m 'cpu and core_model' -sv tests/missing.py::test_one[param]", "tests/missing.py"),
        ("python -m pytest tests/missing_dir", "tests/missing_dir"),
        ("bash .buildkite/common/scripts/missing.sh", ".buildkite/common/scripts/missing.sh"),
        ("python3 tools/nightly/missing.py", "tools/nightly/missing.py"),
    ],
)
def test_buildkite_hook_rejects_missing_literal_paths(tmp_path, monkeypatch, capsys, command, path):
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.touch()
    target.rename(target.with_name("renamed.py"))
    assert _check_commands(tmp_path, monkeypatch, [command]) == 1
    assert f"Checks: command path not found: {path}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command",
    [
        "pytest -sv tests/suite tests/suite/test_model.py::test_one[param] --ignore=tests/ignored.py",
        "bash .buildkite/common/scripts/run.sh",
        "pytest tests/*.py",
        "pytest tests/$TEST_FILE",
        "pytest --custom-output tests/runtime-generated.json",
    ],
)
def test_buildkite_hook_accepts_present_and_dynamic_paths(tmp_path, monkeypatch, capsys, command):
    suite = tmp_path / "tests/suite"
    suite.mkdir(parents=True)
    (suite / "test_model.py").touch()
    runner = tmp_path / ".buildkite/common/scripts"
    runner.mkdir(parents=True)
    (runner / "run.sh").touch()
    assert _check_commands(tmp_path, monkeypatch, ["export RUN=1", command]) == 0
    assert not capsys.readouterr().err


@pytest.mark.parametrize(
    "setup", ["cd generated", "mkdir -p tests/generated && touch tests/generated.py", "touch tests/generated.py"]
)
def test_buildkite_hook_defers_paths_until_after_setup(tmp_path, monkeypatch, capsys, setup):
    assert _check_commands(tmp_path, monkeypatch, [setup, "pytest tests/generated.py"]) == 0
    assert not capsys.readouterr().err


def test_buildkite_hook_defers_heredoc_and_multiline_jobs(tmp_path, monkeypatch, capsys):
    commands = ["cat <<'EOF'\npytest tests/example_only.py\nEOF", "pytest tests/generated.py"]
    assert _check_commands(tmp_path, monkeypatch, commands) == 0
    assert not capsys.readouterr().err
