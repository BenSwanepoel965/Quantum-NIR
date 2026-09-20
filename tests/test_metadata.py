"""Tests for experiment metadata collection and saving."""

import json
import subprocess

import pytest

import src.training.persistence as persistence
import src.utils.metadata as metadata_module

from src.training.persistence import (
    create_run_directory,
    save_metadata,
)
from src.utils.metadata import (
    collect_environment_metadata,
)


# ---------------------------------------------------------------------------
# Git metadata tests
# ---------------------------------------------------------------------------


def test_git_value_returns_stripped_output(
    monkeypatch,
):
    class CompletedProcess:
        stdout = "abc123\n"

    def fake_run(
        command,
        capture_output,
        text,
        check,
    ):
        assert command == [
            "git",
            "rev-parse",
            "HEAD",
        ]
        assert capture_output is True
        assert text is True
        assert check is True

        return CompletedProcess()

    monkeypatch.setattr(
        metadata_module.subprocess,
        "run",
        fake_run,
    )

    result = metadata_module._git_value(
        "rev-parse",
        "HEAD",
    )

    assert result == "abc123"


def test_git_value_returns_none_when_git_is_unavailable(
    monkeypatch,
):
    def failing_run(*args, **kwargs):
        raise OSError("Git is unavailable.")

    monkeypatch.setattr(
        metadata_module.subprocess,
        "run",
        failing_run,
    )

    result = metadata_module._git_value(
        "rev-parse",
        "HEAD",
    )

    assert result is None


def test_git_value_returns_none_when_git_command_fails(
    monkeypatch,
):
    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=["git", "rev-parse", "HEAD"],
        )

    monkeypatch.setattr(
        metadata_module.subprocess,
        "run",
        failing_run,
    )

    result = metadata_module._git_value(
        "rev-parse",
        "HEAD",
    )

    assert result is None


def test_git_value_can_return_empty_clean_status(
    monkeypatch,
):
    class CompletedProcess:
        stdout = ""

    monkeypatch.setattr(
        metadata_module.subprocess,
        "run",
        lambda *args, **kwargs: CompletedProcess(),
    )

    result = metadata_module._git_value(
        "status",
        "--porcelain",
    )

    assert result == ""


# ---------------------------------------------------------------------------
# Environment metadata tests
# ---------------------------------------------------------------------------


def test_collect_environment_metadata_returns_expected_fields(
    monkeypatch,
):
    monkeypatch.setattr(
        metadata_module.platform,
        "python_version",
        lambda: "3.12.0",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "platform",
        lambda: "Test operating system",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "processor",
        lambda: "Test processor",
    )

    package_versions = {
        "pennylane": "1.40.0",
        "numpy": "2.0.0",
        "tensorflow": "2.18.0",
    }

    monkeypatch.setattr(
        metadata_module,
        "version",
        lambda package_name: package_versions[
            package_name
        ],
    )

    def fake_git_value(*arguments):
        git_values = {
            (
                "rev-parse",
                "HEAD",
            ): "abc123",
            (
                "branch",
                "--show-current",
            ): "feature/trainability",
            (
                "status",
                "--porcelain",
            ): "",
        }

        return git_values[arguments]

    monkeypatch.setattr(
        metadata_module,
        "_git_value",
        fake_git_value,
    )

    result = collect_environment_metadata()

    assert result == {
        "python_version": "3.12.0",
        "platform": "Test operating system",
        "processor": "Test processor",
        "pennylane_version": "1.40.0",
        "numpy_version": "2.0.0",
        "tensorflow_version": "2.18.0",
        "git_commit": "abc123",
        "git_branch": "feature/trainability",
        "git_status": "",
    }


def test_collect_environment_metadata_handles_missing_git(
    monkeypatch,
):
    monkeypatch.setattr(
        metadata_module.platform,
        "python_version",
        lambda: "3.12.0",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "platform",
        lambda: "Test platform",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "processor",
        lambda: "Test processor",
    )

    monkeypatch.setattr(
        metadata_module,
        "version",
        lambda package_name: "1.0.0",
    )

    monkeypatch.setattr(
        metadata_module,
        "_git_value",
        lambda *arguments: None,
    )

    result = collect_environment_metadata()

    assert result["git_commit"] is None
    assert result["git_branch"] is None
    assert result["git_status"] is None

    # Non-Git metadata should still be available.
    assert result["python_version"] == "3.12.0"
    assert result["pennylane_version"] == "1.0.0"


def test_collect_environment_metadata_records_dirty_git_status(
    monkeypatch,
):
    monkeypatch.setattr(
        metadata_module.platform,
        "python_version",
        lambda: "3.12.0",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "platform",
        lambda: "Test platform",
    )

    monkeypatch.setattr(
        metadata_module.platform,
        "processor",
        lambda: "Test processor",
    )

    monkeypatch.setattr(
        metadata_module,
        "version",
        lambda package_name: "1.0.0",
    )

    def fake_git_value(*arguments):
        if arguments == (
            "status",
            "--porcelain",
        ):
            return " M src/training/trainer.py"

        return "test-value"

    monkeypatch.setattr(
        metadata_module,
        "_git_value",
        fake_git_value,
    )

    result = collect_environment_metadata()

    assert result["git_status"] == (
        " M src/training/trainer.py"
    )


# ---------------------------------------------------------------------------
# Metadata-saving tests
# ---------------------------------------------------------------------------


def test_save_metadata_creates_json_file(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="metadata_run",
    )

    experiment_metadata = {
        "run": {
            "run_id": "metadata_run",
            "status": "running",
        },
        "model": {
            "type": "vqc",
            "depth": 3,
        },
    }

    save_metadata(
        run_directory=run_directory,
        metadata=experiment_metadata,
    )

    metadata_path = (
        run_directory / "metadata.json"
    )

    assert metadata_path.exists()
    assert metadata_path.is_file()


def test_saved_metadata_contains_expected_values(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="metadata_values_run",
    )

    experiment_metadata = {
        "run": {
            "run_id": "metadata_values_run",
            "status": "running",
            "seed": 42,
        },
        "dataset": {
            "name": "htru2",
            "training_samples": 100,
        },
        "model": {
            "type": "vqc",
            "qubits": 8,
            "depth": 3,
        },
    }

    save_metadata(
        run_directory=run_directory,
        metadata=experiment_metadata,
    )

    with (
        run_directory / "metadata.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_metadata = json.load(file)

    assert saved_metadata == experiment_metadata


def test_save_metadata_replaces_previous_metadata(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="metadata_replace_run",
    )

    save_metadata(
        run_directory=run_directory,
        metadata={
            "run": {
                "status": "running",
            }
        },
    )

    save_metadata(
        run_directory=run_directory,
        metadata={
            "run": {
                "status": "completed",
                "epochs_completed": 10,
            }
        },
    )

    with (
        run_directory / "metadata.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_metadata = json.load(file)

    assert saved_metadata == {
        "run": {
            "status": "completed",
            "epochs_completed": 10,
        }
    }


def test_save_metadata_converts_non_json_values_to_strings(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="metadata_conversion_run",
    )

    save_metadata(
        run_directory=run_directory,
        metadata={
            "example_type": ValueError,
        },
    )

    with (
        run_directory / "metadata.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_metadata = json.load(file)

    assert isinstance(
        saved_metadata["example_type"],
        str,
    )


def test_failed_metadata_save_preserves_previous_file(
    tmp_path,
    monkeypatch,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="atomic_metadata_run",
    )

    original_metadata = {
        "run": {
            "status": "running",
        }
    }

    save_metadata(
        run_directory=run_directory,
        metadata=original_metadata,
    )

    def failing_dump(*args, **kwargs):
        raise OSError(
            "Simulated metadata-saving failure."
        )

    monkeypatch.setattr(
        persistence.json,
        "dump",
        failing_dump,
    )

    with pytest.raises(OSError):
        save_metadata(
            run_directory=run_directory,
            metadata={
                "run": {
                    "status": "completed",
                }
            },
        )

    # The previous valid metadata file should be unchanged.
    with (
        run_directory / "metadata.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_metadata = json.load(file)

    assert saved_metadata == original_metadata


def test_metadata_save_leaves_no_temporary_file(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="clean_metadata_run",
    )

    save_metadata(
        run_directory=run_directory,
        metadata={
            "run": {
                "status": "completed",
            }
        },
    )

    assert not (
        run_directory / "metadata.tmp"
    ).exists()