import platform
import subprocess
from importlib.metadata import version


def _git_value(*arguments) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            capture_output=True,
            text=True,
            check=True,
        )

        return result.stdout.rstrip()

    except (OSError, subprocess.CalledProcessError):
        return None


def collect_environment_metadata() -> dict:
    """Collect software and repository information."""

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "pennylane_version": version("pennylane"),
        "numpy_version": version("numpy"),
        "tensorflow_version": version("tensorflow"),
        "git_commit": _git_value(
            "rev-parse",
            "HEAD",
        ),
        "git_branch": _git_value(
            "branch",
            "--show-current",
        ),
        "git_status": _git_value(
            "status",
            "--porcelain",
        ),
    }