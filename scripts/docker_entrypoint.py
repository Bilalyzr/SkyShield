"""Container entry point: say plainly what the container cannot do, then run the command.

Two things regularly break a containerised service whose state lives on
mounts, and both surface as an opaque failure deep inside a library:

- the directory of the SQLite database is not writable by the container's
  user (``unable to open database file`` at the first request);
- ``data/`` is not writable *and* holds no serving models, so the server
  would try to bootstrap them and fail while starting.

Both are checked here, in words that say what to do about it, before the
command runs. With ``docker compose run --rm skyshield <command>`` the same
checks protect the pipeline commands.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _writable(path: Path) -> bool:
    try:
        return os.access(path, os.W_OK)
    except OSError:
        return False


def _problems() -> list[str]:
    problems: list[str] = []
    data = Path(os.environ.get("SKYSHIELD_DATA_DIR", "/app/data"))
    database_url = os.environ.get("SKYSHIELD_DATABASE_URL", "")
    database_dir = Path(database_url[len("sqlite:///"):]).parent if database_url.startswith("sqlite:///") else None

    if database_dir is not None and not _writable(database_dir):
        problems.append(
            f"The database directory {database_dir} is not writable by this container's user. It must be a volume "
            "owned by uid 10001: keep the `skyshield-state` mount of docker-compose.yml, or start the service with "
            "`docker compose run --rm --user 0 skyshield chown 10001:10001 /var/lib/skyshield` once."
        )
    if not (data / "models" / "serving" / "manifest.json").exists():
        if not _writable(data):
            problems.append(
                f"{data} holds no serving models and is not writable, so they cannot be bootstrapped here. Build "
                "them on the host first (`python scripts/run_all.py bootstrap`), or run this container with your "
                "own user id: `docker compose run --rm --user \"$(id -u):$(id -g)\" skyshield python scripts/run_all.py bootstrap`."
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    problems = _problems()
    if problems:
        for problem in problems:
            print(f"skyshield: {problem}", file=sys.stderr, flush=True)
        return 1
    command = (sys.argv[1:] if argv is None else argv) or ["python", "-m", "backend.main"]
    os.execvp(command[0], command)
    return 0  # unreachable: execvp replaces this process


if __name__ == "__main__":
    raise SystemExit(main())
