"""One entry point for the whole project, on the host or inside the container.

    python scripts/run_all.py bootstrap     sample data -> dataset -> splits -> features -> serving models
    python scripts/run_all.py experiments   E1-E9 over the seeds (real data when data/raw holds any)
    python scripts/run_all.py test          the pytest suite
    python scripts/run_all.py serve         the API and the console on http://127.0.0.1:8000/
    python scripts/run_all.py all           bootstrap, experiments, test, then serve

Each command runs real pipeline modules with the current interpreter and stops
at the first failure, passing its exit code on. Add ``--docker`` to run a
command in the container instead (``--docker serve`` is ``docker compose up
--build``); anything after the command is handed to it::

    python scripts/run_all.py experiments --seeds 42 --dataset real
    python scripts/run_all.py test -k ingestion -q
    python scripts/run_all.py serve --reload
    python scripts/run_all.py --docker bootstrap
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_pipeline import config  # noqa: E402  (after the path fix, like every other script)

SAMPLE = "data/raw/sample/adsb_tracks.parquet"
CLEAN = "data/processed/adsb_clean.parquet"
SPLITS = "data/processed/splits"
FEATURES = "data/processed/features/flight"

#: The bootstrap pipeline: what ``bootstrap`` runs, in order, as module commands.
BOOTSTRAP_STEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sample data", ("-m", "scripts.generate_sample_data",)),
    ("dataset", ("-m", "ml_pipeline.ingestion", "--input", SAMPLE, "--output", CLEAN)),
    ("leakage-safe splits", ("-m", "ml_pipeline.splits", "--input", CLEAN, "--output", SPLITS)),
    ("window features and scaler", ("-m", "ml_pipeline.features", "--splits", f"{SPLITS}/flight", "--output", FEATURES)),
    ("serving models", ("-c", "from backend.inference_service import InferenceService; InferenceService.prepare()")),
)

COMMANDS = ("bootstrap", "experiments", "test", "serve", "all")
DOCKER_ONLY = ("build", "down")
BANNER = config.SAFETY_BANNER


class Stopped(RuntimeError):
    """A step failed; its exit code is the program's."""


def _python(*arguments: str) -> list[str]:
    return [sys.executable, *arguments]


#: The server infers one window at a time, where the OpenMP thread pools of the
#: detectors add scheduling jitter but no speed: on the loaded Docker VM of the
#: development machine the worst of 99 replay updates went from 528 ms to
#: 172 ms with a single thread. Training and experiments keep every core; a
#: value set by the caller wins.
SERVING_ENVIRONMENT = {"OMP_NUM_THREADS": "1"}


def run_step(title: str, command: list[str], *, env: dict[str, str] | None = None) -> None:
    """Run one command in the repository root; raise :class:`Stopped` when it fails."""
    print(f"\n==> {title}\n    {' '.join(command)}", flush=True)
    started = time.perf_counter()
    code = subprocess.run(command, cwd=ROOT, env=env).returncode
    if code != 0:
        raise Stopped(code)
    print(f"    done in {time.perf_counter() - started:.1f} s", flush=True)


def serving_environment() -> dict[str, str]:
    """This process's environment with the server's thread setting filled in."""
    return {**SERVING_ENVIRONMENT, **os.environ}


def local_command(name: str, extra: list[str]) -> list[str]:
    if name == "experiments":
        return _python("-m", "scripts.run_experiments", *extra)
    if name == "test":
        return _python("-m", "pytest", *extra)
    if name == "serve":
        return [*_python("-m", "uvicorn", "backend.main:app", "--host", config.settings.host,
                         "--port", str(config.settings.port), "--log-level", config.settings.log_level.lower()), *extra]
    raise ValueError(f"{name!r} is not a single-command step")


def run_local(name: str, extra: list[str]) -> int:
    """Run a command on this host. ``serve`` is last because it does not return."""
    if name == "all":
        print(BANNER)
        for step, command in BOOTSTRAP_STEPS:
            run_step(step, _python(*command))
        for part in ("experiments", "test"):
            run_step(part, local_command(part, []))
        run_step("serve", local_command("serve", []), env=serving_environment())
        return 0
    if name == "bootstrap":
        print(BANNER)
        for step, command in BOOTSTRAP_STEPS:
            run_step(step, _python(*command))
        print("\nBootstrap complete: start the stack with `python scripts/run_all.py serve`.")
        return 0
    if name == "serve":
        url = f"http://{config.settings.host}:{config.settings.port}/"
        print(f"{BANNER}\nServing the API and the console on {url} (Ctrl+C stops it).", flush=True)
        code = subprocess.run(local_command("serve", extra), cwd=ROOT, env=serving_environment()).returncode
        return 0 if code in (0, -2, 130, 15) else code  # Ctrl+C is a clean stop, not a failure
    run_step(name, local_command(name, extra))
    return 0


# ---------------------------------------------------------------------------
# In the container
# ---------------------------------------------------------------------------


def _compose(*arguments: str) -> list[str]:
    return ["docker", "compose", *arguments]


def inside_container() -> bool:
    """Whether this process already runs in the container (``--docker`` would nest)."""
    return Path("/.dockerenv").exists()


def run_docker(name: str, extra: list[str]) -> int:
    """Run a command through Docker Compose, from the directory holding compose file."""
    if not shutil.which("docker"):
        print("docker was not found on PATH; install Docker Desktop (or Docker Engine with the compose plugin).",
              file=sys.stderr)
        return 1
    if name == "build":
        command = _compose("build", *extra)
    elif name == "down":
        command = _compose("down", *extra)
    elif name == "serve":
        command = _compose("up", "--build", *extra)
    else:
        # a one-off container with the service's mounts; `-p no:cacheprovider` because
        # the image's root filesystem is read-only
        command = _compose("run", "--rm", "skyshield", "python", "scripts/run_all.py", name,
                           *(extra if name != "test" else ["-p", "no:cacheprovider", *extra]))
    print(f"==> {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT).returncode


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"SkyShield, step by step. {BANNER}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Everything after the command is passed to it (for example: experiments --seeds 42).",
    )
    parser.add_argument("--docker", action="store_true",
                        help="run the command in the container (serve builds and starts the compose stack)")
    parser.add_argument("command", choices=(*COMMANDS, *DOCKER_ONLY))
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    extra = args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra
    if args.command in DOCKER_ONLY and not args.docker:
        parser.error(f"'{args.command}' only applies to the container: use --docker {args.command}")
    if args.docker and inside_container():
        parser.error("already inside the container: drop --docker")

    try:
        return run_docker(args.command, extra) if args.docker else run_local(args.command, extra)
    except Stopped as stop:
        print(f"\nStopped: the step above exited with code {stop}. Nothing further was run.", file=sys.stderr)
        return int(stop.args[0]) if stop.args else 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
