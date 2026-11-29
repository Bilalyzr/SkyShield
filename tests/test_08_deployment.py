"""Deployment contract: the helper script, the container files and the entry point.

``docker compose config`` needs the Docker CLI and stays a manual check
(``docker compose config --quiet``); everything here reads the files.
"""

from __future__ import annotations

import http.server
import importlib.util
import os
import re
import subprocess
import sys
import threading
import pytest
from pathlib import Path
from scripts import generate_sample_data as generator, run_all
from ml_pipeline import config
import yaml


# ---------------------------------------------------------------------------
# The helper script
# ---------------------------------------------------------------------------


REPO = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# The helper script
# ---------------------------------------------------------------------------


class Recorder:
    """Stands in for subprocess.run and remembers every command and its environment."""

    def __init__(self, code: int = 0):
        self.commands: list[list[str]] = []
        self.environments: list[dict[str, str] | None] = []
        self.code = code

    def __call__(self, command, cwd=None, env=None, **_):
        self.commands.append(list(command))
        self.environments.append(env)
        return subprocess.CompletedProcess(command, self.code)


def test_bootstrap_runs_the_documented_pipeline_with_the_current_interpreter(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["bootstrap"]) == 0

    assert [command[0] for command in recorder.commands] == [sys.executable] * len(run_all.BOOTSTRAP_STEPS)
    assert recorder.commands[0][1:] == ["-m", "scripts.generate_sample_data"]
    assert recorder.commands[1][1:5] == ["-m", "ml_pipeline.ingestion", "--input", run_all.SAMPLE]
    assert recorder.commands[2][2] == "ml_pipeline.splits" and recorder.commands[3][2] == "ml_pipeline.features"
    assert "InferenceService.prepare()" in recorder.commands[-1][-1]
    for _, command in run_all.BOOTSTRAP_STEPS:
        if command[0] == "-m":
            assert importlib.util.find_spec(command[1]), command[1]
    assert run_all.SAMPLE == f"data/raw/sample/{generator.ADSB_FILE}"


def test_a_failing_step_stops_the_pipeline_and_its_code_is_returned(monkeypatch):
    recorder = Recorder(code=3)
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["bootstrap"]) == 3 and len(recorder.commands) == 1
    assert run_all.main(["all"]) == 3 and len(recorder.commands) == 2  # `all` starts again at the first step


def test_commands_hand_their_arguments_over(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["experiments", "--seeds", "42", "--dataset", "real"]) == 0
    assert run_all.main(["test", "-k", "ingestion", "-q"]) == 0
    assert run_all.main(["serve", "--reload"]) == 0

    experiments, test, serve = recorder.commands
    assert experiments == [sys.executable, "-m", "scripts.run_experiments", "--seeds", "42", "--dataset", "real"]
    assert test == [sys.executable, "-m", "pytest", "-k", "ingestion", "-q"]
    assert serve[:4] == [sys.executable, "-m", "uvicorn", "backend.main:app"] and serve[-1] == "--reload"
    assert config.settings.host in serve and str(config.settings.port) in serve
    assert recorder.environments == [None, None, {**os.environ, "OMP_NUM_THREADS": "1"}]  # the server alone


def test_the_server_gets_one_inference_thread_unless_the_caller_sets_another(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    assert run_all.main(["serve"]) == 0

    # the rest of the caller's environment reaches the server untouched, with its own value kept
    assert recorder.environments == [{**os.environ, "OMP_NUM_THREADS": "4"}]
    assert recorder.commands[0][-1] == config.settings.log_level.lower()


def test_docker_commands_go_through_compose(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    monkeypatch.setattr(run_all.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(run_all, "inside_container", lambda: False)  # the host side of the contract

    assert run_all.main(["--docker", "bootstrap"]) == 0
    assert run_all.main(["--docker", "test", "-q"]) == 0
    assert run_all.main(["--docker", "serve", "-d"]) == 0
    assert run_all.main(["--docker", "down"]) == 0

    assert recorder.commands == [
        ["docker", "compose", "run", "--rm", "backend", "python", "scripts/run_all.py", "bootstrap"],
        ["docker", "compose", "run", "--rm", "backend", "python", "scripts/run_all.py", "test", "-p", "no:cacheprovider", "-q"],
        ["docker", "compose", "up", "--build", "-d"],
        ["docker", "compose", "down"],
    ]


def test_docker_is_required_and_docker_only_commands_stay_there(monkeypatch, capsys):
    monkeypatch.setattr(run_all, "inside_container", lambda: False)  # the host side of the contract
    monkeypatch.setattr(run_all.shutil, "which", lambda name: None)
    assert run_all.main(["--docker", "bootstrap"]) == 1
    assert "docker was not found" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stopped:
        run_all.main(["down"])
    assert stopped.value.code == 2 and "only applies to the container" in capsys.readouterr().err

    monkeypatch.setattr(run_all.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(run_all, "inside_container", lambda: True)  # as inside the image
    with pytest.raises(SystemExit):
        run_all.main(["--docker", "test"])
    assert "already inside the container" in capsys.readouterr().err

    recorder = Recorder()  # inside the image the same command runs in place
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    assert run_all.main(["test", "-q"]) == 0
    assert recorder.commands == [[sys.executable, "-m", "pytest", "-q"]]


def test_running_as_a_program_gives_the_server_one_inference_thread():
    """``python -m backend.main`` sets the thread count before the detectors are imported."""
    program = (
        "import os, runpy, sys\n"
        "from unittest.mock import patch\n"
        "import uvicorn\n"
        "sys.argv = ['backend.main']\n"
        "with patch.object(uvicorn, 'run'):\n"
        "    runpy.run_module('backend.main', run_name='__main__')\n"
        "import torch\n"
        "print(os.environ.get('OMP_NUM_THREADS'), torch.get_num_threads())\n"
    )
    inherited = subprocess.run([sys.executable, "-c", program], cwd=REPO, capture_output=True, text=True)
    assert inherited.returncode == 0, inherited.stderr
    assert inherited.stdout.strip().split()[-2:] == ["1", "1"]  # the variable and the pool torch built from it

    given = subprocess.run([sys.executable, "-c", program], cwd=REPO, capture_output=True, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "3"})
    assert given.stdout.strip().split()[-2:] == ["3", "3"]  # a value set by the caller wins


# ---------------------------------------------------------------------------
# The container files
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The container files
# ---------------------------------------------------------------------------


def test_the_compose_stack_publishes_one_port_and_keeps_state_on_mounts():
    stack = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))

    assert set(stack["services"]) == {"backend", "frontend"}
    backend = stack["services"]["backend"]
    assert backend["ports"] == ["${SKYSHIELD_BIND:-127.0.0.1}:${SKYSHIELD_PORT:-8000}:8000"]
    # short syntax "source:target": the data directory is a bind mount, the database a named volume
    mounts = {target: source for source, target in (mount.split(":", 1) for mount in backend["volumes"])}
    assert mounts == {"/app/data": "./data", "/var/lib/skyshield": "skyshield-state"}
    assert backend["environment"]["SKYSHIELD_DATABASE_URL"] == "sqlite:////var/lib/skyshield/skyshield.db"
    assert backend["environment"]["SKYSHIELD_HOST"] == "0.0.0.0"
    assert backend["read_only"] is True and backend["security_opt"] == ["no-new-privileges:true"]
    assert backend["healthcheck"]["test"][0] == "CMD" and "/api/v1/health" in backend["healthcheck"]["test"][-1]
    assert "skyshield-state" in stack["volumes"]

    frontend = stack["services"]["frontend"]
    assert frontend["ports"] == ["${SKYSHIELD_FRONTEND_BIND:-127.0.0.1}:${SKYSHIELD_FRONTEND_PORT:-3000}:80"]
    assert frontend["depends_on"] == {"backend": {"condition": "service_healthy"}}


def test_the_image_runs_unprivileged_without_build_tools_or_repository_secrets():
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    instructions = [line.strip() for line in dockerfile.splitlines() if line.strip() and not line.startswith("#")]

    assert instructions[-2] == 'ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]'
    assert instructions[-1] == 'CMD ["python", "-m", "backend.main"]'
    assert "EXPOSE 8000" in instructions and "HEALTHCHECK" in dockerfile and "FROM " in dockerfile
    users = [line for line in instructions if line.startswith("USER ")]
    assert users == ["USER skyshield"]
    copies = [line for line in instructions if line.startswith("COPY")]
    assert all(" --from=build " in line or " requirements.txt " in line or " --chown=skyshield:skyshield " in line for line in copies)
    assert not any(line.endswith(" .") for line in copies)  # never the whole checkout

    # this suite ships in the image and reads the build files, so the image must carry them
    assert "COPY --chown=skyshield:skyshield Dockerfile docker-compose.yml .dockerignore ./" in copies
    ignored = [line.strip() for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    for pattern in (".git", ".venv", ".env", "data", "*.pdf", "*.db", "*.joblib", "*.pt"):
        assert pattern in ignored, pattern
    assert "!.env.example" in ignored and "!data/.gitkeep" not in ignored
    assert not {"Dockerfile", "docker-compose.yml", ".dockerignore"} & set(ignored)


def healthcheck_codes():
    """The healthcheck's Python code as the Dockerfile and the compose file state it."""
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    in_dockerfile = re.search(r'HEALTHCHECK .*?CMD \["python", "-c", "(.*?)"\]', dockerfile, re.S).group(1)
    in_compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["backend"]["healthcheck"]["test"]
    assert in_compose[:3] == ["CMD", "python", "-c"]
    return {"Dockerfile": in_dockerfile, "docker-compose.yml": in_compose[3]}


@pytest.mark.parametrize("where", ["Dockerfile", "docker-compose.yml"])
def test_the_healthcheck_exits_zero_only_when_the_server_answers(where):
    code = healthcheck_codes()[where].replace("127.0.0.1:8000", "127.0.0.1:{port}")

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            # the API's answer to /api/v1/health; anything else is a 404, as the real server replies
            self.send_response(200 if self.path == "/api/v1/health" else 404)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        healthy = subprocess.run([sys.executable, "-c", code.format(port=port)], capture_output=True, text=True)
        assert healthy.returncode == 0, healthy.stderr  # a server that answers is healthy
    finally:
        server.shutdown()
        server.server_close()
    dead = subprocess.run([sys.executable, "-c", code.format(port=port)], capture_output=True, text=True)
    assert dead.returncode != 0  # nothing listening: not healthy
    # the same command against a server that answers 404 on the health path is not healthy either
    wrong = code.replace("/api/v1/health", "/definitely-missing")
    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        broken = subprocess.run([sys.executable, "-c", wrong.format(port=port)], capture_output=True, text=True)
        assert broken.returncode != 0
    finally:
        server.shutdown()
        server.server_close()


def test_the_entry_point_explains_what_the_container_cannot_do(tmp_path, monkeypatch):
    from scripts import docker_entrypoint

    data = tmp_path / "data"
    state = tmp_path / "state"
    data.mkdir()
    state.mkdir()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(data))
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    assert docker_entrypoint._problems() == []  # serving models are missing, but data/ can take them

    (data / "models" / "serving").mkdir(parents=True)
    (data / "models" / "serving" / "manifest.json").write_text("{}", encoding="utf-8")
    missing = tmp_path / "missing"  # no volume was mounted here
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{missing.as_posix()}/skyshield.db")
    problems = docker_entrypoint._problems()
    assert len(problems) == 1 and "not writable" in problems[0] and "skyshield-state" in problems[0]

    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    (data / "models" / "serving" / "manifest.json").unlink()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(tmp_path / "elsewhere"))  # a data/ the user cannot write
    problems = docker_entrypoint._problems()
    assert len(problems) == 1 and "holds no serving models and is not writable" in problems[0] and "bootstrap" in problems[0]


def test_the_entry_point_runs_the_given_command_or_refuses_to(tmp_path, monkeypatch, capsys):
    from scripts import docker_entrypoint

    data = tmp_path / "data"
    state = tmp_path / "state"
    (data / "models" / "serving").mkdir(parents=True)
    (data / "models" / "serving" / "manifest.json").write_text("{}", encoding="utf-8")
    state.mkdir()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(data))
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    executed = {}
    monkeypatch.setattr(docker_entrypoint.os, "execvp", lambda name, argv: executed.update(name=name, argv=list(argv)))

    assert docker_entrypoint.main(["python", "scripts/run_all.py", "bootstrap"]) == 0
    assert executed == {"name": "python", "argv": ["python", "scripts/run_all.py", "bootstrap"]}
    assert docker_entrypoint.main([]) == 0  # the image's default: the server
    assert executed == {"name": "python", "argv": ["python", "-m", "backend.main"]}

    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{(tmp_path / 'missing').as_posix()}/skyshield.db")
    assert docker_entrypoint.main([]) == 1
    assert "not writable" in capsys.readouterr().err
