#!/usr/bin/env python3
"""Chay mot cham: tao venv -> tuan luyen neu thieu -> API + Streamlit -> trinh duyet.

Dung:
    Windows: nhay dup run.bat (hoac `python run.py`)
    Linux/macOS: ./run.sh (hoac `python3 run.py`)

Bien moi truong:
    API_PORT=8000   cong cua FastAPI
    UI_PORT=8501    cong cua Streamlit
    NO_BROWSER=1    khong tu mo trinh duyet
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
MODEL_PATH = ROOT / "models" / "mental_health_model.joblib"
REQUIREMENTS = ROOT / "requirements.txt"
MARKER = VENV / ".requirements-installed"

API_HOST = "127.0.0.1"
API_PORT = int(os.getenv("API_PORT", "8000"))
UI_PORT = int(os.getenv("UI_PORT", "8501"))
NO_BROWSER = os.getenv("NO_BROWSER") == "1"
REEXEC_FLAG = "ONECLICK_REEXEC"


def info(message: str) -> None:
    print(f"[one-click] {message}", flush=True)


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def create_venv() -> None:
    python = venv_python()
    if python.exists():
        return
    info(f"Tao moi truong ao tai {VENV} ...")
    subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)


def reexec_in_venv() -> None:
    """Chay lai script bang Python cua venv de dung dung thu vien da cai."""
    python = venv_python()
    current = Path(sys.executable).resolve()
    try:
        same = current == python.resolve()
    except OSError:
        same = False
    if same or os.getenv(REEXEC_FLAG) == "1":
        return
    env = os.environ.copy()
    env[REEXEC_FLAG] = "1"
    os.execve(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]], env)


def dependencies_missing() -> bool:
    modules = ("fastapi", "uvicorn", "streamlit", "sklearn", "pandas", "joblib", "yaml", "requests")
    try:
        for name in modules:
            __import__(name)
    except ImportError as exc:
        info(f"Thieu thu vien: {exc.name}")
        return True
    if not MARKER.exists():
        return True
    try:
        return MARKER.stat().st_mtime < REQUIREMENTS.stat().st_mtime
    except OSError:
        return True


def install_requirements() -> None:
    info("Cai thu vien (chi lan dau hoac khi requirements.txt thay doi) ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)],
        cwd=ROOT,
        check=True,
    )
    MARKER.write_text("ok\n", encoding="utf-8")


def ensure_environment() -> None:
    create_venv()
    reexec_in_venv()
    if dependencies_missing():
        install_requirements()


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((API_HOST, port)) == 0


def api_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://{API_HOST}:{API_PORT}/health", timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_http(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.4)
    return False


def wait_for_port(port: int, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_in_use(port):
            return True
        time.sleep(0.4)
    return False


def tail(path: Path, lines: int = 25) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(khong doc duoc log)"


def stop(process: subprocess.Popen | None, name: str) -> None:
    if process is None or process.poll() is not None:
        return
    info(f"Dung {name} ...")
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main() -> int:
    os.chdir(ROOT)
    ensure_environment()

    if port_in_use(API_PORT) and not api_healthy():
        info(f"Cong {API_PORT} dang bi chiem boi tien trinh khac. Hay tat no hoac dat API_PORT.")
        return 1
    if port_in_use(UI_PORT):
        info(f"Cong {UI_PORT} dang bi chiem. Hay tat tien trinh cu hoac dat UI_PORT.")
        return 1

    if not MODEL_PATH.is_file():
        info("Chua co model, dang huan luyen (python -m app.train) ...")
        subprocess.run([sys.executable, "-m", "app.train"], cwd=ROOT, check=True)

    (ROOT / "logs").mkdir(exist_ok=True)
    api_log_path = ROOT / "logs" / "run_api.log"
    api_proc: subprocess.Popen | None = None
    ui_proc: subprocess.Popen | None = None

    try:
        if api_healthy():
            info(f"API da chay san tai http://{API_HOST}:{API_PORT}")
        else:
            info(f"Khoi dong API tai http://{API_HOST}:{API_PORT} ...")
            with open(api_log_path, "w", encoding="utf-8") as api_log:
                api_proc = subprocess.Popen(
                    [
                        sys.executable, "-m", "uvicorn", "app.main:app",
                        "--host", API_HOST, "--port", str(API_PORT),
                    ],
                    cwd=ROOT,
                    stdout=api_log,
                    stderr=subprocess.STDOUT,
                )
            if not wait_for_http(f"http://{API_HOST}:{API_PORT}/health", timeout=45):
                info("API khong khoi dong duoc. 25 dong log cuoi:")
                print(tail(api_log_path))
                return 1

        info(f"Khoi dong giao dien tai http://localhost:{UI_PORT} ...")
        env = os.environ.copy()
        env["API_URL"] = f"http://{API_HOST}:{API_PORT}"
        ui_proc = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                "--server.address", API_HOST,
                "--server.port", str(UI_PORT),
                "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ],
            cwd=ROOT,
            env=env,
        )
        if not wait_for_port(UI_PORT, timeout=45):
            info("Giao dien khong khoi dong duoc.")
            return 1

        url = f"http://localhost:{UI_PORT}"
        info(f"San sang: {url}  (Ctrl+C de dung)")
        info(f"Tai lieu API: http://{API_HOST}:{API_PORT}/docs")
        if not NO_BROWSER:
            webbrowser.open(url)

        while True:
            if ui_proc.poll() is not None:
                info("Giao dien da dung.")
                return ui_proc.returncode or 0
            if api_proc is not None and api_proc.poll() is not None:
                info("API da dung. 25 dong log cuoi:")
                print(tail(api_log_path))
                return api_proc.returncode or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        info("Nhan Ctrl+C, dang dung ...")
        return 0
    finally:
        stop(ui_proc, "giao dien")
        stop(api_proc, "API")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    raise SystemExit(main())
