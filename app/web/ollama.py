"""Start the local Ollama server with the web page, and stop it again if we started it."""

import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")


def is_running(host: str = HOST) -> bool:
    try:
        with urllib.request.urlopen(f"{host}/api/version", timeout=2):
            return True
    except OSError:
        return False


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(default) if default.is_file() else None


def start(host: str = HOST, log_dir: Path | str = "data", wait: float = 120.0,
          launch=subprocess.Popen, running=is_running, sleep=time.sleep):
    """Return the Ollama process we started, or None if it was already running or cannot be.

    The first start after a reboot can spend a minute finding the GPU, hence the long wait.

    Only a server on this computer is started; a remote OLLAMA_HOST is left alone.
    """
    if running(host):
        return None
    if urlparse(host).hostname not in ("127.0.0.1", "localhost"):
        print(f"Ollama is not reachable at {host}.", flush=True)
        return None
    exe = find_ollama()
    if not exe:
        print("Ollama is not installed; install it from https://ollama.com.", flush=True)
        return None
    print("Starting Ollama...", flush=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / "ollama.log", "ab") as log:
        process = launch([exe, "serve"], stdout=log, stderr=log,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if running(host):
            print("Started Ollama.", flush=True)
            return process
        if process.poll() is not None:
            break
        sleep(0.5)
    print("Ollama did not start; see data/ollama.log.", flush=True)
    stop(process)
    return None


def stop(process) -> None:
    """Stop the server and the model runners it started, which hold the GPU memory."""
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
