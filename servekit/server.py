"""Start and stop llama-server from a script, so every measurement says exactly which flags it ran with."""
from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

IS_WINDOWS = os.name == "nt"


def find(binary: str) -> str:
    """Find a llama.cpp binary: $LLAMA_BIN_DIR first, then PATH."""
    d = os.environ.get("LLAMA_BIN_DIR")
    if d:
        for name in (binary, binary + ".exe") if IS_WINDOWS else (binary,):
            if (Path(d) / name).exists():
                return str(Path(d) / name)
    p = shutil.which(binary)
    if not p:
        raise SystemExit(
            f"Không tìm thấy {binary}. Cài llama.cpp (macOS: brew install llama.cpp; Linux/Windows: bản build sẵn "
            f"trên github.com/ggml-org/llama.cpp/releases) rồi đặt LLAMA_BIN_DIR=<thư mục chứa {binary}>."
        )
    return p


def version() -> str:
    try:
        out = subprocess.run([find("llama-server"), "--version"], capture_output=True, text=True, timeout=30)
        return " ".join((out.stdout + out.stderr).split())[:160]
    except Exception as e:  # noqa: BLE001 - only used as a label in results
        return f"unknown ({e})"


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def env_extra() -> list[str]:
    """$N22_SERVER_EXTRA as argv: quotes group words; on Windows backslashes in paths are kept as-is."""
    raw = os.environ.get("N22_SERVER_EXTRA", "")
    if not IS_WINDOWS:
        return shlex.split(raw)
    return [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t for t in shlex.split(raw, posix=False)]


def server_argv(model: str, port: int, ctx: int, parallel: int, extra: list[str] | None, verbose: bool) -> list[str]:
    """llama-server argv; $N22_SERVER_EXTRA (e.g. "-ngl 99 -fit off") is appended so a run can forbid silent partial offload."""
    return ([find("llama-server"), "-m", model, "-c", str(ctx), "-np", str(parallel), "--port", str(port),
             "--host", "127.0.0.1", "--no-webui"] + (["-v"] if verbose else []) + list(extra or [])
            + env_extra())


@contextmanager
def llama_server(model: str, port: int = 8792, ctx: int = 4096, parallel: int = 1, extra: list[str] | None = None,
                 log: str | Path = "results/logs/server.log", verbose: bool = False, wait_s: float = 180):
    """Run llama-server for the duration of a `with` block; yields (url, argv)."""
    url = f"http://127.0.0.1:{port}"
    if healthy(url):
        raise SystemExit(f"Port {port} đang có server khác chạy. Tắt nó hoặc dùng --port khác.")
    argv = server_argv(model, port, ctx, parallel, extra, verbose)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while not healthy(url):
            if proc.poll() is not None:
                fh.flush()
                tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise SystemExit(f"llama-server thoát với mã {proc.returncode}. Cuối log ({log}):\n{tail}")
            if time.time() - t0 > wait_s:
                raise SystemExit(f"llama-server chưa sẵn sàng sau {wait_s:.0f}s. Xem {log}.")
            time.sleep(0.4)
        yield url, argv
    finally:
        stop(proc)
        fh.close()


def stop(proc: subprocess.Popen, timeout: float = 20) -> None:
    """Ask the server to exit (SIGINT on POSIX; Windows has no SIGINT for child processes), kill it if it hangs."""
    if IS_WINDOWS:
        proc.terminate()
    else:
        proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
