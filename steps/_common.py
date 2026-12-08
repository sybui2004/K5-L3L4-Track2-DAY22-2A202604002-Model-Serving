"""Shared bits for the four starter steps: paths, metadata stamped into every result file, JSON I/O."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
SUBMISSION = ROOT / "submission"
MODELS = Path(os.environ.get("N22_MODELS", ROOT / "models"))


def machine() -> dict:
    """Enough to tell two laptops apart in a results table; nothing personal."""
    info = {"os": f"{platform.system()} {platform.release()}", "arch": platform.machine(), "python": platform.python_version()}
    try:
        if platform.system() == "Darwin":
            info["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            info["ram_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30)
        elif platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["chip"] = line.split(":", 1)[1].strip()
                    break
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    info["ram_gb"] = round(int(line.split()[1]) / 2**20)
                    break
            _nvidia(info)
        elif platform.system() == "Windows":
            ps = ("$c=Get-CimInstance Win32_Processor | Select-Object -First 1; $m=Get-CimInstance Win32_ComputerSystem; "
                  "Write-Output ($c.Name.Trim() + '|' + $m.TotalPhysicalMemory)")
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace").stdout.strip()
            except OSError:  # no powershell.exe on PATH: still record the GPU below
                out = ""
            chip, _, mem = out.rpartition("|")
            if chip and mem.isdigit():
                info["chip"] = chip
                info["ram_gb"] = round(int(mem) / 2**30)
            _nvidia(info)
        else:
            info["chip"] = platform.processor()
    except Exception:  # noqa: BLE001 - metadata is best effort
        pass
    return info


def _nvidia(info: dict) -> None:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    if gpu.returncode == 0 and gpu.stdout.strip():
        info["gpu"] = gpu.stdout.strip().splitlines()[0]


def stamp(engine: str, **extra) -> dict:
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "engine": engine, "machine": machine(), **extra}


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    text = json.dumps(data, ensure_ascii=False, indent=1)
    # results/ gets committed: write the lab folder as "." and the home folder as "~", so no username leaks.
    text = text.replace(json.dumps(str(ROOT))[1:-1] + "/", "").replace(json.dumps(str(Path.home()))[1:-1], "~")
    p.write_text(text, encoding="utf-8")
    print(f"→ {p.relative_to(ROOT)}")
    return p


def find_model(arg: str | None, pattern: str) -> str:
    """--model path, or the first file in models/ matching the pattern (e.g. '*Q4_K_M*.gguf')."""
    if arg:
        if not Path(arg).exists():
            raise SystemExit(f"Không thấy file model: {arg}")
        return arg
    hits = sorted(MODELS.glob(pattern))
    if not hits:
        raise SystemExit(f"Không thấy model khớp {pattern} trong {MODELS}. Tải theo README (mục 0) hoặc truyền --model <file.gguf>.")
    return str(hits[0])


def table(rows: list[list], header: list[str]) -> str:
    cols = [header] + [[("–" if c is None else str(c)) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cols) for i in range(len(header))]
    line = lambda r: "  ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(r))  # noqa: E731
    return "\n".join([line(header), "  ".join("-" * x for x in w)] + [line(r) for r in cols[1:]])
