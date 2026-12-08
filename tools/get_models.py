#!/usr/bin/env python3
"""Download the lab's GGUF files into models/ (or $N22_MODELS), check sha256, resume if the network drops.

  python tools/get_models.py --tier 16gb     # Qwen3-8B Q4_K_M + Q8_0 (13,7 GB) — the outline's lab model
  python tools/get_models.py --tier 8gb      # Qwen3-1.7B Q4_K_M + Q8_0 (2,9 GB) — laptops with 8 GB
  python tools/get_models.py --tier smoke    # Qwen3-0.6B BF16 (1,2 GB), then llama-quantize → Q8_0, Q4_K_M
  python tools/get_models.py --list

Sizes and hashes read from the Hugging Face API on 2026-12-06. Qwen3 is Apache-2.0.
Base logits for KLD (door 1) are NOT here: the GV shares that file (≈ 620 MB for 8 chunks × 512 tokens).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = Path(os.environ.get("N22_MODELS", ROOT / "models"))
HF = "https://huggingface.co/{repo}/resolve/main/{file}"

FILES = {
    "Qwen3-8B-Q4_K_M.gguf": ("Qwen/Qwen3-8B-GGUF", 5027783488, "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"),
    "Qwen3-8B-Q8_0.gguf": ("Qwen/Qwen3-8B-GGUF", 8709518112, "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6"),
    "Qwen3-1.7B-Q4_K_M.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1107409472, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    "Qwen3-1.7B-Q8_0.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1834426944, "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    "Qwen3-1.7B-BF16.gguf": ("unsloth/Qwen3-1.7B-GGUF", 3447349568, "3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9"),
    "Qwen3-0.6B-BF16.gguf": ("unsloth/Qwen3-0.6B-GGUF", 1198182848, "f9c9f1d3c1e21755b82d4e165f88dbbbd4355646d632fb5d6cef7c66ed4ee04e"),
}
TIERS = {
    "16gb": ["Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q8_0.gguf"],
    "8gb": ["Qwen3-1.7B-Q4_K_M.gguf", "Qwen3-1.7B-Q8_0.gguf"],
    "smoke": ["Qwen3-0.6B-BF16.gguf"],
    "8gb-base": ["Qwen3-1.7B-BF16.gguf"],   # 16-bit base for self-computed KLD logits (no GV .kld file)
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name: str) -> Path:
    repo, size, digest = FILES[name]
    out, part = DEST / name, DEST / (name + ".part")
    if out.exists() and out.stat().st_size == size:
        print(f"✓ {name} đã có")
        return out
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(HF.format(repo=repo, file=name), headers={"Range": f"bytes={have}-"} if have else {})
    print(f"↓ {name} ({size / 1e9:.2f} GB){' tiếp từ ' + f'{have / 1e9:.2f} GB' if have else ''}")
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
        got = have
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            print(f"\r  {got / size * 100:5.1f} %", end="", flush=True)
    print()
    if got < size:  # the stream ended early without an error: keep the .part so the next run resumes
        raise SystemExit(f"✗ {name}: kết nối đóng sớm ({got}/{size} byte). Đã giữ file .part, chạy lại lệnh để tải tiếp.")
    print("  kiểm sha256 …", end="", flush=True)
    if sha256(part) != digest:
        part.unlink()
        raise SystemExit(f"\n✗ {name}: sha256 không khớp, đã xoá file. Chạy lại lệnh.")
    part.rename(out)
    print(" khớp")
    return out


def quantize_smoke(bf16: Path) -> None:
    from servekit.server import find
    for q in ("Q8_0", "Q4_K_M"):
        out = DEST / bf16.name.replace("BF16", q)
        if out.exists():
            print(f"✓ {out.name} đã có")
            continue
        print(f"⚙ llama-quantize → {out.name}")
        subprocess.run([find("llama-quantize"), str(bf16), str(out), q], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.tier:
        for t, names in TIERS.items():
            print(f"{t:6} " + ", ".join(f"{n} ({FILES[n][1] / 1e9:.2f} GB)" for n in names))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    paths = [fetch(n) for n in TIERS[a.tier]]
    if a.tier == "smoke":
        quantize_smoke(paths[0])
    print(f"Xong. Model ở {DEST}")


if __name__ == "__main__":
    main()
