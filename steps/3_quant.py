#!/usr/bin/env python3
"""Task 3 · Quant ladder with a gate (35′): what does each quant buy, what does it cost, does it pass?

For every GGUF in --models:
  size      file size on disk
  speed     llama-bench: pp512 (prefill) and tg128 (decode) tokens/s, -r repeats, mean ± stddev
  door 1    llama-perplexity --kl-divergence against base logits: mean KLD, same-top-token %, PPL ratio
  door 3    the 30 Vietnamese LogiX tasks in data/logix/vi_tasks.jsonl, greedy, exact answer

The gate thresholds come from submission/gate.json and must be written BEFORE you measure
(the script refuses to run while they are empty, and records when the file was last edited).

  python steps/3_quant.py --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --kld-base models/Qwen3-8B-base.kld
  python steps/3_quant.py --models ... --base-model models/Qwen3-0.6B-BF16.gguf      # compute base logits yourself (small models)

Output: results/quant.json, results/quant.svg
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from _common import ROOT, SUBMISSION, save, stamp, table

from servekit import svgplot
from servekit.client import complete_sync
from servekit.prompts import DATA, gate_correct, gate_prompt, load_jsonl
from servekit.server import find, llama_server, version

GATE_KEYS = ("max_mean_kld", "min_same_top_pct", "max_vi_drop_pts")


def read_gate() -> dict:
    p = SUBMISSION / "gate.json"
    if not p.exists():
        raise SystemExit("Thiếu submission/gate.json. Copy từ README mục 3 và điền ngưỡng TRƯỚC khi đo.")
    g = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in GATE_KEYS if g.get(k) is None]
    if missing:
        raise SystemExit(f"submission/gate.json chưa có ngưỡng: {', '.join(missing)}. Viết ngưỡng trước khi đo, kèm một câu lý do ở 'why'.")
    g["file_edited"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))
    return g


def bench(model: str, repeats: int) -> dict:
    out = subprocess.run([find("llama-bench"), "-m", model, "-p", "512", "-n", "128", "-r", str(repeats), "-o", "json"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    if out.returncode != 0:
        raise SystemExit(f"llama-bench lỗi:\n{out.stderr[-1500:]}")
    rows = json.loads(out.stdout)
    pp = next(r for r in rows if r["n_prompt"] > 0)
    tg = next(r for r in rows if r["n_gen"] > 0)
    return {"pp512_tok_s": pp["avg_ts"], "pp512_std": pp["stddev_ts"], "tg128_tok_s": tg["avg_ts"], "tg128_std": tg["stddev_ts"],
            "tg128_samples": tg["samples_ts"], "repeats": repeats, "model_type": tg.get("model_type"), "device": tg.get("gpu_info") or tg.get("cpu_info")}


_NUM = r"([-\d.]+)"


def kld(model: str, base: str, ctx: int, chunks: int, log: Path) -> dict:
    cmd = [find("llama-perplexity"), "-m", model, "--kl-divergence-base", base, "--kl-divergence", "-c", str(ctx), "--chunks", str(chunks)]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(out.stdout + out.stderr, encoding="utf-8")
    t = out.stdout + out.stderr
    grab = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, t))  # noqa: E731
    res = {"mean_kld": grab(r"Mean\s+KLD:\s*" + _NUM), "kld_99": grab(r"99\.0%\s+KLD:\s*" + _NUM),
           "same_top_pct": grab(r"Same top p:\s*" + _NUM), "ppl_q": grab(r"Mean PPL\(Q\)\s*:\s*" + _NUM),
           "ppl_base": grab(r"Mean PPL\(base\)\s*:\s*" + _NUM), "ppl_ratio": grab(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*" + _NUM),
           "ctx": ctx, "chunks": chunks, "log": str(log.relative_to(ROOT))}
    if res["mean_kld"] is None:
        raise SystemExit(f"Không đọc được KLD. Xem {log} (base logits phải tính với cùng -c và cùng file văn bản).")
    return res


def make_base(base_model: str, ctx: int, chunks: int, out: Path) -> str:
    print(f"… tính base logits từ {Path(base_model).name} ({chunks} chunk × {ctx} token)")
    subprocess.run([find("llama-perplexity"), "-m", base_model, "-f", str(DATA / "kld_text.txt"), "-c", str(ctx), "--chunks", str(chunks),
                    "--kl-divergence-base", str(out)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=7200, check=True)
    return str(out)


def vi_score(model: str, port: int) -> dict:
    tasks = load_jsonl("vi_tasks.jsonl")
    rows = []
    with llama_server(model, port, 4096, 1, log=ROOT / "results" / "logs" / f"vi-{Path(model).stem}.log") as (url, _):
        for t in tasks:
            r = complete_sync(url, {"prompt": gate_prompt(t), "n_predict": 32, "temperature": 0, "seed": 0})
            rows.append({"id": t["id"], "kind": t["kind"], "ok": bool(r.ok and gate_correct(t, r.text)), "answer": t["answer"],
                         "output": r.text.strip()[:80], "error": r.error})
    n_ok = sum(x["ok"] for x in rows)
    return {"n": len(rows), "correct": n_ok, "score_pct": 100 * n_ok / len(rows), "items": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--kld-base", help="file base logits GV cấp (.kld)")
    ap.add_argument("--base-model", help="hoặc: GGUF 16 bit để tự tính base logits (chỉ hợp với model nhỏ)")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=8, help="cùng số chunk cho mọi quant (8 × 512 token ≈ 620 MB base logits với vocab Qwen3)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--reference", help="model so điểm tiếng Việt (mặc định: file lớn nhất trong --models)")
    ap.add_argument("--port", type=int, default=8792)
    a = ap.parse_args()
    gate = read_gate()
    if not (a.kld_base or a.base_model):
        raise SystemExit("Cần --kld-base (GV cấp) hoặc --base-model (tự tính).")
    base = a.kld_base or make_base(a.base_model, a.ctx, a.chunks, ROOT / "results" / f"{Path(a.base_model).stem}.kld")

    rows = []
    for m in a.models:
        name = Path(m).name
        print(f"… {name}: llama-bench ×{a.repeats}")
        b = bench(m, a.repeats)
        print(f"… {name}: KLD ({a.chunks} chunk)")
        k = kld(m, base, a.ctx, a.chunks, ROOT / "results" / "logs" / f"kld-{Path(m).stem}.log")
        print(f"… {name}: 30 task tiếng Việt")
        v = vi_score(m, a.port)
        rows.append({"model": name, "size_gib": Path(m).stat().st_size / 2**30, **b, "kld": k, "vi": v})

    ref = next((r for r in rows if a.reference and r["model"] == Path(a.reference).name), max(rows, key=lambda r: r["size_gib"]))
    for r in rows:
        drop = ref["vi"]["score_pct"] - r["vi"]["score_pct"]
        doors = {
            "door1_kld": r["kld"]["mean_kld"] <= gate["max_mean_kld"] and r["kld"]["same_top_pct"] >= gate["min_same_top_pct"],
            "door2_long_context": None,  # tuỳ chọn: needle ở độ dài đã hứa (README, phần tuỳ chọn)
            "door3_vi_tasks": drop <= gate["max_vi_drop_pts"],
        }
        r["gate"] = {"vi_drop_pts_vs_ref": drop, "reference": ref["model"], **doors,
                     "pass": all(v for v in doors.values() if v is not None)}

    print(table([[r["model"], f"{r['size_gib']:.2f}", f"{r['tg128_tok_s']:.1f}±{r['tg128_std']:.1f}", f"{r['pp512_tok_s']:.0f}",
                  f"{r['kld']['mean_kld']:.4f}", f"{r['kld']['same_top_pct']:.1f}", f"{r['vi']['correct']}/{r['vi']['n']}",
                  "QUA" if r["gate"]["pass"] else "TRƯỢT"] for r in rows],
                ["model", "GiB", "tg t/s", "pp t/s", "KLD", "top %", "VN", "gate"]))
    names = [r["model"].replace(".gguf", "") for r in rows]
    svgplot.bars(ROOT / "results" / "quant.svg", names,
                 [{"name": "tg128 t/s", "vals": [r["tg128_tok_s"] for r in rows]},
                  {"name": "điểm VN %", "vals": [r["vi"]["score_pct"] for r in rows]},
                  {"name": "same-top %", "vals": [r["kld"]["same_top_pct"] for r in rows]}],
                 title="Quant ladder: tốc độ decode, điểm tiếng Việt, tỉ lệ trùng token đầu", ylabel="")
    save("quant.json", stamp(f"llama.cpp {version()}", gate_thresholds=gate, kld_base=Path(base).name, rows=rows))


if __name__ == "__main__":
    main()
