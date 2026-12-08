"""Tests that need no model and no llama.cpp: arithmetic, parsing, the streaming client against a fake server."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from servekit import kv, load, prompts  # noqa: E402
from servekit.client import complete  # noqa: E402

CFG = ROOT / "data" / "configs"


# ---------------------------------------------------------------- KV arithmetic
@pytest.mark.parametrize("name,bpt", [("Qwen3-0.6B", 114688), ("Qwen3-1.7B", 114688), ("Qwen3-4B", 147456),
                                      ("Qwen3-8B", 147456), ("Qwen3-14B", 163840)])
def test_kv_bytes_per_token_qwen3(name, bpt):
    assert kv.kv_bytes_per_token(kv.load_config(CFG / f"{name}.json")) == bpt


def test_kv_mib_matches_llama_server_measurement():
    # measured on llama.cpp b12977, Apple M4, Qwen3-0.6B, -c 4096: f16 448.00, q8_0 238.00, q4_0 126.00 MiB
    cfg = kv.load_config(CFG / "Qwen3-0.6B.json")
    assert kv.kv_mib(cfg, 4096, "f16") == pytest.approx(448.0)
    assert kv.kv_mib(cfg, 4096, "q8_0") == pytest.approx(238.0)
    assert kv.kv_mib(cfg, 4096, "q4_0") == pytest.approx(126.0)


@pytest.mark.parametrize("cfg,needle", [
    ({"num_hidden_layers": 61, "num_attention_heads": 128, "kv_lora_rank": 512, "hidden_size": 7168}, "MLA"),
    ({"num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048,
      "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10}, "hybrid"),
])
def test_kv_refuses_models_the_formula_does_not_fit(cfg, needle):
    with pytest.raises(ValueError, match=needle):
        kv.kv_bytes_per_token(cfg)


def test_head_dim_falls_back_to_hidden_over_heads():
    cfg = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}  # Llama-3-8B
    assert kv.kv_bytes_per_token(cfg) == 2 * 32 * 8 * 128 * 2


LOG = """\
0.00.127.475 I llama_kv_cache:       MTL0 KV buffer size =     0.00 MiB
0.00.127.476 I llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
0.00.215.000 I llama_kv_cache:       MTL0 KV buffer size =   448.00 MiB
0.00.215.001 I llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
"""


def test_parse_server_log_takes_the_real_allocation_not_the_fit_pass():
    r = kv.parse_server_log(LOG)
    assert r["total_mib"] == 448.0 and r["cells"] == 4096 and r["layers"] == 28 and r["k_type"] == "f16"
    assert r["buffers_mib"] == {"MTL0": 448.0}


def test_parse_server_log_empty():
    assert kv.parse_server_log("nothing here") == {}


# ---------------------------------------------------------------- load generator maths
def test_arrivals_poisson_mean_and_determinism():
    a = load.arrivals(2.0, 4000, seed=1)
    assert a == load.arrivals(2.0, 4000, seed=1)
    assert a[-1] == pytest.approx(4000 / 2.0)  # rescaled: exactly n / rate
    short = load.arrivals(3.0, 20, seed=22)
    assert short[-1] == pytest.approx(20 / 3.0)  # a 20-request run offers exactly the rate asked for
    assert all(x < y for x, y in zip(a, a[1:]))


def test_arrivals_burstiness_changes_spread_not_mean():
    gaps = lambda xs: [y - x for x, y in zip([0] + xs, xs)]  # noqa: E731
    calm, bursty = gaps(load.arrivals(1.0, 4000, 3, 4.0)), gaps(load.arrivals(1.0, 4000, 3, 0.25))
    var = lambda g: sum((x - sum(g) / len(g)) ** 2 for x in g) / len(g)  # noqa: E731
    assert sum(calm) / len(calm) == pytest.approx(1.0, rel=0.08) and sum(bursty) / len(bursty) == pytest.approx(1.0, rel=0.15)
    assert var(bursty) > 4 * var(calm)


def test_percentile_nearest_rank():
    xs = list(range(1, 21))  # 1..20
    assert load.pct(xs, 95) == 19 and load.pct(xs, 50) == 10 and load.pct(xs, 100) == 20
    assert load.pct([], 95) is None and load.pct([None, 3.0], 50) == 3.0


def test_knee_stops_at_first_miss():
    pts = [{"rate": 0.1, "ttft_p95_s": 0.4}, {"rate": 0.2, "ttft_p95_s": 1.1}, {"rate": 0.4, "ttft_p95_s": 2.6},
           {"rate": 0.8, "ttft_p95_s": 1.9}]  # a lucky point after the miss must not count
    assert load.knee(pts, 2.0) == 0.2
    assert load.knee(pts, 0.3) is None
    assert load.knee([{"rate": 0.1, "ttft_p95_s": 0.4, "n_err": 2}], 2.0) is None
    # an overloaded level whose short run still shows a low p95 is not the knee
    assert load.knee([{"rate": 1, "ttft_p95_s": 0.5, "stable": True}, {"rate": 2, "ttft_p95_s": 1.5, "stable": False}], 2.0) == 1


def test_summarize_flags_a_growing_queue():
    from servekit.client import Result
    steady = [Result(ok=True, ttft=0.1, e2e=0.4, n_out=4) for _ in range(20)]
    assert load.summarize(steady, wall_s=10.4, slo_ttft=2, slo_itl=0.1, offered_rps=2.0)["stable"] is True
    # 20 requests offered at 4/s (5 s) but the server needed 9 s: it served ~2.2/s, the queue grew
    assert load.summarize(steady, wall_s=9.0, slo_ttft=2, slo_itl=0.1, offered_rps=4.0)["stable"] is False


def test_summarize_goodput_counts_only_requests_inside_both_slos():
    from servekit.client import Result
    rs = [Result(ok=True, ttft=0.5, itl=[0.05] * 3, n_out=4), Result(ok=True, ttft=2.5, itl=[0.05], n_out=2),
          Result(ok=True, ttft=0.4, itl=[0.3, 0.3], n_out=3), Result(ok=False, error="timeout")]
    s = load.summarize(rs, wall_s=10.0, slo_ttft=2.0, slo_itl=0.1)
    assert s["n_ok"] == 3 and s["n_err"] == 1
    assert s["goodput_rps"] == pytest.approx(0.1) and s["achieved_rps"] == pytest.approx(0.3)
    assert s["throughput_tok_s"] == pytest.approx(0.9)


# ---------------------------------------------------------------- streaming client vs a fake llama-server
async def _fake_server(events: list[tuple[float, dict]], split_at: int = 7, status: int = 200):
    """Chunked SSE; every event is cut into two HTTP chunks to catch clients that assume line == chunk."""
    async def handle(reader, writer):
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        await reader.read(100)  # body (small)
        writer.write(f"HTTP/1.1 {status} OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".encode())
        for delay, ev in events:
            await asyncio.sleep(delay)
            raw = f"data: {json.dumps(ev)}\n\n".encode()
            for part in (raw[:split_at], raw[split_at:]):
                writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            await writer.drain()
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        writer.close()
    return await asyncio.start_server(handle, "127.0.0.1", 0)


def test_client_times_first_token_and_rhythm_and_keeps_timings():
    events = [(0.15, {"content": "Đơn", "tokens": [1], "stop": False}), (0.05, {"content": " LX", "tokens": [2], "stop": False}),
              (0.05, {"content": "1", "tokens": [3], "stop": False}),
              (0.0, {"content": "", "stop": True, "timings": {"prompt_n": 42, "cache_n": 2990}, "tokens_cached": 3036})]

    async def go():
        srv = await _fake_server(events)
        port = srv.sockets[0].getsockname()[1]
        async with srv:
            return await complete(f"http://127.0.0.1:{port}", {"prompt": "x", "n_predict": 3})
    r = asyncio.run(go())
    assert r.ok, r.error
    assert r.text == "Đơn LX1" and r.n_out == 3
    assert 0.12 < r.ttft < 0.5 and len(r.itl) == 2 and all(0.03 < x < 0.3 for x in r.itl)
    assert r.timings == {"prompt_n": 42, "cache_n": 2990} and r.row()["cache_n"] == 2990


def test_client_reports_http_errors():
    async def go():
        srv = await _fake_server([(0, {"error": {"code": 400, "message": "context too long"}})], status=400)
        port = srv.sockets[0].getsockname()[1]
        async with srv:
            return await complete(f"http://127.0.0.1:{port}", {"prompt": "x"})
    r = asyncio.run(go())
    assert not r.ok and "context too long" in r.error


def test_client_connection_refused_is_an_error_not_a_crash():
    r = asyncio.run(complete("http://127.0.0.1:9", {"prompt": "x"}, timeout=3))
    assert not r.ok and r.error


# ---------------------------------------------------------------- prompts and the Vietnamese gate
def test_layouts_share_tokens_but_not_the_prefix():
    a, b = prompts.turn_prompt("A", 3, "Q?"), prompts.turn_prompt("B", 3, "Q?")
    assert sorted(a) == sorted(b) or abs(len(a) - len(b)) < 4  # same content, rearranged
    blk = prompts.agent_block()
    assert a.startswith("<|im_start|>system\n" + blk[:200])
    assert not b.startswith("<|im_start|>system\n" + blk[:50]) and prompts.clock(3) in b.split("\n")[1]
    assert prompts.turn_prompt("A", 4, "Q?")[:3000] == a[:3000]  # A: the first 3000 chars never change between turns


@pytest.mark.parametrize("kind,answer,output,ok", [
    ("weight_sum", "910", "364 + 368 + 178 = 910 kg.", True),
    ("weight_sum", "1846", "Tổng là 1.846 kg", True),
    ("plate", "51C-205.66", "Biển số: 51C-205.66", True),
    ("plate", "51C-205.66", "51C-205.67", False),
    ("time_add", "16:45", "15:15 + 90 phút = 21:05", False),
    ("time_add", "14:45", "14h45", True),
    ("cod_rule", "không", "Không.", True),
    ("overload", "có", "Không, vì vượt 95 %", False),
    ("phone3", "083", "Ba số cuối điện thoại của khách là 908.", False),
    ("phone3", "969", "3 chữ số cuối: 969", True),
    ("status", "giao thất bại", "giao thất bại", True),
    ("status", "đã giao", "đang giao hoặc đã giao", False),
    ("depot_city", "Cần Thơ", "Cần Thơ", True),
    ("depot_city", "Đà Nẵng", "Kho DN1 ở tỉnh HCM.", False),
])
def test_gate_extracts_the_concluded_value(kind, answer, output, ok):
    assert prompts.gate_correct({"kind": kind, "answer": answer, "accept": [answer]}, output) is ok


def test_vi_tasks_have_unique_ids_and_answerable_notes():
    tasks = prompts.load_jsonl("vi_tasks.jsonl")
    assert len(tasks) == 30 and len({t["id"] for t in tasks}) == 30
    for t in tasks:
        assert t["answer"] in t["accept"]
        if t["kind"] in ("plate", "status", "phone3"):
            assert t["answer"] in t["note"]  # the key is in the note, not in the model's memory
        if t["kind"] == "depot_city":
            assert t["answer"] in t["note"]


# ---------------------------------------------------------------- Windows portability
def test_find_adds_exe_suffix_on_windows(tmp_path, monkeypatch):
    from servekit import server
    (tmp_path / "llama-server.exe").write_bytes(b"")
    monkeypatch.setenv("LLAMA_BIN_DIR", str(tmp_path))
    monkeypatch.setattr(server, "IS_WINDOWS", True)
    monkeypatch.setattr(server.shutil, "which", lambda b: None)
    assert server.find("llama-server") == str(tmp_path / "llama-server.exe")


def test_stop_uses_terminate_on_windows(monkeypatch):
    from servekit import server
    calls = []

    class P:
        def send_signal(self, s): raise ValueError("Unsupported signal")
        def terminate(self): calls.append("terminate")
        def wait(self, timeout=None): calls.append("wait"); return 0
        def kill(self): calls.append("kill")
    monkeypatch.setattr(server, "IS_WINDOWS", True)
    server.stop(P())
    assert calls == ["terminate", "wait"]


def test_stop_kills_when_wait_times_out(monkeypatch):
    import subprocess
    from servekit import server
    calls = []

    class P:
        def send_signal(self, s): calls.append("sigint")
        def terminate(self): calls.append("terminate")
        def wait(self, timeout=None): raise subprocess.TimeoutExpired("x", timeout)
        def kill(self): calls.append("kill")
    monkeypatch.setattr(server, "IS_WINDOWS", False)
    server.stop(P(), timeout=0.01)
    assert calls == ["sigint", "kill"]


def test_machine_on_windows_reports_cpu_ram_gpu(monkeypatch):
    sys.path.insert(0, str(ROOT / "steps"))
    import _common
    monkeypatch.setattr(_common.platform, "system", lambda: "Windows")

    def fake_run(cmd, **kw):
        class R:
            returncode = 0
        s = " ".join(cmd)
        R.stdout = ("NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB\n" if "nvidia-smi" in s
                    else "11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz|34047500288\n")
        return R
    monkeypatch.setattr(_common.subprocess, "run", fake_run)
    info = _common.machine()
    assert info["chip"].startswith("11th Gen Intel")
    assert info["ram_gb"] == 32
    assert info["gpu"].startswith("NVIDIA GeForce RTX 3050")


def test_quant_subprocess_calls_decode_utf8():
    src = (ROOT / "steps" / "3_quant.py").read_text(encoding="utf-8")
    assert src.count("subprocess.run(") == src.count('encoding="utf-8", errors="replace"') == 3


def test_fetch_keeps_partial_download_when_stream_ends_early(tmp_path, monkeypatch):
    import io
    sys.path.insert(0, str(ROOT / "tools"))
    import get_models
    monkeypatch.setattr(get_models, "DEST", tmp_path)
    monkeypatch.setitem(get_models.FILES, "x.gguf", ("r/x", 10, "0" * 64))

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(get_models.urllib.request, "urlopen", lambda req, timeout=60: Resp(b"12345"))
    with pytest.raises(SystemExit, match="5/10|tiếp"):
        get_models.fetch("x.gguf")
    assert (tmp_path / "x.gguf.part").read_bytes() == b"12345"


def test_server_argv_appends_env_extra_flags(monkeypatch):
    from servekit import server
    monkeypatch.setattr(server, "find", lambda b: "llama-server")
    monkeypatch.setenv("N22_SERVER_EXTRA", "-ngl 99 -fit off")
    argv = server.server_argv("m.gguf", 8792, 16384, 4, ["--cache-reuse", "0"], verbose=False)
    assert argv[:9] == ["llama-server", "-m", "m.gguf", "-c", "16384", "-np", "4", "--port", "8792"]
    assert argv[-6:] == ["--cache-reuse", "0", "-ngl", "99", "-fit", "off"]
    monkeypatch.delenv("N22_SERVER_EXTRA")
    assert server.server_argv("m.gguf", 8792, 4096, 1, None, verbose=True)[-1] == "-v"


def test_machine_on_windows_keeps_gpu_when_powershell_fails(monkeypatch):
    sys.path.insert(0, str(ROOT / "steps"))
    import _common
    monkeypatch.setattr(_common.platform, "system", lambda: "Windows")

    def fake_run(cmd, **kw):
        class R:
            returncode = 0
        R.stdout = "NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB\n" if "nvidia-smi" in " ".join(cmd) else ""
        return R
    monkeypatch.setattr(_common.subprocess, "run", fake_run)
    info = _common.machine()
    assert info["gpu"].startswith("NVIDIA GeForce RTX 3050")
    assert "ram_gb" not in info


def test_server_argv_keeps_quoted_windows_path_in_env_extra(monkeypatch):
    from servekit import server
    monkeypatch.setattr(server, "find", lambda b: "llama-server")
    monkeypatch.setattr(server, "IS_WINDOWS", True)
    monkeypatch.setenv("N22_SERVER_EXTRA", r'--lora "C:\Model Files\adapter.gguf" -ngl 99')
    argv = server.server_argv("m.gguf", 8792, 4096, 1, None, verbose=False)
    assert argv[-4:] == ["--lora", r"C:\Model Files\adapter.gguf", "-ngl", "99"]


def test_machine_on_windows_keeps_gpu_when_powershell_missing(monkeypatch):
    sys.path.insert(0, str(ROOT / "steps"))
    import _common
    monkeypatch.setattr(_common.platform, "system", lambda: "Windows")

    def fake_run(cmd, **kw):
        if cmd[0] == "powershell":
            raise FileNotFoundError("powershell")

        class R:
            returncode = 0
            stdout = "NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB\n"
        return R
    monkeypatch.setattr(_common.subprocess, "run", fake_run)
    info = _common.machine()
    assert info["gpu"].startswith("NVIDIA GeForce RTX 3050")
