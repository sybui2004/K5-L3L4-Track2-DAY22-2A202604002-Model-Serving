# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 2A202604002 · Máy: laptop Intel i5-11400H, RAM 32 GB, **NVIDIA RTX 3050 Laptop 4 GB** (driver 610.78, WDDM), Windows 11 (`results/*.json` ghi "Windows 10" vì `platform.release()` của Python 3.11 báo Windows 11 là "10"; driver lấy từ `nvidia-smi`, không có trong JSON) · Engine + phiên bản: llama.cpp **b12977** (commit 1579b0254), bản build sẵn `win-cuda-12.4-x64`, chạy CUDA
Model: **Qwen3-1.7B** (tier `8gb` của README; đề dùng Qwen3-8B, xem Giới hạn) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, CUDA, toàn bộ 29/29 layer trên GPU) với **Qwen3-1.7B-Q4_K_M**, `-np 4`, prompt đặt khối system + tool cố định ở đầu. Ở SLO TTFT p95 ≤ 2 s, knee của `-np 4` là **3.125** req/s (`-np 1`: 2.5, `-np 2`: 2.5), goodput cao nhất 2,39 req/s; ITL p50 ở knee 20 ms, rất xa ngưỡng 100 ms. Q4_K_M **qua gate** nhưng sát: top-1 90,34 % so với ngưỡng 90 %. Nếu muốn biên an toàn về chất lượng thì Q8_0 cũng qua gate (top-1 97,5 %), đổi lại decode chậm hơn 24 % (76,9 so với 100,7 t/s). Knee của Q8_0 chưa đo; một lượt thử `-np 4` với Q8_0 dùng 3.677 / 4.096 MiB VRAM, sát giới hạn, chưa kiểm chứng là không tràn sang RAM chung.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.125 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | ghi lúc 2026-12-08 17:26 +07, trước `steps/4_sweep.py` |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Từ `config.json`: Qwen3-0.6B và 1.7B: **114.688 B** (28 × 8 × 128); 4B và 8B: **147.456 B** (36 × 8 × 128); 14B: **163.840 B** (40 × 8 × 128). Ở `-c 4096`, 1.7B cần 448,00 MiB.

Đối chiếu với `llama-server -v` cùng `-c 4096`, `-np 1` (lấy dòng `llama_kv_cache: size = …` của lượt nạp thật; ở lượt thử fit trước đó, dòng `CUDA0 KV buffer size` báo 0,00 MiB). Lượt đo KV q8_0 chạy kèm `-fa on` (flash attention, cần cho KV lượng tử hoá; xem argv trong `results/kv.json`):

| Kiểu KV | Tính | llama-server báo | Lệch |
|---|---|---|---|
| f16 | 448,00 MiB | 448,0 MiB | +0,00 % |
| q8_0 | 238,00 MiB | 238,0 MiB | +0,00 % |

Lệch 0 % vì Qwen3 là attention chuẩn (GQA): không có sliding window, không có layer tuyến tính, nên công thức đúng nguyên. q8_0 là 34 byte cho mỗi khối 32 giá trị (8,5 bit), nên 448 × 8,5 / 16 = 238. Log xác nhận `offloaded 29/29 layers to GPU` và KV nằm trên CUDA0.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 2026-12-08 16:52 +07, trước khi chạy `steps/2_prompt_order.py`):**

| Biến thể | `cache_n` dự đoán | TTFT dự đoán |
|---|---|---|
| A | lượt 1 = 0; từ lượt 2 ≈ 2.900 (cả khối cố định được dùng lại) | lượt 1 ≈ 1 s (prefill lạnh trên GPU), các lượt sau ≈ 0,1 s |
| B · reuse 0 | ≈ 0 (giờ đổi ngay đầu prompt nên mọi token phía sau phải tính lại) | ≈ 1 s mọi lượt, gấp ~10 lần A |
| B · reuse 256 | vẫn ≈ 0 | như B · reuse 0 |

Lý do: prefix cache của llama.cpp chỉ khớp phần đầu giống hệt; một token khác ở đầu là mất cache cho toàn bộ phần sau.

**Kết quả:**

20 lượt mỗi biến thể, `-np 1`, `-c 8192`, Q4_K_M, toàn bộ layer trên GPU:

| Biến thể | TTFT trung vị | `cache_n` trung vị | `prompt_n` trung vị |
|---|---|---|---|
| A · reuse 0 | **28** ms | 2.990 | 42,5 |
| B · reuse 0 | **915** ms | 14 | 3.018,5 |
| B · reuse 256 | **925** ms | 14 | 3.018,5 |

B chậm hơn A khoảng 32 lần. Đọc `cache_n`/`prompt_n` thấy rõ lý do: ở A chỉ 42 token cuối (giờ + câu hỏi) phải tính lại; ở B token giờ nằm ngay sau 14 token đầu nên toàn bộ ~3.000 token phía sau phải prefill lại mỗi lượt (theo `timings.prompt_ms` của server, prefill ≈ 3.700 token/s → ~0,8 s; cộng thời gian còn lại của request thì TTFT ≈ 0,9 s).

So với dự đoán: **đúng** về B (≈ 1 s, cache_n ≈ 0) và về reuse 256 không cứu được B: trong b12977 vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên một token giờ đã đổi chặn mọi khớp phía sau. **Sai** ở lượt 1 của A: dự đoán lượt này prefill lạnh ≈ 1 s, thực tế 27 ms với cache_n 2.992, vì starter chạy một lượt warm-up không tính trước khi đo. Tỉ lệ thực (~32×) cũng lớn hơn dự đoán (~10×) vì phần còn lại của A chỉ 42 token.

Thí nghiệm `--trim-demo` (prompt mới bỏ một đoạn ghi chú ở đầu thay vì đổi một token): với reuse 0, request mới vẫn prefill lại 3.000 token (903 ms, cache_n 3); với reuse 256, chỉ tính lại 1 token (**123 ms**, cache_n 3.002). `--cache-reuse` dùng cho trường hợp cắt bớt lịch sử, không dùng cho trường hợp đổi token ở đầu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 16:58, trước khi chạy `steps/3_quant.py`): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 7 điểm % so với bản lớn nhất (BF16). Lý do: 1.7B lớn hơn 0.6B nên đặt chặt hơn ví dụ của GV ở KLD/top-1; cho tụt tối đa 2/30 câu tiếng Việt vì với 30 câu, 1 câu đã là 3,3 điểm nhiễu.

Base logits tự tính từ Qwen3-1.7B-BF16 (không có file `.kld` của GV): 8 chunk × 512 token trên `data/logix/kld_text.txt`. `llama-bench` pp512/tg128, 5 lần lặp.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | KLD p99 | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 100.7 ± 0.4 | 4219 ± 42 | 0,0201 | 0,260 | 90,34 | 1,0150 | 21 (70,0 %) | **qua** |
| Qwen3-1.7B-Q8_0 | 1.71 | 76.9 ± 0.1 | 4452 ± 60 | 0,0013 | 0,011 | 97,50 | 1,0012 | 22 (73,3 %) | **qua** |
| Qwen3-1.7B-BF16 | 3.21 | 44.7 ± 0.0 | 3094 ± 86 | 0 (base) | 0,00004 | 100,0 | 1,0008 | 21 (70,0 %) | tham chiếu |

Cả hai bản quant qua đủ cửa 1 và cửa 3 (cửa 2, context dài, chưa đo). Q4_K_M qua cửa 1 với biên chỉ 0,34 điểm ở top-1: nếu chọn ngưỡng 91 % thì Q4_K_M đã trượt, nên khuyến nghị Q4_K_M dựa trên một kết quả sát ngưỡng. Ở cửa 3, Q4_K_M bằng BF16 (21/30), Q8_0 hơn BF16 một câu; với 30 câu, chênh ±1 câu là nhiễu.

Quant tăng tốc **decode**: 44,7 → 76,9 → 100,7 t/s, vì decode bị giới hạn bởi băng thông VRAM: mỗi token phải đọc lại toàn bộ trọng số. Tốc độ tăng chậm hơn mức giảm kích thước file: băng thông hiệu dụng (GiB × t/s) là 143 GiB/s với BF16, 131 với Q8_0 và 104 với Q4_K_M. Với Q4_K_M, chi phí giải nén bắt đầu đáng kể. Quant **không** tăng tốc prefill theo cùng cách: Q8_0 (4452) còn nhanh hơn Q4_K_M (4219), vì prefill bị giới hạn bởi sức tính chứ không phải băng thông. Hai giả thuyết chưa kiểm chứng: Q8_0 nhanh hơn có thể do kernel giải nén Q4_K tốn hơn; BF16 thấp hơn (3094) có thể do đường xử lý BF16 trên GPU này kém tối ưu hơn đường int8. `llama-bench` b12977 mặc định đưa mọi layer lên GPU và không tự fit, nhưng `results/quant.json` không giữ trường `n_gpu_layers` của bench. Vì vậy với BF16 (3,21 GiB, sát 3,23 GiB VRAM trống), con số 44,7 t/s **có thể** đã chạy hết trên GPU nhưng chưa được kiểm chứng. Q4_K_M và Q8_0 thì dư chỗ.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson (seed 22), 20 request mỗi mức, cùng một chuỗi đến cho mọi mức; input ≈ 3k token với prefix chung đã warm-up trong mọi slot, output cố định 32 token (`ignore_eos`), `-c = 4096 × -np`. Mọi lượt chạy với `-ngl 99 -fit off`. Lý do: với fit mặc định, b12977 chỉ đưa 22/29 layer của Q4_K_M lên GPU ở `-np 4` mà không báo gì. Log `-v` của đúng ba cấu hình sweep:

| `-np` | `-c` | Dòng log | KV trên GPU |
|---|---|---|---|
| 1 | 4096 | `load_tensors: offloaded 29/29 layers to GPU` | `CUDA0 KV buffer size = 448.00 MiB` |
| 2 | 8192 | `load_tensors: offloaded 29/29 layers to GPU` | `CUDA0 KV buffer size = 896.00 MiB` |
| 4 | 16384 | `load_tensors: offloaded 29/29 layers to GPU` | `CUDA0 KV buffer size = 1792.00 MiB` |

Bảng đầy đủ cho mọi task, kể cả đối chứng fit mặc định (Q4_K_M 22/29, Q8_0 17/29 ở `-np 4`), nằm trong [`results/offload_check.md`](../results/offload_check.md).

| rate (req/s) | p95 TTFT `-np 1` | p95 TTFT `-np 2` | p95 TTFT `-np 4` |
|---|---|---|---|
| 1,25 | 0,69 s | 0,57 s | 0,53 s |
| 1,875 | 0,91 s | 0,81 s | 0,64 s |
| 2,5 | 1,30 s | 1,06 s | 0,78 s |
| 3,125 | 2,18 s ✗ | 2,09 s ✗ | **1,60 s** |
| 3,75 | 2,88 s ✗ | 2,97 s ✗ | 1,96 s (hàng chờ dài ra) |
| 5,0 | — | 4,75 s ✗ | 2,85 s ✗ |

Knee (rate cao nhất có p95 TTFT ≤ 2 s và hàng chờ không dài ra): `-np 1` **2.5**, `-np 2` **2.5**, `-np 4` **3.125** req/s. Ở `-np 4` mức 3,75 có p95 1,96 s (dưới SLO) nhưng không tính là knee, vì starter đánh dấu hàng chờ đang dài ra. Quy tắc trong `servekit/load.py`: số request xong chia cho thời gian chạy phải ≥ 0,9 × rate × hệ số chờ xả hàng; ở mức này 2,485 < 2,611. Các knee đều sát ngưỡng: mức 3,125 của `-np 4` chỉ ổn định với biên khoảng 2 % (2,385 so với 2,332); mức 2,5 của `-np 1` đúng bằng sức phục vụ của một slot (1 / 0,40 s = 2,5 req/s) và chỉ qua vì mỗi mức chỉ có 20 request. Goodput cao nhất: 2,08 / 2,11 / 2,39 req/s.

Giá của việc thêm slot là ITL: ITL p50 lúc tải nhẹ 12 → 14 → 15 ms, lúc tải cao 12 → 21 → 20–30 ms (p95 đến 37 ms ở `-np 4`, rate 2,5). Vẫn xa SLO 100 ms vì một bước decode của 1.7B Q4 trên GPU chỉ ~12 ms. Một request chạy một mình mất 0,40 s, gần hết là decode 32 token (32 × 12 ms), còn prefix đã nằm trong cache. Thêm slot cho phép decode nhiều request trong cùng một bước, nhưng mỗi bước chậm đi (12 → 20–30 ms), nên số request xong mỗi giây chỉ tăng ít (knee +25 %, goodput 2,08 → 2,39); `-np 8` chưa đo vì `-c 32768` không vừa 4 GB VRAM ở KV f16.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model 1.7B, không phải 8B của đề.** Chọn vì GPU chỉ có 4 GB VRAM: 8B Q4_K_M (5 GB) không vừa, sẽ phải chia layer với CPU. Với 8B, mỗi request lâu hơn nhiều, knee thấp hơn, và thứ tự quant/`-np` có thể khác.
- **Base logits tự tính** từ BF16 của chính 1.7B, không phải file `.kld` của GV. Tập KLD nhỏ: 8 chunk × 512 token văn bản LogiX tự sinh. BF16 không vừa hết VRAM khi tính base logits (14/29 layer ở GPU) và khi chấm 30 task (15/29 layer), nên BF16 so với chính nó cho PPL ratio 1,0008 thay vì đúng 1: sai số số học giữa hai lượt chạy CPU/GPU, nhỏ hơn nhiều so với chênh của Q4/Q8.
- **Q4_K_M qua cửa 1 sát ngưỡng** (90,34 % so với 90 %); với tập KLD lớn hơn, kết quả có thể đổi.
- **30 task tiếng Việt** chỉ đủ thấy chênh lớn; ±1 câu là nhiễu. Cửa 2 (context dài) chưa đo.
- **Sweep:** 20 request mỗi mức nên p95 là giá trị thứ 19. Mỗi mức chỉ đo một lần và các knee đều sát ngưỡng ổn định (xem mục 4), nên chênh +25 % giữa `-np 4` và `-np 1/2` chỉ dựa trên một lượt chạy. Knee của Q8_0 chưa đo.
- **VRAM trống khi máy rảnh chỉ còn 3.308 MiB (3,23 GiB) / 4.096 MiB**, theo log của llama.cpp; WDDM giữ phần còn lại. llama.cpp b12977 mặc định giữ thêm 1 GB trống và tự giảm số layer lên GPU khi không vừa: ở `-np 4`, Q4_K_M chỉ còn 22/29 layer, Q8_0 17/29, mà không báo lỗi. Vì vậy sweep chạy với `-ngl 99 -fit off`, và driver NVIDIA đặt "CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback" cho thư mục llama.cpp, để không có layer nào lặng lẽ chạy ở CPU hay RAM chung. Task 1 có `offloaded 29/29` ngay trong `results/logs/kv-*.log`. Với task 2 (`-c 8192 -np 1`), KLD/30 task của Q4/Q8 và sweep `-np 1/2/4`, log đo không chạy `-v`. Số layer được kiểm bằng lượt chạy lại riêng có `-v` với cùng cấu hình: Q4/Q8 đều 29/29, BF16 14/29 (perplexity) và 15/29 (server). Các dòng log nguyên văn, kèm cấu hình, nằm trong [`results/offload_check.md`](../results/offload_check.md). Cài đặt driver do người dùng chọn qua giao diện NVIDIA; trong lúc đo chưa có cách nào ghi lại được là nó đang bật.
- **Laptop**: `nvidia-smi` đo được ~70 °C giữa các lượt, GPU có thể throttle; đo khi cắm sạc, không chạy app nặng khác.
- **Vá starter cho Windows** (có test, 51/51 test pass): `servekit/server.py` tìm `llama-server.exe`, tắt server bằng `terminate()` thay vì SIGINT, thêm `$N22_SERVER_EXTRA` để truyền cờ; `steps/_common.py` ghi CPU/RAM/GPU trên Windows; `steps/3_quant.py` đọc output llama.cpp bằng UTF-8; `tools/get_models.py` thêm Qwen3-1.7B-BF16 và giữ file `.part` khi tải bị đứt (trước đây xoá file khi tải chưa xong).
