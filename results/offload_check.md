# Bằng chứng offload GPU (llama.cpp b12977, RTX 3050 Laptop 4 GB)

Mỗi dòng dưới đây là dòng `offloaded N/N layers to GPU` cuối cùng trong log `-v`, tức lượt nạp thật sau lượt thử fit, chép nguyên văn kèm cấu hình chạy.
Log của các lượt đo chính (`results/logs/`, gitignore) không bật `-v`, trừ task 1. Vì vậy các cấu hình còn lại được chạy lại riêng với `-v`, cùng model, cùng `-c`, `-np` và cờ, trên cùng máy trong ngày 08/12/2026.

| Task | Model | Cấu hình | Dòng log | Nguồn |
|---|---|---|---|---|
| 1 · KV (f16) | Q4_K_M | `llama-server -c 4096 -np 1 -v -ctk f16 -ctv f16` | `load_tensors: offloaded 29/29 layers to GPU` | trong results/logs |
| 1 · KV (q8_0) | Q4_K_M | `llama-server -c 4096 -np 1 -v -ctk q8_0 -ctv q8_0 -fa on` | `load_tensors: offloaded 29/29 layers to GPU` | trong results/logs |
| 2 · Thứ tự prompt | Q4_K_M | `llama-server -c 8192 -np 1 -v (fit mặc định)` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 3 · KLD | Q4_K_M | `llama-perplexity -c 512 -v (fit mặc định)` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 3 · KLD | Q8_0 | `llama-perplexity -c 512 -v (fit mặc định)` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 3 · KLD (base) | BF16 | `llama-perplexity -c 512 -v (fit mặc định)` | `load_tensors: offloaded 14/29 layers to GPU` | chạy lại riêng với -v |
| 3 · 30 task VN | Q4_K_M | `llama-server -c 4096 -np 1 -v (fit mặc định)` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 3 · 30 task VN | Q8_0 | `llama-server -c 4096 -np 1 -v (fit mặc định)` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 3 · 30 task VN | BF16 | `llama-server -c 4096 -np 1 -v (fit mặc định)` | `load_tensors: offloaded 15/29 layers to GPU` | chạy lại riêng với -v |
| 4 · sweep -np 1 | Q4_K_M | `llama-server -c 4096 -np 1 -v -ngl 99 -fit off` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 4 · sweep -np 2 | Q4_K_M | `llama-server -c 8192 -np 2 -v -ngl 99 -fit off` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| 4 · sweep -np 4 | Q4_K_M | `llama-server -c 16384 -np 4 -v -ngl 99 -fit off` | `load_tensors: offloaded 29/29 layers to GPU` | chạy lại riêng với -v |
| đối chứng: fit mặc định ở -np 4 | Q4_K_M | `llama-server -c 16384 -np 4 -v (fit mặc định)` | `load_tensors: offloaded 22/29 layers to GPU` | lý do dùng -fit off |
| đối chứng: fit mặc định ở -np 4 | Q8_0 | `llama-server -c 16384 -np 4 -v (fit mặc định)` | `load_tensors: offloaded 17/29 layers to GPU` | lý do dùng -fit off |
