# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: onlyone · Máy: Windows 11, CPU AMD64 (AuthenticAMD), RAM 15.4 GB, GPU NVIDIA GeForce GTX 1650 Ti (4 GB VRAM) + AMD Radeon Graphics · Engine + phiên bản: llama.cpp b13070 (Vulkan, `llama-server`)
Model: Qwen3-0.6B (tier `smoke` để chạy nhẹ trên laptop; đề bài dùng Qwen3-8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (llama.cpp b13070, Vulkan) với **Qwen3-0.6B-Q8_0**, **`-np 4`**, và bố cục prompt A (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO đã đặt trước (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`), cấu hình này đạt knee **3.948** req/s (cao nhất trong các mức `-np` đã đo, goodput đạt **2.81** req/s, `ITL p50` ở mức `17–24 ms`). Bản `Qwen3-0.6B-Q8_0` **qua gate** ở cả Cửa 1 và Cửa 3; trong khi `Qwen3-0.6B-Q4_K_M` nhanh hơn ~41% ở pha decode nhưng **trượt** cả 3 tiêu chí của gate nên không được chọn để triển khai.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.948 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA, không có sliding window hay layer hybrid):

`bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element`

Kết quả tính với `f16` (2 byte/phần tử) trên 5 config Qwen3 trong `data/configs/`:
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (28 layers, 8 kv_heads, head_dim 128): **114.688 B/token** (112 KiB/token → **448.0 MiB** ở `-c 4096`).
- `Qwen3-4B.json` và `Qwen3-8B.json` (36 layers, 8 kv_heads, head_dim 128): **147.456 B/token** (144 KiB/token → **576.0 MiB** ở `-c 4096`).
- `Qwen3-14B.json` (40 layers, 8 kv_heads, head_dim 128): **163.840 B/token** (160 KiB/token → **640.0 MiB** ở `-c 4096`).

Đối chiếu với dung lượng `llama-server` thực sự cấp phát ở `-c 4096` (chạy với `-v`, lấy dòng cấp phát thật sau lượt dry-fit `0.00 MiB`) trên `Qwen3-0.6B-Q4_K_M.gguf`:
- KV `f16`: tính **448.00 MiB** · server báo **448.0 MiB** · lệch **0.00%**.
- KV `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB** · server báo **238.0 MiB** · lệch **0.00%**.

Hai con số khớp tuyệt đối (0%) vì Qwen3 dùng full attention GQA thuần túy, không có sliding window hay trạng thái cố định kiểu hybrid/MLA.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục A (system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối) sẽ tái sử dụng gần như toàn bộ prefix (~3.000 token) từ lượt 2 trở đi nên TTFT giảm mạnh. Bố cục B (đặt giờ ở đầu) với `--cache-reuse 0` sẽ mất toàn bộ prefix cache vì token đầu tiên đổi theo giờ. Với B (`--cache-reuse 256`), kỳ vọng ban đầu có thể cứu được một phần đoạn cố định phía sau.

**Kết quả đo** (20 lượt, `-np 1`, `Qwen3-0.6B-Q4_K_M.gguf`):
- **A · reuse 0**: TTFT trung vị **54 ms**, `cache_n` trung vị **2.990**, `prompt_n` trung vị **42**.
- **B · reuse 0**: TTFT trung vị **1804 ms**, `cache_n` trung vị **14**, `prompt_n` trung vị **3.018**.
- **B · reuse 256**: TTFT trung vị **1740 ms**, `cache_n` trung vị **14**, `prompt_n` trung vị **3.018**.

**Nhận xét:** Bố cục A nhanh hơn B khoảng **33 lần** vì tái sử dụng được 2.990 token prefix và chỉ phải prefill 42 token mới. Nửa sau của dự đoán **sai**: `--cache-reuse 256` **không cứu được B** (`cache_n` vẫn chỉ là 14, vẫn phải tính lại 3.018 token) vì cơ chế cache-reuse của `llama-server` chỉ bỏ qua token thừa trong cache chứ không bỏ qua token bị thay đổi ở đầu prompt mới; một token giờ thay đổi ngay đầu đã chặn mọi khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld ≤ 0.05`, `min_same_top_pct ≥ 90%`, `max_vi_drop_pts ≤ 5` điểm % so với bản lớn nhất. Lý do: giữ độ lệch phân phối KLD nhỏ, giữ độ nhất quán top-1 token cao và không để độ chính xác tác vụ tiếng Việt tụt quá 5 điểm %. Cụ thể hơn:
- **KLD ≤ 0.05 và top-1 ≥ 90%:** Trợ lý Vận hành phải chọn đúng tool và sinh JSON tham số. Khi top-1 lệch khỏi base, token sai đầu tiên (tên tool, một chữ số trong biển số hay khối lượng) kéo theo cả câu trả lời. Chúng tôi chấp nhận cùng lắm 1/10 vị trí có token đầu khác base, và KLD trung bình ở mức mà các bản quant 8 bit thường đạt được.
- **Tiếng Việt tụt ≤ 5 điểm:** với 30 task, 5 điểm % ≈ 1–2 câu, tức là mức dao động có thể do nhiễu. Tụt nhiều hơn là mất chất lượng thật trên việc của LogiX.

Đo tốc độ bằng `llama-bench` lặp **5 lần** (`-r 5`), Cửa 1 bằng `llama-perplexity --kl-divergence` (8 chunk × 512 token, so với base logits tự tính từ `Qwen3-0.6B-BF16.gguf`), Cửa 3 bằng 30 task tiếng Việt LogiX (`data/logix/vi_tasks.jsonl`):

| Bản quant | Kích thước (GiB) | Decode `tg128` (t/s) | Prefill `pp512` (t/s) | Mean KLD | Same top-1 (%) | Tiếng Việt (/30) | Gate |
|---|---|---|---|---|---|---|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 181.3 ± 3.2 | 2864.3 ± 4.6 | 0.0576 | 85.7% | 17/30 (56.7%) | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0` | 0.60 | 128.2 ± 1.3 | 2537.0 ± 38.8 | 0.0014 | 97.5% | 23/30 (76.7%) | **QUA** |

**Nhận xét:**
- Quant giúp tăng tốc mạnh nhất ở pha **decode (`tg128`)**: từ `128.2` lên `181.3 t/s` (**+41.4%**) vì decode bị nghẽn băng thông bộ nhớ (memory-bandwidth bound), file nhỏ hơn đọc trọng số nhanh hơn.
- Pha **prefill (`pp512`)** tăng ít hơn nhiều (`2537` → `2864 t/s`, chỉ ~12.9%) vì prefill thiên về compute-bound.
- Tuy `Q4_K_M` nhanh hơn rõ rệt, nó **trượt cả 3 tiêu chí gate** (`mean KLD = 0.0576 > 0.05`, `same-top = 85.7% < 90%`, và điểm tiếng Việt tụt tới 20 điểm % từ 23/30 xuống 17/30). Do đó khuyến nghị giữ `Qwen3-0.6B-Q8_0`.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Thí nghiệm open-loop Poisson (`seed = 22`, 20 request mỗi mức rate, `n_predict = 32`, `ignore_eos = true`, prefix chung đã warm-up sẵn trên mọi slot) chạy trên bản qua gate **`Qwen3-0.6B-Q8_0.gguf`** với `-c = 4096 × -np`:

- **`-np 1`**: knee = **2.632 req/s** (`p95 TTFT = 1.20 s`, goodput đạt đỉnh **2.21 req/s**, `ITL p50 = 11 ms`). Từ `3.290 req/s`, `p95 TTFT` vượt SLO (`2.03 s`) và hàng chờ bắt đầu phình dài ra.
- **`-np 2`**: không đạt knee (`–`) do xuất hiện một cú tăng vọt độ trễ ngay ở mức tải đầu tiên `1.316 req/s` (`p95 TTFT = 3.10 s > 2.0 s`), dù mức `1.974 req/s` đạt `0.96 s` (goodput max **1.87 req/s**); tới `2.632 req/s` lại vượt SLO (`2.03 s`). `ITL p50` tăng lên `13–21 ms`.
- **`-np 4`**: knee = **3.948 req/s** (`p95 TTFT = 1.59 s`, goodput đạt đỉnh **2.81 req/s**). Từ `5.264 req/s`, `p95 TTFT` vượt SLO (`2.76 s`) và hàng chờ phình ra.

**Đánh đổi khi thêm slot:** Tăng `-np` từ `1` lên `4` giúp tăng knee thêm **50%** (`2.632 → 3.948 req/s`) và tăng goodput tối đa từ `2.21` lên `2.81 req/s`, nhưng đổi lại mỗi bước decode chậm dần: `ITL p50` tăng từ **11 ms** (`-np 1`) lên **13–21 ms** (`-np 2`) và **17–24 ms** (`-np 4`). Tuy nhiên mức `24 ms` vẫn còn rất xa ngưỡng SLO `100 ms`, nên `-np 4` là lựa chọn tối ưu trên máy này.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề bài:** Do chọn cấu hình nhẹ nhất (`--tier smoke`, `Qwen3-0.6B`) thay vì `Qwen3-8B` của đề, thời gian prefill/decode ngắn hơn nhiều và toàn bộ model + KV cache nằm gọn trong 4 GB VRAM của GTX 1650 Ti. Với `Qwen3-8B`, model không nằm trọn trong 4 GB VRAM nên sẽ phải offload một phần lên CPU, knee sẽ giảm mạnh và thứ tự tối ưu của `-np` có thể thay đổi.
- **Số mẫu nhỏ ở sweep:** 20 request mỗi mức rate khiến `p95` thực chất là request chậm thứ 19; chỉ một lần nhiễu hệ thống cũng đủ làm trượt SLO (như điểm bất thường `3.10 s` ở `-np 2, rate 1.316 req/s`).
- **Tập đo chất lượng nhỏ & thiếu Cửa 2:** KLD chỉ đo trên 8 chunk × 512 token văn bản tổng hợp LogiX; Cửa 3 chỉ có 30 câu tiếng Việt; Cửa 2 (needle-in-a-haystack ở context dài 16k/32k) chưa được đo.
- **Task 2 đo trên bản khác bản khuyến nghị:** thí nghiệm thứ tự prompt chạy trên `Qwen3-0.6B-Q4_K_M`, còn sweep và khuyến nghị dùng `Q8_0`. Kết luận về cache prefix (`cache_n` / `prompt_n`) không phụ thuộc vào quant, nhưng giá trị TTFT tuyệt đối với `Q8_0` sẽ hơi khác.
- **Nhiễu môi trường laptop:** Đo trên máy Windows đang chạy kèm các ứng dụng nền và giới hạn nhiệt/điện của GPU laptop.

## Tái lập

Windows 11, llama.cpp b13070 (bản build sẵn Vulkan, giải nén vào `llama-bin/`), Python 3.14 stdlib. Tham số khớp với `argv` ghi trong `results/*.json`:

```bash
export LLAMA_BIN_DIR=$PWD/llama-bin
python tools/get_models.py --tier smoke          # Qwen3-0.6B BF16 → tự quantize ra Q8_0, Q4_K_M
python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf                  # A:0, B:0, B:256 · 20 lượt · -np 1 · -c 8192
python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf \
       --base-model models/Qwen3-0.6B-BF16.gguf   # ctx 512 · 8 chunk · llama-bench -r 5
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf                           # -np 1 2 4 · n=20 · n_predict 32 · seed 22
PYTHONIOENCODING=utf-8 python verify.py                                              # trên console Windows cần UTF-8
```

Log thô của server/bench nằm trong `results/logs/` (không đẩy lên git).
