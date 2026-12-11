# Qwen4-35B-A3B Uncensored on Kaggle T4 x2 (`llama.cpp` + Cloudflare Tunnel)

Host và chạy mô hình **`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`** (`Q4_K_M` + Vision `mmproj` + MTP Speculative Decoding) hoàn toàn miễn phí trên **Kaggle GPU T4 x2 (30 GB VRAM + 30 GB RAM)**, kèm **Web Chat UI** và **OpenAI-compatible API (`/v1`)** qua **Cloudflare Tunnel**.

---

## 🔗 Liên kết Kaggle (Chạy trực tiếp)

| Thành phần | Liên kết | Ghi chú |
|---|---|---|
| **Notebook Fast-Boot (Khuyên dùng)** | [huylmhuhu/qwen4-35b-a3b-fastboot](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-fastboot) | Khởi động **~2–3 phút**, gắn sẵn Dataset, **không cần `HF_TOKEN`** |
| **Notebook Serve gốc** | [huylmhuhu/qwen4-35b-a3b-uncensored-serve](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-uncensored-serve) | Tải trực tiếp từ Hugging Face + đóng gói runtime |
| **Dataset Runtime CUDA 12.8** | [huylmhuhu/qwen4-llama-cpp-runtime](https://www.kaggle.com/datasets/huylmhuhu/qwen4-llama-cpp-runtime) | `llama.cpp b13132` (CUDA 12.8) + `cudart` + `cloudflared` |
| **Dataset Model GGUF** | [`allenmoraa/qwen4-35b-a3b-uncensored-gguf`](https://www.kaggle.com/datasets/allenmoraa/qwen4-35b-a3b-uncensored-gguf) | Public Dataset chứa đủ `Q4_K_M`, `mmproj-BF16`, `mtp-Q4_K_M` |
| **Dataset Builder (CPU)** | [huylmhuhu/qwen4-build-gguf-private-dataset-cpu](https://www.kaggle.com/code/huylmhuhu/qwen4-build-gguf-private-dataset-cpu) | Notebook CPU phụ trợ dựng dataset GGUF riêng |

---

## ⚡ Bắt đầu nhanh trong 3 bước (Fast-Boot ~2–3 phút)

> Không cần `HF_TOKEN`, không cần `KAGGLE_KEY` — ai cũng có thể chạy ngay!

1. Mở notebook **[qwen4-35b-a3b-fastboot](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-fastboot)** → bấm **Edit** (hoặc **Copy & Edit**).
2. Trong mục **Settings** bên phải:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. Tùy chỉnh cấu hình ở Cell đầu tiên (nếu cần) rồi bấm **Run All**:
   - `REQUIRE_API_KEY = False`: vào thẳng Web Chat qua link Cloudflare không cần nhập API Key (tiện test & chia sẻ).
   - `REQUIRE_API_KEY = True`: bảo vệ endpoint bằng `API_KEY` (đọc từ Kaggle Secrets `API_KEY`, đặt qua `CUSTOM_API_KEY`, hoặc tự sinh ngẫu nhiên).
4. Sau ~2–3 phút, kiểm tra output để lấy:
   - **Web Chat:** `https://<random>.trycloudflare.com`
   - **API Base:** `https://<random>.trycloudflare.com/v1`
   - **Model ID:** `qwen4-35b-a3b-uncensored`

---

## 🛠️ Cấu trúc thư mục

```text
.
├── fastboot/
│   ├── qwen4-35b-a3b-fastboot.ipynb       # Notebook khởi động nhanh 2–3 phút từ Kaggle Datasets
│   └── kernel-metadata.json
├── serve/
│   ├── qwen4-35b-a3b-uncensored-serve.ipynb  # Notebook tải từ Hugging Face & serve đầy đủ
│   └── kernel-metadata.json
├── dataset-builder/
│   ├── build-gguf-dataset.ipynb           # Notebook CPU hỗ trợ build dataset GGUF
│   └── kernel-metadata.json
└── README.md
```

---

## ⚙️ Điểm tối ưu kỹ thuật trên Kaggle T4 x2

### 1. Giải quyết triệt để lỗi treo `processing` / `< 1 tok/s` khi đọc từ `/kaggle/input`
Kaggle gắn `/kaggle/input` qua **GCS FUSE** (filesystem mạng). Nếu dùng `mmap` / lazy loading mặc định trên file `Q4_K_M` (~21 GB, gồm ~11.5 GiB bảng PLE), `llama-server` sẽ đọc ngẫu nhiên từng trang qua mạng khiến tốc độ tụt xuống `< 1 tok/s` và trình duyệt kẹt ở trạng thái `processing`.

Notebook Fast-Boot khắc phục bằng cách truyền:
```bash
--load-mode none --lazy-mode off
```
Lúc khởi động, `llama-server` đọc tuần tự toàn bộ model vào **30 GiB RAM hệ thống** + split đều lên **2x Tesla T4**, hoàn toàn loại bỏ FUSE random I/O khi suy luận.

### 2. Hiệu năng đo thực tế (Fast-Boot trên Kaggle T4 x2)
- **Decode speed:** `~45.8 tok/s` (nhờ MoE A3B + MTP speculative decoding `--draft-max 2`)
- **Prompt processing:** `~104.6 tok/s`
- **VRAM sử dụng:** `~12.6 GiB` (GPU 0) + `~12.4 GiB` (GPU 1)
- **RAM hệ thống:** `~16.39 / 31.35 GiB`
- **Context length:** `65,536` tokens (có thể tăng tới `131,072`)
- **Multimodal Vision:** bật sẵn qua `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`
- **Bảo vệ quota GPU:** tự động dừng sau `IDLE_MINUTES = 60` phút không có request hoặc `MAX_HOURS = 11.5` giờ.

---

## 💻 Gọi qua OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-tunnel-url>.trycloudflare.com/v1",
    api_key="no-key-needed",  # hoặc API_KEY nếu đặt REQUIRE_API_KEY = True
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b-uncensored",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

---

## ⚠️ Lưu ý sử dụng
- Mở link `trycloudflare.com` trong **tab trình duyệt mới** (nếu mở trực tiếp từ iframe/link referer có thể gặp chặn cross-site từ proxy).
- Nếu phiên chạy Batch trên Kaggle bị `QUEUED`, hãy mở notebook trên Kaggle và bấm **Edit → Run All** ở chế độ **Interactive** để nhận GPU T4 x2 nhanh hơn.
