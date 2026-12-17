# Qwen4-35B-A3B Uncensored on Kaggle T4 x2 (`llama.cpp` + Cloudflare Tunnel)

Host and run **`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`** (`Q4_K_M` + Vision `mmproj` + MTP speculative decoding) completely free on **Kaggle GPU T4 x2 (30 GB VRAM + 30 GB RAM)**, with a **Web Chat UI** and **OpenAI-compatible API (`/v1`)** through **Cloudflare Tunnel**.

---

## 🔗 Kaggle Links (Run Directly)

| Component | Link | Notes |
|---|---|---|
| **Fast-Boot Notebook (Recommended)** | [huylmhuhu/qwen4-35b-a3b-fastboot](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-fastboot) | Boots in **~2–3 minutes**, includes attached datasets, and **does not require `HF_TOKEN`** |
| **Original Serve Notebook** | [huylmhuhu/qwen4-35b-a3b-uncensored-serve](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-uncensored-serve) | Downloads directly from Hugging Face and packages the runtime |
| **CUDA 12.8 Runtime Dataset** | [huylmhuhu/qwen4-llama-cpp-runtime](https://www.kaggle.com/datasets/huylmhuhu/qwen4-llama-cpp-runtime) | `llama.cpp b13132` (CUDA 12.8) + `cudart` + `cloudflared` |
| **GGUF Model Dataset** | [`allenmoraa/qwen4-35b-a3b-uncensored-gguf`](https://www.kaggle.com/datasets/allenmoraa/qwen4-35b-a3b-uncensored-gguf) | Public dataset containing `Q4_K_M`, `mmproj-BF16`, and `mtp-Q4_K_M` |
| **Dataset Builder (CPU)** | [huylmhuhu/qwen4-build-gguf-private-dataset-cpu](https://www.kaggle.com/code/huylmhuhu/qwen4-build-gguf-private-dataset-cpu) | CPU notebook that assists with building a private GGUF dataset |

---

## ⚡ Quick Start in 3 Steps (Fast-Boot ~2–3 minutes)

> No `HF_TOKEN` or `KAGGLE_KEY` is needed — anyone can run it immediately!

1. Open the **[qwen4-35b-a3b-fastboot](https://www.kaggle.com/code/huylmhuhu/qwen4-35b-a3b-fastboot)** notebook → click **Edit** (or **Copy & Edit**).
2. In the **Settings** panel on the right:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. Customize the configuration in the first cell if needed, then click **Run All**:
   - `REQUIRE_API_KEY = False`: open the Web Chat directly through the Cloudflare link without entering an API key (convenient for testing and sharing).
   - `REQUIRE_API_KEY = True`: protect the endpoint with `API_KEY` (read from Kaggle Secret `API_KEY`, set through `CUSTOM_API_KEY`, or generated automatically).
4. After ~2–3 minutes, check the output for:
   - **Web Chat:** `https://<random>.trycloudflare.com`
   - **API Base:** `https://<random>.trycloudflare.com/v1`
   - **Model ID:** `qwen4-35b-a3b-uncensored`

---

## 🛠️ Directory Structure

```text
.
├── fastboot/
│   ├── qwen4-35b-a3b-fastboot.ipynb       # Fast 2–3 minute startup notebook from Kaggle Datasets
│   └── kernel-metadata.json
├── serve/
│   ├── qwen4-35b-a3b-uncensored-serve.ipynb  # Downloads from Hugging Face and runs the full server
│   └── kernel-metadata.json
├── dataset-builder/
│   ├── build-gguf-dataset.ipynb           # CPU notebook for building a GGUF dataset
│   └── kernel-metadata.json
└── README.md
```

---

## ⚙️ Technical Optimizations on Kaggle T4 x2

### 1. Completely eliminates the stuck `processing` / `< 1 tok/s` issue when reading from `/kaggle/input`
Kaggle mounts `/kaggle/input` through **GCS FUSE** (a network filesystem). With the default `mmap` / lazy loading on the `Q4_K_M` file (~21 GB, including an ~11.5 GiB PLE table), `llama-server` randomly reads pages over the network, which reduces speed to `< 1 tok/s` and leaves the browser stuck in `processing`.

The Fast-Boot notebook fixes this by passing:
```bash
--load-mode none --lazy-mode off
```
At startup, `llama-server` sequentially loads the entire model into **30 GiB of system RAM** and splits it evenly across **2x Tesla T4**, completely eliminating random FUSE I/O during inference.

### 2. Measured Performance (Fast-Boot on Kaggle T4 x2)
- **Decode speed:** `~45.8 tok/s` (thanks to MoE A3B + MTP speculative decoding `--draft-max 2`)
- **Prompt processing:** `~104.6 tok/s`
- **VRAM usage:** `~12.6 GiB` (GPU 0) + `~12.4 GiB` (GPU 1)
- **System RAM:** `~16.39 / 31.35 GiB`
- **Context length:** `65,536` tokens (can be increased to `131,072`)
- **Multimodal Vision:** enabled through `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`
- **GPU quota protection:** automatically stops after `IDLE_MINUTES = 60` minutes without a request or after `MAX_HOURS = 11.5` hours.

---

## 💻 Call with the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-tunnel-url>.trycloudflare.com/v1",
    api_key="no-key-needed",  # or API_KEY if REQUIRE_API_KEY = True
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b-uncensored",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

---

## ⚠️ Usage Notes
- Open the `trycloudflare.com` link in a **new browser tab** (opening it directly from an iframe or referer link may trigger proxy cross-site blocking).
- If a Kaggle Batch run is `QUEUED`, open the notebook in Kaggle and click **Edit → Run All** in **Interactive** mode to obtain the T4 x2 GPU sooner.
