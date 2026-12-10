# 🧠 Free LLM Server — Qwen3.8 on Kaggle GPU

Run a **multimodal LLM server** (text + images) on a free Kaggle GPU and connect to it from any machine — no local GPU, no paid plan required.

> **Model:** Qwen3.8-27B · **Quant:** Q5_K_M (20.1 GB) · **Backend:** llama.cpp · **Tunnel:** Cloudflare

---

## How it works

```mermaid
graph LR
    subgraph Kaggle["🖥️ Kaggle GPU Server"]
        llama["llama-server\nOpenAI-Compatible API\nlocalhost:8080"]
        model["Qwen3.8 27B\nQ5_K_M · 20 GB\nmmproj vision projector"]
    end

    cf["☁️ Cloudflare Tunnel\nhttps://xxxx.trycloudflare.com"]

    subgraph Client["💻 Your Machine"]
        chat["chat.py"]
        sdk["Python SDK · LangChain"]
        webui["Open WebUI · Any client"]
    end

    Kaggle -->|"tunnel"| cf
    cf -->|"HTTPS"| Client
```

The server exposes a standard **OpenAI-compatible API** (`/v1/chat/completions`).
Any client that works with OpenAI works here — just point it to the Cloudflare URL.

---

## Why these tools?

| Tool | Role | Why not the alternative? |
|---|---|---|
| `llama.cpp` | Inference engine | More precise GPU control (`-ngl`), less memory overhead than wrappers |
| Cloudflare Tunnel | Public URL | Ngrok has request limits and cuts long token streams |
| Kaggle | Free GPU | Colab disconnects after ~1.5h; Kaggle runs 12h straight |

---

## Repository structure

```
📁 kaggle-llm-server/
├── 📓 1_setup_dataset.ipynb    ← Run once: downloads model → Kaggle Dataset
├── 📓 1b_setup_llama.ipynb     ← Run once: compiles llama.cpp → Kaggle Dataset
├── 📓 2_run_server.ipynb       ← Run each session: starts server + tunnel
├── 🐍 chat.py                  ← Optional: interactive CLI client with multimodal
└── 📄 README.md
```

---

## Quick start

1. Run 1_setup_dataset.ipynb once with Internet enabled and no accelerator. It downloads the Q5_K_M model and Q8_0 vision projector from Hugging Face, then uploads them into your private Kaggle Dataset.
2. Run 1b_setup_llama.ipynb once with GPU T4 x2. It builds the current llama.cpp server and saves the binaries as another Kaggle Dataset.
3. Run 2_run_server.ipynb with both datasets attached and GPU T4 x2 selected.

After step 1, model files are read from the attached Kaggle Dataset at startup. The server notebook does not download model weights again.

## Setup (one time only)

### Step 1 - Download the model

1. Open Kaggle and create a notebook.
2. Upload 1_setup_dataset.ipynb.
3. Turn Internet on; no GPU is needed for this step.
4. Fill in your Kaggle username in the configuration cell.
5. Run all cells.

The notebook downloads Qwen3.8-27B-Q5_K_M.gguf (about 20.1 GB) and mmproj-Qwen3.8-27B-Q8_0.gguf (about 629 MB) from qtum/Qwen3.8-27B-GGUF on Hugging Face. It uses huggingface_hub with hf-xet high-performance transfers, then creates or updates a private Kaggle Dataset.

The actual download time depends on Kaggle's network route to Hugging Face; the notebook prints elapsed time. This is a one-time transfer. Later server sessions mount the Kaggle Dataset and do not fetch the weights from Hugging Face.

### Step 2 - Build llama.cpp

1. Upload 1b_setup_llama.ipynb to Kaggle.
2. Turn Internet on and select GPU T4 x2.
3. Fill in your Kaggle username.
4. Run all cells.

The notebook builds the latest llama.cpp from source and creates a Kaggle Dataset with the server binaries. Run this step once, and again after updating llama.cpp.

## Running the server

1. Open 2_run_server.ipynb in Kaggle.
2. Select GPU T4 x2 and turn Internet on for Cloudflare Tunnel.
3. Attach your qwen38-27b-q5-k-m-gguf and llama-cpp-bin Datasets as inputs.
4. Fill in your Kaggle username and run all cells.
5. Copy the Cloudflare URL printed in the output.

The server is configured for a 65,536-token context, one parallel slot, and Q8_0 KV cache, so a single request can use the full 64K context with less cache memory. The model supports a longer native context, but the Kaggle setup intentionally uses 64K.

Select GPU T4 x2 for this Q5_K_M configuration. One T4 has less VRAM than the model weights alone, so it must offload layers to system RAM and will run more slowly.

## Connecting your client

The server speaks the **OpenAI API protocol**. Use any compatible client:

**Open WebUI**
```
Settings → Connections → OpenAI API
URL: https://xxxx.trycloudflare.com/v1
Key: none
```

**Chatbox / LM Studio / any client**
```
API Host : https://xxxx.trycloudflare.com
Model    : qwen3.8-27b
```

**Python (openai SDK)**
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key="none",
)
response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

**chat.py — included CLI client (text + images)**
```bash
# Install
pip install openai

# Direct answers (fast)
python chat.py --url https://xxxx.trycloudflare.com

# Thinking mode (step-by-step reasoning, slower)
python chat.py --url https://xxxx.trycloudflare.com --thinking
```

Commands during conversation:
```
/image path/to/photo.jpg   → send an image with your next message
/clear                     → reset conversation history
/history                   → show current conversation
/exit                      → quit
```

**With an image (multimodal) — Python**
```python
import base64

with open("photo.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
    }],
)
```

---

## Thinking mode

Qwen3.8 is a **hybrid reasoning model** — it can either answer directly or think step-by-step before answering. The mode is controlled **per request**, not at the server level. No restart needed to switch.

### How it works

When thinking is enabled, the model produces a hidden reasoning trace before its final answer. The server strips the trace and returns only the final answer by default.

The mode is passed as an extra parameter in the request body: `chat_template_kwargs`.

### With chat.py

```bash
python chat.py --url https://xxxx.trycloudflare.com             # direct
python chat.py --url https://xxxx.trycloudflare.com --thinking  # thinking
```

### With the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="https://xxxx.trycloudflare.com/v1", api_key="none")

# Direct mode
response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Your question"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    temperature=0.7,
    top_p=0.8,
)

# Thinking mode
response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Your question"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    temperature=1.0,   # recommended for thinking mode
    top_p=0.95,
)
```

### With LangChain

```python
from langchain_openai import ChatOpenAI

# Direct mode
llm = ChatOpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key="none",
    model="qwen3.8-27b",
    temperature=0.7,
    model_kwargs={
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "top_p": 0.8,
    },
)

# Thinking mode
llm_thinking = ChatOpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key="none",
    model="qwen3.8-27b",
    temperature=1.0,
    model_kwargs={
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        "top_p": 0.95,
    },
)
```

### With curl

```bash
# Direct mode
curl https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "temperature": 0.7,
    "top_p": 0.8,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Thinking mode
curl https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "temperature": 1.0,
    "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": true},
    "messages": [{"role": "user", "content": "Solve this step by step..."}]
  }'
```

### Recommended parameters per mode

| Parameter | Direct mode | Thinking mode |
|---|---|---|
| `temperature` | `0.7` | `1.0` |
| `top_p` | `0.8` | `0.95` |
| `enable_thinking` | `false` | `true` |

> **Rule of thumb:** Direct mode for chat, coding, and quick questions. Thinking mode for complex reasoning, math, and analysis tasks.

---

## GPU & performance

Use GPU T4 x2 for Qwen3.8-27B Q5_K_M with a 64K context. The model weights are about 20.1 GB, and the vision projector and context cache require additional memory. The server uses one parallel slot to reserve the configured context for one request.

A single T4 has less VRAM than the model files, so llama.cpp will use system RAM for some layers. Actual speed depends on the GPUs Kaggle assigns, prompt length, and network latency through the tunnel; this repository does not promise a fixed tokens-per-second rate.

## Kaggle session notes

The model and llama.cpp binaries persist in Kaggle Datasets between notebook sessions. When a session ends, attach the same datasets and start 2_run_server.ipynb again; it will not download the model weights again. Session duration and background-run options vary by account, so use the current option available in your Kaggle notebook.

## Updating llama.cpp

Re-run `1b_setup_llama.ipynb`. Cell 4 detects the existing dataset and creates a new version automatically.

---

## Troubleshooting

**Dataset not found at startup**
Make sure your model Dataset and llama-cpp-bin are attached as notebook inputs, and that KAGGLE_USERNAME and DATASET_NAME match the dataset paths.

**Server fails while loading**
Select GPU T4 x2, confirm that 1b_setup_llama.ipynb was run recently, and inspect /tmp/llama-server.log. The 64K context needs memory beyond the model weights.

**Slow responses**
Check the GPU names printed by the notebook. A single T4 uses CPU/RAM offload for this Q5_K_M model. Long prompts also take longer to process.

## License

MIT — do whatever you want with this.
The repository code is MIT licensed. The Qwen3.8-27B model and the selected GGUF repo declare Apache 2.0: [qtum/Qwen3.8-27B-GGUF](https://huggingface.co/qtum/Qwen3.8-27B-GGUF).
