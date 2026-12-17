# `torch-ojanvu` — Quantum Mixed-Precision PyTorch & LLM Compression on Planck 2

**`torch-ojanvu`** is a 1-line quantum-accelerated mixed-precision model compression SDK for PyTorch and HuggingFace Transformers (`Qwen`, `Llama`, `GPT-2`, `Whisper`, `BERT`), powered by **Ojanvu Planck 2** room-temperature 512-variable all-to-all optical QUBO hardware (`https://cloud.ojanvu.com`).

## Why `torch-ojanvu`?
Classical uniform quantization (`int3` / `int2`) treats every layer equally, causing perplexity explosions and hallucinations when sensitive attention or early projection layers are compressed too aggressively.

`torch-ojanvu` measures per-layer activation-weighted sensitivity and solves a **global 512-variable Dense QUBO** on Planck 2 (`/v1/solve/qubo`) to assign optimal per-layer bit-widths (`2/3/4/8`-bit) under your target RAM/VRAM budget — packing weights into `uint8` buffers (`QuantumQuantizedLinear`) with a cross-platform fused C++ / ARM64 NEON dequantize-matmul kernel and seamless `CUDA` / `MPS` GPU support.

## Quickstart
```bash
pip install torch-ojanvu
export OJANVU_API_KEY="oj_live_..."  # Get yours at https://cloud.ojanvu.com
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch_ojanvu import quantize_model, save_quantized

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
calib = [tokenizer("Sample calibration prompt for layer sensitivity.", return_tensors="pt")]

# 1-line Quantum Mixed-Precision Compression (3.5-bit average on Planck 2)
qmodel, report = quantize_model(model, calib, target_avg_bits=3.5, bit_choices=(3, 4))
print(f"RAM: {report.original_mb} MB -> {report.compressed_mb} MB ({report.ram_reduction_pct}% saved)")
print("Planck 2 receipts:", report.receipt_urls)

# Save compact uint8 checkpoint to disk
save_quantized(qmodel, "qwen2.5_1.5b_mpq.pt", report=report)
```

## Live Planck 2 Benchmarks

### 1. `Qwen/Qwen2.5-1.5B-Instruct` (`196` Linear Layers → `392`-var Dense QUBO)
Verified on live Planck 2 ([oj_job_7a2a7136016b4c64](https://cloud.ojanvu.com/verify?job=oj_job_7a2a7136016b4c64)):

| Configuration | RAM (vs FP32 / FP16) | Time to Understand (TTFT) | Decode Speed | Generated Interview Output |
| :--- | :--- | :---: | :---: | :--- |
| **FP32 Baseline** (`FP16 = 2944.4 MB`) | `5888.8 MB` | `2138.0 ms` | `8.33 tok/s` | *"Can you explain how you would handle a scenario where a microservice is experiencing high load..."* |
| **Uniform 3-bit** | `1417.9 MB` | `4266.9 ms` | `11.21 tok/s` | *"What is the difference between using a traditional relational database and a microservice..."* *(drifted off-topic)* |
| **`torch-ojanvu` Planck 2 MPQ (`3.46 bits`)** | **`1489.1 MB`** (`74.7%` / `49.4%` saved) | **`1026.9 ms`** (**`2.08×` faster**) | **`14.10 tok/s`** (**`1.69×` faster**) | *"How would you handle a situation where a FastAPI microservice fails to communicate with a PostgreSQL database..."* *(on-topic)* |

### 2. `Qwen/Qwen2.5-0.5B` (`168` Linear Layers → `336`-var Dense QUBO) & `Whisper-small 244M`
- **`Qwen/Qwen2.5-0.5B`** ([oj_job_0f7b6688f9fa43a0](https://cloud.ojanvu.com/verify?job=oj_job_0f7b6688f9fa43a0)): `1884.59 MB → 684.35 MB` (`63.7%` saved vs FP32), Perplexity **`309.610`** vs Uniform 3-bit `440.052` (and Uniform 2-bit `1,058,516`).
- **`openai/whisper-small` (`244M`)** ([oj_job_75b1f2b885bb44bd](https://cloud.ojanvu.com/verify?job=oj_job_75b1f2b885bb44bd)): `922.15 MB → 259.52 MB` (`71.9%` RAM saved, `3.55×` smaller), Logit Cosine Similarity `0.90638`.
- **84-Layer `Qwen`-Dimension Transformer** ([oj_job_b22fb52cdc914138](https://cloud.ojanvu.com/verify?job=oj_job_b22fb52cdc914138)): `682.55 MB → 86.40 MB` (`87.3%` RAM saved), **`121.68 tok/s`** vs FP32 `91.85 tok/s` (**`1.32×` faster**) via the fused ARM64 NEON C++ kernel.

## Cross-Platform & GPU Support
- **CPUs (macOS ARM64, Linux x86-64/ARM64, Windows):** Automatically compiles `torch_ojanvu/csrc/fused_qlinear.cpp` on first decode (with automatic fallback to pure PyTorch unpacking if no compiler is present).
- **GPUs (`CUDA` & `MPS`):** Registered `uint8` weight buffers move cleanly with `model.to("cuda")` or `model.to("mps")`.
