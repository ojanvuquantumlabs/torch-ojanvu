"""Live Qwen/Qwen2.5-0.5B Mixed-Precision Quantization Benchmark on Planck 2.

Compares FP16 Baseline, Uniform 2-bit, Uniform 3-bit, Uniform 4-bit, and
torch-ojanvu Planck 2 MPQ on real Qwen2.5-0.5B weights (168 Linear layers ->
336-var single Dense QUBO pass!), saves the compressed checkpoint, and
optionally cleans the HuggingFace download cache afterwards.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_ojanvu import QuantumMixedPrecisionQuantizer, model_weight_bytes, save_quantized
from torch_ojanvu.packed_linear import QuantumQuantizedLinear
from torch_ojanvu.quantizer import _extract_linear_weight_bias, _get_parent_and_attr


CALIB_TEXTS = [
    "Quantum computing uses optical interferometers and squeezed light states to solve combinatorial optimization problems at room temperature.",
    "Large language models require substantial GPU memory for weights and key-value caches during parallel inference serving.",
    "Mixed-precision quantization assigns higher bit-widths to sensitive attention projections while compressing feed-forward layers aggressively.",
    "PostgreSQL vector extensions combined with compact transformer models enable fast enterprise document retrieval and shortlisting.",
]

EVAL_TEXTS = [
    "Photonic quantum processors encode continuous variables into optical quadrature modes, enabling room-temperature matrix operations and global QUBO optimization without cryogenic dilution refrigerators.",
    "In production artificial intelligence systems, memory bandwidth bottlenecks often limit token generation latency when multiple large language models compete for shared accelerator VRAM.",
    "Sensitivity-aware mixed-precision compression preserves critical attention and output projection layers at four bits while packing redundant feed-forward parameters down to two or three bits.",
]


def eval_perplexity(model, tokenizer, texts: list[str]) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt")
            out = model(**enc, labels=enc["input_ids"])
            losses.append(float(out.loss.item()))
    return math.exp(sum(losses) / len(losses))


def uniform_quantize(model, bits: int, group_size: int = 64):
    m = copy.deepcopy(model)
    targets = []
    for name, mod in m.named_modules():
        if name == "lm_head" or name.endswith(".lm_head"):
            continue
        wb = _extract_linear_weight_bias(mod)
        if wb is not None:
            targets.append((name, wb[0], wb[1]))
    for name, w, b in targets:
        parent, attr = _get_parent_and_attr(m, name)
        setattr(parent, attr, QuantumQuantizedLinear(w, b, bits=bits, group_size=group_size))
    return m


def main() -> None:
    if not os.environ.get("OJANVU_API_KEY"):
        raise SystemExit("Set OJANVU_API_KEY before running qwen_quantization_benchmark.py")

    model_id = "Qwen/Qwen2.5-0.5B"
    print(f"Loading {model_id} (float32 on CPU for exact eval)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    base_model.eval()

    calib_batches = [tokenizer(t, return_tensors="pt") for t in CALIB_TEXTS]

    fp32_mb = model_weight_bytes(base_model) / (1024 * 1024)
    fp16_equiv_mb = fp32_mb / 2.0
    fp32_ppl = eval_perplexity(base_model, tokenizer, EVAL_TEXTS)
    print(f"FP32 (FP16 equiv {fp16_equiv_mb:.1f} MB): {fp32_mb:.2f} MB | Perplexity = {fp32_ppl:.3f}")

    u2_model = uniform_quantize(base_model, bits=2)
    u2_mb = model_weight_bytes(u2_model) / (1024 * 1024)
    u2_ppl = eval_perplexity(u2_model, tokenizer, EVAL_TEXTS)
    print(f"Uniform 2-bit: {u2_mb:.2f} MB ({100*(1-u2_mb/fp32_mb):.1f}% vs FP32, {100*(1-u2_mb/fp16_equiv_mb):.1f}% vs FP16) | PPL = {u2_ppl:.3f}")
    del u2_model

    u3_model = uniform_quantize(base_model, bits=3)
    u3_mb = model_weight_bytes(u3_model) / (1024 * 1024)
    u3_ppl = eval_perplexity(u3_model, tokenizer, EVAL_TEXTS)
    print(f"Uniform 3-bit: {u3_mb:.2f} MB ({100*(1-u3_mb/fp32_mb):.1f}% vs FP32, {100*(1-u3_mb/fp16_equiv_mb):.1f}% vs FP16) | PPL = {u3_ppl:.3f}")
    del u3_model

    u4_model = uniform_quantize(base_model, bits=4)
    u4_mb = model_weight_bytes(u4_model) / (1024 * 1024)
    u4_ppl = eval_perplexity(u4_model, tokenizer, EVAL_TEXTS)
    print(f"Uniform 4-bit: {u4_mb:.2f} MB ({100*(1-u4_mb/fp32_mb):.1f}% vs FP32, {100*(1-u4_mb/fp16_equiv_mb):.1f}% vs FP16) | PPL = {u4_ppl:.3f}")
    del u4_model

    # Live Planck 2 Quantum Mixed-Precision (168 Linear layers -> 336-var single QUBO pass!)
    t0 = time.perf_counter()
    quantizer = QuantumMixedPrecisionQuantizer(target_avg_bits=3.5, bit_choices=(3, 4), shots=100)
    q_model, report = quantizer.quantize(base_model, calib_batches, inplace=False)
    dt = time.perf_counter() - t0
    q_ppl = eval_perplexity(q_model, tokenizer, EVAL_TEXTS)

    bit_hist = {b: sum(1 for v in report.layer_bits.values() if v == b) for b in (3, 4)}
    print(
        f"Planck 2 MPQ:  {report.compressed_mb:.2f} MB ({report.ram_reduction_pct:.1f}% vs FP32, "
        f"{100*(1-report.compressed_mb/fp16_equiv_mb):.1f}% vs FP16, avg={report.avg_bits:.2f} bits) | "
        f"PPL = {q_ppl:.3f} | bits_dist={bit_hist} | wall={dt:.2f}s | receipts={report.receipt_urls}"
    )

    bdir = Path("/Users/siddhuchelluru/Documents/Project-KerrQ/MyWork/Ojanvu/torch-ojanvu/benchmarks")
    bdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = bdir / "qwen2.5_0.5b_planck2_mpq.pt"
    save_quantized(q_model, str(ckpt_path), report=report)
    saved_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"Saved compressed checkpoint: {ckpt_path} ({saved_mb:.2f} MB)")

    out = {
        "model": f"{model_id} (168 Linear layers -> 336-var Dense QUBO)",
        "fp32": {"mb": round(fp32_mb, 2), "fp16_equiv_mb": round(fp16_equiv_mb, 2), "ppl": round(fp32_ppl, 3)},
        "uniform_2bit": {"mb": round(u2_mb, 2), "ppl": round(u2_ppl, 3)},
        "uniform_3bit": {"mb": round(u3_mb, 2), "ppl": round(u3_ppl, 3)},
        "uniform_4bit": {"mb": round(u4_mb, 2), "ppl": round(u4_ppl, 3)},
        "planck2_mpq": {
            "mb": report.compressed_mb,
            "saved_ckpt_mb": round(saved_mb, 2),
            "ram_saved_vs_fp32_pct": report.ram_reduction_pct,
            "ram_saved_vs_fp16_pct": round(100 * (1 - report.compressed_mb / fp16_equiv_mb), 2),
            "avg_bits": report.avg_bits,
            "bit_distribution": bit_hist,
            "ppl": round(q_ppl, 3),
            "qpu_time_s": report.qpu_time_s,
            "receipts": report.receipt_urls,
        },
    }
    (bdir / "qwen_quantization_results.json").write_text(json.dumps(out, indent=2))

    # Clean up downloaded HF cache for tested models to keep disk free
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in ("models--gpt2*", "models--Qwen--Qwen2.5-0.5B*"):
        for p in hf_hub.glob(pat):
            shutil.rmtree(p, ignore_errors=True)
    # Remove large blobs if no models remain or clean qwen blobs
    print("Cleaned HF cache for tested models.")


if __name__ == "__main__":
    main()
