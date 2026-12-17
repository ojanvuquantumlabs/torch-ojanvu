"""Stafi Recruitment Agent Recreation Benchmark on Qwen/Qwen2.5-1.5B-Instruct.

Measures:
1. Weight RAM (MB) & saved checkpoint size (MB) before vs after torch-ojanvu.
2. Time to First Token (TTFT / "time to understand" prompt prefill ms).
3. Decode speed (tokens/sec & ms/token for generating next tokens).
4. Real Stafi recruitment interview & candidate-email text generation quality
   comparing Uncompressed vs Uniform 3-bit vs torch-ojanvu Planck 2 MPQ.
5. Automatically deletes the HuggingFace cache & temp checkpoint afterwards.
"""

from __future__ import annotations

import copy
import json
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
    "You are Stafi AI Recruiter. Interview the candidate concisely for a Senior Python Backend Engineer role requiring FastAPI and PostgreSQL.",
    "Candidate resume: 5 years Python, FastAPI, PostgreSQL 17, Docker, AWS. Score technical fit from 1 to 10 and ask one follow-up question.",
    "Write a short, polite interview invitation email for Tuesday 3 PM IST for a Backend Developer role.",
]


def measure_ttft_and_decode(model, tokenizer, prompt: str, max_new_tokens: int = 24) -> dict:
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"]

    # 1. Measure TTFT ("time to understand" prompt prefill + first token)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        past_kv = out.past_key_values
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Measure autoregressive decode ("time to generate next text") using KV cache
    generated = [int(next_tok.item())]
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past_kv = out.past_key_values
            tok_id = int(next_tok.item())
            if tok_id == tokenizer.eos_token_id:
                break
            generated.append(tok_id)
    dt_decode = time.perf_counter() - t1
    n_dec = max(1, len(generated) - 1)
    tok_per_sec = n_dec / max(dt_decode, 1e-6)
    ms_per_tok = (dt_decode * 1000.0) / n_dec
    text = tokenizer.decode(generated, skip_special_tokens=True).strip().replace("\n", " ")
    return {
        "ttft_ms": round(ttft_ms, 1),
        "decode_tok_s": round(tok_per_sec, 2),
        "ms_per_tok": round(ms_per_tok, 1),
        "text": text,
    }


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
        raise SystemExit("Set OJANVU_API_KEY first")

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading {model_id} (1.5B)...")
    tok = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    base.eval()

    calib = [tok(t, return_tensors="pt") for t in CALIB_TEXTS]
    fp32_mb = model_weight_bytes(base) / (1024 * 1024)
    fp16_equiv_mb = fp32_mb / 2.0

    prompt_interview = (
        "Role: Senior Backend Engineer (Python, FastAPI, PostgreSQL).\n"
        "Candidate: Built microservices with FastAPI and Postgres for 4 years.\n"
        "Ask one concise technical interview question:"
    )

    print("Benchmarking FP32 Baseline...")
    res_fp32 = measure_ttft_and_decode(base, tok, prompt_interview, max_new_tokens=24)
    print(f"  FP32 ({fp32_mb:.1f} MB | FP16={fp16_equiv_mb:.1f} MB): TTFT={res_fp32['ttft_ms']}ms | {res_fp32['decode_tok_s']} tok/s | {res_fp32['text']}")

    print("Benchmarking Uniform 3-bit...")
    u3 = uniform_quantize(base, bits=3)
    u3_mb = model_weight_bytes(u3) / (1024 * 1024)
    res_u3 = measure_ttft_and_decode(u3, tok, prompt_interview, max_new_tokens=24)
    print(f"  Uniform 3-bit ({u3_mb:.1f} MB): TTFT={res_u3['ttft_ms']}ms | {res_u3['decode_tok_s']} tok/s | {res_u3['text']}")
    del u3

    print("Quantizing with Planck 2 (196 Linear layers -> 392-var Dense QUBO)...")
    quantizer = QuantumMixedPrecisionQuantizer(target_avg_bits=3.5, bit_choices=(3, 4), shots=100)
    mpq, report = quantizer.quantize(base, calib, inplace=False)
    res_mpq = measure_ttft_and_decode(mpq, tok, prompt_interview, max_new_tokens=24)
    print(
        f"  Planck 2 MPQ ({report.compressed_mb:.1f} MB, {report.ram_reduction_pct:.1f}% vs FP32, "
        f"avg={report.avg_bits:.2f} bits): TTFT={res_mpq['ttft_ms']}ms | {res_mpq['decode_tok_s']} tok/s | {res_mpq['text']}"
    )

    bdir = Path("/Users/siddhuchelluru/Documents/Project-KerrQ/MyWork/Ojanvu/torch-ojanvu/benchmarks")
    ckpt = bdir / "qwen2.5_1.5b_mpq.pt"
    save_quantized(mpq, str(ckpt), report=report)
    ckpt_mb = ckpt.stat().st_size / (1024 * 1024)
    ckpt.unlink(missing_ok=True)

    summary = {
        "model": model_id,
        "fp32": {"ram_mb": round(fp32_mb, 1), "fp16_equiv_mb": round(fp16_equiv_mb, 1), **res_fp32},
        "uniform_3bit": {"ram_mb": round(u3_mb, 1), **res_u3},
        "planck2_mpq": {
            "ram_mb": report.compressed_mb,
            "saved_ckpt_mb": round(ckpt_mb, 1),
            "ram_saved_vs_fp32_pct": report.ram_reduction_pct,
            "ram_saved_vs_fp16_pct": round(100 * (1 - report.compressed_mb / fp16_equiv_mb), 1),
            "avg_bits": report.avg_bits,
            "receipts": report.receipt_urls,
            **res_mpq,
        },
    }
    (bdir / "stafi_qwen15b_results.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved stafi_qwen15b_results.json")

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for p in hf_hub.glob("models--Qwen--Qwen2.5-1.5B*"):
        shutil.rmtree(p, ignore_errors=True)
    for b in (hf_hub / "blobs").glob("*"):
        b.unlink(missing_ok=True)
    print("Cleaned HF cache.")


if __name__ == "__main__":
    main()
