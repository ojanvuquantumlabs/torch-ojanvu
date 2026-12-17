"""Unit and CI tests for torch-ojanvu."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from torch_ojanvu import (
    OjanvuQuboClient,
    QuantumMixedPrecisionQuantizer,
    QuantumQuantizedLinear,
    QuboSolveResult,
    model_weight_bytes,
    quantize_model,
)
from torch_ojanvu.packed_linear import pack_weights, unpack_weights


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_bit_packing_roundtrip_and_ram_savings(bits):
    w = torch.randn(128, 256, dtype=torch.float32)
    packed, scale, zp, shape = pack_weights(w, bits=bits, group_size=64)
    w_rec = unpack_weights(packed, scale, zp, bits=bits, group_size=64, shape=shape)
    assert w_rec.shape == w.shape
    mse = float(torch.mean((w - w_rec) ** 2))
    assert mse < (0.25 if bits == 2 else 0.08)

    layer = QuantumQuantizedLinear(w, bias=None, bits=bits, group_size=64)
    fp32_bytes = w.numel() * 4
    assert layer.storage_bytes() < fp32_bytes * (0.45 if bits <= 4 else 0.6)


def test_missing_api_key_guides_user(monkeypatch):
    monkeypatch.delenv("OJANVU_API_KEY", raising=False)
    client = OjanvuQuboClient(api_key=None)
    with pytest.raises(ValueError, match="https://cloud.ojanvu.com"):
        client.solve_qubo(np.eye(4))


def test_quantize_model_ci(monkeypatch):
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
    )
    calib = [torch.randn(8, 128)]

    def _stub_solve(self, matrix, shots=100, name="ci"):
        n = matrix.shape[0]
        bits = np.zeros(n, dtype=np.int8)
        # Pick 3-bit (index 1 of (2, 3, 4)) for each layer
        for i in range(0, n, 3):
            bits[i + 1] = 1
        return QuboSolveResult(
            bits=bits,
            energy=-1.0,
            job_id="oj_job_torch_ci",
            receipt_url="https://cloud.ojanvu.com/verify?job=oj_job_torch_ci",
            elapsed_s=0.01,
        )

    monkeypatch.setattr(OjanvuQuboClient, "solve_qubo", _stub_solve)
    qmodel, report = quantize_model(model, calib, target_avg_bits=3.0, inplace=False)
    assert report.compressed_mb < report.original_mb
    assert report.ram_reduction_pct > 60.0
    assert report.receipt_urls == ["https://cloud.ojanvu.com/verify?job=oj_job_torch_ci"]
    out = qmodel(torch.randn(2, 128))
    assert out.shape == (2, 64)
