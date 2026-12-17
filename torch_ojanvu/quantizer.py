"""Quantum Mixed-Precision Quantizer powered by Ojanvu Planck 2 Dense QUBO."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .client import DEFAULT_API_BASE, OjanvuQuboClient
from .packed_linear import QuantumQuantizedLinear, model_weight_bytes, pack_weights, unpack_weights


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _extract_linear_weight_bias(mod: nn.Module) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if isinstance(mod, nn.Linear):
        return mod.weight, mod.bias
    # Support HuggingFace GPT-2 Conv1D (weight shape is (in_features, out_features))
    if mod.__class__.__name__ == "Conv1D" and hasattr(mod, "weight") and mod.weight.ndim == 2:
        return mod.weight.t().contiguous(), getattr(mod, "bias", None)
    return None


@dataclass
class CompressionReport:
    original_mb: float
    compressed_mb: float
    ram_reduction_pct: float
    compression_ratio: float
    avg_bits: float
    layer_bits: dict[str, int]
    receipt_urls: list[str]
    qpu_time_s: float


class QuantumMixedPrecisionQuantizer:
    """
    Replaces uniform quantization / classical greedy bit allocation with global
    512-variable Dense QUBO optimization on Ojanvu Planck 2.

    For each linear layer i and candidate bit-width b in `bit_choices` (default: 2, 3, 4),
    we measure activation-weighted output MSE on a small calibration set and solve:
        min sum_{i,b} sensitivity(i,b) * z_{i,b}
            + coupling * sum_{i<j} C_{ij} * z_{i,b_i} * z_{j,b_j}
            + lam_onehot * sum_i (sum_b z_{i,b} - 1)^2
            + lam_mem * (sum_{i,b} bytes(i,b) * z_{i,b} - B_target)^2
    """

    def __init__(
        self,
        target_avg_bits: float = 3.5,
        bit_choices: Sequence[int] = (2, 4, 8),
        group_size: int = 64,
        shots: int = 100,
        coupling_weight: float = 0.08,
        skip_modules: Sequence[str] = ("lm_head",),
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
    ):
        self.target_avg_bits = float(target_avg_bits)
        self.bit_choices = tuple(int(b) for b in bit_choices)
        self.group_size = int(group_size)
        self.shots = int(shots)
        self.coupling_weight = float(coupling_weight)
        self.skip_modules = tuple(skip_modules)
        self.client = OjanvuQuboClient(api_key=api_key, api_base=api_base, device_id=device_id)

    def _measure_layer_sensitivities(
        self,
        model: nn.Module,
        calibration_batches: Iterable[dict | torch.Tensor],
    ) -> list[dict]:
        """Run calibration forward passes to measure per-layer activation-weighted MSE per bit-width."""
        model.eval()
        targets: list[tuple[str, nn.Module, torch.Tensor, Optional[torch.Tensor]]] = []
        for name, mod in model.named_modules():
            if any(name == s or name.endswith(f".{s}") for s in self.skip_modules):
                continue
            wb = _extract_linear_weight_bias(mod)
            if wb is not None:
                targets.append((name, mod, wb[0], wb[1]))

        act_sq_norms: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(lname: str, in_f: int):
            def hook_fn(_mod, inp, _out):
                x = inp[0].detach().to(torch.float32).reshape(-1, in_f)
                sq = torch.mean(x * x, dim=0).cpu()
                if lname not in act_sq_norms:
                    act_sq_norms[lname] = sq
                else:
                    act_sq_norms[lname] = 0.5 * (act_sq_norms[lname] + sq)
            return hook_fn

        for name, mod, w, _ in targets:
            hooks.append(mod.register_forward_hook(make_hook(name, w.shape[1])))

        with torch.no_grad():
            for batch in calibration_batches:
                if isinstance(batch, Mapping):
                    model(**batch)
                else:
                    model(batch)

        for h in hooks:
            h.remove()

        layer_infos: list[dict] = []
        for name, mod, w, b in targets:
            sq_x = act_sq_norms.get(name)
            w_fp = w.detach().to(torch.float32).cpu()
            if sq_x is None:
                sq_x = torch.ones(w_fp.shape[1], dtype=torch.float32)

            sens_by_bit: dict[int, float] = {}
            bytes_by_bit: dict[int, int] = {}
            for bits in self.bit_choices:
                packed, scale, zp, shape = pack_weights(w_fp, bits=bits, group_size=self.group_size)
                w_rec = unpack_weights(packed, scale, zp, bits=bits, group_size=self.group_size, shape=shape)
                diff = w_fp - w_rec
                # Weighted output-error proxy: sum_j (w_ij - w_rec_ij)^2 * E[x_j^2]
                mse_proxy = float(torch.mean((diff * diff) @ sq_x))
                sens_by_bit[bits] = mse_proxy
                bytes_by_bit[bits] = int(packed.numel() + scale.numel() * 2 + zp.numel())

            layer_infos.append({
                "name": name,
                "module": mod,
                "weight": w,
                "bias": b,
                "n_params": int(w.numel()),
                "sens": sens_by_bit,
                "bytes": bytes_by_bit,
            })
        return layer_infos

    def _solve_block_qubo(self, block: list[dict]) -> tuple[dict[str, int], str, float]:
        """Encode a block of layers (L * B <= 512) as a Dense QUBO and solve on Planck 2."""
        m_layers = len(block)
        n_bits = len(self.bit_choices)
        n_vars = m_layers * n_bits

        # Normalize sensitivity & byte costs into [0, 1] for crisp QUBO conditioning
        all_sens = [v for info in block for v in info["sens"].values()]
        s_max = max(max(all_sens), 1e-12)
        total_params = sum(info["n_params"] for info in block)
        target_bytes = sum(
            info["n_params"] * (self.target_avg_bits / 8.0) for info in block
        )
        max_bytes = max(sum(max(info["bytes"].values()) for info in block), 1.0)

        norm_bytes = [
            [info["bytes"][b] / max_bytes for b in self.bit_choices]
            for info in block
        ]
        target_norm = target_bytes / max_bytes

        lam_onehot = 2.5
        lam_mem = 35.0
        Q = np.zeros((n_vars, n_vars), dtype=float)

        for i, info in enumerate(block):
            for bi, b in enumerate(self.bit_choices):
                idx = i * n_bits + bi
                s_norm = info["sens"][b] / s_max
                nb = norm_bytes[i][bi]
                # Linear terms: sensitivity + one-hot (-1) + memory (b_i^2 - 2*T*b_i)
                Q[idx, idx] += s_norm - lam_onehot + lam_mem * (nb * nb - 2.0 * target_norm * nb)

            # One-hot pairwise penalty within layer i: +2 * lam_onehot
            for bi in range(n_bits):
                for bj in range(bi + 1, n_bits):
                    Q[i * n_bits + bi, i * n_bits + bj] += 2.0 * lam_onehot

        # Cross-layer memory budget & adjacent-layer error coupling
        for i in range(m_layers):
            for j in range(i + 1, m_layers):
                adj = 1.0 if j == i + 1 else 0.0
                for bi, b_i in enumerate(self.bit_choices):
                    for bj, b_j in enumerate(self.bit_choices):
                        idx_i = i * n_bits + bi
                        idx_j = j * n_bits + bj
                        mem_term = 2.0 * lam_mem * norm_bytes[i][bi] * norm_bytes[j][bj]
                        err_term = 0.0
                        if adj > 0.0:
                            si = block[i]["sens"][b_i] / s_max
                            sj = block[j]["sens"][b_j] / s_max
                            err_term = self.coupling_weight * math.sqrt(si * sj)
                        Q[idx_i, idx_j] += mem_term + err_term

        res = self.client.solve_qubo(Q, shots=self.shots, name=f"torch-ojanvu-mpq-{m_layers}L")
        bits_vec = res.bits

        chosen: dict[str, int] = {}
        for i, info in enumerate(block):
            slice_b = bits_vec[i * n_bits : (i + 1) * n_bits]
            ones = np.where(slice_b == 1)[0]
            if len(ones) == 1:
                chosen[info["name"]] = self.bit_choices[int(ones[0])]
            elif len(ones) > 1:
                # Pick highest-sensitivity-reducing valid option among active bits
                best_bi = min(ones, key=lambda idx_b: info["sens"][self.bit_choices[int(idx_b)]])
                chosen[info["name"]] = self.bit_choices[int(best_bi)]
            else:
                # Fallback to nearest bit-width to target_avg_bits
                nearest = min(self.bit_choices, key=lambda b: abs(b - self.target_avg_bits))
                chosen[info["name"]] = nearest

        return chosen, res.receipt_url, res.elapsed_s

    def quantize(
        self,
        model: nn.Module,
        calibration_batches: Iterable[dict | torch.Tensor],
        inplace: bool = True,
    ) -> tuple[nn.Module, CompressionReport]:
        """Quantize all linear layers using Planck 2 QUBO bit-width optimization."""
        if not inplace:
            import copy
            model = copy.deepcopy(model)

        orig_bytes = model_weight_bytes(model)
        layer_infos = self._measure_layer_sensitivities(model, calibration_batches)
        if not layer_infos:
            raise ValueError("No nn.Linear or Conv1D layers found in model.")

        max_layers_per_block = max(1, 512 // len(self.bit_choices))
        layer_bits: dict[str, int] = {}
        receipts: list[str] = []
        total_qpu_s = 0.0

        for start in range(0, len(layer_infos), max_layers_per_block):
            block = layer_infos[start : start + max_layers_per_block]
            chosen, receipt, dt = self._solve_block_qubo(block)
            layer_bits.update(chosen)
            if receipt:
                receipts.append(receipt)
            total_qpu_s += dt

        # Replace modules with real bit-packed QuantumQuantizedLinear
        total_params = 0
        weighted_bits = 0
        for info in layer_infos:
            name = info["name"]
            bits = layer_bits[name]
            total_params += info["n_params"]
            weighted_bits += info["n_params"] * bits
            parent, attr = _get_parent_and_attr(model, name)
            qmod = QuantumQuantizedLinear(
                weight=info["weight"],
                bias=info["bias"],
                bits=bits,
                group_size=self.group_size,
            )
            setattr(parent, attr, qmod)

        comp_bytes = model_weight_bytes(model)
        avg_bits = weighted_bits / float(max(1, total_params))
        report = CompressionReport(
            original_mb=round(orig_bytes / (1024 * 1024), 3),
            compressed_mb=round(comp_bytes / (1024 * 1024), 3),
            ram_reduction_pct=round(100.0 * (1.0 - comp_bytes / max(1, orig_bytes)), 2),
            compression_ratio=round(orig_bytes / max(1, comp_bytes), 2),
            avg_bits=round(avg_bits, 3),
            layer_bits=layer_bits,
            receipt_urls=receipts,
            qpu_time_s=round(total_qpu_s, 3),
        )
        return model, report


def quantize_model(
    model: nn.Module,
    calibration_batches: Iterable[dict | torch.Tensor],
    target_avg_bits: float = 3.25,
    bit_choices: Sequence[int] = (2, 3, 4),
    group_size: int = 64,
    api_key: Optional[str] = None,
    inplace: bool = True,
) -> tuple[nn.Module, CompressionReport]:
    """1-line quantum mixed-precision compression for any PyTorch / HuggingFace model."""
    quantizer = QuantumMixedPrecisionQuantizer(
        target_avg_bits=target_avg_bits,
        bit_choices=bit_choices,
        group_size=group_size,
        api_key=api_key,
    )
    return quantizer.quantize(model, calibration_batches, inplace=inplace)


def save_quantized(model: nn.Module, path: str, report: Optional[CompressionReport] = None) -> None:
    """Save a torch-ojanvu compressed model's state_dict and bit-width map to disk."""
    layer_bits = {
        name: mod.bits
        for name, mod in model.named_modules()
        if isinstance(mod, QuantumQuantizedLinear)
    }
    payload = {
        "state_dict": model.state_dict(),
        "layer_bits": layer_bits,
        "group_size": next(
            (m.group_size for m in model.modules() if isinstance(m, QuantumQuantizedLinear)),
            64,
        ),
        "report": report.__dict__ if report is not None else None,
    }
    torch.save(payload, path)

