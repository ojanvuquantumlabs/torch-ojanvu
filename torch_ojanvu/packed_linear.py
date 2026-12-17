"""Bit-packed 2/3/4/8-bit QuantumQuantizedLinear layer for real PyTorch RAM reduction."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_FUSED_LIB = None
_FUSED_CHECKED = False


def _get_fused_lib():
    global _FUSED_LIB, _FUSED_CHECKED
    if _FUSED_CHECKED:
        return _FUSED_LIB
    _FUSED_CHECKED = True

    csrc = Path(__file__).parent / "csrc" / "fused_qlinear.cpp"
    if not csrc.exists():
        return None
    cache_dir = Path.home() / ".cache" / "torch_ojanvu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        ext = ".dylib"
    elif sys.platform == "win32":
        ext = ".dll"
    else:
        ext = ".so"
    out_lib = cache_dir / f"libfused_qlinear{ext}"

    if not out_lib.exists() or out_lib.stat().st_mtime < csrc.stat().st_mtime:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            return None
        flags = [cxx, "-O3", "-std=c++17", "-shared"]
        if sys.platform != "win32":
            flags.append("-fPIC")
        if sys.platform == "darwin":
            flags.append("-mcpu=native")
        elif sys.platform.startswith("linux"):
            flags += ["-march=native", "-pthread"]
        flags += [str(csrc), "-o", str(out_lib)]
        try:
            subprocess.run(flags, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(out_lib))
        argt = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.qlinear_4bit_f32.argtypes = argt
        lib.qlinear_3bit_f32.argtypes = argt
        _FUSED_LIB = lib
    except Exception:
        _FUSED_LIB = None
    return _FUSED_LIB


def pack_weights(weight: torch.Tensor, bits: int, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    """
    Pack a 2D weight tensor (out_features, in_features) into `bits` (2, 3, 4, 8)
    unsigned integers stored inside a compact `torch.uint8` buffer.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit-width {bits}; choose from (2, 3, 4, 8).")

    out_f, in_f = weight.shape
    w = weight.detach().to(torch.float32)
    pad_in = (group_size - (in_f % group_size)) % group_size
    if pad_in > 0:
        w = F.pad(w, (0, pad_in))
    n_groups = w.shape[1] // group_size
    wg = w.view(out_f, n_groups, group_size)

    qmax = (1 << bits) - 1
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / float(qmax)
    zp = torch.round(-w_min / scale).clamp(0, qmax)
    q = torch.round(wg / scale + zp).clamp(0, qmax).to(torch.uint8).view(out_f, -1)

    flat = q.reshape(-1)
    if bits == 8:
        packed = flat
    elif bits == 4:
        if flat.numel() % 2 != 0:
            flat = F.pad(flat, (0, 1))
        pairs = flat.view(-1, 2)
        packed = (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)
    elif bits == 2:
        rem = flat.numel() % 4
        if rem != 0:
            flat = F.pad(flat, (0, 4 - rem))
        quads = flat.view(-1, 4)
        packed = (
            (quads[:, 0] & 0x03)
            | ((quads[:, 1] & 0x03) << 2)
            | ((quads[:, 2] & 0x03) << 4)
            | ((quads[:, 3] & 0x03) << 6)
        )
    else:  # bits == 3: pack 8 values (24 bits) into 3 uint8 bytes
        rem = flat.numel() % 8
        if rem != 0:
            flat = F.pad(flat, (0, 8 - rem))
        octs = flat.view(-1, 8).to(torch.int32)
        packed24 = (
            octs[:, 0]
            | (octs[:, 1] << 3)
            | (octs[:, 2] << 6)
            | (octs[:, 3] << 9)
            | (octs[:, 4] << 12)
            | (octs[:, 5] << 15)
            | (octs[:, 6] << 18)
            | (octs[:, 7] << 21)
        )
        b0 = (packed24 & 0xFF).to(torch.uint8)
        b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
        packed = torch.stack([b0, b1, b2], dim=-1).reshape(-1)

    return packed.contiguous(), scale.squeeze(-1).to(torch.float16), zp.squeeze(-1).to(torch.uint8), (out_f, in_f)


def unpack_weights(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zp: torch.Tensor,
    bits: int,
    group_size: int,
    shape: tuple[int, int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    out_f, in_f = shape
    padded_in = int(math.ceil(in_f / group_size) * group_size)
    total_elems = out_f * padded_in

    if bits == 8:
        q = packed[:total_elems]
    elif bits == 4:
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        q = torch.stack([lo, hi], dim=-1).reshape(-1)[:total_elems]
    elif bits == 2:
        q0 = packed & 0x03
        q1 = (packed >> 2) & 0x03
        q2 = (packed >> 4) & 0x03
        q3 = (packed >> 6) & 0x03
        q = torch.stack([q0, q1, q2, q3], dim=-1).reshape(-1)[:total_elems]
    else:  # bits == 3
        triplets = packed.view(-1, 3).to(torch.int32)
        p24 = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        shifts = torch.arange(8, device=packed.device, dtype=torch.int32) * 3
        q = ((p24.unsqueeze(-1) >> shifts) & 0x07).reshape(-1)[:total_elems].to(torch.uint8)

    n_groups = padded_in // group_size
    qg = q.view(out_f, n_groups, group_size).to(dtype)
    w = (qg - zp.unsqueeze(-1).to(dtype)) * scale.unsqueeze(-1).to(dtype)
    return w.view(out_f, padded_in)[:, :in_f]


class QuantumQuantizedLinear(nn.Module):
    """Drop-in bit-packed quantized Linear layer with real uint8 RAM savings."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        bits: int,
        group_size: int = 64,
    ):
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.compute_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

        packed, scale, zp, _ = pack_weights(weight, bits=self.bits, group_size=self.group_size)
        self.register_buffer("qweight", packed)
        self.register_buffer("scales", scale)
        self.register_buffer("qzeros", zp)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def storage_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        total += self.qzeros.numel() * self.qzeros.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.bits in (3, 4)
            and x.device.type == "cpu"
            and x.dtype == torch.float32
            and (self.out_features * ((self.in_features + self.group_size - 1) // self.group_size) * self.group_size) % 8 == 0
        ):
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features).contiguous()
            if x2d.shape[0] <= 4:
                lib = _get_fused_lib()
                if lib is not None:
                    out = torch.empty((x2d.shape[0], self.out_features), dtype=torch.float32)
                    fn = lib.qlinear_4bit_f32 if self.bits == 4 else lib.qlinear_3bit_f32
                    bias_ptr = self.bias.data_ptr() if self.bias is not None else 0
                    qw_ptr = self.qweight.data_ptr()
                    sc_ptr = self.scales.data_ptr()
                    zp_ptr = self.qzeros.data_ptr()
                    for r in range(x2d.shape[0]):
                        fn(
                            x2d[r].data_ptr(),
                            qw_ptr,
                            sc_ptr,
                            zp_ptr,
                            bias_ptr,
                            out[r].data_ptr(),
                            self.out_features,
                            self.in_features,
                            self.group_size,
                        )
                    return out.reshape(*orig_shape[:-1], self.out_features)

        w = unpack_weights(
            self.qweight,
            self.scales,
            self.qzeros,
            bits=self.bits,
            group_size=self.group_size,
            shape=(self.out_features, self.in_features),
            dtype=x.dtype,
        )
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def model_weight_bytes(model: nn.Module) -> int:
    """Return total parameter + buffer bytes currently resident in RAM/VRAM."""
    seen: set[int] = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        ptr = tensor.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += tensor.numel() * tensor.element_size()
    return int(total)
