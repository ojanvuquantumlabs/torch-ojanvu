"""Production HTTPS client for Ojanvu Planck 2 QUBO solver (/v1/solve/qubo)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional

import numpy as np


DEFAULT_API_BASE = "https://api.ojanvu.com"
VERIFY_URL_PREFIX = "https://cloud.ojanvu.com/verify?job="


@dataclass
class QuboSolveResult:
    bits: np.ndarray
    energy: float
    job_id: str
    receipt_url: str
    elapsed_s: float


class OjanvuQuboClient:
    """Client for Ojanvu Planck 2 `/v1/solve/qubo` (up to 512 dense variables)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.environ.get("OJANVU_API_KEY")
        self.api_base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self.device_id = device_id
        self.timeout = float(timeout)

    def _require_key(self) -> str:
        if not self.api_key:
            raise ValueError(
                "OJANVU_API_KEY is required for live Planck 2 execution. "
                "Get a free API key at https://cloud.ojanvu.com (API & SDK tab) "
                "and run `export OJANVU_API_KEY='oj_live_...'`."
            )
        return self.api_key

    def solve_qubo(
        self,
        matrix: np.ndarray,
        shots: int = 100,
        name: str = "torch-ojanvu-mpq",
    ) -> QuboSolveResult:
        key = self._require_key()
        n = int(matrix.shape[0])
        if n > 512:
            raise ValueError(f"Dense QUBO size {n} exceeds 512-variable Planck 2 limit.")

        payload: dict = {
            "matrix": np.asarray(matrix, dtype=float).tolist(),
            "shots": int(shots),
            "name": name,
        }
        if self.device_id:
            payload["device_id"] = self.device_id

        req = urllib.request.Request(
            f"{self.api_base}/v1/solve/qubo?sync=true",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ojanvu Cloud API error HTTP {exc.code}: {body}") from exc

        job_id = str(data.get("job_id") or "")
        while data.get("status") not in ("COMPLETED", "FAILED", "ERROR"):
            if time.perf_counter() - t0 > self.timeout:
                raise TimeoutError(f"Planck 2 job {job_id} timed out.")
            time.sleep(0.5)
            poll = urllib.request.Request(
                f"{self.api_base}/v1/jobs/{job_id}",
                headers={"Authorization": f"Bearer {key}"},
            )
            with urllib.request.urlopen(poll, timeout=30) as presp:
                data = json.loads(presp.read().decode("utf-8"))

        if data.get("status") != "COMPLETED":
            raise RuntimeError(f"Planck 2 job {job_id} failed: {data.get('error')}")

        res = data.get("result") or {}
        raw_bits = res.get("best_bitstring") or res.get("solution") or res.get("bitstring")
        if isinstance(raw_bits, str):
            bits = np.array([int(c) for c in raw_bits.strip()], dtype=np.int8)
        else:
            bits = np.array(raw_bits, dtype=np.int8)

        energy = float(res.get("energy") or res.get("best_energy") or 0.0)
        return QuboSolveResult(
            bits=bits,
            energy=energy,
            job_id=job_id,
            receipt_url=f"{VERIFY_URL_PREFIX}{job_id}" if job_id else "",
            elapsed_s=time.perf_counter() - t0,
        )
