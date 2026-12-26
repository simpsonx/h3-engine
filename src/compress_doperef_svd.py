"""Offline GPU SVD compression for MiniMax H3 DopeRef ``.diff`` weights.

Compresses large 2D ``F8_E5M2`` attention diff matrices (``blocks.35..49.attn.*``)
into low-rank BF16 ``.diff_lora_a`` / ``.diff_lora_b`` pairs while preserving all
other small ``F16``/``BF16`` tensors losslessly.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import src.env_guard as env_guard  # noqa: E402, F401
from src.validator import ENGINE_ROOT

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

env_guard.apply_torch_guards(patch_comfy_kitchen=False)


def compress_doperef_svd(
    src_path: Path,
    dst_paths: dict[int, Path],
    *,
    min_energy: float | None = None,
    device: str = "cuda",
) -> list[dict[str, object]]:
    t0 = time.perf_counter()
    max_rank_req = max(dst_paths.keys())
    per_rank_tensors: dict[int, dict[str, torch.Tensor]] = {r: {} for r in dst_paths}
    per_rank_energies: dict[int, list[float]] = {r: [] for r in dst_paths}
    per_rank_used: dict[int, list[int]] = {r: [] for r in dst_paths}
    per_rank_bytes: dict[int, int] = {r: 0 for r in dst_paths}
    raw_fp8_bytes = 0
    meta: dict[str, str] = {}

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        fp8_total = sum(
            1
            for k in keys
            if k.endswith(".diff") and f.get_slice(k).get_dtype() == "F8_E5M2" and len(f.get_slice(k).get_shape()) == 2
        )
        idx = 0
        for k in keys:
            t = f.get_tensor(k)
            if t.dtype == torch.float8_e5m2 and t.ndim == 2 and k.endswith(".diff"):
                idx += 1
                prefix = k[: -len(".diff")]
                raw_fp8_bytes += t.numel() * t.element_size()

                w = t.to(device=device, dtype=torch.float32)
                total_e = float(w.pow(2).sum().item())
                top_q = min(min(w.shape), max_rank_req + 32)
                u, s, v = torch.svd_lowrank(w, q=top_q, niter=2)
                vh = v.mT
                s2 = s.pow(2)

                for cap_r in sorted(dst_paths.keys()):
                    max_r = min(min(w.shape), int(cap_r))
                    if min_energy is not None and total_e > 0:
                        cum_e = torch.cumsum(s2, dim=0) / total_e
                        hits = (cum_e >= float(min_energy)).nonzero(as_tuple=False)
                        r = int(hits[0].item()) + 1 if hits.numel() > 0 else max_r
                        r = min(r, max_r)
                    else:
                        r = max_r

                    retained = float(s2[:r].sum().item() / total_e) if total_e > 0 else 1.0
                    per_rank_energies[cap_r].append(retained)
                    per_rank_used[cap_r].append(r)

                    sqrt_s = s[:r].sqrt()
                    b_mat = (u[:, :r] * sqrt_s.unsqueeze(0)).to(torch.bfloat16).cpu().contiguous()
                    a_mat = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(torch.bfloat16).cpu().contiguous()
                    per_rank_tensors[cap_r][f"{prefix}.diff_lora_a"] = a_mat
                    per_rank_tensors[cap_r][f"{prefix}.diff_lora_b"] = b_mat
                    per_rank_bytes[cap_r] += a_mat.numel() * a_mat.element_size() + b_mat.numel() * b_mat.element_size()

                print(f"[{idx}/{fp8_total}] {prefix} {tuple(w.shape)} -> energy@{max_rank_req}={per_rank_energies[max_rank_req][-1]*100:.2f}%", flush=True)
                del w, u, s, v, vh, s2, sqrt_s
            else:
                tc = t.contiguous()
                for cap_r in dst_paths:
                    per_rank_tensors[cap_r][k] = tc

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: list[dict[str, object]] = []
    for cap_r, dst_path in sorted(dst_paths.items()):
        energies = per_rank_energies[cap_r]
        ranks_used = per_rank_used[cap_r]
        m = dict(meta)
        m["svd_rank_cap"] = str(cap_r)
        if min_energy is not None:
            m["svd_min_energy"] = str(min_energy)
        m["svd_mean_energy"] = f"{(sum(energies) / len(energies)):.6f}" if energies else "1.0"
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(per_rank_tensors[cap_r], str(dst_path), metadata=m)
        results.append(
            {
                "rank": cap_r,
                "dst": str(dst_path),
                "compressed_layers": len(energies),
                "ranks_min_max": (min(ranks_used), max(ranks_used)) if ranks_used else (0, 0),
                "energy_min": round(min(energies) * 100, 2) if energies else 100.0,
                "energy_mean": round((sum(energies) / len(energies)) * 100, 2) if energies else 100.0,
                "fp8_gb": round(raw_fp8_bytes / (1024 ** 3), 3),
                "lora_gb": round(per_rank_bytes[cap_r] / (1024 ** 3), 3),
                "file_gb": round(dst_path.stat().st_size / (1024 ** 3), 3),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline GPU SVD compression for DopeRef weights")
    parser.add_argument(
        "--src",
        type=Path,
        default=ENGINE_ROOT / "models" / "loras" / "minimax_h3_DopeRef_lora_diff.safetensors",
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--min-energy", type=float, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dst_paths = {
        r: args.src.parent / f"minimax_h3_DopeRef_svd_r{r}.safetensors"
        for r in args.ranks
    }
    stats = compress_doperef_svd(
        args.src, dst_paths, min_energy=args.min_energy, device=args.device
    )
    for row in stats:
        print(row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
