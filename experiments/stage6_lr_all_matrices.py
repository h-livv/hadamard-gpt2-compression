"""
Stage 6 (extension): does stage 5.5's learning-rate result hold on all 20 matrices, and for perplexity?
docs/REPORT.md, "Open questions", item 1. Plan and decision rules: docs/EXTENSION.md.

Rebuilt from the reverted v2.1 script (commit 1d6e398, experiments/lr_rerun.py) for the
stage layout: same fit grid, convergence rule, re-runs and policies, checked against
stage 3 instead of the removed archive/v1-gpt2. The machinery is in src/extension.py.

What it does
    GPT-2 small, the 20 MLP matrices of blocks 2-11 (blocks 0 and 1 stay whole, as stage 3),
    r = 64, 128, 256, stage 3's four methods, HadNet at lr 0.1 (paper), 0.03 and 0.01:
      1. Gate. svd and svd_w at every r, then test perplexity, compared with
         results/stage3/activation_aware.csv to 2 decimals. Stops on a mismatch: both
         are deterministic, so a mismatch means the environment changed or src/models.py
         does not reproduce src/gpt2.py.
      2. All HadNet fits (2000 steps), then 5000-step re-runs of the unconverged ones.
         No perplexity is looked at.
      3. The fixed policies of src/extension.py `policies` (chosen from calibration losses
         only), then their test perplexity, then a check that the restored model scores
         the uncompressed perplexity again.

    Note on hadamard_w at lr 0.1. Stage 3 fitted it with G on the column index of the
    (out, in) matrix; today's code fits the transpose with G on the row index (same loss,
    different float32 order; docs/REPORT.md, Reproduction). At lr 0.1 that path is
    rounding-sensitive, so ref_hadamard_w is reported next to stage 3's value but does not
    gate the run (the v2.1 attempt measured 89.00 against 90.04 at r = 64).

Reads     GPT-2 small, WikiText-2 (Hugging Face Hub, cached after first use);
          results/stage3/activation_aware.csv.
Writes    results/stage6/fits.csv        one row per fit
          results/stage6/perplexity.csv  one row per (policy, r)
          results/stage6/curves.npz      every HadNet loss curve, key = fit_id
          ~/.cache/hadamard-gpt2-compression/gpt2/   fitted matrices, outside the repository
Runtime   not yet measured; estimated about 3 hours on an RTX 4050 laptop GPU
          (the v2.1 estimate for the same grid).

Run:  python experiments/stage6_lr_all_matrices.py
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, so `src` imports

import numpy as np
import torch

from src.extension import CACHE_ROOT, Bench, fit_grid, policies, policy_row
from src.gpt2 import SEED
from src.paths import RESULTS_DIR, write_csv

# ---- settings -------------------------------------------------------------
RANKS = [64, 128, 256]
COMPRESSED_LAYERS = range(2, 12)         # blocks 0 and 1 stay uncompressed, as stage 3
LRS = [0.1, 0.03, 0.01]                  # 0.1 is the paper's; 0.03 and 0.01 are this project's
STAGE3_CSV = RESULTS_DIR / "stage3" / "activation_aware.csv"
OUT = RESULTS_DIR / "stage6"
# ---------------------------------------------------------------------------


def stage3_perplexities():
    """{(method, r): perplexity} from stage 3 (one value per (method, r), repeated on its 20 rows)."""
    with open(STAGE3_CSV, newline="") as f:
        return {(row["method"], int(row["r"])): float(row["perplexity"]) for row in csv.DictReader(f)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 6: learning-rate fix on all 20 matrices of blocks 2-11.")
    ap.add_argument("--cache", type=Path, default=CACHE_ROOT, help="root of the fit cache")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    t0 = time.time()
    bench = Bench("gpt2", args.cache)
    baseline = bench.perplexity()
    print(f"uncompressed perplexity {baseline:.2f}", flush=True)
    stage3 = stage3_perplexities()

    # ---- 1. gate ----
    ppl_rows = []
    for r in RANKS:
        for method in ("svd", "svd_w"):
            chosen = {(l, n): bench.fit(l, n, r, method) for l in COMPRESSED_LAYERS for n in bench.matrices}
            ppl, rows = bench.evaluate(chosen)
            ppl_rows.append(policy_row(bench, f"ref_{method}", r, ppl, rows, stage3[(method, r)]))
            ok = f"{ppl:.2f}" == f"{stage3[(method, r)]:.2f}"
            print(f"GATE r={r:3d} {method:6s} {ppl:9.2f}  stage 3 {stage3[(method, r)]:9.2f}  "
                  f"{'match' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                sys.exit("stage 3 not reproduced for a deterministic method; see the docstring")
    write_csv(ppl_rows, OUT / "perplexity.csv")

    # ---- 2. the fit grid (cached svd / svd_w fits are reused) ----
    fits = fit_grid(bench, COMPRESSED_LAYERS, RANKS, LRS)
    write_csv([f["row"] for f in fits.values()], OUT / "fits.csv")
    np.savez_compressed(OUT / "curves.npz", **{k: np.asarray(f["hist"], dtype=np.float32)
                                               for k, f in fits.items() if f["hist"] is not None})
    print(f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- 3. policies, then perplexity ----
    reference = {"ref_hadamard": "hadamard", "ref_hadamard_w": "hadamard_w"}
    for r in RANKS:
        for policy, chosen in policies(fits, COMPRESSED_LAYERS, bench.matrices, r, LRS).items():
            if policy in ("ref_svd", "ref_svd_w"):
                continue                                            # measured in the gate
            ppl, rows = bench.evaluate(chosen)
            ref = stage3[(reference[policy], r)] if policy in reference else ""
            ppl_rows.append(policy_row(bench, policy, r, ppl, rows, ref))
            print(f"PPL r={r:3d} {policy:22s} {ppl:9.2f}" + (f"  stage 3 {ref:9.2f}" if ref != "" else ""),
                  flush=True)
            write_csv(ppl_rows, OUT / "perplexity.csv")

    restored = bench.perplexity()
    print(f"restored model perplexity {restored:.2f} (before: {baseline:.2f})", flush=True)
    assert f"{restored:.2f}" == f"{baseline:.2f}"
    print(f"done in {(time.time() - t0) / 60:.1f} min")
