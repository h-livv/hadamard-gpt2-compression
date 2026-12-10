"""
Stage 7 (extension): the GPT-2 findings on a second model. Plan: docs/EXTENSION.md.

Runs the protocol of stages 1, 2 and 3 (and stage 6's learning-rate grid) on another model
through src/models.py. Pythia-160M and OPT-125M have 12 blocks of 768 x 3072 MLP matrices,
like GPT-2 small, so every storage share is the same as in stages 1-6.

Parts (--parts, comma-separated; run in this order, each writes its own files):
    spectra      singular values of every MLP matrix; per r, SVD(2r) error and Prop 3.5's
                 bound on HadNet's possible gain (both / ||A||^2); top-10% energy share.
                 Tests "flat MLP spectra" (REPORT stage 5.1) on this model. No GPU-heavy work.
    sensitivity  one matrix at a time, SVD(2r) at --sensitivity-r (default 64), scored by the
                 CALIBRATION loss (train windows), never the test set. Stage 2 picked blocks 0-1
                 from single-matrix test perplexity on GPT-2; this gives a test-free way to see
                 whether the same blocks are fragile here. It reports; it does not choose.
    plain        stage 1/2 protocol: all MLP matrices, plain SVD(2r) vs HadNet(r) at the paper's
                 settings, r = 8 ... 256, one test perplexity per (method, r).
    aware        stage 3 + stage 6 protocol: blocks not in --keep-whole (default 0,1, the
                 GPT-2 choice, fixed in advance), r = 64, 128, 256, the four methods with HadNet
                 at --lrs, 5000-step re-runs, then src/extension.py `policies` and perplexity.

With --model gpt2 the deterministic rows are checked against stages 1 and 3 (svd in plain,
svd and svd_w in aware) and the run stops on a mismatch. Run that once first: it is the check
that src/models.py reproduces src/gpt2.py.

Reads     the model and WikiText-2 from the Hugging Face Hub (cached after first use);
          results/stage1, results/stage3 (gpt2 only).
Writes    results/stage7/<model>/spectra.npz, spectra.csv, sensitivity.csv,
          plain.csv, aware_fits.csv, aware_perplexity.csv, aware_curves.npz
          ~/.cache/hadamard-gpt2-compression/<model>/   fitted matrices, outside the repository
Runtime   not yet measured. Rough estimates on an RTX 4050 laptop GPU, from stages 1-3 and 6:
          spectra < 1 min, sensitivity ~5 min, plain ~1.5 h, aware ~3 h.

Run:  python experiments/stage7_second_model.py --model gpt2 --parts plain,aware --methods svd,svd_w
      python experiments/stage7_second_model.py --model pythia-160m
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, so `src` imports

import numpy as np
import torch

from src.extension import CACHE_ROOT, HADNET, METHODS, STEPS, Bench, fit_grid, policies, policy_row
from src.gpt2 import SEED
from src.models import SPECS
from src.paths import RESULTS_DIR, write_csv

# ---- settings -------------------------------------------------------------
PLAIN_RANKS = [8, 16, 32, 64, 128, 256]   # stage 1 (8-64) and stage 2 (128, 256)
AWARE_RANKS = [64, 128, 256]              # stage 3
SPECTRA_RANKS = PLAIN_RANKS
TOP_SHARE = 0.10                          # "top 10% of singular values hold x% of the energy" (REPORT 5.1)
PAPER_LR = 0.1
# ---------------------------------------------------------------------------


def stage_perplexities(path, method_col="method"):
    """{(method, r): perplexity} from a stage CSV whose rows repeat one perplexity per (method, r)."""
    with open(path, newline="") as f:
        return {(row[method_col], int(row["r"])): float(row["perplexity"]) for row in csv.DictReader(f)}


def gate(model_name, label, ppl, reference):
    """For gpt2 only: stop unless ppl equals the stage 1/3 value to 2 decimals."""
    if model_name != "gpt2":
        return
    ok = f"{ppl:.2f}" == f"{reference:.2f}"
    print(f"GATE {label:24s} {ppl:9.2f}  reference {reference:9.2f}  {'match' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        sys.exit("src/models.py does not reproduce the GPT-2 stages; fix that before any other model")


def part_spectra(bench, out):
    rows, arrays = [], {}
    for layer in bench.layers:
        for name in bench.matrices:
            s = torch.linalg.svdvals(bench.weight(layer, name).double()).cpu().numpy()   # descending
            arrays[f"h{layer}.{name}"] = s
            energy = s ** 2
            total = energy.sum()
            k_top = max(1, int(round(TOP_SHARE * len(s))))
            row = dict(model=bench.name, layer=layer, matrix=name, n_singular=len(s),
                       top10_energy_share=energy[:k_top].sum() / total)
            for r in SPECTRA_RANKS:
                k = 2 * r
                row[f"svd2r_err2_r{r}"] = energy[k:].sum() / total                         # ||A - A_2r||^2 / ||A||^2
                row[f"prop35_bound_r{r}"] = energy[k:min(r * r, len(s))].sum() / total    # 0 when r^2 <= 2r
            rows.append(row)
    np.savez_compressed(out / "spectra.npz", **arrays)
    write_csv(rows, out / "spectra.csv")
    print(f"spectra: mean top-10% energy share {np.mean([r['top10_energy_share'] for r in rows]):.3f}", flush=True)


def part_sensitivity(bench, out, r):
    base = bench.calibration_loss()
    rows = [dict(model=bench.name, layer=-1, matrix="", r=0, calibration_loss=base, delta=0.0)]
    for layer in bench.layers:
        for name in bench.matrices:
            loss, _ = bench.evaluate({(layer, name): bench.fit(layer, name, r, "svd")}, score="calibration")
            rows.append(dict(model=bench.name, layer=layer, matrix=name, r=r, calibration_loss=loss,
                             delta=loss - base))
            print(f"sensitivity h{layer}.{name:14s} r={r}  calibration loss {loss:.4f} (+{loss - base:.4f})",
                  flush=True)
            write_csv(rows, out / "sensitivity.csv")


def part_plain(bench, out, methods):
    every = [(l, n) for l in bench.layers for n in bench.matrices]
    ref = stage_perplexities(RESULTS_DIR / "stage1" / "results.csv") if bench.name == "gpt2" else {}
    rows = [dict(model=bench.name, method="baseline", r=0, perplexity=bench.perplexity(),
                 model_mb=bench.megabytes(0, []), mean_weight_error=0.0, mean_output_error=0.0)]
    for r in PLAIN_RANKS:
        for method in methods:
            lr, steps = (PAPER_LR, STEPS) if method == "hadamard" else ("", "")
            chosen = {key: bench.fit(*key, r, method, lr, steps) for key in every}
            ppl, fit_rows = bench.evaluate(chosen)
            rows.append(dict(model=bench.name, method=method, r=r, perplexity=ppl,
                             model_mb=bench.megabytes(r, every),
                             mean_weight_error=float(np.mean([f["weight_error"] for f in fit_rows])),
                             mean_output_error=float(np.mean([f["output_error"] for f in fit_rows]))))
            print(f"plain {method:9s} r={r:3d}  perplexity {ppl:10.2f}", flush=True)
            write_csv(rows, out / "plain.csv")
            if method == "svd" and (method, r) in ref:
                gate(bench.name, f"stage 1 svd r={r}", ppl, ref[(method, r)])


def part_aware(bench, out, keep_whole, lrs, methods):
    layers = [l for l in bench.layers if l not in keep_whole]
    ref = stage_perplexities(RESULTS_DIR / "stage3" / "activation_aware.csv") if bench.name == "gpt2" else {}
    ppl_rows = []
    # deterministic methods first, so that the gpt2 gate fails early
    for r in AWARE_RANKS:
        for method in [m for m in ("svd", "svd_w") if m in methods]:
            chosen = {(l, n): bench.fit(l, n, r, method) for l in layers for n in bench.matrices}
            ppl, rows = bench.evaluate(chosen)
            ppl_rows.append(policy_row(bench, f"ref_{method}", r, ppl, rows, ref.get((method, r), "")))
            print(f"aware ref_{method:6s} r={r:3d}  perplexity {ppl:10.2f}", flush=True)
            write_csv(ppl_rows, out / "aware_perplexity.csv")
            if (method, r) in ref:
                gate(bench.name, f"stage 3 {method} r={r}", ppl, ref[(method, r)])
    if not set(HADNET) & set(methods):
        return
    fits = fit_grid(bench, layers, AWARE_RANKS, lrs, methods)
    write_csv([f["row"] for f in fits.values()], out / "aware_fits.csv")
    np.savez_compressed(out / "aware_curves.npz", **{k: np.asarray(f["hist"], dtype=np.float32)
                                                     for k, f in fits.items() if f["hist"] is not None})
    if set(methods) != set(METHODS):
        print("aware: policies need all four methods; skipped", flush=True)
        return
    for r in AWARE_RANKS:
        for policy, chosen in policies(fits, layers, bench.matrices, r, lrs).items():
            if policy in ("ref_svd", "ref_svd_w"):
                continue
            ppl, rows = bench.evaluate(chosen)
            ppl_rows.append(policy_row(bench, policy, r, ppl, rows))
            print(f"aware {policy:22s} r={r:3d}  perplexity {ppl:10.2f}", flush=True)
            write_csv(ppl_rows, out / "aware_perplexity.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 7: the GPT-2 protocol on a second model.")
    ap.add_argument("--model", default="pythia-160m", choices=sorted(SPECS))
    ap.add_argument("--parts", default="spectra,sensitivity,plain,aware")
    ap.add_argument("--methods", default=",".join(METHODS),
                    help="subset of svd,svd_w,hadamard,hadamard_w (plain uses svd and hadamard only)")
    ap.add_argument("--lrs", default="0.1,0.03,0.01", help="HadNet learning rates for the aware part")
    ap.add_argument("--keep-whole", default="0,1", help="blocks left uncompressed in the aware part")
    ap.add_argument("--sensitivity-r", type=int, default=64)
    ap.add_argument("--cache", type=Path, default=CACHE_ROOT, help="root of the fit cache")
    args = ap.parse_args()

    parts = args.parts.split(",")
    methods = [m for m in args.methods.split(",") if m]
    unknown = set(parts) - {"spectra", "sensitivity", "plain", "aware"} or set(methods) - set(METHODS)
    if unknown:
        sys.exit(f"unknown part or method: {sorted(unknown)}")
    lrs = [float(x) for x in args.lrs.split(",")]
    keep_whole = {int(x) for x in args.keep_whole.split(",") if x}

    torch.manual_seed(SEED)
    t0 = time.time()
    out = RESULTS_DIR / "stage7" / args.model
    out.mkdir(parents=True, exist_ok=True)
    bench = Bench(args.model, args.cache)
    baseline = bench.perplexity()
    print(f"{args.model}: uncompressed perplexity {baseline:.2f}", flush=True)

    if "spectra" in parts:
        part_spectra(bench, out)
    if "sensitivity" in parts:
        part_sensitivity(bench, out, args.sensitivity_r)
    if "plain" in parts:
        part_plain(bench, out, [m for m in ("svd", "hadamard") if m in methods])
    if "aware" in parts:
        part_aware(bench, out, keep_whole, lrs, methods)

    restored = bench.perplexity()
    print(f"restored model perplexity {restored:.2f} (before: {baseline:.2f})", flush=True)
    assert f"{restored:.2f}" == f"{baseline:.2f}"
    print(f"done in {(time.time() - t0) / 60:.1f} min")
