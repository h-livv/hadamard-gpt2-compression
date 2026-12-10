"""
Shared machinery of the extension stages 6 and 7 (docs/EXTENSION.md).

    Bench        one loaded model with its test tokens, calibration Gram matrices and
                 a fit cache; fit / evaluate / perplexity / calibration_loss
    fit_grid     the 2000-step fits of stage 6's grid, plus 5000-step re-runs of
                 every unconverged HadNet fit
    run_policies the fixed, calibration-only selection rules, then test perplexity

Fits follow stage 3 exactly (src/methods.py `compress`): plain fits on the (out, in)
matrix, weighted fits on its transpose with G_fit on the row index, float32 on the
GPU, whitened SVD in float64, the paper's HadNet start and schedule. Only lr and the
number of steps are exposed, and the loss curve is kept.

Every fitted matrix is written to the cache as a dense (out, in) tensor together with
its metrics; only the metrics stay in memory. The cache lives outside the repository
(CACHE_ROOT/<model>/, about 2-3 GB per model for the full grid), so an interrupted
run resumes where it stopped.
"""

import time
from pathlib import Path

import numpy as np
import torch

from src import models
from src.gpt2 import DEVICE
from src.hadamard import hadnet_fit, reconstruct, svd_truncate, weighted_error, whitened_svd
from src.methods import damped
from src.metrics import output_error, relative_error

HADNET = ("hadamard", "hadamard_w")
METHODS = ("svd", "svd_w") + HADNET            # stage 3's names
STEPS, LONG_STEPS = 2000, 5000                 # paper's budget; re-run budget for unconverged fits
WINDOW, TOLERANCE = 200, 1e-3                  # converged: best loss fell < 0.1% over the last 200 steps
CACHE_ROOT = Path.home() / ".cache" / "hadamard-gpt2-compression"


def converged(hist):
    """True if the best loss improved by less than TOLERANCE (relative) over the last WINDOW steps."""
    best = np.minimum.accumulate(np.asarray(hist))
    return bool((best[-WINDOW - 1] - best[-1]) / best[-WINDOW - 1] < TOLERANCE)


def fit_id(layer, name, r, method, lr="", steps=""):
    return f"h{layer}.{name}_r{r}_{method}" + (f"_lr{lr}_s{steps}" if method in HADNET else "")


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


class Bench:
    """One model, ready to be compressed and scored.

    On construction: loads the model, the WikiText-2 test tokens and the calibration
    tokens (64 x 512, train split, seed 42), and collects every MLP matrix's Gram
    matrix from the uncompressed model, as stage 3 does.
    """

    def __init__(self, model_name, cache_root=CACHE_ROOT):
        self.name = model_name
        self.model, self.tokenizer, self.spec = models.load(model_name)
        self.matrices = self.spec.matrices
        self.layers = models.layers(self.model, self.spec)
        self.input_ids = models.load_test_tokens(self.tokenizer)
        self.calibration_ids = models.load_calibration_tokens(self.tokenizer)
        self.grams = models.collect_gram_matrices(self.model, self.spec, self.calibration_ids)
        self.cache = Path(cache_root) / model_name
        self.cache.mkdir(parents=True, exist_ok=True)

    # ---- model access ----
    def weight(self, layer, name):
        return models.get_weight(self.model, self.spec, layer, name)          # (out, in)

    def set(self, layer, name, X):
        models.set_weight(self.model, self.spec, layer, name, X)

    def perplexity(self):
        return models.perplexity(self.model, self.input_ids)

    def calibration_loss(self):
        """Mean next-token NLL on the 64 calibration windows (train split). Used to choose, never to report."""
        total, n = 0.0, 0
        with torch.no_grad():
            for seq in self.calibration_ids:
                ids = seq[None, :].to(DEVICE)
                total += self.model(ids, labels=ids).loss.item() * (ids.size(1) - 1)
                n += ids.size(1) - 1
        return total / n

    def megabytes(self, r, compressed):
        return models.model_megabytes(self.model, self.spec, r, compressed)

    # ---- fitting ----
    def fit(self, layer, name, r, method, lr="", steps=""):
        """Fit (or load from the cache) one matrix. Returns {'row': metrics, 'hist': curve or None, 'path'}."""
        key = fit_id(layer, name, r, method, lr, steps)
        path = self.cache / f"{key}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu")
            return dict(row=saved["row"], hist=saved["hist"], path=path)
        X = self.weight(layer, name)                                         # (out, in)
        G = self.grams[(layer, name)]                                        # (in, in) float64, raw
        G_fit = damped(G)                                                    # (in, in) float32
        _sync()
        start = time.perf_counter()
        hist = None
        if method == "svd":
            A, B = svd_truncate(X, 2 * r)
            X_hat = A @ B
        elif method == "svd_w":
            A, B = whitened_svd(X.T.double(), 2 * r, G_fit.double())
            X_hat = (A @ B).T.float()
        elif method == "hadamard_w":
            *f, hist = hadnet_fit(X.T, r, max_epochs=steps, lr=lr, G=G_fit)
            X_hat = reconstruct(*f).detach().T
        elif method == "hadamard":
            *f, hist = hadnet_fit(X, r, max_epochs=steps, lr=lr)
            X_hat = reconstruct(*f).detach()
        else:
            raise ValueError(method)
        _sync()
        seconds = time.perf_counter() - start
        row = dict(
            model=self.name, fit_id=key, layer=layer, matrix=name, r=r, method=method, lr=lr, steps=steps,
            best_step=int(np.argmin(hist)) if hist else "", converged=converged(hist) if hist else "",
            weight_error=relative_error(X, X_hat),
            output_error=output_error(X.T, X_hat.T, G),                      # stage 3's column (raw G)
            weighted_loss_Gfit=weighted_error((X - X_hat).T, G_fit).item(),  # what hadamard_w minimises
            plain_loss=torch.linalg.norm(X - X_hat).item(),                  # what hadamard minimises
            seconds=seconds)
        torch.save(dict(row=row, X_hat=X_hat.cpu(), hist=hist), path)
        print(f"  {self.name} {key:44s} w_err {row['weight_error']:.4f}  out_err {row['output_error']:.4f}  "
              f"conv {row['converged']!s:5s} {seconds:6.1f}s", flush=True)
        return dict(row=row, hist=hist, path=path)

    def evaluate(self, chosen, score="perplexity"):
        """Write the chosen fits into the model, score it, restore every original matrix.

        Args:    chosen {(layer, name): fit}; score "perplexity" (test) or "calibration" (train windows).
        Returns: (score, [fit rows]).
        """
        originals = {}
        for (layer, name), fit in chosen.items():
            originals[(layer, name)] = self.weight(layer, name)
            X_hat = torch.load(fit["path"], map_location="cpu")["X_hat"]        # (out, in)
            self.set(layer, name, X_hat.to(DEVICE))
        value = self.perplexity() if score == "perplexity" else self.calibration_loss()
        for (layer, name), X in originals.items():
            self.set(layer, name, X)
        return value, [fit["row"] for fit in chosen.values()]


def fit_grid(bench, layers, ranks, lrs, methods=METHODS):
    """Every (matrix, r, method[, lr]) at STEPS, then LONG_STEPS re-runs of unconverged HadNet fits.

    Returns {fit_id: fit}. No perplexity is computed here.
    """
    fits = {}
    for layer in layers:
        for name in bench.matrices:
            for r in ranks:
                for method in methods:
                    for lr in (lrs if method in HADNET else [""]):
                        fit = bench.fit(layer, name, r, method, lr, STEPS if method in HADNET else "")
                        fits[fit["row"]["fit_id"]] = fit
    n_redo = 0
    for fit in list(fits.values()):
        row = fit["row"]
        if row["method"] in HADNET and row["converged"] is False and row["steps"] == STEPS:
            redo = bench.fit(row["layer"], row["matrix"], row["r"], row["method"], row["lr"], LONG_STEPS)
            fits[redo["row"]["fit_id"]] = redo
            n_redo += 1
    print(f"{bench.name}: {n_redo} unconverged fits re-run at {LONG_STEPS} steps", flush=True)
    return fits


def policy_row(bench, policy, r, ppl, rows, reference=""):
    return dict(model=bench.name, policy=policy, r=r, perplexity=ppl, reference_perplexity=reference,
                model_mb=bench.megabytes(r, [(row["layer"], row["matrix"]) for row in rows]),
                mean_output_error=float(np.mean([row["output_error"] for row in rows])),
                mean_weight_error=float(np.mean([row["weight_error"] for row in rows])),
                lrs_used="/".join(sorted({str(row["lr"]) for row in rows})),
                steps_used="/".join(sorted({str(row["steps"]) for row in rows})),
                fit_ids=";".join(row["fit_id"] for row in rows))


def policies(fits, layers, matrices, r, lrs):
    """The fixed selection rules of stage 6, as {policy name: {(layer, name): fit}}.

    Every rule uses calibration-side quantities only (plain or G_fit-weighted fit losses):
      ref_svd, ref_svd_w           stage 3's deterministic methods
      ref_hadamard, ref_hadamard_w HadNet at the paper's lr 0.1, 2000 steps (if 0.1 in lrs)
      B_hadamard_w_lr<lr>          weighted HadNet at one other lr, 2000 steps, every matrix
      C_hadamard_w_select          per matrix, the weighted HadNet fit (any lr, any steps)
                                   with the lowest weighted calibration loss
      D_hadamard_lr<lr>            plain HadNet at the lr with the lowest mean plain error
    """
    def pick(method, lr="", steps=""):
        return {(l, n): fits[fit_id(l, n, r, method, lr, steps)] for l in layers for n in matrices}

    out = {"ref_svd": pick("svd"), "ref_svd_w": pick("svd_w")}
    if 0.1 in lrs:
        out["ref_hadamard"] = pick("hadamard", 0.1, STEPS)
        out["ref_hadamard_w"] = pick("hadamard_w", 0.1, STEPS)
    for lr in lrs:
        if lr != 0.1:
            out[f"B_hadamard_w_lr{lr}"] = pick("hadamard_w", lr, STEPS)
    out["C_hadamard_w_select"] = {
        (l, n): min((f for f in fits.values() if f["row"]["layer"] == l and f["row"]["matrix"] == n
                     and f["row"]["r"] == r and f["row"]["method"] == "hadamard_w"),
                    key=lambda f: f["row"]["weighted_loss_Gfit"])
        for l in layers for n in matrices}
    mean_err = {lr: np.mean([fits[fit_id(l, n, r, "hadamard", lr, STEPS)]["row"]["weight_error"]
                             for l in layers for n in matrices]) for lr in lrs}
    lr_d = min(lrs, key=lambda lr: mean_err[lr])
    out[f"D_hadamard_lr{lr_d}"] = pick("hadamard", lr_d, STEPS)
    return out
