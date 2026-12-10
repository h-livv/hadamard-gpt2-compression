# Extension: stages 6 and 7

Two experiments that close the main gaps in [REPORT.md](REPORT.md) before writing it up as a paper. Nothing in stages 1–5 is changed: their code, results, figures and `tests/checks.py` are as they were at tag `v2-final`. The extension only adds files.

| Stage | Question | Script | Status |
|---|---|---|---|
| 6 | Does stage 5.5's learning-rate result (weighted HadNet beats whitened SVD by 24–26% on block 5 `c_proj`) hold on all 20 matrices of blocks 2–11, and does it change perplexity at r = 64, 128, 256? (REPORT, open question 1) | `experiments/stage6_lr_all_matrices.py` | written, not run |
| 7 | Do the GPT-2 findings hold on a second model? (REPORT, limitation "one model") | `experiments/stage7_second_model.py` | written, not run |

## Files added

| File | What it is |
|---|---|
| `src/models.py` | Model adapters for `gpt2`, `pythia-160m` and `opt-125m`. They re-implement the model-specific parts of `src/gpt2.py` (weights in (out, in), Gram hooks, perplexity, storage) behind one interface. `src/gpt2.py` itself is untouched. |
| `src/extension.py` | Shared machinery for both stages: `Bench` (a loaded model with its Gram matrices and a fit cache), `fit_grid`, and the fixed selection `policies`. Fits follow stage 3's `compress` exactly; only the learning rate and number of steps are exposed, and the loss curve is kept. |
| `experiments/stage6_lr_all_matrices.py` | Stage 6. Rebuilt from the reverted v2.1 script (commit `1d6e398`, `experiments/lr_rerun.py`). |
| `experiments/stage7_second_model.py` | Stage 7, in four parts: `spectra`, `sensitivity`, `plain`, `aware`. |
| `tests/checks_extension.py` | Offline checks E1–E6 of the new code. They use tiny random models, so they need no downloads and no GPU. |

## Order to run

```
python tests/checks.py                      # unchanged; must still pass
python tests/checks_extension.py            # E1-E6, CPU, no downloads

# Stage 6. Its first step is a gate: svd and svd_w must reproduce stage 3 to 2 decimals.
python experiments/stage6_lr_all_matrices.py

# Stage 7, adapter gate: GPT-2 through src/models.py must reproduce stages 1 and 3 (svd, svd_w).
python experiments/stage7_second_model.py --model gpt2 --parts plain,aware --methods svd,svd_w

# Stage 7 proper
python experiments/stage7_second_model.py --model pythia-160m
```

**Runtimes.** None of these has been measured yet. Rough estimates for the RTX 4050, extrapolated from stages 1–3 and the v2.1 plan:

| Run | Estimate |
|---|---|
| Stage 6 | about 3 h |
| Stage 7 gate on GPT-2 | about 15 min |
| Stage 7 `spectra` | under 1 min |
| Stage 7 `sensitivity` | about 5 min |
| Stage 7 `plain` | about 1.5 h |
| Stage 7 `aware` | about 3 h |

Fitted matrices are cached under `~/.cache/hadamard-gpt2-compression/<model>/`, outside the repository. Expect 2–3 GB per model. An interrupted run resumes from the cache, and `--cache` moves it. Stage 6 and the stage 7 GPT-2 gate share the `gpt2/` cache.

## Decision rules, fixed before any result

1. **No test-set tuning.** Every choice of learning rate or fit uses calibration-side quantities only: the plain fit loss, or the G_fit-weighted loss on the 64 × 512 train windows. The test perplexity of every policy is reported, including the ones that lose.
2. **Policies** (`src/extension.py`, `policies`):
   - `ref_svd`, `ref_svd_w`: stage 3's two SVD methods.
   - `ref_hadamard`, `ref_hadamard_w`: plain and weighted HadNet at the paper's lr 0.1.
   - `B_hadamard_w_lr0.03`, `B_hadamard_w_lr0.01`: weighted HadNet at a fixed lr, on every matrix.
   - `C_hadamard_w_select`: per matrix, the weighted HadNet fit with the lowest weighted calibration loss, across every lr and step budget.
   - `D_hadamard_lr*`: plain HadNet at the lr with the lowest mean plain error.
3. **Convergence.** A HadNet fit is converged if its best loss fell by less than 0.1% over its last 200 steps. Every unconverged 2000-step fit is re-run for 5000 steps from the same start, and both results are kept.
4. **Stage 7's protected blocks.** These are 0 and 1, GPT-2's choice, fixed in advance. The `sensitivity` part scores single-matrix damage on the calibration loss only. It reports whether the same blocks are fragile in the new model, but it never selects them.
5. **Gates.** Deterministic methods (svd, svd_w) must reproduce stage 3, and for the adapter also stage 1, to 2 decimals. Otherwise the run stops.
   - Weighted HadNet at lr 0.1 is reported next to stage 3's value but is not gated. Stage 3 used the transposed loss form, which takes a different float32 path (REPORT, Reproduction). The v2.1 attempt measured 89.00 against 90.04 at r = 64.

## How the results feed the paper

| Outcome of stage 6 | Framing |
|---|---|
| `C_hadamard_w_select` or `B_*` beats `ref_svd_w` on perplexity at r = 128 or 256 | Positive result: properly fitted Hadamard beats the strongest SVD baseline at equal storage on transformer weights. |
| It improves on `ref_hadamard_w` but stays behind `ref_svd_w` | Mixed result: stage 3's failure was optimisation, but the Hadamard form still loses to whitened SVD on perplexity. |
| No improvement | Analysis paper: the comparison at equal storage, and the spectrum as the deciding factor. Stage 5.5 is reported as a single-matrix effect. |

Stage 7 answers whether each claim is specific to GPT-2:
- `spectra` tests the flat MLP spectra and Prop 3.5.
- `plain` tests HadNet's lower weight error alongside broken models at low r.
- `aware` tests whether fitting on real inputs is the largest effect, and repeats stage 6.

## Not included

- **Error bars across calibration samples.** The calibration seed is the constant `SEED` in `src/gpt2.py`. Varying it would mean changing stage 1–5 code, so it was left out.
- **Fine-tuning after compression,** and recomputing calibration from a partly compressed model (REPORT, open question 6).
- **Pythia checkpoint.** `EleutherAI/pythia-160m` loads the default revision (the final checkpoint). Record the resolved commit hash when stage 7 is run.
