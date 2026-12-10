"""
Checks for the extension code: src/models.py and src/extension.py (docs/EXTENSION.md).
Run:  python tests/checks_extension.py   (CPU, no downloads: tiny randomly initialised models)

tests/checks.py is unchanged and still covers the library of stages 1-5.

 E1  each adapter's get_weight is the (out, in) matrix the layer applies: module(x) = x W^T + b
 E2  set_weight(get_weight(.)) round-trips exactly, and set_weight writes what get_weight reads
 E3  the Gram hook gives X^T X of the inputs the layer actually sees
 E4  for GPT-2, models.get_weight / perplexity / collect_gram_matrices equal src/gpt2.py's
 E5  converged() on synthetic curves; fit_id naming
 E6  policies() picks per the stated rules on a synthetic fit table
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, so `src` imports

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM, OPTConfig, OPTForCausalLM

import src.gpt2 as gpt2
from src import models
from src.extension import STEPS, converged, fit_id, policies

torch.manual_seed(42)
DEV = gpt2.DEVICE


def tiny(name):
    """A 2-block model with the real architecture of SPECS[name], random weights, d=32, ffn=128, context 64."""
    if name == "gpt2":
        m = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=32, n_head=2, n_inner=128, n_positions=64, vocab_size=100))
    elif name == "pythia-160m":
        m = GPTNeoXForCausalLM(GPTNeoXConfig(num_hidden_layers=2, hidden_size=32, num_attention_heads=2,
                                             intermediate_size=128, max_position_embeddings=64, vocab_size=100))
    else:
        m = OPTForCausalLM(OPTConfig(num_hidden_layers=2, hidden_size=32, num_attention_heads=2, ffn_dim=128,
                                     word_embed_proj_dim=32, max_position_embeddings=64, vocab_size=100))
    return m.to(DEV).eval()


for name, spec in models.SPECS.items():
    model = tiny(name)

    # E1: orientation
    for layer in models.layers(model, spec):
        for mat in spec.matrices:
            mod = models.mlp_module(model, spec, layer, mat)
            W = models.get_weight(model, spec, layer, mat)                 # (out, in)
            x = torch.randn(5, W.shape[1], device=DEV)
            with torch.no_grad():
                assert torch.allclose(mod(x), x @ W.T + mod.bias, atol=1e-5), (name, layer, mat)
    shapes = [tuple(models.get_weight(model, spec, 0, m).shape) for m in spec.matrices]
    assert shapes == [(128, 32), (32, 128)], (name, shapes)

    # E2: round trip, and set then get
    W = models.get_weight(model, spec, 1, spec.matrices[1])
    models.set_weight(model, spec, 1, spec.matrices[1], W)
    assert torch.equal(models.get_weight(model, spec, 1, spec.matrices[1]), W)
    Z = torch.randn_like(W)
    models.set_weight(model, spec, 1, spec.matrices[1], Z)
    assert torch.equal(models.get_weight(model, spec, 1, spec.matrices[1]), Z)
    models.set_weight(model, spec, 1, spec.matrices[1], W)

    # E3: Gram hook against inputs captured independently
    ids = torch.randint(0, 100, (3, 16))
    grams = models.collect_gram_matrices(model, spec, ids)
    seen = []
    mod = models.mlp_module(model, spec, 1, spec.matrices[1])
    h = mod.register_forward_hook(lambda m, a, o: seen.append(a[0].detach().double().reshape(-1, a[0].size(-1))))
    with torch.no_grad():
        for seq in ids:
            model(seq[None, :].to(DEV))
    h.remove()
    X = torch.cat(seen)
    assert torch.allclose(grams[(1, spec.matrices[1])], X.T @ X, rtol=1e-10, atol=1e-8), name
    assert len(grams) == 2 * len(spec.matrices)
    print(f"E1-E3 {name}: orientation, round trip and Gram matrices ok")

# E4: GPT-2 through the adapter equals src/gpt2.py (gpt2.py hard-codes 12 blocks, so compare block 0-1 by hand)
model = tiny("gpt2")
spec = models.SPECS["gpt2"]
for layer in range(2):
    for mat in spec.matrices:
        assert torch.equal(models.get_weight(model, spec, layer, mat), gpt2.get_weight(model, layer, mat))
ids = torch.randint(0, 100, (1, 300))
p_adapter, p_original = models.perplexity(model, ids), gpt2.perplexity(model, ids)
assert p_adapter == p_original, (p_adapter, p_original)
print(f"E4 gpt2: adapter weights and perplexity equal src/gpt2.py ({p_adapter:.4f})")

# E5: convergence rule and names
flat = [1.0] * 2000
falling = list(np.linspace(2.0, 1.0, 2000))
assert converged(flat) and not converged(falling)
assert converged(list(np.linspace(1.0005, 1.0, 2000)))            # 0.05% over the whole curve
assert fit_id(3, "c_fc", 64, "svd") == "h3.c_fc_r64_svd"
assert fit_id(3, "c_fc", 64, "hadamard_w", 0.03, STEPS) == "h3.c_fc_r64_hadamard_w_lr0.03_s2000"
print("E5 converged() and fit_id ok")

# E6: policies on a synthetic table
layers, mats, r, lrs = [2, 3], ["a", "b"], 64, [0.1, 0.03, 0.01]
fits = {}
def add(l, n, method, lr="", steps="", werr=0.5, wloss=1.0):
    key = fit_id(l, n, r, method, lr, steps)
    fits[key] = dict(row=dict(fit_id=key, layer=l, matrix=n, r=r, method=method, lr=lr, steps=steps,
                              weight_error=werr, weighted_loss_Gfit=wloss), hist=None, path=None)
for l in layers:
    for n in mats:
        add(l, n, "svd"); add(l, n, "svd_w")
        for lr in lrs:
            add(l, n, "hadamard", lr, STEPS, werr={0.1: 0.5, 0.03: 0.4, 0.01: 0.45}[lr])
            add(l, n, "hadamard_w", lr, STEPS, wloss={0.1: 3.0, 0.03: 2.0, 0.01: 2.5}[lr])
add(3, "b", "hadamard_w", 0.03, 5000, wloss=1.5)                    # a re-run that improved
pol = policies(fits, layers, mats, r, lrs)
assert set(pol) == {"ref_svd", "ref_svd_w", "ref_hadamard", "ref_hadamard_w", "B_hadamard_w_lr0.03",
                    "B_hadamard_w_lr0.01", "C_hadamard_w_select", "D_hadamard_lr0.03"}, sorted(pol)
C = pol["C_hadamard_w_select"]
assert C[(2, "a")]["row"]["fit_id"].endswith("lr0.03_s2000")
assert C[(3, "b")]["row"]["fit_id"].endswith("lr0.03_s5000")
print("E6 policies ok")

print("All extension checks passed.")
