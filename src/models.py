"""
Model adapters for the extension (docs/EXTENSION.md): the same test bench as
src/gpt2.py, for any of the models in SPECS.

src/gpt2.py is left exactly as stages 1-5 ran it. This file re-implements its
four model-specific pieces behind one interface, so that stages 6 and 7 can run
the same protocol on a second model:

    mlp_module / get_weight / set_weight   the MLP matrices, always seen in (out, in)
    collect_gram_matrices                  G = X^T X of each MLP matrix's inputs
    perplexity                             WikiText-2 test perplexity, same windows
    total_params / model_megabytes         storage accounting

Everything else (load_test_tokens, load_calibration_tokens) is model-agnostic in
src/gpt2.py and is re-exported from here unchanged.

For "gpt2" every function here must give exactly what src/gpt2.py gives;
experiments/stage7_second_model.py checks that against results/stage3 before
it runs any other model (--model gpt2).

All three models have 768 x 3072 MLP matrices in 12 blocks, so storage shares
(2r(m+n) numbers per matrix) are identical across them.
"""

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.gpt2 import DEVICE, STRIDE, load_calibration_tokens, load_test_tokens  # noqa: F401 (re-exported)

MAX_WINDOW = 1024   # GPT-2's context; used for every model so that perplexities share one protocol


@dataclass(frozen=True)
class ModelSpec:
    """Where one model keeps its MLP matrices.

    hub_id     Hugging Face Hub id.
    blocks     attribute path from the model to its list of transformer blocks.
    mlp        attribute path from one block to the module holding the two matrices ("" = the block itself).
    matrices   (input-side name, output-side name): the up-projection (768 -> 3072) and
               the down-projection (3072 -> 768). Stage 1-5 names for GPT-2: c_fc, c_proj.
    conv1d     True if the matrices are transformers' Conv1D, stored (in, out) (GPT-2 only);
               False for nn.Linear, stored (out, in).
    """
    hub_id: str
    blocks: str
    mlp: str
    matrices: tuple
    conv1d: bool


SPECS = {
    # transformers/models/gpt2/modeling_gpt2.py: GPT2Block.mlp (GPT2MLP) .c_fc / .c_proj, Conv1D
    "gpt2": ModelSpec("gpt2", "transformer.h", "mlp", ("c_fc", "c_proj"), True),
    # transformers/models/gpt_neox/modeling_gpt_neox.py: GPTNeoXLayer.mlp (GPTNeoXMLP)
    # .dense_h_to_4h / .dense_4h_to_h, nn.Linear. Pythia uses a parallel residual, so the
    # MLP's input is LayerNorm(h), not LayerNorm(h + attn(h)); the hooks see whatever it is.
    "pythia-160m": ModelSpec("EleutherAI/pythia-160m", "gpt_neox.layers", "mlp",
                             ("dense_h_to_4h", "dense_4h_to_h"), False),
    # transformers/models/opt/modeling_opt.py: OPTDecoderLayer .fc1 / .fc2 (no mlp submodule), nn.Linear
    "opt-125m": ModelSpec("facebook/opt-125m", "model.decoder.layers", "",
                          ("fc1", "fc2"), False),
}


def _get_path(obj, path):
    for part in filter(None, path.split(".")):
        obj = getattr(obj, part)
    return obj


def load(name):
    """Load model (eval, on DEVICE, float32) and tokenizer for SPECS[name]. Returns (model, tokenizer, spec)."""
    spec = SPECS[name]
    model = AutoModelForCausalLM.from_pretrained(spec.hub_id, dtype=torch.float32).to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(spec.hub_id)
    return model, tokenizer, spec


def layers(model, spec):
    """range over the model's transformer blocks."""
    return range(len(_get_path(model, spec.blocks)))


def mlp_module(model, spec, layer, name):
    """The Conv1D / nn.Linear module of one MLP matrix."""
    block = _get_path(model, spec.blocks)[layer]
    return getattr(_get_path(block, spec.mlp), name)


def get_weight(model, spec, layer, name):
    """One MLP matrix in the (out, in) layout, as src/gpt2.get_weight returns it. A copy."""
    w = mlp_module(model, spec, layer, name).weight.detach()
    return (w.T if spec.conv1d else w).clone()


def set_weight(model, spec, layer, name, X):
    """Copy a dense (out, in) matrix into one MLP matrix. Inverse of get_weight."""
    w = mlp_module(model, spec, layer, name).weight
    with torch.no_grad():
        w.copy_(X.T if spec.conv1d else X)


def perplexity(model, input_ids):
    """WikiText-2 perplexity with src/gpt2.perplexity's algorithm, window min(1024, context), stride 512.

    Identical to src/gpt2.perplexity for GPT-2 (whose context is 1024). For models with a
    longer context the window is still 1024, so every model is scored the same way.
    Source: as src/gpt2.perplexity (Hugging Face, "Perplexity of fixed-length models").
    """
    max_length = min(MAX_WINDOW, model.config.max_position_embeddings)
    seq_len = input_ids.size(1)
    nll_sum, n_tokens, prev_end_loc = 0.0, 0, 0
    for begin_loc in range(0, seq_len, STRIDE):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        window = input_ids[:, begin_loc:end_loc].to(DEVICE)
        target_ids = window.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            neg_log_likelihood = model(window, labels=target_ids).loss
        num_loss_tokens = (target_ids != -100).sum().item() - target_ids.size(0)
        nll_sum += neg_log_likelihood.item() * num_loss_tokens
        n_tokens += num_loss_tokens
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break
    return float(np.exp(nll_sum / n_tokens))


def _add_to_gram(module, args, output):
    """Forward hook: add X^T X of this call's input (any leading shape) to module.G, in float64."""
    X = args[0].detach().double().reshape(-1, args[0].size(-1))
    if module.G is None:
        module.G = torch.zeros(X.size(1), X.size(1), dtype=torch.float64, device=X.device)
    module.G += X.T @ X


def collect_gram_matrices(model, spec, calibration_ids, which=None):
    """G = X^T X of the inputs to each MLP matrix over all calibration tokens, from the model as it is now.

    Same as src/gpt2.collect_gram_matrices, for any spec.
    Args:    which: iterable of (layer, name) to collect (default: every MLP matrix).
    Returns: {(layer, name): G (in, in) float64 on DEVICE}.
    """
    if which is None:
        which = [(l, n) for l in layers(model, spec) for n in spec.matrices]
    handles = []
    for layer, name in which:
        module = mlp_module(model, spec, layer, name)
        module.G = None
        handles.append(module.register_forward_hook(_add_to_gram))
    with torch.no_grad():
        for sequence in calibration_ids:
            model(sequence[None, :].to(DEVICE))
    for h in handles:
        h.remove()
    grams = {}
    for layer, name in which:
        module = mlp_module(model, spec, layer, name)
        grams[(layer, name)] = module.G
        del module.G
    return grams


def total_params(model):
    """All parameters of the model (tied weights counted once, as nn.Module.parameters() does)."""
    return sum(p.numel() for p in model.parameters())


def model_megabytes(model, spec, r, compressed):
    """Stored float32 size (10^6 bytes) when the (layer, name) pairs in `compressed` are kept as 2r(m+n) numbers.

    Same accounting as src/methods.model_megabytes, read from the model instead of GPT-2 constants.
    """
    params = total_params(model)
    for layer, name in compressed:
        out_f, in_f = get_weight(model, spec, layer, name).shape
        params += -out_f * in_f + 2 * r * (out_f + in_f)
    return params * 4 / 1e6
