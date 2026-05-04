"""
model.py
========
Differentiable Logic models for Aging Conway's Game of Life.

GoL is Game Of Life

Contains:
  - Core building blocks (gates, wiring, layers, networks)
  - DLCAModel: feedforward baseline (not recurrent)
  - GoLPatchCell: Logic Memory Cell for 3x3 patches
  - GoLPatchCellFast: speed-optimized LMC with shared perception
  - GoLPatchLMC: full recurrent model wrapping GoLPatchCell
  - PerceptionUpdateNetwork: two-stage architecture with parallel kernels

Martin Watson, Bradley University, 2026
"""

import math
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


# =============================================================================
# GATE DEFINITIONS
# =============================================================================

GATE_NAMES = [
    "FALSE", "AND", "A^~B", "A", "~A^B", "B", "XOR", "OR",
    "NOR", "XNOR", "~B", "B->A", "~A", "A->B", "NAND", "TRUE",
]
TRIVIAL_GATES = {0, 15}
PASSTHROUGH_GATES = {3, 5, 10, 12}


# =============================================================================
# GATE COMPUTATION MODE
#
# USE_POLYNOMIAL_GATES = True:  Tensorized polynomial (faster, algebraically identical)
# USE_POLYNOMIAL_GATES = False: Original 16-gate stack (from thesis, slow, known to work)
# =============================================================================

USE_POLYNOMIAL_GATES = False  # Set to True for polynomial optimization


# --- Original: compute all 16 gates explicitly ---

def compute_all_16_gates_tnorm(a: torch.Tensor, b: torch.Tensor,
                                eps: float = 1e-7) -> torch.Tensor:
    """Compute all 16 boolean gates using product T-norm relaxation.
    Returns [batch, neurons, 16] with each gate's output."""
    # Clamp to avoid log(0) in downstream entropy calculations
    a = torch.clamp(a, eps, 1 - eps)
    b = torch.clamp(b, eps, 1 - eps)
    return torch.stack([
        torch.zeros_like(a),           # 0:  FALSE
        a * b,                          # 1:  AND
        a * (1 - b),                    # 2:  A ^ ~B
        a,                              # 3:  A
        (1 - a) * b,                    # 4:  ~A ^ B
        b,                              # 5:  B
        a + b - 2 * a * b,             # 6:  XOR
        a + b - a * b,                 # 7:  OR
        1 - (a + b - a * b),           # 8:  NOR
        1 - (a + b - 2 * a * b),       # 9:  XNOR
        1 - b,                          # 10: NOT B
        1 - b + a * b,                 # 11: B -> A
        1 - a,                          # 12: NOT A
        1 - a + a * b,                 # 13: A -> B
        1 - a * b,                      # 14: NAND
        torch.ones_like(a),            # 15: TRUE
    ], dim=-1)


# --- Polynomial: tensorized coefficient matrix ---

#     c0   c1   c2   c3
GATE_COEFFICIENTS = torch.tensor([
    [ 0.,  0.,  0.,  0.],  # 0:  FALSE
    [ 0.,  0.,  0.,  1.],  # 1:  AND          = a*b
    [ 0.,  1.,  0., -1.],  # 2:  A^~B         = a - a*b
    [ 0.,  1.,  0.,  0.],  # 3:  A
    [ 0.,  0.,  1., -1.],  # 4:  ~A^B         = b - a*b
    [ 0.,  0.,  1.,  0.],  # 5:  B
    [ 0.,  1.,  1., -2.],  # 6:  XOR          = a + b - 2*a*b
    [ 0.,  1.,  1., -1.],  # 7:  OR           = a + b - a*b
    [ 1., -1., -1.,  1.],  # 8:  NOR          = 1 - a - b + a*b
    [ 1., -1., -1.,  2.],  # 9:  XNOR         = 1 - a - b + 2*a*b
    [ 1.,  0., -1.,  0.],  # 10: ~B           = 1 - b
    [ 1.,  0., -1.,  1.],  # 11: B->A         = 1 - b + a*b
    [ 1., -1.,  0.,  0.],  # 12: ~A           = 1 - a
    [ 1., -1.,  0.,  1.],  # 13: A->B         = 1 - a + a*b
    [ 1.,  0.,  0., -1.],  # 14: NAND         = 1 - a*b
    [ 1.,  0.,  0.,  0.],  # 15: TRUE
])


def _apply_polynomial(a: torch.Tensor, b: torch.Tensor,
                      alpha: torch.Tensor) -> torch.Tensor:
    """Apply the degree-2 polynomial: alpha[0] + alpha[1]*a + alpha[2]*b + alpha[3]*a*b."""
    return alpha[:, 0] + alpha[:, 1] * a + alpha[:, 2] * b + alpha[:, 3] * a * b


# =============================================================================
# N/2 VALIDATION
# =============================================================================

def validate_layer_sizes(sizes: List[int], label: str = ""):
    """Warn if any layer violates the N/2 width policy."""
    for i in range(len(sizes) - 1):
        n_in, n_out = sizes[i], sizes[i + 1]
        half = n_in / 2
        if n_out < half:
            msg = (f"[N/2 VIOLATION] {label} layer {i}: {n_in} -> {n_out}. "
                   f"Min recommended: {math.ceil(half)}.")
            warnings.warn(msg, UserWarning, stacklevel=3)


# =============================================================================
# ROUND-ROBIN WIRING
# =============================================================================

def build_round_robin_wiring(input_size: int, output_size: int,
                              seed: int = 0) -> torch.Tensor:
    """Assign each gate 2 inputs without replacement.
    Ensures balanced fan-out: every input is used before any is reused."""
    rng = np.random.RandomState(seed)
    pool = []  # available input indices
    wiring = []
    for _ in range(output_size):
        # Refill pool when exhausted
        if len(pool) < 2:
            refill = list(range(input_size))
            rng.shuffle(refill)
            pool.extend(refill)
        idx1 = pool.pop(0)
        found = False
        for j in range(len(pool)):
            if pool[j] != idx1:
                idx2 = pool.pop(j)
                found = True
                break
        if not found:
            refill = list(range(input_size))
            rng.shuffle(refill)
            pool.extend(refill)
            for j in range(len(pool)):
                if pool[j] != idx1:
                    idx2 = pool.pop(j)
                    found = True
                    break
            if not found:
                idx2 = (idx1 + 1) % max(input_size, 2)
        wiring.append([idx1, idx2])
    return torch.tensor(wiring, dtype=torch.long)


# =============================================================================
# AUTO HIDDEN SIZES (respects N/2 policy)
# =============================================================================

def auto_hidden_sizes(input_size: int, output_size: int,
                      num_layers: int = 3) -> List[int]:
    if num_layers <= 1:
        return []
    sizes = []
    ratio = (output_size / input_size) ** (1 / num_layers)
    current = input_size
    for i in range(1, num_layers):
        next_val = int(current * ratio)
        next_val = max(next_val, math.ceil(current / 2))
        next_val = max(next_val, output_size)
        sizes.append(next_val)
        current = next_val
    return sizes


# =============================================================================
# LOGIC LAYER
# =============================================================================

class LogicLayer(nn.Module):
    def __init__(self, input_size: int, output_size: int,
                 use_residual: bool = True, seed: int = 0):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.use_residual = use_residual and (input_size == output_size)

        wiring = build_round_robin_wiring(input_size, output_size, seed=seed)
        self.register_buffer('wiring', wiring)
        self.register_buffer('gate_coeffs', GATE_COEFFICIENTS.clone())

        # Initialize gate logits: bias toward AND, XOR, OR; suppress FALSE, TRUE
        init_logits = torch.zeros(output_size, 16)
        init_logits[:, [1, 6, 7]] = 0.5   # AND, XOR, OR start higher
        init_logits[:, [0, 15]] = -1.0     # FALSE, TRUE start suppressed
        self.gate_logits = nn.Parameter(
            init_logits + torch.randn(output_size, 16) * 0.1
        )

        if self.use_residual:
            self.residual_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, temperature: float = 1.0,
                hard: bool = False, use_ste: bool = False,
                skip_scale_override: float = None) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        if x.dim() == 3:
            batch, seq, feat = x.shape
            x_flat = x.reshape(batch * seq, feat)
        else:
            x_flat = x

        eps = 1e-7
        # Select the two inputs for each gate via wiring
        a = torch.clamp(x_flat[:, self.wiring[:, 0]], eps, 1 - eps)
        b = torch.clamp(x_flat[:, self.wiring[:, 1]], eps, 1 - eps)

        # Softmax over 16 gate types, controlled by temperature
        gate_probs = F.softmax(self.gate_logits / temperature, dim=1)
        # Entropy measures how committed each gate is (lower = more committed)
        entropy = -(gate_probs * (gate_probs + 1e-10).log()).sum(dim=1).mean()

        if USE_POLYNOMIAL_GATES:
            # Tensorized polynomial approach
            if hard and not use_ste:
                alpha = self.gate_coeffs[torch.argmax(self.gate_logits, dim=1)]
                output = _apply_polynomial(a, b, alpha)
            elif use_ste:
                alpha_soft = gate_probs @ self.gate_coeffs
                soft_out = _apply_polynomial(a, b, alpha_soft)
                alpha_hard = self.gate_coeffs[torch.argmax(self.gate_logits, dim=1)]
                hard_out = _apply_polynomial(a, b, alpha_hard)
                output = hard_out.detach() - soft_out.detach() + soft_out
            else:
                alpha = gate_probs @ self.gate_coeffs
                output = _apply_polynomial(a, b, alpha)
        else:
            # Original 16-gate approach (from thesis)
            all_gates = compute_all_16_gates_tnorm(a, b)
            if hard and not use_ste:
                idx = torch.argmax(self.gate_logits, dim=1)
                idx = idx.unsqueeze(0).unsqueeze(-1).expand(x_flat.shape[0], -1, 1)
                output = torch.gather(all_gates, -1, idx).squeeze(-1)
            elif use_ste:
                # STE: forward uses hard (argmax), backward uses soft (weighted blend)
                soft_output = torch.sum(all_gates * gate_probs.unsqueeze(0), dim=-1)
                idx = torch.argmax(self.gate_logits, dim=1)
                idx = idx.unsqueeze(0).unsqueeze(-1).expand(x_flat.shape[0], -1, 1)
                hard_output = torch.gather(all_gates, -1, idx).squeeze(-1)
                # Straight-through: hard value flows forward, soft gradient flows backward
                output = hard_output.detach() - soft_output.detach() + soft_output
            else:
                output = torch.sum(all_gates * gate_probs.unsqueeze(0), dim=-1)

        # Residual connection: blend gate output with original input
        if self.use_residual:
            if skip_scale_override is not None:
                res_alpha = skip_scale_override
            else:
                res_alpha = torch.sigmoid(self.residual_scale)
            output = res_alpha * output + (1 - res_alpha) * x_flat

        if len(orig_shape) == 3:
            output = output.reshape(batch, seq, -1)

        return output, entropy

    def get_gate_counts(self) -> Dict[str, int]:
        indices = torch.argmax(self.gate_logits, dim=1).tolist()
        counts: Dict[str, int] = {}
        for idx in indices:
            name = GATE_NAMES[idx]
            counts[name] = counts.get(name, 0) + 1
        return counts


# =============================================================================
# LOGIC NETWORK (multi-layer with skip connections)
# =============================================================================

class LogicNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int],
                 output_size: int, skip_connection: bool = True,
                 seed: int = 0):
        super().__init__()
        self.skip_connection = skip_connection

        sizes = [input_size] + hidden_sizes + [output_size]
        validate_layer_sizes(sizes, label=f"LogicNetwork(seed={seed})")

        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            use_res = (sizes[i] == sizes[i + 1])
            self.layers.append(
                LogicLayer(sizes[i], sizes[i + 1],
                           use_residual=use_res, seed=seed + i)
            )

        if skip_connection and input_size != output_size:
            self.skip_proj = nn.Linear(input_size, output_size, bias=False)
        else:
            self.skip_proj = None

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        original = x
        total_entropy = 0.0

        for layer in self.layers:
            x, entropy = layer(x, temperature=temperature, hard=hard,
                               use_ste=use_ste,
                               skip_scale_override=skip_scale_override)
            total_entropy += entropy

        if self.skip_connection and len(self.layers) > 1:
            if skip_scale_override is not None and skip_scale_override == 0.0:
                pass
            else:
                skip = self.skip_proj(original) if self.skip_proj else original
                x = torch.clamp(x + 0.1 * skip, 0.0, 1.0)

        return x, total_entropy / max(len(self.layers), 1)

    def get_gate_counts(self) -> Dict[str, int]:
        total: Dict[str, int] = {}
        for layer in self.layers:
            for name, count in layer.get_gate_counts().items():
                total[name] = total.get(name, 0) + count
        return total


# =============================================================================
# FUSED LOGIC LAYER (K parallel layers as one)
# =============================================================================

class FusedLogicLayer(nn.Module):
    def __init__(self, input_size: int, output_size: int,
                 num_parallel: int = 3, shared_input: bool = True,
                 use_residual: bool = True, seeds: List[int] = None):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.num_parallel = num_parallel
        self.shared_input = shared_input
        self.total_output = num_parallel * output_size
        self.use_residual = use_residual and (input_size == output_size)

        if seeds is None:
            seeds = list(range(num_parallel))

        all_wiring = []
        for k in range(num_parallel):
            w = build_round_robin_wiring(input_size, output_size, seed=seeds[k])
            if not shared_input:
                w = w + k * input_size
            all_wiring.append(w)
        self.register_buffer('wiring', torch.cat(all_wiring, dim=0))
        self.register_buffer('gate_coeffs', GATE_COEFFICIENTS.clone())

        init_logits = torch.zeros(self.total_output, 16)
        init_logits[:, [1, 6, 7]] = 0.5
        init_logits[:, [0, 15]] = -1.0
        self.gate_logits = nn.Parameter(
            init_logits + torch.randn(self.total_output, 16) * 0.1
        )

        if self.use_residual:
            self.residual_scale = nn.Parameter(torch.full((num_parallel,), 0.5))

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        orig_shape = x.shape
        if x.dim() == 3:
            batch, seq, feat = x.shape
            x = x.reshape(batch * seq, feat)

        eps = 1e-7
        if self.shared_input:
            a = torch.clamp(x[:, self.wiring[:, 0]], eps, 1 - eps)
            b = torch.clamp(x[:, self.wiring[:, 1]], eps, 1 - eps)
        else:
            x_rep = x.repeat(1, self.num_parallel)
            a = torch.clamp(x_rep[:, self.wiring[:, 0]], eps, 1 - eps)
            b = torch.clamp(x_rep[:, self.wiring[:, 1]], eps, 1 - eps)

        gate_probs = F.softmax(self.gate_logits / temperature, dim=1)
        entropy = -(gate_probs * (gate_probs + 1e-10).log()).sum(dim=1).mean()

        if USE_POLYNOMIAL_GATES:
            if hard and not use_ste:
                alpha = self.gate_coeffs[torch.argmax(self.gate_logits, dim=1)]
                output = _apply_polynomial(a, b, alpha)
            elif use_ste:
                alpha_soft = gate_probs @ self.gate_coeffs
                soft_out = _apply_polynomial(a, b, alpha_soft)
                alpha_hard = self.gate_coeffs[torch.argmax(self.gate_logits, dim=1)]
                hard_out = _apply_polynomial(a, b, alpha_hard)
                output = hard_out.detach() - soft_out.detach() + soft_out
            else:
                alpha = gate_probs @ self.gate_coeffs
                output = _apply_polynomial(a, b, alpha)
        else:
            all_gates = compute_all_16_gates_tnorm(a, b)
            if hard and not use_ste:
                idx = torch.argmax(self.gate_logits, dim=1)
                idx = idx.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, 1)
                output = torch.gather(all_gates, -1, idx).squeeze(-1)
            elif use_ste:
                soft_output = torch.sum(all_gates * gate_probs.unsqueeze(0), dim=-1)
                idx = torch.argmax(self.gate_logits, dim=1)
                idx = idx.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, 1)
                hard_output = torch.gather(all_gates, -1, idx).squeeze(-1)
                output = hard_output.detach() - soft_output.detach() + soft_output
            else:
                output = torch.sum(all_gates * gate_probs.unsqueeze(0), dim=-1)

        if self.use_residual:
            if skip_scale_override is not None:
                res_alpha = skip_scale_override
            else:
                res_alpha = torch.sigmoid(self.residual_scale)
                res_alpha = res_alpha.repeat_interleave(self.output_size)
            if self.shared_input:
                x_res = x.repeat(1, self.num_parallel)
            else:
                x_res = x
            output = res_alpha * output + (1 - res_alpha) * x_res

        if len(orig_shape) == 3:
            output = output.reshape(batch, seq, -1)

        return output, entropy

    def get_gate_counts(self) -> Dict[str, int]:
        indices = torch.argmax(self.gate_logits, dim=1).tolist()
        counts: Dict[str, int] = {}
        for idx in indices:
            name = GATE_NAMES[idx]
            counts[name] = counts.get(name, 0) + 1
        return counts


# =============================================================================
# FUSED LOGIC NETWORK (K parallel networks as one)
# =============================================================================

class FusedLogicNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int],
                 output_size: int, num_parallel: int = 3,
                 skip_connection: bool = True, seeds: List[int] = None):
        super().__init__()
        self.num_parallel = num_parallel
        self.output_size = output_size
        self.skip_connection = skip_connection

        sizes = [input_size] + hidden_sizes + [output_size]
        validate_layer_sizes(sizes, label=f"FusedLogicNetwork(K={num_parallel})")

        if seeds is None:
            seeds = [i * 1000 for i in range(num_parallel)]

        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            is_first = (i == 0)
            use_res = (sizes[i] == sizes[i + 1])
            layer_seeds = [s + i for s in seeds]
            self.layers.append(
                FusedLogicLayer(
                    sizes[i], sizes[i + 1], num_parallel,
                    shared_input=is_first, use_residual=use_res,
                    seeds=layer_seeds
                )
            )

        if skip_connection and input_size != output_size:
            self.skip_proj = nn.Linear(input_size, num_parallel * output_size, bias=False)
        else:
            self.skip_proj = None

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        original = x
        total_entropy = 0.0

        for layer in self.layers:
            x, entropy = layer(x, temperature=temperature, hard=hard,
                               use_ste=use_ste,
                               skip_scale_override=skip_scale_override)
            total_entropy += entropy

        if self.skip_connection and len(self.layers) > 1:
            if skip_scale_override is not None and skip_scale_override == 0.0:
                pass
            else:
                if self.skip_proj is not None:
                    skip = self.skip_proj(original)
                else:
                    skip = original.repeat(1, self.num_parallel)
                x = torch.clamp(x + 0.1 * skip, 0.0, 1.0)

        return x, total_entropy / max(len(self.layers), 1)

    def get_gate_counts(self) -> Dict[str, int]:
        total: Dict[str, int] = {}
        for layer in self.layers:
            for name, count in layer.get_gate_counts().items():
                total[name] = total.get(name, 0) + count
        return total


# =============================================================================
# PERCEPTION + UPDATE NETWORK
#
# Two-stage architecture that solves the gradient depth problem:
#   Stage 1: K parallel perception kernels (shallow, each learns one feature)
#   Stage 2: Update network (combines features, can be deep and wide)
#
# Key insight: each kernel is only 3-4 layers deep, so gradients don't
# vanish. The update network operates on K pre-computed features rather
# than raw inputs, making its job much easier. From Original Paper https://google-research.github.io/self-organising-systems/difflogic-ca/
# =============================================================================

def _n2_taper(in_size: int, out_size: int) -> List[int]:
    """Build N/2 compliant hidden sizes from in_size down to out_size."""
    hidden = []
    s = in_size
    while True:
        next_s = max(math.ceil(s / 2), out_size)
        if next_s <= out_size:
            break
        hidden.append(next_s)
        s = next_s
    return hidden


class PerceptionUpdateNetwork(nn.Module):
    """
    Two-stage logic network:
      Stage 1: K parallel perception kernels run as ONE fused operation.
               Each kernel maps input_size -> kernel_hidden -> 1 bit.
               All K run in a single batched GPU op via FusedLogicNetwork.
      Stage 2: One LogicNetwork mapping K features -> update_hidden -> output_size

    This architecture allows training to converge on problems with 8+ input
    bits where monolithic pyramids fail (~82% cap -> 99%+ with this).
    """

    def __init__(self, input_size: int, output_size: int,
                 n_kernels: int = 16,
                 kernel_hidden: List[int] = None,
                 update_hidden: List[int] = None,
                 seed: int = 0):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.n_kernels = n_kernels

        # Default kernel hidden: N/2 compliant taper from input_size to 1
        if kernel_hidden is None:
            kernel_hidden = _n2_taper(input_size, 1)

        # Default update hidden: wide repeated + taper
        if update_hidden is None:
            update_hidden = [n_kernels] * 2 + _n2_taper(n_kernels, output_size)

        # Stage 1: K parallel kernels fused into one batched operation
        # FusedLogicNetwork runs K copies sharing the same input,
        # each with independent wiring and gate logits single GPU pass
        kernel_seeds = [seed + k * 100 for k in range(n_kernels)]
        self.perception = FusedLogicNetwork(
            input_size, kernel_hidden, 1,
            num_parallel=n_kernels,
            skip_connection=True,
            seeds=kernel_seeds
        )

        # Stage 2: update network on K-bit feature vector
        self.update = LogicNetwork(n_kernels, update_hidden, output_size,
                                   skip_connection=True, seed=seed + 10000)

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        fwd = dict(temperature=temperature, hard=hard,
                   use_ste=use_ste, skip_scale_override=skip_scale_override)

        # Stage 1: all K kernels in one fused pass
        # Output shape: [batch, K * 1] = [batch, K]
        feat, e_perc = self.perception(x, **fwd)

        # Stage 2: update network
        result, e_upd = self.update(feat, **fwd)

        return result, (e_perc + e_upd) / 2

    def get_gate_counts(self) -> Dict[str, int]:
        total: Dict[str, int] = {}
        for name, count in self.perception.get_gate_counts().items():
            total[name] = total.get(name, 0) + count
        for name, count in self.update.get_gate_counts().items():
            total[name] = total.get(name, 0) + count
        return total


# =============================================================================
# PATCH-BASED DLCA (Feedforward - No Memory)
#
# Input:  3x3 patch (9 bits) -> Output: center cell next state (1 bit)
# Applied convolutionally across the grid.
# =============================================================================

PATCH_BITS = 9   # 3x3 neighborhood
OUTPUT_BITS = 1  # center cell prediction


class DLCAModel(nn.Module):
    """
    Feedforward DLCA operating on 3x3 patches.
    Input: [batch, 9] (3x3 neighborhood)
    Output: [batch, 1] (center cell next state)
    No memory: cannot track age or cooldown.
    """

    def __init__(self, hidden_sizes: List[int] = None,
                 num_layers: int = 2, seed: int = 0):
        super().__init__()

        if hidden_sizes is None:
            hidden_sizes = auto_hidden_sizes(PATCH_BITS, OUTPUT_BITS,
                                              num_layers=num_layers)

        self.net = LogicNetwork(PATCH_BITS, hidden_sizes, OUTPUT_BITS,
                                skip_connection=True, seed=seed)

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        """x: [batch, 9] patches."""
        return self.net(x, temperature=temperature, hard=hard,
                        use_ste=use_ste,
                        skip_scale_override=skip_scale_override)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_gate_counts(self) -> Dict[str, int]:
        return self.net.get_gate_counts()


# =============================================================================
# PATCH-BASED DLCA MULTI-FRAME (K stacked frames of patches)
#
# Input:  K * 9 bits (K frames of 3x3 patches) -> Output: 1 bit
# With K=3, the model has all info to infer age and cooldown.
# =============================================================================

class DLCAMultiFrameModel(nn.Module):
    """
    Feedforward DLCA with K stacked frames of 3x3 patches.
    Input: [batch, num_frames * 9] (K frames of neighborhoods)
    Output: [batch, 1] (center cell next state)
    """

    def __init__(self, num_frames: int = 3,
                 hidden_sizes: List[int] = None, num_layers: int = 2,
                 seed: int = 0):
        super().__init__()
        self.num_frames = num_frames
        self.input_bits = PATCH_BITS * num_frames

        if hidden_sizes is None:
            hidden_sizes = auto_hidden_sizes(self.input_bits, OUTPUT_BITS,
                                              num_layers=num_layers)

        self.net = LogicNetwork(self.input_bits, hidden_sizes, OUTPUT_BITS,
                                skip_connection=True, seed=seed)

    def forward(self, x, temperature=1.0, hard=False, use_ste=False,
                skip_scale_override=None):
        """x: [batch, num_frames * 9] stacked patches."""
        return self.net(x, temperature=temperature, hard=hard,
                        use_ste=use_ste,
                        skip_scale_override=skip_scale_override)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_gate_counts(self) -> Dict[str, int]:
        return self.net.get_gate_counts()


# =============================================================================
# PATCH-BASED LMC (Logic Memory Cell per cell)
#
# Input:  3x3 patch (9 bits) + memory state -> Output: 1 bit + updated memory
# Each cell on the grid maintains its own memory state across timesteps.
# =============================================================================

class GoLPatchCell(nn.Module):
    """
    Logic Memory Cell operating on 3x3 patches.
    Input: 9-bit patch + memory -> Output: 1-bit prediction + updated memory.

    Architecture (LSTM-inspired with three key improvements):
      1. Three INDEPENDENT gate networks (forget, activity, candidate)
         instead of one fused network - each gets its own perception kernels.
      2. HARDWIRED memory update (no learned L_merge):
             c_t = forget * c_prev + activity * candidate
         This is the known-correct LSTM equation using product T-norm.
      3. Output network gets BOTH old and new memory as skip connection
         for shorter gradient paths during BPTT.

    Each gate network uses PerceptionUpdateNetwork to solve the gradient
    depth problem on 8+ bit inputs.
    """

    def __init__(self, memory_size: int,
                 n_kernels: int = 16,
                 kernel_hidden: List[int] = None,
                 gate_hidden_layers: int = 2, seed: int = 0):
        super().__init__()
        self.memory_size = memory_size

        z_size = PATCH_BITS + memory_size

        # Default kernel hidden: N/2 compliant taper from input to 1
        if kernel_hidden is None:
            kernel_hidden = _n2_taper(z_size, 1)

        # Build update hidden sizes for each sub-network
        def _build_update_hidden(n_kern, out_size):
            """Wide repeated layers + taper for update network."""
            hidden = [n_kern] * 2
            s = n_kern
            while True:
                next_s = max(math.ceil(s / 2), out_size)
                if next_s <= out_size:
                    break
                hidden.append(next_s)
                s = next_s
            return hidden

        # Fix 2: Three independent gate networks instead of one fused L_fac
        self.L_forget = PerceptionUpdateNetwork(
            z_size, memory_size,
            n_kernels=n_kernels,
            kernel_hidden=kernel_hidden,
            update_hidden=_build_update_hidden(n_kernels, memory_size),
            seed=seed
        )
        self.L_activity = PerceptionUpdateNetwork(
            z_size, memory_size,
            n_kernels=n_kernels,
            kernel_hidden=kernel_hidden,
            update_hidden=_build_update_hidden(n_kernels, memory_size),
            seed=seed + 1000
        )
        self.L_candidate = PerceptionUpdateNetwork(
            z_size, memory_size,
            n_kernels=n_kernels,
            kernel_hidden=kernel_hidden,
            update_hidden=_build_update_hidden(n_kernels, memory_size),
            seed=seed + 2000
        )

        # Fix 1: No L_merge - memory update is hardwired (see forward)

        # Fix 3: Output gets [c_t, c_prev, x_t] for shorter gradient path
        out_in_size = 2 * memory_size + PATCH_BITS
        self.L_output = PerceptionUpdateNetwork(
            out_in_size, OUTPUT_BITS,
            n_kernels=n_kernels,
            kernel_hidden=_n2_taper(out_in_size, 1),
            update_hidden=_build_update_hidden(n_kernels, OUTPUT_BITS),
            seed=seed + 4000
        )

    def forward(self, x_t, c_prev, temperature=1.0, hard=False,
                use_ste=False, skip_scale_override=None):
        """
        Args:
            x_t: [batch, 9] -- 3x3 patch (batch = all cells on grid)
            c_prev: [batch, memory_size] -- per-cell memory
        Returns:
            y_t: [batch, 1] -- center cell prediction
            c_t: [batch, memory_size] -- updated memory
            entropy: gate entropy
        """
        z_t = torch.cat([x_t, c_prev], dim=-1)

        fwd = dict(temperature=temperature, hard=hard,
                   use_ste=use_ste, skip_scale_override=skip_scale_override)

        # Three independent gate computations
        forget_t, e_f = self.L_forget(z_t, **fwd)
        activity_t, e_a = self.L_activity(z_t, **fwd)
        candidate_t, e_c = self.L_candidate(z_t, **fwd)

        # Fix 1: Hardwired LSTM-style memory update (product T-norm)
        # c_t = forget * c_prev + activity * candidate
        # This is element-wise: no learned parameters, no gradient depth
        c_t = forget_t * c_prev + activity_t * candidate_t
        c_t = torch.clamp(c_t, 0.0, 1.0)

        # Fix 3: Output sees both old and new memory
        out_in = torch.cat([c_t, c_prev, x_t], dim=-1)
        y_t, e_out = self.L_output(out_in, **fwd)

        entropy = (e_f + e_a + e_c + e_out) / 4
        return y_t, c_t, entropy


class GoLPatchCellFast(nn.Module):
    """
    Speed-optimized Logic Memory Cell.

    Key optimization: shared perception for forget/activity/candidate.
    All three gates see the same input z_t, so we run ONE shared
    perception stage and then split into 3 independent update heads
    via a single FusedLogicNetwork(num_parallel=3).

    This cuts the gate computation from 3 perception + 3 update calls
    down to 1 perception + 1 fused update call (~2x faster).
    """

    def __init__(self, memory_size: int,
                 n_kernels: int = 16,
                 kernel_hidden: List[int] = None,
                 gate_hidden_layers: int = 2, seed: int = 0):
        super().__init__()
        self.memory_size = memory_size

        z_size = PATCH_BITS + memory_size

        if kernel_hidden is None:
            kernel_hidden = _n2_taper(z_size, 1)

        def _build_update_hidden(n_kern, out_size):
            hidden = [n_kern] * 2
            s = n_kern
            while True:
                next_s = max(math.ceil(s / 2), out_size)
                if next_s <= out_size:
                    break
                hidden.append(next_s)
                s = next_s
            return hidden

        # SHARED perception: one FusedLogicNetwork for all 3 gates
        kernel_seeds = [seed + k * 100 for k in range(n_kernels)]
        self.shared_perception = FusedLogicNetwork(
            z_size, kernel_hidden, 1,
            num_parallel=n_kernels,
            skip_connection=True,
            seeds=kernel_seeds
        )

        # FUSED update: 3 parallel update heads (forget, activity, candidate)
        gate_update_hidden = _build_update_hidden(n_kernels, memory_size)
        self.gate_updates = FusedLogicNetwork(
            n_kernels, gate_update_hidden, memory_size,
            num_parallel=3,
            skip_connection=True,
            seeds=[seed + 5000, seed + 6000, seed + 7000]
        )

        # Output: separate (different input)
        out_in_size = 2 * memory_size + PATCH_BITS
        self.L_output = PerceptionUpdateNetwork(
            out_in_size, OUTPUT_BITS,
            n_kernels=n_kernels,
            kernel_hidden=_n2_taper(out_in_size, 1),
            update_hidden=_build_update_hidden(n_kernels, OUTPUT_BITS),
            seed=seed + 4000
        )

    def forward(self, x_t, c_prev, temperature=1.0, hard=False,
                use_ste=False, skip_scale_override=None):
        z_t = torch.cat([x_t, c_prev], dim=-1)
        fwd = dict(temperature=temperature, hard=hard,
                   use_ste=use_ste, skip_scale_override=skip_scale_override)

        # ONE shared perception call for all 3 gates
        features, e_perc = self.shared_perception(z_t, **fwd)
        # features: [batch, n_kernels]

        # ONE fused update call producing [batch, 3 * memory_size]
        gate_out, e_gates = self.gate_updates(features, **fwd)
        forget_t = gate_out[:, :self.memory_size]
        activity_t = gate_out[:, self.memory_size:2 * self.memory_size]
        candidate_t = gate_out[:, 2 * self.memory_size:]

        # Hardwired memory update
        c_t = forget_t * c_prev + activity_t * candidate_t
        c_t = torch.clamp(c_t, 0.0, 1.0)

        # Output
        out_in = torch.cat([c_t, c_prev, x_t], dim=-1)
        y_t, e_out = self.L_output(out_in, **fwd)

        entropy = (e_perc + e_gates + e_out) / 3
        return y_t, c_t, entropy


class GoLPatchLMC(nn.Module):
    """
    Full patch-based LMC model.
    Wraps GoLPatchCell with learnable initial memory.

    During training: receives [batch, seq_len, 9] patch sequences
    and [batch, seq_len-1] target sequences (center cell next states).

    During inference: applied to every cell on the grid at each step,
    maintaining per-cell memory.
    """

    def __init__(self, memory_size: int,
                 n_kernels: int = 16,
                 kernel_hidden: List[int] = None,
                 gate_hidden_layers: int = 2, seed: int = 42,
                 fast: bool = False):
        super().__init__()
        self.memory_size = memory_size
        self.fast = fast

        CellClass = GoLPatchCellFast if fast else GoLPatchCell
        self.cell = CellClass(
            memory_size,
            n_kernels=n_kernels,
            kernel_hidden=kernel_hidden,
            gate_hidden_layers=gate_hidden_layers, seed=seed
        )
        self.initial_memory = nn.Parameter(torch.zeros(memory_size))

    def forward(self, X, temperature=1.0, hard=False,
                teacher_forcing_ratio=1.0, use_ste=False,
                skip_scale_override=None,
                ar_start_step=None, ar_ste=False):
        """
        Args:
            X: [batch, seq_len, 9] -- patch sequences for individual cells
        Returns:
            outputs: [batch, seq_len, 1] -- predictions at each step
            entropy: mean gate entropy
        """
        batch_size = X.shape[0]
        seq_len = X.shape[1]

        c = self.initial_memory.unsqueeze(0).expand(batch_size, -1).clone()
        outputs, entropies = [], []

        for t in range(seq_len):
            x_t = X[:, t]  # [batch, 9]

            y_t, c, entropy = self.cell(
                x_t, c, temperature, hard,
                use_ste=use_ste, skip_scale_override=skip_scale_override
            )
            outputs.append(y_t)
            entropies.append(entropy)

        return torch.stack(outputs, dim=1), sum(entropies) / len(entropies)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_gate_counts(self) -> Dict[str, int]:
        total: Dict[str, int] = {}
        for net in [self.cell.L_forget, self.cell.L_activity,
                    self.cell.L_candidate, self.cell.L_output]:
            for name, count in net.get_gate_counts().items():
                total[name] = total.get(name, 0) + count
        return total