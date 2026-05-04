"""
utils.py
========
Visualization, evaluation metrics, and weight export for HTML demo.

"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Dict, List


# =============================================================================
# EVALUATION METRICS
# =============================================================================

def compute_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Per-bit accuracy between predicted and target binary grids."""
    pred_bin = (pred > 0.5).float()
    return (pred_bin == target).float().mean().item()


def compute_per_step_accuracy(pred_seq: torch.Tensor,
                               true_seq: torch.Tensor) -> List[float]:
    """
    Per-step accuracy for a sequence.

    Args:
        pred_seq: [batch, steps, bits] or [steps, bits]
        true_seq: [batch, steps, bits] or [steps, bits]

    Returns:
        list of accuracy values, one per step
    """
    if pred_seq.dim() == 2:
        pred_seq = pred_seq.unsqueeze(0)
        true_seq = true_seq.unsqueeze(0)

    steps = min(pred_seq.shape[1], true_seq.shape[1])
    accs = []
    for t in range(steps):
        acc = compute_accuracy(pred_seq[:, t], true_seq[:, t])
        accs.append(acc)
    return accs


def compute_metrics(pred_seq: torch.Tensor,
                    true_seq: torch.Tensor) -> Dict:
    """
    Comprehensive metrics for sequence prediction.

    Returns:
        dict with per_step_accuracy, mean_accuracy, and divergence_step
    """
    per_step = compute_per_step_accuracy(pred_seq, true_seq)
    mean_acc = np.mean(per_step) if per_step else 0.0

    # Find first step where accuracy drops below 90%
    divergence = None
    for t, acc in enumerate(per_step):
        if acc < 0.9:
            divergence = t
            break

    return {
        'per_step_accuracy': per_step,
        'mean_accuracy': mean_acc,
        'divergence_step': divergence,
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_grid(grid: np.ndarray, ax=None, title=None, age=None):
    """Plot a single grid. Optionally color by age."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))

    n = grid.shape[0]

    if age is not None:
        # Color by age: 0=white, 1=light green, 2=yellow, 3+=red
        display = np.zeros((*grid.shape, 3))
        colors = {
            0: [1.0, 1.0, 1.0],      # dead: white
            1: [0.6, 0.9, 0.6],      # age 1: light green
            2: [1.0, 0.9, 0.4],      # age 2: yellow
            3: [0.9, 0.3, 0.3],      # age 3+: red (about to die)
        }
        for i in range(n):
            for j in range(n):
                if grid[i, j] == 0:
                    display[i, j] = colors[0]
                else:
                    a = min(age[i, j], 3)
                    display[i, j] = colors[a]
        ax.imshow(display, interpolation='nearest')
    else:
        ax.imshow(grid, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='gray', linewidth=0.5)
    ax.tick_params(which='both', bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=10)


def plot_sequence(grids: list, title: str = "", ages: list = None,
                  max_steps: int = 10):
    """Plot a sequence of grids as a filmstrip."""
    n_show = min(len(grids), max_steps)
    fig, axes = plt.subplots(1, n_show, figsize=(2.5 * n_show, 2.5))
    if n_show == 1:
        axes = [axes]

    for t in range(n_show):
        age = ages[t] if ages else None
        plot_grid(grids[t], ax=axes[t], title=f"t={t}", age=age)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_comparison(true_seq, lmc_seq, dlca_seq, grid_size,
                    max_steps=8, title=""):
    """Side-by-side comparison of ground truth vs LMC vs DLCA."""
    n_show = min(max_steps, true_seq.shape[0] if isinstance(true_seq, np.ndarray)
                 else true_seq.shape[1] if true_seq.dim() == 3 else true_seq.shape[0])

    fig, axes = plt.subplots(3, n_show, figsize=(2.2 * n_show, 7))

    labels = ["Ground Truth", "LMC", "DLCA"]
    seqs = [true_seq, lmc_seq, dlca_seq]

    for row, (label, seq) in enumerate(zip(labels, seqs)):
        if isinstance(seq, torch.Tensor):
            if seq.dim() == 3:
                seq = seq[0]  # take first batch
            seq = seq.detach().cpu().numpy()

        for t in range(n_show):
            grid = seq[t].reshape(grid_size, grid_size)
            grid_bin = (grid > 0.5).astype(np.int32)
            ax = axes[row, t] if n_show > 1 else axes[row]
            plot_grid(grid_bin, ax=ax,
                      title=f"t={t}" if row == 0 else None)
            if t == 0:
                ax.set_ylabel(label, fontsize=11, fontweight='bold')

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_accuracy_curves(results: Dict[str, Dict], title="Per-Step Accuracy"):
    """Plot accuracy curves for multiple models."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for name, metrics in results.items():
        accs = metrics['per_step_accuracy']
        ax.plot(range(len(accs)), accs, marker='o', label=name, linewidth=2)

    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0.4, 1.02)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_scaling_results(model_sizes: Dict[str, int],
                         model_accs: Dict[str, float],
                         title="Model Size vs Accuracy"):
    """Bar chart comparing model sizes and accuracies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Separate DLCA and LMC
    dlca_names = [k for k in model_sizes if 'DLCA' in k or 'dlca' in k]
    lmc_names = [k for k in model_sizes if 'LMC' in k or 'lmc' in k]

    # Parameters
    all_names = dlca_names + lmc_names
    colors = ['#C0392B'] * len(dlca_names) + ['#0E8A7B'] * len(lmc_names)
    params = [model_sizes[n] for n in all_names]
    accs = [model_accs[n] for n in all_names]

    ax1.bar(range(len(all_names)), params, color=colors, alpha=0.8)
    ax1.set_xticks(range(len(all_names)))
    ax1.set_xticklabels(all_names, rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel("Parameters", fontsize=12)
    ax1.set_title("Model Size (Parameters)", fontsize=13)

    ax2.bar(range(len(all_names)), accs, color=colors, alpha=0.8)
    ax2.set_xticks(range(len(all_names)))
    ax2.set_xticklabels(all_names, rotation=45, ha='right', fontsize=9)
    ax2.set_ylabel("Mean Accuracy", fontsize=12)
    ax2.set_title("Autoregressive Accuracy", fontsize=13)
    ax2.set_ylim(0.4, 1.02)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# WEIGHT EXPORT FOR HTML DEMO
# =============================================================================

def _export_logic_network(net, prefix="") -> Dict:
    """Export a LogicNetwork's wiring and gate selections as JSON-safe dict."""
    layers_data = []
    for i, layer in enumerate(net.layers):
        gate_indices = torch.argmax(layer.gate_logits, dim=1).tolist()
        wiring = layer.wiring.tolist()
        layer_dict = {
            'input_size': layer.input_size,
            'output_size': layer.output_size,
            'wiring': wiring,
            'gates': gate_indices,
            'has_residual': layer.use_residual,
        }
        if layer.use_residual:
            layer_dict['residual_scale'] = torch.sigmoid(
                layer.residual_scale
            ).item()
        layers_data.append(layer_dict)

    result = {'layers': layers_data}

    if net.skip_proj is not None:
        result['skip_proj'] = net.skip_proj.weight.detach().cpu().tolist()

    return result


def _export_fused_logic_network(net, prefix="") -> Dict:
    """Export a FusedLogicNetwork for JS."""
    layers_data = []
    for i, layer in enumerate(net.layers):
        gate_indices = torch.argmax(layer.gate_logits, dim=1).tolist()
        wiring = layer.wiring.tolist()
        layer_dict = {
            'input_size': layer.input_size,
            'output_size': layer.output_size,
            'num_parallel': layer.num_parallel,
            'shared_input': layer.shared_input,
            'wiring': wiring,
            'gates': gate_indices,
            'has_residual': layer.use_residual,
        }
        if layer.use_residual:
            layer_dict['residual_scale'] = torch.sigmoid(
                layer.residual_scale
            ).detach().cpu().tolist()
        layers_data.append(layer_dict)

    result = {
        'num_parallel': net.num_parallel,
        'output_size': net.output_size,
        'layers': layers_data,
    }

    if net.skip_proj is not None:
        result['skip_proj'] = net.skip_proj.weight.detach().cpu().tolist()

    return result


def export_dlca_weights(model, filepath: str):
    """Export DLCA model weights as JSON for the HTML demo."""
    data = {
        'type': 'dlca',
        'grid_bits': model.grid_bits,
        'network': _export_logic_network(model.net),
    }
    with open(filepath, 'w') as f:
        json.dump(data, f)
    print(f"DLCA weights exported to {filepath}")


def export_lmc_weights(model, filepath: str):
    """Export GoLMemoryNetwork weights as JSON for the HTML demo."""
    cell = model.cell
    data = {
        'type': 'lmc',
        'grid_bits': model.grid_bits,
        'memory_size': model.memory_size,
        'initial_memory': model.initial_memory.detach().cpu().tolist(),
        'L_fac': _export_fused_logic_network(cell.L_fac),
        'L_merge': _export_logic_network(cell.L_merge),
        'L_output': _export_logic_network(cell.L_output),
    }
    with open(filepath, 'w') as f:
        json.dump(data, f)
    print(f"LMC weights exported to {filepath}")