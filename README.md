# Thesis Code — Logic Memory Cell

Standalone evaluation suite for the Logic Memory Cell (LMC) and baseline architectures on the Aging Conway's Game of Life task. This is an unbiased, task-level comparison of model performance, separate from the thesis *Synthetic Population Generation: Identifying Patterns in Student Behavior Through Differentiable Logic Networks* (Bradley University, 2026). A live version of this demo is available at [lmc.curruptnation.com](https://lmc.curruptnation.com).

## Quick Start

Open `evaluation.ipynb`. All cells are pre-run so results are visible immediately. The notebook loads pretrained models from `pretrained/`, evaluates them autoregressively, and displays accuracy plots and side-by-side grid comparisons.

**Requirements:** PyTorch, NumPy, Matplotlib, Jupyter.

## What's Where

| File / Folder | Purpose |
|---|---|
| `evaluation.ipynb` | **Main entry point** - loads all models, runs autoregressive evaluation, displays results |
| `source/model.py` | Core architectures: differentiable logic gates, Logic Memory Cell (`GoLPatchLMC`), Kernel LMC (`PerceptionUpdateNetwork`), and logic network building blocks (`FusedLogicNetwork`, `LogicNetwork`) |
| `source/simulator.py` | Aging Game of Life simulator - generates grid sequences with birth, survival, fatigue, and cooldown rules |
| `source/utils.py` | Visualization helpers, evaluation metrics, and weight export for the HTML demo |
| `demo.html` | Interactive in-browser demo of trained LMC models running the Game of Life |
| `lmc_architecture.png` | Architecture diagram of the Logic Memory Cell |
| `pretrained/` | Pretrained weights for 15 models across 5 architecture families (Dense, LSTM, DLCA, LMC, Kernel LMC) |
| `Thesis.pdf` | The full thesis (PDF) |
| `thesis_defense_slide.pptx` | Defense presentation slides |

## The Task

The Aging Game of Life adds fatigue and cooldown to Conway's original rules. Each model sees 3x3 neighborhoods (9 bits) and predicts the center cell's next state (1 bit). The task tests whether an architecture can learn a deterministic cellular automaton rule and maintain accuracy across many autoregressive steps, where errors compound because each prediction becomes the input for the next.

## Models Evaluated

- **Dense / Dense+Mem** - fully-connected baselines (with and without memory)
- **LSTM** - standard recurrent baseline
- **DLCA** - feedforward differentiable logic networks (1-frame and 3-frame)
- **LMC** - Logic Memory Cell (thesis contribution)
- **Kernel LMC** - LMC variant with parallel perception kernels