"""
simulator.py
============
Aging Conway's Game of Life with Fatigue and Cooldown.

Rules:
  1. Birth: dead cell + exactly 3 alive neighbors + cooldown == 0 -> alive
  2. Survival: alive cell + 2-3 alive neighbors + age < 3 -> stays alive
  3. Fatigue: alive cell with age >= 3 -> dies (regardless of neighbors)
  4. Cooldown: on death, cell enters 2-step cooldown (cannot be reborn)
  5. Age increments each step a cell stays alive, resets to 0 on death

The model sees 3x3 neighborhoods (9 bits) and predicts the center cell (1 bit).
This is applied convolutionally across the grid, like the actual rule.

Martin Watson, Bradley University, 2026
"""

import numpy as np
import torch


# =============================================================================
# CORE SIMULATION
# =============================================================================

def count_neighbors(grid: np.ndarray) -> np.ndarray:
    """Count alive neighbors for each cell using wrap-around boundaries."""
    n = grid.shape[0]
    count = np.zeros_like(grid, dtype=np.int32)
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            if di == 0 and dj == 0:
                continue
            count += np.roll(np.roll(grid, di, axis=0), dj, axis=1)
    return count


def step_vectorized(grid: np.ndarray, age: np.ndarray, cooldown: np.ndarray):
    """Apply one step of Aging GoL rules to the entire grid."""
    neighbors = count_neighbors(grid)

    alive = grid == 1
    dead = ~alive

    # Rule 3: fatigue kills cells at age 3+
    fatigued = alive & (age >= 3)
    # Rule 2: alive cells with 2-3 neighbors survive (if not fatigued)
    survives = alive & ~fatigued & ((neighbors == 2) | (neighbors == 3))
    # Rule 1: dead cells with exactly 3 neighbors and no cooldown are born
    born = dead & (neighbors == 3) & (cooldown == 0)

    new_grid = np.zeros_like(grid)
    new_grid[survives] = 1
    new_grid[born] = 1

    # Age increments for surviving cells, resets to 1 for newborns
    new_age = np.zeros_like(age)
    new_age[survives] = age[survives] + 1
    new_age[born] = 1

    # Rule 4: dying cells enter 2-step cooldown
    new_cooldown = np.zeros_like(cooldown)
    died = alive & ~survives
    new_cooldown[died] = 2
    # Cooldown decrements each step for cells still cooling
    still_cooling = dead & (cooldown > 0) & ~born
    new_cooldown[still_cooling] = cooldown[still_cooling] - 1

    return new_grid, new_age, new_cooldown


# =============================================================================
# SEQUENCE GENERATION
# =============================================================================

def generate_sequence(grid_size: int, num_steps: int,
                      initial_density: float = 0.3,
                      seed: int = None) -> dict:
    """
    Generate a full sequence of Aging GoL states.

    Returns:
        dict with 'grids', 'ages', 'cooldowns' (lists of NxN arrays),
        and 'grids_flat' [num_steps, N*N]
    """
    rng = np.random.RandomState(seed)

    grid = (rng.random((grid_size, grid_size)) < initial_density).astype(np.int32)
    age = grid.copy()
    cooldown = np.zeros((grid_size, grid_size), dtype=np.int32)

    grids = [grid.copy()]
    ages = [age.copy()]
    cooldowns = [cooldown.copy()]

    for _ in range(num_steps - 1):
        grid, age, cooldown = step_vectorized(grid, age, cooldown)
        grids.append(grid.copy())
        ages.append(age.copy())
        cooldowns.append(cooldown.copy())

    grids_flat = np.array([g.flatten() for g in grids])

    return {
        'grids': grids,
        'ages': ages,
        'cooldowns': cooldowns,
        'grids_flat': grids_flat,
    }


# =============================================================================
# PATCH EXTRACTION (3x3 neighborhoods)
# =============================================================================

def extract_patches(grid: np.ndarray) -> np.ndarray:
    """
    Extract all 3x3 neighborhoods from grid with toroidal wrapping.

    Args:
        grid: NxN binary array

    Returns:
        patches: [N*N, 9] array where each row is a flattened 3x3 patch
                 centered on that cell. Layout: row-major from top-left,
                 so index 4 is the center cell.
    """
    n = grid.shape[0]
    patches = np.zeros((n * n, 9), dtype=np.int32)

    for i in range(n):
        for j in range(n):
            idx = 0
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ni = (i + di) % n
                    nj = (j + dj) % n
                    patches[i * n + j, idx] = grid[ni, nj]
                    idx += 1

    return patches


def extract_patches_vectorized(grid: np.ndarray) -> np.ndarray:
    """Extract 3x3 neighborhood for every cell using toroidal wrapping.
    Returns [N*N, 9] where each row is a flattened 3x3 patch."""
    n = grid.shape[0]
    patches = np.zeros((n, n, 9), dtype=np.int32)

    # Roll the grid in each direction to get each neighbor position
    idx = 0
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            rolled = np.roll(np.roll(grid, -di, axis=0), -dj, axis=1)
            patches[:, :, idx] = rolled
            idx += 1

    return patches.reshape(n * n, 9)


def generate_patch_training_data(grid_size: int, num_sequences: int,
                                  seq_length: int,
                                  density_range: tuple = (0.2, 0.5),
                                  base_seed: int = 0) -> dict:
    """
    Generate patch-based training data.

    For each sequence, at each timestep, extract all 3x3 patches (input)
    and the corresponding center cell's next state (target).

    Returns:
        dict with:
            'patches': [total_samples, 9] float tensor -- 3x3 input patches
            'targets': [total_samples, 1] float tensor -- center cell next state
            'sequences': list of raw sequence dicts (for visualization)
    """
    all_patches = []
    all_targets = []
    sequences = []
    rng = np.random.RandomState(base_seed)

    for i in range(num_sequences):
        density = rng.uniform(*density_range)
        seq = generate_sequence(grid_size, seq_length,
                                initial_density=density,
                                seed=base_seed + i)
        sequences.append(seq)

        # For each pair of consecutive grids: patches from t -> target from t+1
        for t in range(seq_length - 1):
            patches = extract_patches_vectorized(seq['grids'][t])
            targets = seq['grids'][t + 1].flatten()
            all_patches.append(patches)
            all_targets.append(targets)

    patches_tensor = torch.FloatTensor(np.concatenate(all_patches, axis=0))
    targets_tensor = torch.FloatTensor(np.concatenate(all_targets, axis=0)).unsqueeze(-1)

    return {
        'patches': patches_tensor,
        'targets': targets_tensor,
        'sequences': sequences,
    }


def generate_patch_sequence_data(grid_size: int, num_sequences: int,
                                  seq_length: int,
                                  density_range: tuple = (0.2, 0.5),
                                  base_seed: int = 0) -> dict:
    """
    Generate patch-based data organized by sequence (for LMC training).

    Returns:
        dict with:
            'patch_sequences': [num_seq, seq_length, N*N, 9] tensor
                At each timestep, the 3x3 patch for every cell.
            'target_sequences': [num_seq, seq_length-1, N*N] tensor
                Next state of each cell at each step.
            'grid_sequences': [num_seq, seq_length, N*N] tensor
                Raw flattened grids (for evaluation).
            'sequences': raw sequence dicts
    """
    all_patch_seqs = []
    all_target_seqs = []
    all_grid_seqs = []
    sequences = []
    rng = np.random.RandomState(base_seed)
    n_cells = grid_size * grid_size

    for i in range(num_sequences):
        density = rng.uniform(*density_range)
        seq = generate_sequence(grid_size, seq_length,
                                initial_density=density,
                                seed=base_seed + i)
        sequences.append(seq)

        # Patches at each timestep
        patch_seq = np.zeros((seq_length, n_cells, 9), dtype=np.int32)
        for t in range(seq_length):
            patch_seq[t] = extract_patches_vectorized(seq['grids'][t])

        # Targets: next state of each cell
        target_seq = np.zeros((seq_length - 1, n_cells), dtype=np.int32)
        for t in range(seq_length - 1):
            target_seq[t] = seq['grids'][t + 1].flatten()

        all_patch_seqs.append(patch_seq)
        all_target_seqs.append(target_seq)
        all_grid_seqs.append(seq['grids_flat'])

    return {
        'patch_sequences': torch.FloatTensor(np.array(all_patch_seqs)),
        'target_sequences': torch.FloatTensor(np.array(all_target_seqs)),
        'grid_sequences': torch.FloatTensor(np.array(all_grid_seqs)),
        'sequences': sequences,
    }


def generate_multiframe_patch_data(grid_size: int, num_sequences: int,
                                    seq_length: int, num_frames: int = 3,
                                    density_range: tuple = (0.2, 0.5),
                                    base_seed: int = 0) -> dict:
    """
    Generate multi-frame patch data for the stacked DLCA.

    For each cell, stack the 3x3 patches from the last K frames.
    Input: K * 9 bits, Output: 1 bit.

    Returns:
        'patches': [total_samples, num_frames * 9] tensor
        'targets': [total_samples, 1] tensor
    """
    all_patches = []
    all_targets = []
    rng = np.random.RandomState(base_seed)

    for i in range(num_sequences):
        density = rng.uniform(*density_range)
        seq = generate_sequence(grid_size, seq_length,
                                initial_density=density,
                                seed=base_seed + i)

        # Extract patches for every timestep
        all_step_patches = []
        for t in range(seq_length):
            all_step_patches.append(extract_patches_vectorized(seq['grids'][t]))

        # Build multi-frame windows: [t-K+1 ... t] -> t+1
        for t in range(num_frames - 1, seq_length - 1):
            # Stack K frames of patches for each cell
            frames = np.concatenate(
                [all_step_patches[t - num_frames + 1 + k] for k in range(num_frames)],
                axis=1
            )  # [N*N, K*9]
            targets = seq['grids'][t + 1].flatten()
            all_patches.append(frames)
            all_targets.append(targets)

    patches_tensor = torch.FloatTensor(np.concatenate(all_patches, axis=0))
    targets_tensor = torch.FloatTensor(np.concatenate(all_targets, axis=0)).unsqueeze(-1)

    return {
        'patches': patches_tensor,
        'targets': targets_tensor,
    }


# =============================================================================
# GRID PREDICTION FROM PATCHES
# =============================================================================

def _get_device(model):
    """Get the device a model's parameters live on."""
    return next(model.parameters()).device


def predict_grid_from_patches(model, grid: np.ndarray, hard=True,
                               output_idx: int = None) -> np.ndarray:
    """
    Apply a patch-based model to predict the next grid state.

    Args:
        model: takes [batch, 9] -> [batch, 1] or [batch, 9]
        grid: NxN binary array
        output_idx: if model outputs 9 bits, which index is the center

    Returns:
        NxN predicted binary array
    """
    n = grid.shape[0]
    dev = _get_device(model)
    patches = extract_patches_vectorized(grid)
    patches_t = torch.FloatTensor(patches).to(dev)

    with torch.no_grad():
        pred, _ = model(patches_t, temperature=1.0, hard=hard)
        if pred.shape[-1] > 1:
            idx = output_idx if output_idx is not None else 4
            pred = pred[:, idx]
        else:
            pred = pred.squeeze(-1)
        binary = (pred > 0.5).float().cpu().numpy()

    return binary.reshape(n, n).astype(np.int32)


def predict_sequence_from_model(model, initial_grid: np.ndarray,
                                 num_steps: int) -> list:
    """
    Autoregressively predict a full sequence using a patch model.

    Args:
        model: patch model ([batch, 9] -> [batch, 1])
        initial_grid: NxN binary array
        num_steps: total steps including initial

    Returns:
        list of NxN arrays
    """
    grids = [initial_grid.copy()]
    current = initial_grid.copy()

    model.eval()
    for _ in range(num_steps - 1):
        current = predict_grid_from_patches(model, current)
        grids.append(current.copy())

    return grids


def predict_sequence_multiframe(model, initial_grids: list,
                                 num_steps: int, num_frames: int = 3,
                                 output_idx: int = None) -> list:
    """
    Autoregressively predict using a multi-frame patch model.

    Args:
        model: takes [batch, num_frames * 9] -> [batch, 1] or [batch, 9]
        initial_grids: list of K initial NxN grids
        num_steps: total steps including initial frames
        output_idx: if model outputs 9 bits, which index is the center prediction
                    (default None = model outputs 1 bit, or auto-detect)

    Returns:
        list of NxN arrays
    """
    grids = [g.copy() for g in initial_grids]
    n = initial_grids[0].shape[0]

    model.eval()
    for _ in range(num_steps - len(initial_grids)):
        dev = _get_device(model)
        frame_patches = [extract_patches_vectorized(grids[-num_frames + k])
                         for k in range(num_frames)]
        stacked = np.concatenate(frame_patches, axis=1)  # [N*N, K*9]
        stacked_t = torch.FloatTensor(stacked).to(dev)

        with torch.no_grad():
            pred, _ = model(stacked_t, temperature=1.0, hard=True)
            # Handle both 1-output and 9-output models
            if pred.shape[-1] > 1:
                idx = output_idx if output_idx is not None else 4  # center of 3x3
                pred = pred[:, idx]
            else:
                pred = pred.squeeze(-1)
            binary = (pred > 0.5).float().cpu().numpy()

        grids.append(binary.reshape(n, n).astype(np.int32))

    return grids


def predict_sequence_lmc(model, initial_grid: np.ndarray,
                          num_steps: int) -> list:
    """
    Autoregressively predict using the LMC patch model.

    The LMC maintains a memory state per cell, updated each step.

    Args:
        model: GoLPatchLMC
        initial_grid: NxN binary array
        num_steps: total steps including initial

    Returns:
        list of NxN arrays
    """
    n = initial_grid.shape[0]
    n_cells = n * n
    grids = [initial_grid.copy()]
    current = initial_grid.copy()

    model.eval()
    dev = _get_device(model)
    # Initialize per-cell memory from learned initial state
    memory = model.initial_memory.unsqueeze(0).expand(n_cells, -1).clone()

    with torch.no_grad():
        for _ in range(num_steps - 1):
            # Extract 3x3 patches from current grid
            patches = extract_patches_vectorized(current)
            patches_t = torch.FloatTensor(patches).to(dev)

            # Run one step: predict next state and update memory
            pred, memory, _ = model.cell(
                patches_t, memory, temperature=1.0, hard=True
            )
            # Threshold to binary and reshape back to grid
            binary = (pred > 0.5).float().squeeze(-1).cpu().numpy()
            current = binary.reshape(n, n).astype(np.int32)
            grids.append(current.copy())

    return grids


# =============================================================================
# HIDDEN STATE DEMONSTRATION
# =============================================================================

def demonstrate_hidden_state(grid_size: int = 5, seed: int = 42):
    """
    Generate two sequences that look identical at some step t but
    diverge at t+1 due to different hidden state (age/cooldown).
    """
    seq_a = generate_sequence(grid_size, 6, initial_density=0.3, seed=seed)

    for t in range(1, len(seq_a['grids'])):
        grid_t = seq_a['grids'][t]
        age_t = seq_a['ages'][t]

        if np.any((grid_t == 1) & (age_t >= 2)):
            age_b = np.where(grid_t == 1, 1, 0).astype(np.int32)
            cooldown_b = np.zeros_like(grid_t, dtype=np.int32)

            next_a, _, _ = step_vectorized(grid_t, age_t, seq_a['cooldowns'][t])
            next_b, _, _ = step_vectorized(grid_t, age_b, cooldown_b)

            if not np.array_equal(next_a, next_b):
                return {
                    'matching_grid': grid_t,
                    'age_a': age_t,
                    'age_b': age_b,
                    'next_a': next_a,
                    'next_b': next_b,
                    'step': t,
                    'diverged': True,
                }

    return {'diverged': False}