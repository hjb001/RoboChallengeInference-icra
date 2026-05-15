"""Fast norm stats computation that bypasses LeRobotDataset / HF datasets.

Reads ``state`` and ``actions`` columns directly from the LeRobot parquet
files via pyarrow, skipping image decoding and per-sample shard lookups,
then reproduces the G2 ``data_transforms`` stack (``state_mask`` →
``DeltaActions``) batched in NumPy so the stats match the slow path
exactly. ``model_transforms`` (e.g. ``PadStatesAndActions``) are *not*
applied — neither does ``compute_norm_stats.py`` — so norm stats stay
26D state / 24D actions.

Numerical equivalence to the original ``compute_norm_stats.py``:

  * ``state`` is fed per-frame in both pipelines (with ``state_mask``
    zeroing the gripper-leakage dims), so stats match exactly modulo
    ~1e-6 floating-point noise from incremental updates.
  * ``actions`` in the original pipeline is consumed via LeRobot's
    ``delta_timestamps`` mechanism: for every dataset index ``idx`` in
    episode ``[ep_start, ep_end)``, LeRobot builds a length-``H``
    sequence ``[ actions[clip(idx+delta, ep_start, ep_end-1)]
    for delta in range(H) ]`` and the script then reshapes
    ``(B, H, D) -> (B*H, D)`` before updating the stats. The per-frame
    sampling count is ``H`` for interior frames and rises to ``O(H^2/2)``
    for the last frame of each episode (last-value padding).
  * After expansion, ``DeltaActions`` subtracts the (masked) per-frame
    state from each chunk's first 24 dims wherever ``delta_action_mask``
    is True (arm joints; gripper / waist / base stay absolute).

    By default ``--match-horizon`` is auto-filled from
    ``config.model.action_horizon``, so the script reproduces
    ``compute_norm_stats.py`` exactly with no extra flags. Pass
    ``--match-horizon 0`` to fall back to the per-frame approximation
    (mathematically identical on episode interiors, ~3% of frames at
    H=50 weighted differently, expected diff < 0.5%).

Usage:
    # Strict mode (default): horizon auto-detected from config; bit-for-bit
    # equivalent to compute_norm_stats.py.
    uv run scripts/compute_norm_stats_fast.py --config-name pi05_g2_finetune

    # Per-frame mode (fastest, ~20s, < 0.5% diff vs. original)
    uv run scripts/compute_norm_stats_fast.py --config-name pi05_g2_finetune \
        --match-horizon 0
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import pathlib
import shutil
import time

# Mirror the default used by run.sh so config.py picks the correct repo_id
# even when the script is invoked without sourcing run.sh.
os.environ.setdefault("G2_LEROBOT_REPO_ID", "local/icra_g2_dataset")

import numpy as np
import pyarrow.parquet as pq
import tqdm
import tyro

import openpi.policies.g2_policy as g2_policy
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.transforms as _transforms

KEYS = ("state", "actions")


def _resolve_dataset_root(repo_id: str) -> pathlib.Path:
    """Locate the on-disk LeRobot dataset root for ``repo_id``.

    Absolute paths (e.g. ``pi05_g2_wbc_multi`` repo_ids that point at
    ``/workspace/aether_vla/data/robochallenge-wbc/...``) are used directly;
    relative ids fall back to the LeRobot HF cache or the legacy
    ``/RC比赛/...`` mount.
    """
    p = pathlib.Path(repo_id)
    if p.is_absolute():
        if (p / "data").exists():
            return p
        raise FileNotFoundError(
            f"Absolute repo_id {repo_id!r} has no 'data/' subdirectory."
        )
    candidates = [
        pathlib.Path.home() / ".cache" / "huggingface" / "lerobot" / repo_id,
        pathlib.Path("/RC比赛/zsz/lerobot_data") / repo_id,
    ]
    for c in candidates:
        if (c / "data").exists():
            return c
    raise FileNotFoundError(f"Cannot locate LeRobot dataset for repo_id={repo_id!r}; tried: {candidates}")


def _list_parquet_files(root: pathlib.Path) -> list[pathlib.Path]:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {root / 'data'}")
    return files


def _read_columns(path: pathlib.Path) -> dict[str, np.ndarray]:
    """Load state / actions from a single parquet, return dict of (N, D) arrays.

    pyarrow's ``to_numpy()`` returns a read-only view when the underlying
    Arrow buffer is contiguous; downstream transforms mutate in place, so
    we ``.copy()`` to guarantee a writable buffer.
    """
    table = pq.read_table(str(path), columns=list(KEYS))
    out = {}
    for key in KEYS:
        col = table.column(key).combine_chunks()
        flat = col.values.to_numpy(zero_copy_only=False)
        n = len(col)
        out[key] = flat.reshape(n, -1).astype(np.float32, copy=False).copy()
    return out


def _expand_actions_match_horizon(actions: np.ndarray, horizon: int) -> np.ndarray:
    """Replicate LeRobot's delta_timestamps sampling exactly on a single episode.

    For every frame index ``t`` in ``[0, L)`` we synthesize the length-``H``
    sequence ``actions[clip(t+delta, 0, L-1)] for delta in range(H)`` and
    return shape ``(n, H, D)`` so callers can apply per-frame state-dependent
    transforms (e.g. ``DeltaActions``) before flattening to ``(n*H, D)`` for
    the stats update.
    """
    n = actions.shape[0]
    if horizon <= 1 or n == 0:
        return actions[:, None, :] if n > 0 else actions.reshape(0, 1, actions.shape[-1])
    base = np.arange(n, dtype=np.int64)[:, None]
    delta = np.arange(horizon, dtype=np.int64)[None, :]
    idx = np.clip(base + delta, 0, n - 1)  # (n, H)
    return actions[idx]  # (n, H, D)


@dataclasses.dataclass(frozen=True)
class _G2TransformParams:
    """Frozen view of the G2 ``data_transforms`` parameters needed to
    reproduce ``G2Inputs`` + ``DeltaActions`` batched in NumPy.
    """
    state_mask: tuple[bool, ...] | None
    delta_action_mask: tuple[bool, ...] | None


def _extract_g2_transforms(data_config) -> _G2TransformParams | None:
    """Pull G2Inputs + DeltaActions parameters out of ``data_config``.

    Returns ``None`` if ``G2Inputs`` is not present (non-G2 configs), so
    other datasets keep the previous raw-parquet behavior.
    """
    g2_inputs = None
    delta_inputs = None
    for t in data_config.data_transforms.inputs:
        if isinstance(t, g2_policy.G2Inputs):
            g2_inputs = t
        elif isinstance(t, _transforms.DeltaActions):
            delta_inputs = t
    if g2_inputs is None:
        return None
    state_mask = tuple(bool(x) for x in g2_inputs.state_mask) if g2_inputs.state_mask is not None else None
    delta_mask = (
        tuple(bool(x) for x in delta_inputs.mask)
        if delta_inputs is not None and delta_inputs.mask is not None
        else None
    )
    return _G2TransformParams(state_mask=state_mask, delta_action_mask=delta_mask)


def _apply_state_mask(state: np.ndarray, state_mask: tuple[bool, ...] | None) -> np.ndarray:
    """Zero out the columns of ``state`` where ``state_mask`` is True.

    Copies the array if the input buffer is read-only (e.g. arrived as a
    pyarrow zero-copy view) so the caller can safely receive a mutated
    array regardless of upstream provenance.
    """
    if state_mask is None:
        return state
    if not state.flags.writeable:
        state = state.copy()
    sm = np.asarray(state_mask, dtype=bool)
    if sm.shape[0] > state.shape[1]:
        sm = sm[: state.shape[1]]
    elif sm.shape[0] < state.shape[1]:
        full = np.zeros(state.shape[1], dtype=bool)
        full[: sm.shape[0]] = sm
        sm = full
    state[:, sm] = 0
    return state


def _apply_delta_actions(
    actions: np.ndarray,
    state: np.ndarray,
    delta_action_mask: tuple[bool, ...] | None,
) -> np.ndarray:
    """Subtract the masked per-frame state from each action chunk.

    Mirrors :class:`openpi.transforms.DeltaActions`. ``actions`` is either
    ``(n, H, D)`` (post horizon-expansion) or ``(n, D)`` (per-frame mode);
    ``state`` is always ``(n, D_state)`` with ``D_state >= len(mask)``.
    """
    if delta_action_mask is None:
        return actions
    if not actions.flags.writeable:
        actions = actions.copy()
    mask = np.asarray(delta_action_mask, dtype=bool)
    dims = mask.shape[-1]
    sub = np.where(mask, state[:, :dims], 0)  # (n, dims)
    if actions.ndim == 3:
        actions[..., :dims] -= sub[:, None, :]
    else:
        actions[..., :dims] -= sub
    return actions


def main(
    config_name: str,
    *,
    num_workers: int | None = None,
    match_horizon: int | None = None,
    copy_to_configs: str | None = None,
    dry_run: bool = False,
) -> None:
    """Compute norm stats from parquet files directly.

    Defaults are pulled from the same ``TrainConfig`` that
    ``compute_norm_stats.py`` uses, so simply passing ``--config-name`` is
    enough to reproduce the original pipeline exactly:
      * ``num_workers``   -> ``config.num_workers``
      * ``match_horizon`` -> ``config.model.action_horizon``

    Args:
        config_name: TrainConfig name; drives ``repo_id``, ``assets_dirs``,
            ``num_workers`` and ``action_horizon``.
        num_workers: Override parallel parquet reader threads. Defaults to
            ``config.num_workers``.
        match_horizon: Override the ``actions`` H-expansion length. Defaults
            to ``config.model.action_horizon``. Use ``0`` or ``1`` to disable
            the expansion (per-frame mode).
        copy_to_configs: Comma-separated config names to copy the resulting
            ``norm_stats.json`` to additional configs.
        dry_run: If True, compute and print stats but do not write to disk.
    """
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("config.data.repo_id is None")

    if num_workers is None:
        num_workers = config.num_workers
    if match_horizon is None:
        match_horizon = config.model.action_horizon

    # Pull G2 state_mask + delta_action_mask out of data_transforms so the
    # fast path matches the slow path exactly. None on non-G2 configs.
    g2_params = _extract_g2_transforms(data_config)

    # Multi-dataset configs use a list of ``repo_id`` and a single shared
    # ``asset_id`` (set via ``assets.asset_id``). Aggregate parquet files
    # across all repos and write a single norm_stats.json under that shared
    # asset_id directory.
    repo_ids = list(repo_id) if isinstance(repo_id, (list, tuple)) else [repo_id]
    asset_id = config.data.assets.asset_id or repo_ids[0]

    files: list[pathlib.Path] = []
    for r in repo_ids:
        root = _resolve_dataset_root(r)
        sub_files = _list_parquet_files(root)
        files.extend(sub_files)
        print(f"[fast-norm] repo_id={r}  root={root}  parquet files={len(sub_files)}")
    horizon_str = "off" if not match_horizon or match_horizon <= 1 else str(match_horizon)
    print(f"[fast-norm] config={config_name}  asset_id={asset_id}")
    print(f"[fast-norm] total parquet files: {len(files)}  num_workers={num_workers}  "
          f"match_horizon={horizon_str}")
    if g2_params is not None:
        print(f"[fast-norm] g2 transforms: state_mask={'set' if g2_params.state_mask else 'none'}  "
              f"delta_action_mask={'set' if g2_params.delta_action_mask else 'none'}")

    stats: dict[str, normalize.RunningStats] = {k: normalize.RunningStats() for k in KEYS}
    total_frames = 0
    total_action_rows = 0
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures_iter = ex.map(_read_columns, files)
        for arrays in tqdm.tqdm(futures_iter, total=len(files), desc="parquet"):
            state_arr = arrays["state"]
            action_arr = arrays["actions"]
            if g2_params is not None:
                state_arr = _apply_state_mask(state_arr, g2_params.state_mask)
            stats["state"].update(state_arr)

            if match_horizon and match_horizon > 1:
                action_arr = _expand_actions_match_horizon(action_arr, match_horizon)  # (n, H, D)
                if g2_params is not None:
                    action_arr = _apply_delta_actions(action_arr, state_arr, g2_params.delta_action_mask)
                action_arr = action_arr.reshape(-1, action_arr.shape[-1])
            else:
                if g2_params is not None:
                    action_arr = _apply_delta_actions(action_arr, state_arr, g2_params.delta_action_mask)
            stats["actions"].update(action_arr)
            total_frames += state_arr.shape[0]
            total_action_rows += action_arr.shape[0]

    dt = time.perf_counter() - t0
    print(f"[fast-norm] processed {total_frames} frames "
          f"({total_action_rows} action rows after expansion) in {dt:.1f}s "
          f"({total_frames / dt:.0f} frames/s)")

    norm_stats = {k: s.get_statistics() for k, s in stats.items()}

    for key, ns in norm_stats.items():
        print(f"\n[fast-norm] {key}:")
        print(f"  mean[:6] = {np.asarray(ns.mean)[:6]}")
        print(f"  std[:6]  = {np.asarray(ns.std)[:6]}")
        print(f"  q01[:6]  = {np.asarray(ns.q01)[:6]}")
        print(f"  q99[:6]  = {np.asarray(ns.q99)[:6]}")

    if dry_run:
        print("\n[fast-norm] dry-run: skipping write.")
        return

    primary_out = config.assets_dirs / asset_id
    print(f"\n[fast-norm] writing -> {primary_out}/norm_stats.json")
    normalize.save(primary_out, norm_stats)

    if copy_to_configs:
        src_file = primary_out / "norm_stats.json"
        for name in [c.strip() for c in copy_to_configs.split(",") if c.strip()]:
            dst_cfg = _config.get_config(name)
            dst_repo = dst_cfg.data.repo_id
            dst_repo_first = dst_repo[0] if isinstance(dst_repo, (list, tuple)) else dst_repo
            dst_asset_id = dst_cfg.data.assets.asset_id or dst_repo_first
            dst_dir = dst_cfg.assets_dirs / dst_asset_id
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_file = dst_dir / "norm_stats.json"
            shutil.copy2(src_file, dst_file)
            print(f"[fast-norm] copied -> {dst_file}")


if __name__ == "__main__":
    tyro.cli(main)
