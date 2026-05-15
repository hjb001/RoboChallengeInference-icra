"""Convert raw WBC robot data to LeRobot v2.1 format WITHOUT video decode/encode.

Same H5 schema, state/action layout (26D state, 24D action), and language
instruction logic as ``convert_wbc_data_to_lerobot.py``. Differences:

  - Source mp4 are NOT decoded or resized; they are copied (or hardlinked)
    verbatim into the output ``videos/`` tree at native resolution. Resize is
    the caller's responsibility at training time.
  - The LeRobot v2.1 directory layout is built directly (parquet + videos/ +
    meta/) instead of going through ``LeRobotDataset.create`` + ``add_frame``.
  - H5/video length alignment is still enforced via ``cv2.CAP_PROP_FRAME_COUNT``;
    excess mp4 frames are harmless because the loader only reads up to
    ``length-1``.
  - Per-episode image stats are placeholder (zeros, count=0), matching the
    pattern used by reference v2.1 datasets like agibot ``task_7186``.

Usage:
  uv run examples/g2/convert_wbc_data_to_lerobot_fast.py \
      --data-dir /workspace/aether_vla/data/wbc \
      --output-dir /workspace/aether_vla/data/robochallenge-wbc
"""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import tyro

ACTION_DIM = 24
STATE_DIM = 26
CAM_NAMES = ("head_color", "hand_left_color", "hand_right_color")
CHUNKS_SIZE = 1000

_GRASP_RE = re.compile(r"grasp\s+(.+?)\s*$", re.IGNORECASE)
_LEAD_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


# ---------- language instruction (verbatim from convert_wbc_data_to_lerobot.py) ----------

def _split_targets(raw: str) -> list[str]:
    parts = re.split(r"\s+and\s+", raw, flags=re.IGNORECASE)
    items: list[str] = []
    for p in parts:
        item = _LEAD_ARTICLE_RE.sub("", p.strip()).rstrip(".").strip()
        if item:
            items.append(item)
    return items


def _build_language_instruction(extra_steps: list[str]) -> str:
    items: list[str] = []
    for s in extra_steps:
        m = _GRASP_RE.match(str(s).strip())
        if m:
            items = _split_targets(m.group(1))
            break
    if not items:
        return ", ".join(str(s) for s in extra_steps)
    if len(items) == 1:
        target_phrase = items[0]
        action_phrase = f"Pick the {items[0]} from the shelf and place it into the cart."
    else:
        target_phrase = " and ".join(items)
        action_object = " and ".join(f"the {it}" for it in items)
        action_phrase = f"Pick {action_object} from the shelf and place them into the cart."
    return f"Target: {target_phrase}. {action_phrase}"


# ---------- state / action builders (verbatim layout) ----------

def _build_state(step) -> np.ndarray:
    joint = step["state/joint/position"][:]
    left_eff = step["state/left_effector/position"][:]
    right_eff = step["state/right_effector/position"][:]
    waist = step["state/waist/position"][:]
    robot_pos = step["state/robot/position"][:]
    robot_ori = step["state/robot/orientation"][:]
    return np.concatenate([
        joint[:7], left_eff, joint[7:14], right_eff,
        waist, robot_pos, robot_ori[2:],
    ]).astype(np.float32)


def _build_action(step) -> np.ndarray:
    joint = step["action/joint/position"][:]
    left_eff = step["action/left_effector/position"][:]
    right_eff = step["action/right_effector/position"][:]
    waist = step["action/waist/position"][:]
    vel = step["action/robot/velocity"][:]
    return np.concatenate([
        joint[:7], left_eff, joint[7:14], right_eff, waist,
        np.array([float(vel[0]), float(vel[1]), float(vel[5])]),
    ]).astype(np.float32)


def _read_states_actions(h5_path: str, num_steps: int) -> tuple[np.ndarray, np.ndarray]:
    states = np.empty((num_steps, STATE_DIM), dtype=np.float32)
    actions = np.empty((num_steps, ACTION_DIM), dtype=np.float32)
    with h5py.File(h5_path, "r") as h5f:
        for t in range(num_steps):
            ts = str(t)
            if ts not in h5f:
                return states[:t], actions[:t]
            step = h5f[ts]
            states[t] = _build_state(step)
            actions[t] = _build_action(step)
    return states, actions


# ---------- per-episode preprocess (worker process) ----------

def _probe_video(path: str) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return n, h, w, fps


def preprocess_episode(h5_path: str) -> dict | None:
    """Read state/action from H5, probe videos, build instruction. No pixel decode."""
    ep_dir = Path(h5_path).parent.parent
    meta_path = ep_dir / "meta" / "episode_meta.json"
    if not meta_path.exists():
        return None

    with open(meta_path) as f:
        meta = json.load(f)
    text_data = json.loads(meta.get("text", "{}"))
    extra_steps = text_data.get("extra", [])
    instruction = (
        _build_language_instruction(extra_steps) if isinstance(extra_steps, list)
        else (str(extra_steps) if extra_steps else "")
    )

    video_dir = ep_dir / "videos"
    video_paths = {cam: video_dir / f"{cam}.mp4" for cam in CAM_NAMES}
    if not all(p.exists() for p in video_paths.values()):
        return None

    video_info = {}
    for cam, p in video_paths.items():
        n, h, w, fps = _probe_video(str(p))
        if n <= 0:
            return None
        video_info[cam] = {"n": n, "h": h, "w": w, "fps": fps}

    with h5py.File(h5_path, "r") as f:
        n_h5 = len(f.keys())
    if n_h5 <= 0:
        return None

    states, actions = _read_states_actions(h5_path, n_h5)
    length = min(len(states), *(v["n"] for v in video_info.values()))
    if length <= 0:
        return None

    return {
        "h5_path": h5_path,
        "length": int(length),
        "states": states[:length],
        "actions": actions[:length],
        "instruction": instruction,
        "video_paths": {cam: str(video_paths[cam]) for cam in CAM_NAMES},
        "video_shapes": {cam: (video_info[cam]["h"], video_info[cam]["w"]) for cam in CAM_NAMES},
        "fps": video_info["head_color"]["fps"],
    }


# ---------- stats helpers ----------

def _vec_stats(arr: np.ndarray) -> dict:
    return {
        "min": arr.min(axis=0).astype(np.float64).tolist(),
        "max": arr.max(axis=0).astype(np.float64).tolist(),
        "mean": arr.mean(axis=0).astype(np.float64).tolist(),
        "std": arr.std(axis=0).astype(np.float64).tolist(),
        "count": [int(arr.shape[0])],
    }


def _scalar_stats(arr: np.ndarray) -> dict:
    return {
        "min": [arr.min().item()],
        "max": [arr.max().item()],
        "mean": [float(arr.mean())],
        "std": [float(arr.std())],
        "count": [int(arr.shape[0])],
    }


def _placeholder_image_stats() -> dict:
    zeros = [[[0.0]], [[0.0]], [[0.0]]]
    return {"min": zeros, "max": zeros, "mean": zeros, "std": zeros, "count": [0]}


def _probe_codec(mp4_path: str) -> tuple[str, str]:
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", mp4_path,
        ], text=True)
        s = json.loads(out)["streams"][0]
        return s.get("codec_name", "h264"), s.get("pix_fmt", "yuv420p")
    except Exception:
        return "h264", "yuv420p"


# ---------- writers ----------

def _write_episode_parquet(
    out_path: Path, ep: dict, ep_idx: int, task_idx: int, global_offset: int, fps: float,
) -> None:
    length = ep["length"]
    state = ep["states"]
    actions = ep["actions"]

    timestamps = (np.arange(length, dtype=np.float32) / fps).astype(np.float32)
    frame_idx = np.arange(length, dtype=np.int64)
    global_idx = np.arange(global_offset, global_offset + length, dtype=np.int64)
    ep_idx_arr = np.full(length, ep_idx, dtype=np.int64)
    task_idx_arr = np.full(length, task_idx, dtype=np.int64)

    state_flat = pa.array(state.reshape(-1).astype(np.float32), type=pa.float32())
    action_flat = pa.array(actions.reshape(-1).astype(np.float32), type=pa.float32())
    state_col = pa.FixedSizeListArray.from_arrays(state_flat, STATE_DIM)
    action_col = pa.FixedSizeListArray.from_arrays(action_flat, ACTION_DIM)

    table = pa.table({
        "state": state_col,
        "actions": action_col,
        "timestamp": pa.array(timestamps),
        "frame_index": pa.array(frame_idx),
        "episode_index": pa.array(ep_idx_arr),
        "index": pa.array(global_idx),
        "task_index": pa.array(task_idx_arr),
    })
    pq.write_table(table, out_path)


def _build_info_json(*, num_episodes, num_frames, num_tasks, cam_shapes, fps, codec, pix_fmt) -> dict:
    features: dict = {}
    for cam in CAM_NAMES:
        h, w = cam_shapes[cam]
        features[cam] = {
            "dtype": "video",
            "shape": [h, w, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(fps),
                "video.codec": codec,
                "video.pix_fmt": pix_fmt,
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    features["state"] = {"dtype": "float32", "shape": [STATE_DIM], "names": ["state"]}
    features["actions"] = {"dtype": "float32", "shape": [ACTION_DIM], "names": ["actions"]}
    features["episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["frame_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["task_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}

    return {
        "codebase_version": "v2.1",
        "robot_type": "g2",
        "total_episodes": num_episodes,
        "total_frames": num_frames,
        "total_tasks": num_tasks,
        "total_videos": num_episodes * len(CAM_NAMES),
        "total_chunks": (num_episodes + CHUNKS_SIZE - 1) // CHUNKS_SIZE,
        "chunks_size": CHUNKS_SIZE,
        "fps": int(round(fps)),
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


# ---------- file installer (copy / hardlink / symlink) ----------

def _install_file(src: str, dst: str, mode: str) -> None:
    if os.path.exists(dst):
        os.remove(dst)
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # cross-device: fall back to copy
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
        return
    shutil.copyfile(src, dst)


# ---------- per-task pipeline ----------

def _build_one_dataset(task_name, h5_paths, output_path, num_workers, link_mode):
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)

    print(f"[{task_name}] preprocessing {len(h5_paths)} episodes "
          f"(num_workers={num_workers}, link_mode={link_mode})")

    # Phase 1: parallel preprocess (read h5 + probe videos + read meta json).
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(preprocess_episode, str(p)): p for p in h5_paths}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"[{task_name}] H5+probe"):
            try:
                r = fut.result()
            except Exception as e:
                print(f"  ERROR on {futures[fut]}: {e}", file=sys.stderr)
                continue
            if r is not None:
                results.append(r)

    if not results:
        print(f"[{task_name}] no usable episodes, skipping")
        return

    # Sort by source path so episode_index is deterministic across runs.
    results.sort(key=lambda r: r["h5_path"])

    # Reference camera shapes / fps (from first episode); skip mismatches.
    ref = results[0]
    cam_shapes = ref["video_shapes"]
    fps = ref["fps"]
    filtered: list[dict] = []
    for r in results:
        ok = True
        for cam in CAM_NAMES:
            if r["video_shapes"][cam] != cam_shapes[cam]:
                print(f"  SKIP (cam shape mismatch): {r['h5_path']} cam={cam} "
                      f"got={r['video_shapes'][cam]} ref={cam_shapes[cam]}", file=sys.stderr)
                ok = False
                break
        if ok and abs(r["fps"] - fps) > 0.1:
            print(f"  SKIP (fps mismatch): {r['h5_path']} got={r['fps']} ref={fps}", file=sys.stderr)
            ok = False
        if ok:
            filtered.append(r)
    results = filtered

    # Build instruction → task_index map (dedup across the task).
    instr_to_idx: dict[str, int] = {}
    for r in results:
        if r["instruction"] not in instr_to_idx:
            instr_to_idx[r["instruction"]] = len(instr_to_idx)

    codec, pix_fmt = _probe_codec(ref["video_paths"]["head_color"])

    (output_path / "meta").mkdir(parents=True, exist_ok=True)

    episodes_lines = []
    episodes_stats_lines = []
    install_jobs: list[tuple[str, str]] = []
    global_offset = 0

    print(f"[{task_name}] writing parquet for {len(results)} episodes ...")
    for new_ep_idx, r in enumerate(tqdm(results, desc=f"[{task_name}] parquet")):
        chunk = new_ep_idx // CHUNKS_SIZE
        chunk_str = f"chunk-{chunk:03d}"

        data_chunk_dir = output_path / "data" / chunk_str
        data_chunk_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = data_chunk_dir / f"episode_{new_ep_idx:06d}.parquet"
        task_idx = instr_to_idx[r["instruction"]]
        _write_episode_parquet(parquet_path, r, new_ep_idx, task_idx, global_offset, fps)

        for cam in CAM_NAMES:
            cam_dir = output_path / "videos" / chunk_str / cam
            cam_dir.mkdir(parents=True, exist_ok=True)
            dst = cam_dir / f"episode_{new_ep_idx:06d}.mp4"
            install_jobs.append((r["video_paths"][cam], str(dst)))

        length = r["length"]
        episodes_lines.append({
            "episode_index": new_ep_idx,
            "tasks": [r["instruction"]],
            "length": length,
        })

        ep_idx_arr = np.full(length, new_ep_idx, dtype=np.int64)
        frame_idx_arr = np.arange(length, dtype=np.int64)
        global_idx_arr = np.arange(global_offset, global_offset + length, dtype=np.int64)
        task_idx_arr = np.full(length, task_idx, dtype=np.int64)
        timestamp_arr = np.arange(length, dtype=np.float32) / fps

        ep_stats = {
            "state": _vec_stats(r["states"]),
            "actions": _vec_stats(r["actions"]),
            "episode_index": _scalar_stats(ep_idx_arr),
            "frame_index": _scalar_stats(frame_idx_arr),
            "index": _scalar_stats(global_idx_arr),
            "task_index": _scalar_stats(task_idx_arr),
            "timestamp": _scalar_stats(timestamp_arr),
        }
        for cam in CAM_NAMES:
            ep_stats[cam] = _placeholder_image_stats()
        episodes_stats_lines.append({"episode_index": new_ep_idx, "stats": ep_stats})

        global_offset += length

    # Parallel mp4 install (copy / hardlink / symlink). I/O bound, threads are fine.
    print(f"[{task_name}] installing {len(install_jobs)} mp4 files (mode={link_mode}) ...")
    with ThreadPoolExecutor(max_workers=max(8, num_workers)) as pool:
        list(tqdm(
            pool.map(lambda j: _install_file(j[0], j[1], link_mode), install_jobs),
            total=len(install_jobs), desc=f"[{task_name}] mp4 {link_mode}",
        ))

    with open(output_path / "meta" / "tasks.jsonl", "w") as f:
        for instr, idx in sorted(instr_to_idx.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": idx, "task": instr}) + "\n")

    with open(output_path / "meta" / "episodes.jsonl", "w") as f:
        for line in episodes_lines:
            f.write(json.dumps(line) + "\n")

    with open(output_path / "meta" / "episodes_stats.jsonl", "w") as f:
        for line in episodes_stats_lines:
            f.write(json.dumps(line) + "\n")

    info = _build_info_json(
        num_episodes=len(results),
        num_frames=global_offset,
        num_tasks=len(instr_to_idx),
        cam_shapes=cam_shapes,
        fps=fps,
        codec=codec,
        pix_fmt=pix_fmt,
    )
    with open(output_path / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=4)

    print(f"[{task_name}] done -> {output_path}  "
          f"(episodes={len(results)}, frames={global_offset}, tasks={len(instr_to_idx)})")


def main(
    data_dir: str = "/workspace/aether_vla/data/wbc",
    *,
    output_dir: str = "/workspace/aether_vla/data/robochallenge-wbc",
    num_workers: int = 16,
    link_mode: str = "copy",
    limit: int | None = None,
):
    """Convert raw WBC episodes to LeRobot v2.1 (one dataset per task subdir).

    Args:
        data_dir: Root directory containing raw WBC tasks.
        output_dir: Where per-task LeRobot datasets are written.
        num_workers: Worker processes for the H5 + video-probe phase.
        link_mode: How to install mp4 files into the output. ``copy`` is a real
            copy (safe, costs disk space); ``hardlink`` is instant and uses no
            extra disk (requires same filesystem); ``symlink`` is also instant
            but breaks if the source is moved.
        limit: If set, process only the first N episodes per task (useful for
            smoke tests).
    """
    if link_mode not in {"copy", "hardlink", "symlink"}:
        raise ValueError(f"link_mode must be copy/hardlink/symlink, got {link_mode!r}")

    data_dir_path = Path(data_dir)
    output_root = Path(output_dir)

    all_h5 = sorted(data_dir_path.glob("**/aligned_joints.h5"))
    all_h5 = [p for p in all_h5 if "record" not in p.parts]

    by_task: dict[str, list[Path]] = {}
    for p in all_h5:
        rel = p.relative_to(data_dir_path)
        task_name = rel.parts[0]
        by_task.setdefault(task_name, []).append(p)

    if not by_task:
        print(f"No aligned_joints.h5 found under {data_dir_path}")
        return

    print(f"Found {len(all_h5)} episodes across {len(by_task)} task(s): {sorted(by_task)}")

    for task_name in sorted(by_task):
        paths = sorted(by_task[task_name])
        if limit is not None:
            paths = paths[:limit]
        _build_one_dataset(
            task_name=task_name,
            h5_paths=paths,
            output_path=output_root / task_name,
            num_workers=num_workers,
            link_mode=link_mode,
        )


if __name__ == "__main__":
    tyro.cli(main)
