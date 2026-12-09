"""Check a recorded cup-stacking LeRobot dataset: which episodes really succeeded, which look bad,
and whether the kept episodes cover what the verification specs and the evaluation file ask for.

Why this exists
---------------
generate.py keeps an episode when the state machine's own ``success_mask`` passes
(scripts/datagen/generate.py:214, 232-233). For cup stacking that mask only checks the blue cup is
within +-5 cm of the pink cup in x and y, with no height check
(packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py:50-51, 179-189).
The task's real success term, which evaluation uses, is stricter: within 2 cm in x and y AND the blue
cup's root 8-10 cm above the pink cup's root
(packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py:60-91,
eval/cup_stacking_eval.py:60-89). So saved episodes can still be failures.

The recorder writes ``object_position.<cup>`` on every frame
(packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py:289,
packages/simulator/src/simulator/utils/lerobot_recorder.py:67-81), so the real success term can be
re-checked offline from the last frame. ``scripts/store.py verify`` only checks coverage (initial
positions, lighting, reference forms), never success.

Runs in the general environment (numpy + pyarrow only, no simulator, no GPU):

    uv run python scripts/datagen/check_dataset.py datasets/${HF_USER}/<repo_name>
    uv run python scripts/datagen/check_dataset.py datasets/${HF_USER}/<repo_name> \
        --csv outputs/check.csv --drop-list outputs/drop_episodes.txt

Exit code: 0 when every episode passes and coverage is met, 1 otherwise (handy in scripts).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# --- task success term (cup_stacking_env_cfg.py:83-91 and eval/cup_stacking_eval.py:81-89) ---------
TASK_XY_TOL = 0.02
TASK_Z_RANGE = (0.08, 0.10)
# --- the state machine's looser check (cup_stacking.py:50-51) -------------------------------------
SM_XY_TOL = 0.05

# --- what evaluation samples (eval/cup_stacking_eval.py:47, 55, 142-163) and the group's specs ------
# (verification branch my_specs/*.ttl use the same boxes, 3x3 grids, min 2 per cell, min 10 per reference)
EVAL_BOX = {
    "blue_cup": (8.80, 9.00, 6.38, 6.58),
    "pink_cup": (9.00, 9.20, 6.38, 6.58),
}
EVAL_LIGHT = {"intensity": (2500.0, 8000.0), "color_temperature": (3000.0, 6500.0)}
COLOR_PHRASES = {"blue_cup": "blue object", "pink_cup": "pink object"}
NAME_PHRASES = {"blue_cup": "blue cup", "pink_cup": "pink cup"}

BLUE, PINK = "object_position.blue_cup", "object_position.pink_cup"
LIGHT = "lighting.rect_light"


@dataclass
class Episode:
    index: int
    frames: int
    task: str = ""
    blue0: np.ndarray | None = None
    pink0: np.ndarray | None = None
    offset_final: np.ndarray | None = None
    light0: np.ndarray | None = None
    flags: list[str] = field(default_factory=list)  # BAD:..., WARN:...
    metrics: dict = field(default_factory=dict)

    @property
    def bad(self) -> bool:
        return any(f.startswith("BAD") for f in self.flags)


def _fixed_list_to_numpy(col: pa.ChunkedArray) -> np.ndarray:
    """A column of fixed-size float lists -> (rows, width) float64 array (NaN for nulls)."""
    col = col.combine_chunks()
    n = len(col)
    if n == 0:
        return np.zeros((0, 0))
    if col.null_count:
        rows = [np.full(len(next(v for v in col.to_pylist() if v is not None)), np.nan) if v is None else v
                for v in col.to_pylist()]
        return np.asarray(rows, dtype=np.float64)
    flat = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.float64)
    return flat.reshape(n, -1)


def load(root: Path) -> tuple[dict, dict[str, np.ndarray], dict[int, str]]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        sys.exit(f"Not a LeRobot dataset: {info_path} is missing")
    features = json.loads(info_path.read_text()).get("features", {})
    for key in (BLUE, PINK):
        if key not in features:
            sys.exit(f"{key} is not in meta/info.json; record with simulator.utils.lerobot_recorder.LeRobotRecorderManager")
    wanted = ["episode_index", "frame_index", BLUE, PINK]
    wanted += [k for k in ("action", "observation.state", LIGHT) if k in features] + ["task_index"]
    shards = sorted((root / "data").glob("**/*.parquet"))
    if not shards:
        sys.exit(f"No parquet shards under {root / 'data'}")
    tables = []
    for shard in shards:
        names = set(pq.read_schema(shard).names)
        tables.append(pq.read_table(shard, columns=[c for c in wanted if c in names]))
    table = pa.concat_tables(tables, promote_options="default")
    cols: dict[str, np.ndarray] = {}
    for name in table.column_names:
        col = table.column(name)
        if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type) or pa.types.is_large_list(col.type):
            cols[name] = _fixed_list_to_numpy(col)
        else:
            cols[name] = col.to_numpy(zero_copy_only=False)
    tasks: dict[int, str] = {}
    tasks_path = root / "meta" / "tasks.parquet"
    if tasks_path.is_file():
        t = pq.read_table(tasks_path).to_pydict()
        texts = t.get("task") or t.get("__index_level_0__")
        if texts is not None and "task_index" in t:
            tasks = {int(i): str(s) for i, s in zip(t["task_index"], texts)}
    return features, cols, tasks


def task_success(offset: np.ndarray) -> np.ndarray:
    """offset = blue - pink, (..., 3). The task's success term."""
    xy_ok = np.all(np.abs(offset[..., :2]) <= TASK_XY_TOL, axis=-1)
    return xy_ok & (offset[..., 2] >= TASK_Z_RANGE[0]) & (offset[..., 2] <= TASK_Z_RANGE[1])


def check_episode(idx: int, rows: np.ndarray, cols: dict[str, np.ndarray], tasks: dict[int, str], args) -> Episode:
    blue, pink = cols[BLUE][rows], cols[PINK][rows]
    ep = Episode(index=idx, frames=len(rows))
    if "task_index" in cols:
        ep.task = tasks.get(int(cols["task_index"][rows[0]]), "")
    ep.blue0, ep.pink0 = blue[0], pink[0]
    if LIGHT in cols:
        ep.light0 = cols[LIGHT][rows[0]]

    numeric = [blue, pink] + [cols[k][rows] for k in ("action", "observation.state") if k in cols]
    if any(not np.all(np.isfinite(a)) for a in numeric):
        ep.flags.append("BAD:nan_or_inf")
        return ep

    offset = blue - pink
    ep.offset_final = offset[-1]
    ok_final = bool(task_success(offset[-1]))
    ok_any = bool(task_success(offset).any())
    sm_ok = bool(np.all(np.abs(offset[-1, :2]) < SM_XY_TOL))
    lift = float(blue[:, 2].max() - blue[0, 2])
    pink_xy_move = float(np.linalg.norm(pink[:, :2] - pink[0, :2], axis=1).max())
    pink_z_move = float(np.abs(pink[:, 2] - pink[0, 2]).max())
    tail = blue[-min(args.settle_frames, len(blue)):]
    settle = float(np.linalg.norm(tail - tail[-1], axis=1).max())
    ep.metrics = dict(
        task_success_final=ok_final, task_success_any=ok_any, sm_success_final=sm_ok,
        final_dx=float(offset[-1, 0]), final_dy=float(offset[-1, 1]), final_dz=float(offset[-1, 2]),
        blue_max_lift=lift, pink_max_xy_move=pink_xy_move, pink_max_z_move=pink_z_move,
        blue_motion_last_frames=settle,
    )

    if not ok_final:
        why = []
        if np.any(np.abs(offset[-1, :2]) > TASK_XY_TOL):
            why.append(f"xy off by ({offset[-1, 0]*100:+.1f},{offset[-1, 1]*100:+.1f}) cm")
        if not (TASK_Z_RANGE[0] <= offset[-1, 2] <= TASK_Z_RANGE[1]):
            why.append(f"dz {offset[-1, 2]*100:.1f} cm")
        ep.flags.append("BAD:task_fail_final[" + "; ".join(why) + "]")
    if lift < args.min_lift:
        ep.flags.append(f"BAD:blue_never_lifted({lift*100:.1f}cm)")
    if lift > args.max_lift:
        ep.flags.append(f"WARN:blue_lifted_very_high({lift*100:.0f}cm)")
    if pink_xy_move > args.pink_move:
        ep.flags.append(f"WARN:pink_pushed({pink_xy_move*100:.1f}cm)")
    if pink_z_move > args.pink_move:
        ep.flags.append(f"WARN:pink_tipped_or_lifted({pink_z_move*100:.1f}cm)")
    if ok_final and settle > args.settle_tol:
        ep.flags.append(f"WARN:blue_still_moving_at_end({settle*1000:.0f}mm)")
    if ok_any and not ok_final:
        ep.flags.append("WARN:was_stacked_then_lost")

    if "action" in cols:
        act = cols["action"][rows]
        if act.shape[1] >= 8:
            jump = float(np.abs(np.diff(act[:, :7], axis=0)).max()) if len(act) > 1 else 0.0
            ep.metrics["max_arm_action_step"] = jump
            if jump > args.action_jump:
                ep.flags.append(f"WARN:arm_action_jump({jump:.2f}rad)")
            if act[-1, 7] <= 0:
                ep.flags.append("WARN:gripper_closed_at_end")
    return ep


def grid_counts(points: np.ndarray, box, n=3) -> tuple[np.ndarray, int]:
    x0, x1, y0, y1 = box
    i = np.floor((points[:, 0] - x0) / (x1 - x0) * n)
    j = np.floor((points[:, 1] - y0) / (y1 - y0) * n)
    # the right/top edge belongs to the last cell
    i = np.where(points[:, 0] == x1, n - 1, i)
    j = np.where(points[:, 1] == y1, n - 1, j)
    inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    counts = np.zeros((n, n), dtype=int)
    for a, b in zip(i[inside].astype(int), j[inside].astype(int)):
        counts[b, a] += 1
    return counts, int((~inside).sum())


def print_grid(title: str, counts: np.ndarray, outside: int, minimum: int, xlabel: str, ylabel: str) -> bool:
    print(f"\n{title}  (rows: {ylabel} high->low, cols: {xlabel} low->high; need >= {minimum} per cell)")
    for row in counts[::-1]:
        print("   " + " ".join(f"{c:4d}{'' if c >= minimum else '!'}" for c in row))
    short = int((counts < minimum).sum())
    print(f"   cells short: {short}/{counts.size}; outside the box: {outside}")
    return short == 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path, help="LeRobot dataset folder, e.g. datasets/<hf_user>/<repo_name>")
    p.add_argument("--csv", type=Path, help="write one row per episode here")
    p.add_argument("--drop-list", type=Path, help="write the indices of BAD episodes here (one line, JSON list)")
    p.add_argument("--strict", action="store_true", help="also drop episodes that only have WARN flags")
    p.add_argument("--min-lift", type=float, default=0.05, help="m; less than this and the blue cup was never picked up")
    p.add_argument("--max-lift", type=float, default=0.45, help="m; warn above this lift")
    p.add_argument("--pink-move", type=float, default=0.02, help="m; warn when the pink cup moves more than this")
    p.add_argument("--settle-frames", type=int, default=15, help="frames at the end checked for motion")
    p.add_argument("--settle-tol", type=float, default=0.005, help="m; motion over the last frames above this is 'still moving'")
    p.add_argument("--action-jump", type=float, default=0.15, help="rad; per-frame arm action change to warn on")
    p.add_argument("--min-per-cell", type=int, default=2, help="as cp:minEpisodesPerCell in my_specs")
    p.add_argument("--min-per-reference", type=int, default=10, help="as cp:minEpisodesPerReference in my_specs")
    args = p.parse_args()

    _, cols, tasks = load(args.dataset)
    ep_idx = cols["episode_index"].astype(int)
    order = np.lexsort((cols["frame_index"], ep_idx))
    ids, starts, counts = np.unique(ep_idx[order], return_index=True, return_counts=True)
    episodes = [check_episode(int(e), order[s:s + n], cols, tasks, args) for e, s, n in zip(ids, starts, counts)]

    # duplicate start layouts (same --seed reused across --resume runs replays the same resets)
    seen: dict[tuple, int] = {}
    for ep in episodes:
        key = tuple(np.round(np.concatenate([ep.blue0, ep.pink0])[[0, 1, 3, 4]], 4))
        if key in seen:
            ep.flags.append(f"WARN:same_start_as_episode_{seen[key]}")
        else:
            seen[key] = ep.index

    frames = np.array([e.frames for e in episodes])
    med = float(np.median(frames))
    for ep in episodes:
        if ep.frames < 0.8 * med:
            ep.flags.append(f"WARN:short_episode({ep.frames}<{med:.0f} median)")

    # ---- per-episode report ---------------------------------------------------------------------
    n = len(episodes)
    real = sum(bool(e.metrics.get("task_success_final")) for e in episodes)
    bad = [e for e in episodes if e.bad]
    warn_only = [e for e in episodes if not e.bad and e.flags]
    print(f"Dataset: {args.dataset}  episodes: {n}  frames: {int(frames.sum())}  (median {med:.0f}/episode)")
    print(f"Real task success at the last frame (2 cm xy, 8-10 cm up): {real}/{n}"
          f" ({100 * real / max(n, 1):.0f}%)")
    print(f"BAD episodes: {len(bad)}   WARN-only episodes: {len(warn_only)}   clean: {n - len(bad) - len(warn_only)}")
    dz = np.array([e.metrics["final_dz"] for e in episodes if "final_dz" in e.metrics])
    if len(dz):
        print(f"Final blue-pink height dz (cm): min {dz.min()*100:.1f}  median {np.median(dz)*100:.1f}  max {dz.max()*100:.1f}"
              f"   (task needs 8.0-10.0)")
    reasons = Counter(f.split("(")[0].split("[")[0] for e in episodes for f in e.flags)
    if reasons:
        print("Flag counts: " + ", ".join(f"{k} x{v}" for k, v in reasons.most_common()))
    for e in episodes:
        if e.flags:
            print(f"  ep {e.index:4d}: " + "  ".join(e.flags))

    drop = [e.index for e in episodes if e.bad or (args.strict and e.flags)]
    keep = [e for e in episodes if e.index not in set(drop)]

    # ---- coverage of the kept episodes vs evaluation / my_specs ---------------------------------
    print(f"\nCoverage of the {len(keep)} episodes that would be kept, against the evaluation ranges:")
    ok_cov = True
    if keep:
        for name, key in (("blue_cup", "blue0"), ("pink_cup", "pink0")):
            pts = np.array([getattr(e, key)[:2] for e in keep])
            c, out = grid_counts(pts, EVAL_BOX[name])
            ok_cov &= print_grid(f"{name} start x/y {EVAL_BOX[name]}", c, out, args.min_per_cell, "x", "y")
        lights = np.array([e.light0 for e in keep if e.light0 is not None])
        if len(lights):
            box = (*EVAL_LIGHT["intensity"], *EVAL_LIGHT["color_temperature"])
            c, out = grid_counts(lights[:, :2], box)
            ok_cov &= print_grid(f"rect_light intensity/colour temperature {box}", c, out, args.min_per_cell,
                                 "intensity", "temperature")
        print(f"\nReference forms (need >= {args.min_per_reference} each):")
        for obj in ("blue_cup", "pink_cup"):
            by_color = sum(COLOR_PHRASES[obj] in e.task for e in keep)
            by_name = sum(NAME_PHRASES[obj] in e.task for e in keep)
            enough = by_color >= args.min_per_reference and by_name >= args.min_per_reference
            ok_cov &= enough
            print(f"   {obj}: by name {by_name}, by color {by_color}{'' if enough else '   <- short'}")
    else:
        ok_cov = False

    # ---- outputs ---------------------------------------------------------------------------------
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        metric_keys = sorted({k for e in episodes for k in e.metrics})
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode_index", "frames", "verdict", "blue0_x", "blue0_y", "pink0_x", "pink0_y",
                        "light_intensity", "light_temperature", "task", *metric_keys, "flags"])
            for e in episodes:
                verdict = "BAD" if e.bad else ("WARN" if e.flags else "OK")
                light = list(e.light0[:2]) if e.light0 is not None else [math.nan, math.nan]
                w.writerow([e.index, e.frames, verdict, *e.blue0[:2], *e.pink0[:2], *light, e.task,
                            *[e.metrics.get(k, "") for k in metric_keys], " ".join(e.flags)])
        print(f"\nWrote {args.csv}")
    if args.drop_list:
        args.drop_list.parent.mkdir(parents=True, exist_ok=True)
        args.drop_list.write_text(json.dumps(drop) + "\n")
        print(f"Wrote {args.drop_list}")
    if drop:
        root = args.dataset.resolve()
        print("\nTo make a filtered copy without these episodes (keeps the original):")
        print(f"  HF_LEROBOT_HOME={root.parent.parent} uv run lerobot-edit-dataset \\\n"
              f"      --repo_id {root.parent.name}/{root.name} --new_repo_id {root.parent.name}/{root.name}_filtered \\\n"
              f"      --operation.type delete_episodes --operation.episode_indices \"{json.dumps(drop)}\"")
    return 0 if not drop and ok_cov else 1


if __name__ == "__main__":
    sys.exit(main())
