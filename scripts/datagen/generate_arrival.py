"""
References: https://github.com/LightwheelAI/leisaac
Unified data generation script using state machines.

Selects the state machine for --task and runs --num_demos episodes. The task's
reset events randomize the object positions at the start of every episode.

With --num_envs N, the N envs run one episode each per round, in lockstep
(the state machine steps all envs together and the round ends when it is
done). Each env's episode is judged and recorded on its own: a round records
the envs that succeeded. --num_demos counts episodes over all envs and is
rounded up to whole rounds.

Usage:
    python scripts/datagen/generate.py \
        --task HCIS-CupStacking-SingleArm-v0 --num_demos 10 \
        --num_envs 1 --device cuda --enable_cameras \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id <hf_user>/cup_stacking
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import os
import signal
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="State machine data generation for LeIsaac tasks.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed for the environment.")
parser.add_argument("--record", action="store_true", help="Whether to enable record function.")
parser.add_argument("--step_hz", type=int, default=60, help="Environment stepping rate in Hz.")
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/dataset.hdf5", help="File path to export recorded demos."
)
parser.add_argument("--resume", action="store_true", help="Whether to resume recording in the existing dataset file.")
parser.add_argument(
    "--num_demos",
    type=int,
    default=0,
    help="Number of episodes to run (successful or not).",
)
parser.add_argument("--blue_cell", type=str, default=None, help="Blue cup start cell, e.g. middle-left (row: back/middle/front, col: left/mid/right). Default: full range.")
parser.add_argument("--pink_cell", type=str, default=None, help="Pink cup start cell, same format. Default: full range.")
parser.add_argument("--intensity_range", type=float, nargs=2, default=None, help="Light intensity range for collection, e.g. 1500 2500.")
parser.add_argument("--blue_x_range", type=float, nargs=2, default=None, help="Blue cup start x range in world coords, e.g. 8.80 8.815.")
parser.add_argument("--blue_y_range", type=float, nargs=2, default=None, help="Blue cup start y range in world coords, e.g. 6.56 6.58.")
parser.add_argument("--trace_dir", type=str, default=None, help="Write a per-step jsonl trace for every episode into this folder.")
parser.add_argument("--temp_range", type=float, nargs=2, default=None, help="Light color temperature range in K, e.g. 2500 3000.")
parser.add_argument("--quality", action="store_true", help="Whether to enable quality render mode.")
parser.add_argument("--use_lerobot_recorder", action="store_true", help="Whether to use lerobot recorder.")
parser.add_argument("--lerobot_dataset_repo_id", type=str, default=None, help="Lerobot Dataset repository ID.")
parser.add_argument("--lerobot_dataset_fps", type=int, default=60, help="Lerobot Dataset frames per second (one frame per env.step at 60 Hz).")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.managers import EnhanceDatasetExportMode, StreamingRecorderManager

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine

# Arrival-based phase transitions (set 1 pace, no fixed-timer waiting).
# Phases with an entry in _ARRIVE end when the hand reaches the phase target instead of on a timer:
#   (min_steps, cap_steps, pos_tol_m, speed_tol_m_per_s or None, extra check)
# Phase 0 keeps the stock 160-frame interpolation (min_steps=160) and then needs the hand within 1.5 cm of the hover point.
# Phase 1 (approach) needs the hand centered over the cup and slowed down before the gripper closes.
# Phase 4 (carry) needs the hand over the pink cup, slowed down, and the blue cup within 1 cm of the pink cup in x/y.
# Phase 5 (lower) aims the cup at 9.0 cm above the pink cup's root (no pressing) and ends once it has landed and
# settled: 9.7 cm or less above the pink cup's root, within 1.5 cm in x/y, moving 5 cm/s or less. (The hand target pink+0.09 is never reached while holding the cup: the hand stops about
# 8 cm higher, and pressing on after landing pushes the cup off sideways.)
# Phases 2 (close), 3 (lift: its target follows the lifted cup), 6 (open and lift away) keep the stock counts 20, 100, 80.
import sys as _sys, json as _json
_ARRIVE = {
    0: (160, 260, 0.015, None, None),
    1: (30, 250, 0.006, 0.03, None),
    4: (30, 400, 0.010, 0.05, "over"),
    5: (15, 70, None, None, "seated"),
}
_orig_get_action = CupStackingStateMachine.get_action
_orig_jpfa = CupStackingStateMachine._joint_position_franka_action
_orig_reset = CupStackingStateMachine.reset
_TRACE = {"dir": None, "fh": None, "ep": 0}

def _arr_jpfa(self, env, target_pos_w, target_quat_w, gripper_cmd):
    self._arr_target = target_pos_w.clone()
    act = _orig_jpfa(self, env, target_pos_w, target_quat_w, gripper_cmd)
    self._arr_last_act = act
    return act

def _arr_get_action(self, env):
    self._arr_env = env
    if self._event == 0 and self._step_count == 0 and _TRACE["dir"]:
        if _TRACE["fh"]:
            _TRACE["fh"].close()
        _TRACE["ep"] += 1
        _TRACE["fh"] = open(os.path.join(_TRACE["dir"], f"ep_{_TRACE['ep']:03d}.jsonl"), "w")
    act = _orig_get_action(self, env)
    if _TRACE["fh"]:
        robot = env.scene["robot"]
        o = env.scene.env_origins[0]
        rec = {
            "ev": self._event, "k": self._step_count,
            "hand": (self._ee_pos_w(robot)[0] - o).tolist(),
            "tgt": (self._arr_target[0] - o).tolist(),
            "blue": (env.scene["blue_cup"].data.root_pos_w[0] - o).tolist(),
            "pink": (env.scene["pink_cup"].data.root_pos_w[0] - o).tolist(),
            "act": act[0].tolist(),
        }
        _TRACE["fh"].write(_json.dumps(rec) + "\n")
    return act

def _arr_advance(self):
    if self._episode_done:
        return
    self._step_count += 1
    rule = _ARRIVE.get(self._event)
    env = getattr(self, "_arr_env", None)
    if rule is None or env is None:
        go = self._step_count >= self._events_dt[self._event]
    else:
        min_s, cap, ptol, vtol, extra = rule
        robot = env.scene["robot"]
        ee = self._ee_pos_w(robot)
        prev = getattr(self, "_arr_prev_ee", None)
        speed = (torch.linalg.norm(ee - prev, dim=-1) * 60.0) if prev is not None and prev.shape == ee.shape else torch.full((ee.shape[0],), 9.0, device=ee.device)
        target = self._arr_target
        if self._event == 0:
            # the real hover point (the interpolation endpoint)
            target = env.scene["blue_cup"].data.root_pos_w.clone()
            target[:, 2] += 0.15
        ok = torch.ones(ee.shape[0], dtype=torch.bool, device=ee.device)
        if ptol is not None:
            ok &= torch.linalg.norm(ee - target, dim=-1) <= ptol
        if vtol is not None:
            ok &= speed <= vtol
        if extra in ("over", "seated"):
            blue = env.scene["blue_cup"].data
            pink = env.scene["pink_cup"].data
            dxy = torch.abs(blue.root_pos_w[:, :2] - pink.root_pos_w[:, :2])
            if extra == "over":
                ok &= torch.all(dxy <= 0.010, dim=-1)
            else:
                ok &= torch.all(dxy <= 0.015, dim=-1)
                ok &= (blue.root_pos_w[:, 2] - pink.root_pos_w[:, 2]) <= 0.097
                # settled: blue cup moved 5 cm/s or less over the last frame (set 1 median at release: 5.1 cm/s).
                # Position difference, not root_lin_vel_w, which stays noisy while the cups touch.
                pb = getattr(self, "_arr_prev_blue", None)
                bspeed = torch.linalg.norm(blue.root_pos_w - pb, dim=-1) * 60.0 if pb is not None else torch.full_like(ok, 9.0, dtype=torch.float)
                ok &= bspeed <= 0.05
        go = (self._step_count >= min_s and bool(ok.all().item())) or self._step_count >= cap
        if self._step_count >= cap and not bool(ok.all().item()):
            print(f"[ARRIVE] phase {self._event} hit cap {cap} without arriving: episode will not be recorded")
            self._arr_capped = True
    self._arr_prev_ee = self._ee_pos_w(env.scene["robot"]).clone() if env is not None else None
    self._arr_prev_blue = env.scene["blue_cup"].data.root_pos_w.clone() if env is not None else None
    if not go:
        return
    print(f"[ARRIVE] phase {self._event} -> {self._event + 1} after {self._step_count} steps")
    self._event += 1
    self._step_count = 0
    if self._event >= len(self._events_dt):
        self._episode_done = True

_orig_lower = CupStackingStateMachine._phase_lower_to_release
def _arr_lower(self, pink_cup_pos_w, num_envs, device):
    # Lower until the blue cup sits 9.0 cm above (it seats at about 9.2 cm) the pink cup's root (inside the 8-10 cm success band), instead of
    # aiming the hand at pink+0.09, which it can't reach while holding the cup: pressing on pushes the cup sideways.
    target, grip = _orig_lower(self, pink_cup_pos_w, num_envs, device)
    env = getattr(self, "_arr_env", None)
    if env is not None:
        if self._step_count == 0 or getattr(self, "_arr_grip_dz", None) is None:
            self._arr_grip_dz = (self._ee_pos_w(env.scene["robot"])[:, 2] - env.scene["blue_cup"].data.root_pos_w[:, 2]).clone()
        target = target.clone()
        target[:, 2] = pink_cup_pos_w[:, 2] + 0.090 + self._arr_grip_dz
    return target, grip
CupStackingStateMachine._phase_lower_to_release = _arr_lower

def _arr_reset(self):
    _orig_reset(self)
    self._arr_prev_ee = None
    self._arr_grip_dz = None
    self._arr_prev_blue = None
    self._arr_capped = False

_orig_success_mask = CupStackingStateMachine.success_mask
def _arr_success_mask(self, env):
    # an episode where a phase timed out (e.g. waited 400 frames over the pink cup) is not recorded
    m = _orig_success_mask(self, env)
    return m & (not getattr(self, "_arr_capped", False))
CupStackingStateMachine.success_mask = _arr_success_mask

CupStackingStateMachine._joint_position_franka_action = _arr_jpfa
CupStackingStateMachine.get_action = _arr_get_action
CupStackingStateMachine.advance = _arr_advance
CupStackingStateMachine.reset = _arr_reset
from simulator.datagen.state_machine.cutlery_arrangement import CutleryArrangementStateMachine
from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine

# Maps gym task id → (StateMachineClass, device_type)
TASK_REGISTRY = {
    "HCIS-CupStacking-SingleArm-v0": (CupStackingStateMachine, "keyboard"),
    "HCIS-ToyBlocksCollection-SingleArm-v0": (ToyBlocksCollectionStateMachine, "keyboard"),
    "HCIS-CutleryArrangement-SingleArm-v0": (CutleryArrangementStateMachine, "keyboard"),
}

class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        """Attempt to sleep at the specified rate in hz."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def auto_terminate(env: ManagerBasedRLEnv | DirectRLEnv, success: bool | torch.Tensor):
    """Set the success term the recorder reads at the next reset: one bool for every env, or a (num_envs,) mask."""
    if isinstance(success, torch.Tensor):
        mask = success.to(device=env.device, dtype=torch.bool).clone()
    else:
        mask = torch.full((env.num_envs,), bool(success), dtype=torch.bool, device=env.device)
    if hasattr(env, "termination_manager"):
        if "success" not in env.termination_manager.active_terms:
            return  # not recording: success term was removed in the env cfg
        env.termination_manager.set_term_cfg("success", TerminationTermCfg(func=lambda env: mask))
        env.termination_manager.compute()
    elif hasattr(env, "_get_dones"):
        env.cfg.return_success_status = bool(mask.all().item())


def _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name):
    """Configure termination and recorder settings on env_cfg."""
    if is_direct_env:
        env_cfg.never_time_out = True
        env_cfg.auto_terminate = True
    else:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None

    if args_cli.record:
        if args_cli.use_lerobot_recorder:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        else:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_ALL_RESUME
                assert os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file does not exist, please don't use '--resume' if you want to record a new dataset"
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
                assert not os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file already exists, please use '--resume' to resume recording"
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_file_name
        if is_direct_env:
            env_cfg.return_success_status = False
        else:
            if not hasattr(env_cfg.terminations, "success"):
                setattr(env_cfg.terminations, "success", None)
            env_cfg.terminations.success = TerminationTermCfg(
                func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            )
    else:
        env_cfg.recorders = None


def _replace_recorder_manager(env, env_cfg, args_cli):
    """Replace the default recorder manager with streaming or lerobot recorder."""
    del env.recorder_manager
    if args_cli.use_lerobot_recorder:
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from simulator.utils.lerobot_recorder import LeRobotRecorderManager

        dataset_cfg = LeRobotDatasetCfg(
            repo_id=args_cli.lerobot_dataset_repo_id,
            fps=args_cli.lerobot_dataset_fps,
        )
        env.recorder_manager = LeRobotRecorderManager(env_cfg.recorders, dataset_cfg, env)
    else:
        env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
        env.recorder_manager.flush_steps = 100
        env.recorder_manager.compression = "lzf"


# z below which a task object is considered to have fallen off the table.
# Objects sit at object_z ≈ 0.05; anything under the table surface trips this.
_FALL_THRESHOLD_Z: float = 0.0


def _any_object_fell(env, object_names, z_threshold: float) -> bool:
    """Return True if any named scene object has root_pos_w.z below z_threshold."""
    for name in object_names:
        try:
            obj = env.scene[name]
        except KeyError:
            continue
        if torch.any(obj.data.root_pos_w[:, 2] < z_threshold).item():
            return True
    return False


def _on_episode_done(
    env,
    sm,
    args_cli,
    episodes,
    next_episode_idx,
    resume_recorded_demo_count,
    current_recorded_demo_count,
    start_record_state,
):
    """Handle end-of-episode logic.

    Returns (next_episode_idx, current_recorded_demo_count, start_record_state, should_break,
    success per env as a list of bools).
    """
    total_episodes = len(episodes)

    try:
        success_mask = sm.success_mask(env).bool()
    except Exception as e:
        print("Success check failed:", e)
        success_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    successes = success_mask.tolist()
    success = any(successes)

    if env.num_envs == 1:
        print("Episode success!" if success else "Episode failed!")
    else:
        print(f"Round done: {sum(successes)}/{env.num_envs} envs succeeded "
              f"(envs {[i for i, ok in enumerate(successes) if ok]}).")

    if start_record_state:
        if args_cli.record:
            print("Stop Recording!!!")
        start_record_state = False

    if args_cli.record and success:
        auto_terminate(env, success_mask)
        current_recorded_demo_count += sum(successes)
    else:
        auto_terminate(env, False)

    if (
        args_cli.record
        and env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        > current_recorded_demo_count
    ):
        current_recorded_demo_count = (
            env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        )
        print(f"Recorded {current_recorded_demo_count} successful demonstrations.")

    # RecorderManager exports the episode from its pre-reset hook.  In
    # particular, LeRobotRecorderManager.finalize() only finalizes the dataset
    # writer; it does not export an episode that never reached reset.  Always
    # reset here, including after the final attempt, so the final successful
    # episode is flushed to parquet/video before leaving the loop.
    env.reset()
    sm.reset()
    auto_terminate(env, False)

    # This round ran episodes next_episode_idx .. next_episode_idx + num_envs - 1.
    if next_episode_idx + env.num_envs - 1 >= total_episodes:
        print(f"Completed all {total_episodes} episodes. Exiting the app.")
        return next_episode_idx, current_recorded_demo_count, start_record_state, True, successes

    next_episode_idx += env.num_envs

    return next_episode_idx, current_recorded_demo_count, start_record_state, False, successes


def main():
    """Run a state machine in a LeIsaac manipulation environment."""
    task_name = args_cli.task
    if task_name not in TASK_REGISTRY:
        raise ValueError(
            f"Task '{task_name}' is not registered in TASK_REGISTRY.\nAvailable tasks: {list(TASK_REGISTRY.keys())}"
        )
    SMClass, device = TASK_REGISTRY[task_name]

    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    env_cfg = parse_env_cfg(task_name, device=args_cli.device, num_envs=args_cli.num_envs)
    # Cell fill: --blue_cell / --pink_cell restrict a cup's start to one object_pose cell (5 mm margin).
    # Cells as in the README: x thirds of blue 8.80-9.00 / pink 9.00-9.20, y thirds of 6.38-6.58
    # (front = low y, back = high y, near the wall). Offsets are from the task's init_state.
    # Light keeps the evaluation's full range (intensity 2500-8000, 3000-6500 K), drawn per episode.
    def _cell_range(cell, x0, init_xy):
        row, col = cell.split("-")
        xi = {"left": 0, "mid": 1, "right": 2}[col]
        yi = {"front": 0, "middle": 1, "back": 2}[row]
        w = 0.2 / 3
        # 5 mm margin only between cells; none on the outer borders, so the edge strips the evaluation uses are covered
        m = lambda i, side: 0.0 if (i == 0 and side == 0) or (i == 2 and side == 1) else 0.005
        xs = (x0 + xi * w + m(xi, 0), x0 + (xi + 1) * w - m(xi, 1))
        ys = (6.38 + yi * w + m(yi, 0), 6.38 + (yi + 1) * w - m(yi, 1))
        return {"x": (xs[0] - init_xy[0], xs[1] - init_xy[0]), "y": (ys[0] - init_xy[1], ys[1] - init_xy[1]), "z": (0.0, 0.0)}
    _ranges = env_cfg.events.domain_randomize_0.params["pose_ranges"]
    if args_cli.blue_cell:
        _ranges["blue_cup"] = _cell_range(args_cli.blue_cell, 8.80, (8.95, 6.52))
    if args_cli.pink_cell:
        _ranges["pink_cup"] = _cell_range(args_cli.pink_cell, 9.00, (9.07, 6.43))
    # Absolute world ranges for the blue cup (override its cell on that axis), e.g. --blue_y_range 6.56 6.58 for the back edge.
    if args_cli.blue_x_range or args_cli.blue_y_range:
        _ranges["blue_cup"] = dict(_ranges["blue_cup"])
        if args_cli.blue_x_range:
            _ranges["blue_cup"]["x"] = (args_cli.blue_x_range[0] - 8.95, args_cli.blue_x_range[1] - 8.95)
        if args_cli.blue_y_range:
            _ranges["blue_cup"]["y"] = (args_cli.blue_y_range[0] - 6.52, args_cli.blue_y_range[1] - 6.52)
    env_cfg.events.domain_randomize_0.params["max_retries"] = 50
    _light = env_cfg.events.domain_randomize_1.params
    if args_cli.intensity_range:
        _light["intensity_range"] = tuple(args_cli.intensity_range)
    if args_cli.temp_range:
        _light["color_temperature_range"] = tuple(args_cli.temp_range)
    print("[LIGHT] intensity_range:", _light["intensity_range"], "color_temperature_range:", _light["color_temperature_range"])
    print("[CELLS] blue_cup range:", _ranges["blue_cup"], "pink_cup range:", _ranges["pink_cup"])
    # Same action space, gravity and gripper settings as scripts/rollout.py.
    env_cfg.use_teleop_device(device)
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int(time.time())

    if args_cli.num_demos <= 0:
        raise ValueError("--num_demos must be greater than 0.")
    episodes = list(range(args_cli.num_demos))

    is_direct_env = "Direct" in task_name
    _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name)

    env: ManagerBasedRLEnv | DirectRLEnv = gym.make(task_name, cfg=env_cfg).unwrapped

    if args_cli.record:
        _replace_recorder_manager(env, env_cfg, args_cli)

    rate_limiter = RateLimiter(args_cli.step_hz)
    if args_cli.trace_dir:
        os.makedirs(args_cli.trace_dir, exist_ok=True)
        _TRACE['dir'] = args_cli.trace_dir
    assert args_cli.num_envs == 1, 'arrival checks need --num_envs 1 (envs would wait for each other)'

    if hasattr(env, "initialize"):
        env.initialize()

    # one-time state machine setup (e.g. FK calibration)
    sm = SMClass()
    sm.setup(env)
    env.reset()
    sm.reset()

    fall_check_object_names = tuple(getattr(sm, "task_object_names", ()))

    resume_recorded_demo_count = 0
    if args_cli.record and args_cli.resume:
        resume_recorded_demo_count = env.recorder_manager._dataset_file_handler.get_num_episodes()
        print(f"Resume recording from existing dataset file with {resume_recorded_demo_count} demonstrations.")
    current_recorded_demo_count = resume_recorded_demo_count

    next_episode_idx = min(resume_recorded_demo_count, len(episodes))
    if next_episode_idx >= len(episodes):
        print(f"Resume count {next_episode_idx} ≥ total episodes {len(episodes)}; nothing to do.")
        env.close()
        simulation_app.close()
        return
    next_episode_idx += 1

    start_record_state = False
    interrupted = False

    def signal_handler(signum, frame):
        """Handle SIGINT (Ctrl+C) signal."""
        nonlocal interrupted
        interrupted = True
        print("\n[INFO] KeyboardInterrupt (Ctrl+C) detected. Cleaning up resources...")

    original_sigint_handler = signal.signal(signal.SIGINT, signal_handler)
    cnt = 1
    success_ID = []
    try:
        while simulation_app.is_running() and not simulation_app.is_exiting() and not interrupted:
            with torch.inference_mode():
                if sm.is_episode_done:
                    (
                        next_episode_idx,
                        current_recorded_demo_count,
                        start_record_state,
                        should_break,
                        successes,
                    ) = _on_episode_done(
                        env,
                        sm,
                        args_cli,
                        episodes,
                        next_episode_idx,
                        resume_recorded_demo_count,
                        current_recorded_demo_count,
                        start_record_state,
                    )
                    if _TRACE["fh"]:
                        _TRACE["fh"].write(_json.dumps({"end": True, "success": bool(successes[0])}) + "\n")
                        _TRACE["fh"].close(); _TRACE["fh"] = None
                    for success in successes:
                        if success:
                            print(f"\033[92m[Data Usage]{cnt}/{len(episodes)} success.\033[0m")
                            success_ID.append(cnt)
                        else:
                            print(f"\033[91m[Data Usage]{cnt}/{len(episodes)} fail.\033[0m")
                        cnt += 1
                    if should_break:
                        break
                else:
                    if not start_record_state:
                        if args_cli.record:
                            print("Start Recording!!!")
                        start_record_state = True

                    sm.pre_step(env)
                    actions = sm.get_action(env)
                    env.step(actions)
                    sm.advance()

                    if fall_check_object_names and _any_object_fell(
                        env, fall_check_object_names, _FALL_THRESHOLD_Z
                    ):
                        print(
                            "[INFO] Task object fell off the table; aborting this "
                            "episode and skipping to next."
                        )
                        sm._episode_done = True

                if rate_limiter:
                    rate_limiter.sleep(env)

            if interrupted:
                break
    except Exception as e:
        import traceback

        print(f"\n[ERROR] An error occurred: {e}\n")
        traceback.print_exc()
        print("[INFO] Cleaning up resources...")
    finally:
        signal.signal(signal.SIGINT, original_sigint_handler)
        if args_cli.record and hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        env.close()
        simulation_app.close()

    print(f"Successful episodes: {success_ID}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
