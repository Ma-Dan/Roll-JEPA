#!/usr/bin/env python3
"""Roll-JEPA real-time live demo on macOS / Linux.

Loads a trained Roll-JEPA checkpoint, runs the policy in closed loop inside the
LIBERO simulator, and shows the live scene (agentview + wrist camera) in an
OpenCV window with wall-clock pacing.

Window keys:
    Q / ESC   quit
    R         restart current episode
    N         next task in the suite
    SPACE / P pause / resume
    - / =     slower / faster (target simulator FPS)
"""

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def configure_libero_environment():
    """Set LIBERO / MuJoCo env vars before mujoco, robosuite or libero load."""
    if "MUJOCO_GL" not in os.environ:
        # EGL does not exist on macOS; GLFW works for offscreen rendering.
        os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" else "egl"
    if "LIBERO_HOME" not in os.environ:
        for candidate in (
            PROJECT_ROOT / "LIBERO-master",
            PROJECT_ROOT.parent / "LIBERO-master",
        ):
            if (candidate / "libero").is_dir():
                os.environ["LIBERO_HOME"] = str(candidate)
                break
    if "LIBERO_CONFIG_PATH" not in os.environ and "LIBERO_HOME" in os.environ:
        config_dir = Path(os.environ["LIBERO_HOME"]) / "libero"
        if (config_dir / "config.yaml").is_file():
            os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)


configure_libero_environment()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from eval_roll_jepa import MAX_STEPS
from models.policy import create_jepa_model
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8, rotate_libero_rgb
from utils.libero_env_roll_jepa import (
    SIM_CAMERA_KEYS,
    create_libero_env,
    get_libero_dummy_action,
    get_libero_proprio,
    get_task_suite,
)
from utils.training import validate_proprio_mode

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
SETTLE_STEPS = 10
WINDOW_NAME = "Roll-JEPA live"


def find_default_checkpoint():
    candidates = sorted((PROJECT_ROOT / "checkpoints").glob("*/checkpoint_epoch_*.pt"))
    if not candidates:
        raise FileNotFoundError(
            "No checkpoint found under checkpoints/*/checkpoint_epoch_*.pt. "
            "Pass --checkpoint explicitly."
        )

    def epoch_of(path):
        try:
            return int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    preferred = [p for p in candidates if p.parent.name == "roll_jepa_40tasks"]
    return max(preferred or candidates, key=epoch_of)


def load_task_init_states(suite, index):
    """LIBERO calls torch.load() on NumPy-pickled init states.

    PyTorch >= 2.6 defaults to weights_only=True and rejects those files, so we
    temporarily restore the old behavior for this call only.
    """
    original_load = torch.load

    def load_with_weights_only_false(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_with_weights_only_false
    try:
        return suite.get_task_init_states(index)
    finally:
        torch.load = original_load


def put_text(image, text, org, color=(255, 255, 255), scale=0.58, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, org, font, scale, color, thickness, cv2.LINE_AA)


class LiveRollJEPA:
    def __init__(self, args):
        self.args = args
        self.checkpoint_path = (
            Path(args.checkpoint).expanduser()
            if args.checkpoint
            else find_default_checkpoint()
        )
        if args.config:
            self.config_path = Path(args.config).expanduser()
        else:
            sibling = self.checkpoint_path.parent / "config_roll_jepa.yaml"
            self.config_path = (
                sibling
                if sibling.is_file()
                else PROJECT_ROOT / "configs" / "libero_unfreeze30_roll_jepa.yaml"
            )

        self.config = OmegaConf.load(self.config_path)
        if args.device == "auto":
            device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device_name = args.device
        self.device = torch.device(device_name)

        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        validate_proprio_mode(self.config, checkpoint)
        self.task_names = list(checkpoint["task_names"])

        self.model = create_jepa_model(
            self.config, self.task_names, self._resolve_norm_stats()
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device, torch.float32)
        self.model.eval()

        self.image_size = tuple(self.config.dataset.image_size)
        self.cameras = tuple(self.config.dataset.camera_names)
        self.execution_horizon = int(self.config.inference.action_execution_horizon)
        self.binarize_gripper = bool(
            self.config.inference.get("binarize_gripper", False)
        )
        self.render_size = int(args.render_size)
        self.fps = float(args.fps)
        self.suite_name = args.suite
        self.suite = get_task_suite(self.suite_name)
        self.task_index = -1
        self.task = None
        self.task_id = None
        self.initial_states = None
        self.env = None
        self.episodes_done = 0
        self.task_episodes = 0
        self.task_successes = 0
        self.set_task(int(args.task))

    def _resolve_norm_stats(self):
        candidates = []
        configured = self.config.dataset.get("norm_stats_path")
        if configured:
            candidates.append(Path(str(configured)).expanduser())
        candidates.extend(
            [
                self.config_path.parent / "libero_all_stats_proprio7.json",
                PROJECT_ROOT / "configs" / "libero_all_stats_proprio7.json",
            ]
        )
        for candidate in candidates:
            if candidate.is_file():
                if configured and str(candidate) != str(configured):
                    print(f"[info] norm stats not found at {configured}; using {candidate}")
                return str(candidate)
        raise FileNotFoundError(
            "Could not find libero_all_stats_proprio7.json; set "
            "dataset.norm_stats_path in the config."
        )

    def set_task(self, index):
        index %= self.suite.n_tasks
        task = self.suite.get_task(index)
        if task.name not in self.task_names:
            raise KeyError(
                f"Task {task.name!r} was not present in the checkpoint task list."
            )
        if self.env is not None:
            self.env.close()
        self.task_index = index
        self.task = task
        self.task_id = self.task_names.index(task.name)
        self.initial_states = load_task_init_states(self.suite, index)
        self.env, self.task_description = create_libero_env(
            task, resolution=self.render_size
        )
        self.task_episodes = 0
        self.task_successes = 0
        print(
            f"[task {index + 1}/{self.suite.n_tasks}] {task.name}  "
            f"(suite={self.suite_name}, init_states={len(self.initial_states)}, "
            f"max_steps={MAX_STEPS[self.suite_name]})"
        )
        print(f"  instruction: {self.task_description}")

    def reset_episode(self, init_index):
        try:
            self.env.seed(0)
        except (AttributeError, TypeError):
            pass
        self.env.reset()
        state = self.initial_states[init_index % len(self.initial_states)]
        return self.env.set_init_state(state)

    def _predict_actions(self, obs):
        images = np.stack(
            [
                prepare_libero_rgb_uint8(
                    obs[SIM_CAMERA_KEYS[camera]],
                    camera,
                    self.image_size,
                    rotate=True,
                )
                for camera in self.cameras
            ]
        )
        pixel_values = torch.from_numpy(images).unsqueeze(0).to(self.device)
        state = None
        if self.model.use_proprio:
            state = (
                torch.from_numpy(get_libero_proprio(obs))
                .reshape(1, 1, -1)
                .to(self.device)
            )
        task_ids = torch.tensor([self.task_id], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            prediction = self.model(pixel_values, state, task_ids)
        return (
            self.model.denormalize_action(prediction["action"])[0]
            .float()
            .cpu()
            .numpy()
        )

    def _postprocess_action(self, action):
        action = action.copy()
        if self.binarize_gripper:
            action[-1] = 1.0 if action[-1] > 0.0 else -1.0
        else:
            action[-1] = np.clip(action[-1], -1.0, 1.0)
        return action

    def _overlay_lines(
        self,
        *,
        step,
        max_steps,
        settle_left,
        plan_left,
        paused,
        last_action,
        episode_over,
        fps_actual,
    ):
        if episode_over == "SUCCESS":
            status, status_color = episode_over, (90, 255, 130)
        elif episode_over is not None:
            status, status_color = episode_over, (90, 160, 255)
        elif settle_left > 0:
            status, status_color = "SETTLING", (255, 220, 120)
        elif paused:
            status, status_color = "PAUSED", (0, 220, 255)
        else:
            status, status_color = "RUNNING", (255, 255, 255)
        lines = [
            (
                f"[{self.task_index + 1}/{self.suite.n_tasks}] {self.task.name}"
                f"  ({self.suite_name})",
                (255, 255, 255),
            ),
            (
                f"episode {self.episodes_done + 1}  task {self.task_successes}/"
                f"{self.task_episodes}  step {step}/{max_steps}  status {status}  "
                f"plan {plan_left}/{self.execution_horizon}  exec {fps_actual:4.1f} fps  "
                f"target {self.fps:g} fps",
                status_color,
            ),
        ]
        if last_action is not None:
            a = last_action
            lines.append(
                (
                    f"action: dx {a[0]:+.3f}  dy {a[1]:+.3f}  dz {a[2]:+.3f}  "
                    f"rx {a[3]:+.3f}  ry {a[4]:+.3f}  rz {a[5]:+.3f}  grip {a[6]:+.2f}",
                    (215, 215, 215),
                )
            )
        else:
            lines.append(("action: --", (150, 150, 150)))
        lines.append(
            (
                "Q/ESC quit   R reset   N next task   SPACE pause   -/= speed",
                (165, 165, 165),
            )
        )
        return lines

    def make_frame(self, obs, lines):
        agentview = rotate_libero_rgb(obs["agentview_image"], "agentview")
        wristview = obs["robot0_eye_in_hand_image"]
        agent_bgr = cv2.cvtColor(np.ascontiguousarray(agentview), cv2.COLOR_RGB2BGR)
        wrist_bgr = cv2.cvtColor(np.ascontiguousarray(wristview), cv2.COLOR_RGB2BGR)
        gap = 4
        top = np.hstack(
            [agent_bgr, np.full((agent_bgr.shape[0], gap, 3), 120, dtype=np.uint8), wrist_bgr]
        )
        put_text(top, "scene (agentview)", (10, 24))
        put_text(top, "wrist camera", (agent_bgr.shape[1] + gap + 10, 24))
        bar_height = 28 * len(lines) + 14
        bar = np.full((bar_height, top.shape[1], 3), 24, dtype=np.uint8)
        for row, (text, color) in enumerate(lines):
            put_text(bar, text, (10, 28 + row * 28), color)
        return np.vstack([top, bar])

    def _handle_keys(self, key):
        if key in (ord("q"), ord("Q"), 27):
            return "quit"
        if key in (ord("r"), ord("R")):
            return "reset"
        if key in (ord("n"), ord("N")):
            return "next"
        if key in (ord("p"), ord("P"), 32):
            return "pause"
        if key in (ord("-"), ord("_")):
            self.fps = max(2.0, self.fps - 5.0)
            print(f"target speed: {self.fps:g} fps")
            return "speed"
        if key in (ord("="), ord("+")):
            self.fps = min(60.0, self.fps + 5.0)
            print(f"target speed: {self.fps:g} fps")
            return "speed"
        return None

    def _pump_events(self, delay_ms):
        if self.args.headless:
            return 255
        return cv2.waitKey(max(1, int(delay_ms))) & 0xFF

    def run(self):
        print(f"checkpoint: {self.checkpoint_path}")
        print(f"config:     {self.config_path}")
        print(f"device:     {self.device}")
        print("keys: Q/ESC quit | R reset | N next task | SPACE pause | -/= speed")
        window_ready = False
        target_episodes = int(self.args.episodes)
        init_index = int(self.args.init_state)

        while True:
            if not self.args.headless and not window_ready:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                window_ready = True
            obs = self.reset_episode(init_index)
            max_steps = int(self.args.max_steps) or MAX_STEPS[self.suite_name]
            settle_left = SETTLE_STEPS
            step = 0
            actions = deque()
            plan_left = 0
            last_action = None
            paused = False
            episode_over = None
            step_times = deque(maxlen=30)
            restart_cmd = None

            while episode_over is None:
                frame_start = time.perf_counter()
                if len(step_times) >= 2 and step_times[-1] > step_times[0]:
                    fps_actual = (len(step_times) - 1) / (
                        step_times[-1] - step_times[0]
                    )
                else:
                    fps_actual = 0.0
                if not self.args.headless:
                    lines = self._overlay_lines(
                        step=step,
                        max_steps=max_steps,
                        settle_left=settle_left,
                        plan_left=plan_left,
                        paused=paused,
                        last_action=last_action,
                        episode_over=None,
                        fps_actual=fps_actual,
                    )
                    cv2.imshow(WINDOW_NAME, self.make_frame(obs, lines))

                if paused:
                    key = self._pump_events(30)
                    cmd = self._handle_keys(key)
                    if cmd == "pause":
                        paused = False
                    elif cmd == "quit":
                        return self._finish(window_ready)
                    elif cmd in ("reset", "next"):
                        restart_cmd = cmd
                        break
                    continue

                if settle_left > 0:
                    obs, _, _, _ = self.env.step(get_libero_dummy_action())
                    settle_left -= 1
                else:
                    if not actions:
                        predicted = self._predict_actions(obs)
                        for row in predicted[: self.execution_horizon]:
                            actions.append(self._postprocess_action(row))
                        plan_left = len(actions)
                    action = actions.popleft()
                    plan_left = len(actions)
                    last_action = action
                    obs, _, done, _ = self.env.step(action.tolist())
                    step += 1
                    step_times.append(time.perf_counter())
                    if done:
                        episode_over = "SUCCESS"
                    elif step >= max_steps:
                        episode_over = "TIMEOUT"

                elapsed = time.perf_counter() - frame_start
                remain_ms = max(1, int((1.0 / max(self.fps, 0.1) - elapsed) * 1000))
                if self.args.headless:
                    key = 255
                else:
                    key = self._pump_events(remain_ms)
                cmd = self._handle_keys(key)
                if cmd == "pause":
                    paused = True
                elif cmd == "quit":
                    return self._finish(window_ready)
                elif cmd in ("reset", "next"):
                    restart_cmd = cmd
                    break

            if restart_cmd == "next":
                self.set_task((self.task_index + 1) % self.suite.n_tasks)
                init_index = 0
                continue
            if restart_cmd == "reset":
                continue

            self.task_episodes += 1
            if episode_over == "SUCCESS":
                self.task_successes += 1
            self.episodes_done += 1
            print(
                f"episode {self.episodes_done}: {episode_over} in {step} steps "
                f"(task success {self.task_successes}/{self.task_episodes})"
            )

            final_cmd = None
            if not self.args.headless:
                fps_actual = (
                    (len(step_times) - 1) / (step_times[-1] - step_times[0])
                    if len(step_times) >= 2 and step_times[-1] > step_times[0]
                    else 0.0
                )
                lines = self._overlay_lines(
                    step=step,
                    max_steps=max_steps,
                    settle_left=0,
                    plan_left=plan_left,
                    paused=False,
                    last_action=last_action,
                    episode_over=episode_over,
                    fps_actual=fps_actual,
                )
                cv2.imshow(WINDOW_NAME, self.make_frame(obs, lines))
                hold_until = time.perf_counter() + float(self.args.hold_seconds)
                while time.perf_counter() < hold_until:
                    key = cv2.waitKey(30) & 0xFF
                    cmd = self._handle_keys(key)
                    if cmd in ("quit", "reset", "next", "pause"):
                        final_cmd = cmd
                        break
                self._flush_keys()
            if final_cmd == "quit":
                break
            if final_cmd == "next":
                self.set_task((self.task_index + 1) % self.suite.n_tasks)
                init_index = 0
                continue
            if final_cmd == "reset":
                continue
            if target_episodes > 0 and self.episodes_done >= target_episodes:
                break
            init_index = (init_index + 1) % len(self.initial_states)
        self._finish(window_ready)

    def _flush_keys(self):
        if self.args.headless:
            return
        cv2.waitKey(1)

    def _finish(self, window_ready):
        if window_ready:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="checkpoint_epoch_*.pt path (default: newest under checkpoints/)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="config_roll_jepa.yaml path (default: next to the checkpoint)",
    )
    parser.add_argument("--suite", choices=list(SUITES), default="libero_goal")
    parser.add_argument("--task", type=int, default=0, help="0-based task index")
    parser.add_argument(
        "--init-state",
        type=int,
        default=0,
        help="initial state index; cycles through the suite's states on later episodes",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="override max policy steps per episode (0 = suite default)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="stop after N episodes (0 = run until quit)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=20.0,
        help="target real-time simulator steps per second",
    )
    parser.add_argument(
        "--render-size",
        type=int,
        default=480,
        help="simulator/display render resolution (policy still uses dataset image_size)",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps"]
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=1.2,
        help="time to hold the final frame after each episode",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="no window and no key input (for testing)",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="list tasks in the chosen suite and exit",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.list_tasks:
        suite = get_task_suite(args.suite)
        for index in range(suite.n_tasks):
            print(f"{index:2d}  {suite.get_task(index).name}")
        return
    demo = LiveRollJEPA(args)
    demo.run()


if __name__ == "__main__":
    main()
