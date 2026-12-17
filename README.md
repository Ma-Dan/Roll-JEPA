# Roll-JEPA — Temporally Factorized Latent Prediction for Robot Manipulation

<p align="center">
  <strong>Fan Yang</strong><sup>1</sup>, 
  <strong>Yuting Su</strong><sup>1</sup>, 
  <strong>Yuncheng You</strong><sup>1</sup>, 
  <strong>Fugui Fan</strong><sup>1</sup>
  <strong>Peiguang Jing</strong><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Tianjin University
</p>

![Roll-JEPA achieves 96.7% success across 40 LIBERO tasks with approximately 20M inference parameters and two hours of training on one RTX 5090.](assets/roll_jepa.png)

**Roll-JEPA** learns one policy for 40 tasks across LIBERO-Goal, LIBERO-Spatial, LIBERO-Object and LIBERO-Long. Training takes about **two hours on a single RTX 5090**. The best checkpoint achieves **96.70% success** over 2,000 evaluation trials.

## Method

Roll-JEPA divides a long prediction horizon into shorter transitions. A shared predictor advances the visual representation using consecutive groups of expert actions. Only the final prediction is compared with an encoded future observation. At inference, the action head uses the current wrist-camera image, end-effector pose and task ID. The predictor is used only during training.

[![Roll-JEPA training and inference. A shared encoder processes the current and future observations, and a recurrent MLP predicts the future latent from expert actions.](assets/Roll-JEPA-Framework.png)](assets/Roll-JEPA-Framework.pdf)

[View the framework as a vector PDF](assets/Roll-JEPA-Framework.pdf)

- **Trainable visual encoder.** Both branches of the joint-embedding predictive architecture (JEPA) use the same encoder. Gradients from the prediction loss reach both branches without an EMA target encoder or a stop-gradient operation.
- **Action supervision.** A shared action head predicts expert action chunks at both ends of each training window. Gradients from these losses help prevent representation collapse by preserving distinctions that matter for control. Training uses no dedicated anti-collapse loss such as SIGReg or VICReg and no explicit feature-difference targets.
- **Temporal factorization.** Backpropagation through time (BPTT) trains the predictor across the full rollout.
- **Compact policy.** The inference path has **19.88M parameters**. The predictor and its action projection bring the full training model to **23.18M**.

## LIBERO results

We jointly train a single policy on all 40 tasks for each experiment. Each checkpoint is evaluated on 50 trials per task, giving 500 trials per suite and 2,000 trials overall. **Bold** marks the best overall checkpoint for each training schedule.

| ResNet-18 schedule | Epoch | Goal | Spatial | Object | Long | Overall | Successes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unfreeze at 20 | 36 | 95.80% | 97.60% | 96.80% | 90.00% | 95.05% | 1,901 / 2,000 |
| Unfreeze at 20 | 40 | 96.00% | 97.80% | 97.80% | 89.20% | 95.20% | 1,904 / 2,000 |
| **Unfreeze at 20** | **44** | **96.00%** | **97.40%** | **99.00%** | **90.40%** | **95.70%** | **1,914 / 2,000** |
| Unfreeze at 30 | 36 | 95.40% | 97.20% | 98.20% | 89.80% | 95.15% | 1,903 / 2,000 |
| Unfreeze at 30 | 40 | 96.60% | 98.20% | 98.00% | 88.00% | 95.20% | 1,904 / 2,000 |
| **Unfreeze at 30** | **44** | **97.60%** | **98.60%** | **98.60%** | **92.00%** | **96.70%** | **1,934 / 2,000** |
| Always frozen | 36 | 92.00% | 94.20% | 98.20% | 86.40% | 92.70% | 1,854 / 2,000 |
| **Always frozen** | **40** | **95.00%** | **96.20%** | **97.40%** | **85.40%** | **93.50%** | **1,870 / 2,000** |
| Always frozen | 44 | 94.00% | 95.20% | 96.40% | 86.20% | 92.95% | 1,859 / 2,000 |
| w/o future state prediction | 36 | 97.20% | 96.20% | 98.40% | 82.00% | 93.45% | 1,869 / 2,000 |
| w/o future state prediction | 40 | 96.40% | 95.40% | 98.80% | 84.60% | 93.80% | 1,876 / 2,000 |
| **w/o future state prediction** | **44** | **98.00%** | **96.20%** | **98.00%** | **89.40%** | **95.40%** | **1,908 / 2,000** |

The best checkpoint reached **96.70%** at epoch 44, with **1,934 successful trials**. This is **3.20 percentage points** above the best checkpoint with a fully frozen backbone (93.50% at epoch 40).

### Training schedules

All three experiments used seed 8. The adapter and both heads trained from the first epoch. The schedules below refer to the pretrained ResNet-18 backbone.

| Experiment | Backbone schedule | Peak vision learning rate | Configuration |
| --- | --- | ---: | --- |
| 1 | Fine-tune from epoch 20 | `5e-5` | [Unfreeze at 20](configs/libero_unfreeze20_lr5e-5_roll_jepa.yaml) |
| 2 | Fine-tune from epoch 30 | `1e-4` | [Unfreeze at 30](configs/libero_unfreeze30_roll_jepa.yaml) |
| 3 | Keep frozen for all 45 epochs | `1e-4` | [Always frozen](configs/libero_frozen_roll_jepa.yaml) |

Experiments 1 and 2 differ in both the unfreezing epoch and the vision learning rate. The training instructions below reproduce the settings of experiment 2. To fine-tune the backbone from the first update in a separate run, set `model.vision_encoder.unfreeze_epoch` to `1`.

## Data preparation

Download the following six archives from [Roll-JEPA on ModelScope](https://modelscope.cn/models/yangfan97/roll_jepa_libero/files).

| Archive | Contents |
| --- | --- |
| `LIBERO-master.zip` | LIBERO checkout, task definitions and assets |
| `libero_goal.zip`, `libero_spatial.zip`, `libero_object.zip`, `libero_10.zip` | Original HDF5 demonstrations for the four suites |
| `libero_render_support.zip` | Rendering scripts, verification tools and a separate rendering README |

**Follow the README inside `libero_render_support.zip` to regenerate the training data.** The training loader expects the converted, pre-action 224 × 224 episodes. The original demonstration files have a different layout and observation timing.

### Match the simulator versions

The reference data were rendered using **MuJoCo 3.3.7** and **robosuite 1.4.1**. Changing MuJoCo versions can change the simulated trajectories and rendered observations. Use the same versions, LIBERO checkout, assets and camera conventions for rendering and evaluation. If the simulator or preprocessing changes, render into a fresh directory to avoid mixing incompatible episodes.

The bundled LIBERO requirements file lists robosuite 1.4.0 and Gym 0.25.2. The reference conversion used **robosuite 1.4.1 and Gym 0.26.2**. Check the installed versions after setting up LIBERO.

### Restore each frame from its recorded state

Load each demonstration's scene XML once. For every time step `t`, restore `states[t]`, render the image and read the robot pose **before** executing `actions[t]`. Pair that observation with the recorded action.

```python
# Conceptual rendering loop after loading this demonstration's scene XML.
for state, action in zip(states, actions):
    observation = env.set_init_state(state)
    # Save the cameras and pose from this observation alongside action.
```

Replaying all actions sequentially from the first frame can accumulate numerical errors. Even a small change in contact timing can alter the final object pose enough for a successful demonstration to fail the simulator's success check. Restoring each recorded state independently avoids carrying that error into the next frame. The renderer never calls `env.step()` to generate training images.

The final saved state precedes the last action. In the reference conversion, 14 demonstrations did not yet satisfy the task condition at that point, although all 14 had a final recorded reward of 1. Keep these demonstrations. This diagnostic is separate from the policy success rate above.

### Render and verify

Use the rendering toolkit's environment instructions. The following example assumes a Bash shell with the six archives in the current directory. Allow at least 40 GiB of additional space for rendered data. Keep the exported variables in the same shell for evaluation.

```bash
export BASE="$PWD"
export LIBERO_HOME="$BASE/LIBERO-master"
export LIBERO_RAW_DIR="$BASE/libero_dataset_original"
export DATA224="$BASE/libero_dataset_hdf5_224"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

unzip -q LIBERO-master.zip -d "$BASE"
for suite in libero_goal libero_spatial libero_object libero_10; do
    unzip -q "$suite.zip" -d "$LIBERO_RAW_DIR"
done
unzip -q libero_render_support.zip -d "$DATA224"
export PYTHONPATH="$LIBERO_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$DATA224"
export LIBERO_CONFIG_PATH="$DATA224/libero_config"
if [ -f configure_libero.py ]; then
    python -B configure_libero.py
else
    # Initialize a fresh configuration for the original toolkit.
    python -B - <<'PY'
import os
from pathlib import Path
import yaml

root = Path(os.environ["LIBERO_HOME"]) / "libero" / "libero"
cfg = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
cfg.parent.mkdir(exist_ok=True)
paths = dict(benchmark_root=str(root), assets=str(root / "assets"),
             bddl_files=str(root / "bddl_files"), init_states=str(root / "init_files"),
             datasets=os.environ["LIBERO_RAW_DIR"])
if cfg.exists() and yaml.safe_load(cfg.read_text()) != paths:
    raise SystemExit("Choose a fresh LIBERO_CONFIG_PATH before continuing.")
if not cfg.exists():
    cfg.write_text(yaml.safe_dump(paths))
PY
fi
python -B -u render_224.py --workers 2
python -B -u verify_224.py
python -B -u check_224.py cameras
python -B -u check_224.py loader
```

The full conversion produces **2,000 demonstrations, 338,575 time steps and 677,150 RGB images**. Each rendered episode follows `$DATA224/<suite>_hdf5_224/<task>/demo_clean/data/episode_XXXXX.hdf5`. Both cameras are stored. The external view is rotated 180° during conversion and the wrist view retains its original orientation. **Do not rotate either view after decoding.** The reported policy uses only `robot0_eye_in_hand` and the first seven values of `proprio` (position and quaternion).

## Train and evaluate

Run the commands below from the **Roll-JEPA source directory** containing `train_roll_jepa.py`. Keep the data paths exported above. Use a compatible PyTorch and torchvision pair with CUDA support, plus the simulator dependencies listed in the rendering README. The training scripts also import OmegaConf, tqdm, h5py, NumPy, OpenCV and imageio. The pretrained backbone uses torchvision's default ResNet-18 weights. Cache these weights first if training offline.

### 1. Create a machine-local training configuration

The following snippet replaces dataset and normalization paths in a local copy. It leaves the reference YAML unchanged.

```bash
export PYTHON_BIN="$(command -v python)"
export CONFIG_PATH="configs/roll_jepa_local.yaml"
export RUN_NAME="roll_jepa_40tasks"
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["DATA224"]).resolve()
cfg = OmegaConf.load("configs/libero_unfreeze30_roll_jepa.yaml")
for suite in cfg.dataset.task_suites:
    folder = root / f"{suite}_hdf5_224"
    episodes = list(folder.glob("*/demo_clean/data/*.hdf5"))
    if len(episodes) != 500:
        raise RuntimeError(f"Expected 500 episodes in {folder}, found {len(episodes)}")
    cfg.dataset.dataset_dirs[suite] = str(folder)
cfg.dataset.norm_stats_path = str(root / "libero_all_stats_proprio7.json")
OmegaConf.save(cfg, os.environ["CONFIG_PATH"])
PY
python scripts/calculate_joint_stats_roll_jepa.py --config "$CONFIG_PATH"
```

### 2. Train jointly and evaluate epoch 44

```bash
EVAL_WORKERS=2 NUM_TRIALS=50 SEED=8 bash scripts/train_eval_roll_jepa.sh 44
```

The wrapper trains for the configured 45 epochs and evaluates the selected checkpoint on all four suites. To evaluate the three checkpoints in the table, pass `36 40 44` in place of `44`. The argument `44` selects the evaluation checkpoint. Increase `EVAL_WORKERS` if GPU memory permits. The training script defaults to seed 8. The wrapper's `SEED` variable controls evaluation.

| Reference setting | Value |
| --- | --- |
| Visual input | One 224 × 224 wrist RGB image |
| Encoder and adapter | Pretrained ResNet-18, three attention layers, one learned query, 384-dimensional output |
| Action head and predictor | Separate MLPs with three hidden layers of width 1,024 |
| Dropout | 0.08 in the action head, 0 in the adapter and predictor |
| Batch size / epochs | 192 / 45 |
| Optimizer | AdamW, FP32 parameters and optimizer states, BF16 autocast where supported |
| Learning rate | 1,000 warmup steps to 1e-4, then cosine decay to 4e-5 |
| Prediction / execution horizon | Predict 16 actions, execute the first 9, then replan |

### 3. Evaluate an existing run

```bash
SKIP_TRAIN=1 EVAL_WORKERS=2 NUM_TRIALS=50 SEED=8 bash scripts/train_eval_roll_jepa.sh 44
```

The wrapper reads `checkpoints/$RUN_NAME/config_roll_jepa.yaml` and `checkpoint_epoch_44.pt` from the same run directory. Keep the corresponding normalization file accessible. Find each suite's `success_rates.json` under `log/rollout_roll_jepa/$RUN_NAME/<suite>/checkpoint_epoch_44/`. Check that `complete` is true, `total_episodes` is 500 and `total_skipped_episodes` is zero for every suite before aggregating results.

## Temporally factorized latent prediction

Let $h = nk$, where $n$ is the number of predictor updates and $k$ is the number of expert actions per update. Starting from the current encoding $z_t$, the same predictor processes consecutive groups of actions.

$$
\hat z_t = z_t, \qquad
\hat z_{t+(i+1)k} =
g_\theta\!\left(\hat z_{t+ik}, a_{t+ik:t+(i+1)k-1}\right),
\quad i=0,\ldots,n-1.
$$

Only the final prediction is matched to the encoded future observation. The shared action head receives the observed latent, task embedding and pose at each endpoint. With the reference weights, the objective is

$$
\mathcal L =
\mathcal L_{\mathrm{act}}(t)
+ \mathcal L_{\mathrm{act}}(t+h)
+ \operatorname{MSE}(\hat z_{t+h},z_{t+h}).
$$

The two action terms use masked L1 regression on normalized expert action chunks. The latent loss ignores samples without a valid future observation. Gradients flow through every predictor update and into the shared trainable encoder. During deployment, the action head predicts directly from the current inputs.

When changing the horizon, keep `common.action_chunk_size` equal to `model.future_feature_bptt.steps` multiplied by `model.future_feature_bptt.action_chunk_size`. The execution horizon is controlled separately by `inference.action_execution_horizon`.

## Real-time live demo

The saved configuration is included under `checkpoints/roll_jepa_40tasks/config_roll_jepa.yaml`. The trained epoch 44 checkpoint is hosted on ModelScope at [CandyMa/Roll-JEPA](https://modelscope.cn/models/CandyMa/Roll-JEPA); download it into the same directory:

```bash
modelscope download --model CandyMa/Roll-JEPA checkpoint_epoch_44.pt --local_dir checkpoints/roll_jepa_40tasks
modelscope download --model CandyMa/Roll-JEPA config_roll_jepa.yaml --local_dir checkpoints/roll_jepa_40tasks
```

Checkpoint weights are not stored in git, and the script automatically picks the newest `checkpoint_epoch_*.pt` under `checkpoints/`. `live_roll_jepa.py` runs the policy in closed loop inside the LIBERO simulator and displays the scene view (agentview), the wrist camera and a live status bar in an OpenCV window with wall-clock pacing.

```bash
python live_roll_jepa.py
```

On macOS the script selects `MUJOCO_GL=glfw` (EGL is unavailable), resolves a sibling or repository-local `LIBERO-master` checkout for `LIBERO_HOME`/`LIBERO_CONFIG_PATH` when those variables are not set, and uses the MPS device when available. If `dataset.norm_stats_path` in the saved config does not exist on the current machine, it falls back to `configs/libero_all_stats_proprio7.json`; the checkpoint's action and proprio normalization bounds are loaded from its state dict. The simulator needs the LIBERO checkout from the data preparation archives and the simulator stack (for example `robosuite==1.4.1`, `mujoco==3.3.7`, `gym==0.25.2`, `bddl`, `easydict`, `matplotlib`, `huggingface_hub`), plus `opencv-python` for the window.

Window keys:

| Key | Action |
| --- | --- |
| `Q` / `Esc` | Quit |
| `R` | Restart the current episode |
| `N` | Switch to the next task in the suite |
| `Space` / `P` | Pause or resume |
| `-` / `=` | Decrease or increase the target FPS |

Useful options: `--suite` (`libero_goal`, `libero_spatial`, `libero_object`, `libero_10`), `--task`, `--init-state`, `--episodes`, `--max-steps`, `--fps` (default 20), `--render-size` (default 480; the policy still receives 224 × 224 input), `--device` (`auto`, `cpu`, `mps`), `--checkpoint`, `--config`, `--list-tasks` and `--headless` (no window, for quick checks).

## Code guide

| File | Purpose |
| --- | --- |
| [models/vision_encoder.py](models/vision_encoder.py) | ResNet-18 features and learned-query adapter |
| [models/policy.py](models/policy.py) | Action prediction and recurrent latent rollout |
| [models/losses.py](models/losses.py) | Masked action and latent losses |
| [dataloader/libero_dataset.py](dataloader/libero_dataset.py) | Endpoint sampling, padding and masks |
| [train_roll_jepa.py](train_roll_jepa.py) | Optimization, backbone schedule and checkpointing |
| [eval_parallel_roll_jepa.py](eval_parallel_roll_jepa.py) | Parallel evaluation and per-task results |
| [live_roll_jepa.py](live_roll_jepa.py) | Real-time LIBERO demo with live scene view and keyboard controls |
