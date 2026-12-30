# Dual-Arm Collaborative Tobacco Leaf Main Vein Cutting Simulation and ACT Imitation Learning

This project uses MuJoCo to simulate dual robotic arms collaboratively processing a tobacco leaf: robot0 uses a press plate to fix the leaf, while robot1 uses a knife to follow the main vein trajectory. The repository provides scripts for expert data collection, training of an image-free ACT (Action Chunking with Transformers) policy, policy inference, and simulation evaluation.

> This is a MuJoCo simulation project. The leaf and main vein in the current scene are collision geometries and do **not** simulate real material topology changes after being cut by the knife. In inference results, `success` uses a 1 cm near-contact tolerance; `strict_success` retains the actual contact forces and the original strict threshold criteria. Please interpret evaluation results together with `*_contact_fraction` (actual contact) and `*_proximity_fraction` (near-contact by distance).

## Action Demonstration

A video is provided with the repository: [Dual-arm motion along the tobacco leaf main vein (MP4)](./main%20vein%20cut%20with%20dual-arm%20robot.mp4).

<video src="./main%20vein%20cut%20with%20dual-arm%20robot.mp4" controls width="720">
  Your browser cannot embed the video. Please use the MP4 link above.
</video>

When uploading to GitHub, please commit the MP4 file together with the README, keeping the filename and relative path unchanged.

## Project Structure

```
base_robot/
|-- scene.xml                         MuJoCo scene, dual UR5e, leaf and tools
|-- assets/                           Mesh assets for UR5e and grippers

act_tobacco_leaf/
|-- dataset.py                        HDF5 validation, episode splitting, normalization and DataLoader
|-- model.py                          Transformer/CVAE ACT model core
|-- policy.py                         Training loss, optimizer and model interface wrapper
|-- position_encoding.py              Positional encoding used by the Transformer
|-- train.py                          Training entry point, validation, checkpoints and loss curves
|-- test_pipeline.py                  Regression tests for data/training/inference contracts
|-- __init__.py                       Python package marker

record_tobacco_episodes.py            Scripted expert, demonstration collection and HDF5 writing
test_tobacco_model.py                 Scene loading, kinematics/control helpers and expert demonstration
infer.py                              ACT checkpoint loading, closed-loop inference and evaluation
tobacco_leaf_dataset_v2/              Collected dataset (HDF5 demonstration episodes)
checkpoints/tobacco_act/              Trained weights, config, normalization statistics and training logs
main vein cut with dual-arm robot.mp4 Dual-arm action demonstration video
requirements.txt                      Python dependency versions
```

Collected data is saved in HDF5 format containing states, targets, actions and contact information. The project does **not** collect camera images. The ACT policy predicts a chunk of joint-position actions from the current task observation in one forward pass; during inference the predicted actions are sent directly to a position servo controller.

## Observation Vector and Action Definition

The default observation keys `DEFAULT_OBS_KEYS`, when flattened, form a **99-dimensional** vector. Items are concatenated in the order shown in the table below:

| Observation item   | Original shape | Flattened dim | Meaning |
|--------------------|----------------|---------------|---------|
| `qpos`             | `(12,)`        | 12            | 6 joint positions of robot0 followed by 6 joint positions of robot1 |
| `qvel`             | `(12,)`        | 12            | 6 joint velocities of each arm (same order as `qpos`) |
| `leaf_pose`        | `(7,)`         | 7             | Leaf pose `x, y, z, qw, qx, qy, qz` |
| `vein_points`      | `(9, 3)`       | 27            | 3-D positions of the 9 actual main-vein sites on the leaf |
| `current_target`   | `(3,)`         | 3             | Current knife-tip target point |
| `next_targets`     | `(10, 3)`      | 30            | Next 10 knife-tip target points (length determined by the horizon in training metadata) |
| `progress`         | `(1,)`         | 1             | Normalized progress within the current action phase |
| `phase`            | `(1,)`         | 1             | Approach / press / cutting / retract phase; divided by 3 before being fed to the model |
| `force`            | `(6,)`         | 6             | 3-axis force sensor readings from robot0 press plate and robot1 knife tip (3 dims each) |
| **Total**          |                | **99**        | Default image-free observation vector |

The sum above is \(12 + 12 + 7 + 27 + 3 + 30 + 1 + 1 + 6 = 99\).  
`contact_force` is an optional extra observation of shape `(2,)` representing the actual normal contact forces of the press plate/leaf and knife/leaf. Adding it to the default observation yields **101 dimensions**.

The training commands in this README use `--obs_keys task`, which selects only leaf pose, vein points, current/future targets, progress and phase. Consequently the model trained by these commands has a **69-dimensional** input and does **not** include `qpos`/`qvel`, wrist force sensors or images. The training configuration saves the selected keys and dimensions; inference must load a matching checkpoint configuration and normalization statistics.

The action is a **12-dimensional joint-position control command**: the first 6 dimensions correspond to the 6 UR5e joints of robot0 (press-plate arm) and the last 6 dimensions correspond to the 6 UR5e joints of robot1 (knife arm). The training supervision target is the position-servo command actually written by the data collector, **not** an image action and **not** the Cartesian pose of the leaf.

## HDF5 Demonstration Data Format

Each episode is saved as `episode_N.hdf5`. \(T\) is the number of recorded frames in that episode. By default the simulation runs for 6500 steps and records every 10 steps, therefore \(T = 650\). In the current data examples a complete knife path contains \(N = 146\) target points and the future-target horizon is \(K = 10\).

```text
/
├── action                         (T, 12)       Dual-arm joint-position actions
└── observations/
    ├── qpos                       (T, 12)
    ├── qvel                       (T, 12)
    ├── leaf_pose                  (T, 7)
    ├── vein_points                (T, 9, 3)
    ├── knife_targets              (T, N, 3)     Complete knife-path targets
    ├── current_target             (T, 3)
    ├── next_targets               (T, K, 3)
    ├── progress                   (T, 1)
    ├── phase                      (T, 1)        Integer phase ID 0–3
    ├── force                      (T, 6)
    └── contact_force              (T, 2)        Normal forces of press/leaf and knife/leaf
```

HDF5 attributes at the root node store the task name, controller/data version, action space, simulation step size and recording interval, leaf randomization parameters, contact/solver settings, quality metrics and the `success` flag. All collected arrays are floating-point except `phase`, which uses integers. Each observation row corresponds to the `/action` command that should be executed at the same time step.

Training by default only accepts episodes that match the current version, physics settings and observation shapes, contain valid numerical values, and are marked as successful by the collector. The train/validation split is performed at the episode level; normalization statistics are computed only on the training set.

## Environment Requirements

Verified environment:

- Windows/Linux
- Python 3.8.16
- MuJoCo Python package 2.3.7
- Collection, training and inference can be performed on CPU; GPU training requires an NVIDIA GPU, a compatible driver and a CUDA-enabled PyTorch build.

Install Git and Miniconda/Anaconda first, clone the repository and enter the repository root. Replace the placeholders in the commands with your GitHub username and repository name after uploading; if the source code is already on the local machine, simply enter the project directory.

```powershell
git clone https://github.com/<YOUR_ACCOUNT>/<YOUR_REPOSITORY>.git
cd <YOUR_REPOSITORY>
```

All of the following commands should be executed from the repository root. The examples use Conda; if you use another environment manager, make sure the `python` command points to the same Python 3.8 environment.

### 1. Create the environment

```powershell
conda create -n dual-arm-robosuite python=3.8.16 -y
conda activate dual-arm-robosuite
python -m pip install --upgrade pip
```

Confirm that the current terminal is using the new environment:

```powershell
python --version
```

### 2. Install PyTorch and project dependencies

First choose a PyTorch wheel according to the runtime device, then install the remaining project dependencies. Do **not** install both the CPU and CUDA wheels at the same time.

**CPU:**

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**NVIDIA GPU (CUDA 12.1 wheel):**

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The CUDA wheel requires a local NVIDIA driver that supports it. You can first run the following command to verify that PyTorch can use CUDA:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### 3. Optional: View the scripted-expert demonstration

```powershell
python test_tobacco_model.py
```

## Data Collection

During collection the planar position and yaw of the leaf are randomized for each episode and the demonstration is saved as HDF5. Please use an **empty directory** for new collections; files named `episode_N.hdf5` will be overwritten, so do not write new collections directly into an existing data directory.

```powershell
python record_tobacco_episodes.py --dataset_dir tobacco_leaf_dataset_new --num_episodes 50 --onscreen_render
```

For headless collection, omit `--onscreen_render`. After collection finishes, check the terminal output for `Success: N / 50`. Training by default only reads successful episodes and needs at least 2 usable episodes; increase the number of collected episodes if necessary. Keep the leaf free to move; do not use the debug-only flag `--lock-leaf`.

## ACT Model Training

The two commands below use the same task observations and training hyperparameters. Choose either the CPU or the GPU version. Use a new checkpoint directory for every experiment; the training program will not overwrite an existing training directory.

**CPU training:**

```powershell
python -m act_tobacco_leaf.train --dataset_dir tobacco_leaf_dataset_new --ckpt_dir checkpoints\tobacco_act_cpu --obs_keys task --batch_size 32 --num_epochs 400 --chunk_size 20 --hidden_dim 64 --dim_feedforward 256 --enc_layers 1 --dec_layers 2 --nheads 4 --latent_dim 8 --dropout 0 --lr 0.0003 --kl_weight 0.1 --samples_per_episode 64 --cpu_threads 2 --device cpu
```

**GPU training:**

```powershell
python -m act_tobacco_leaf.train --dataset_dir tobacco_leaf_dataset_new --ckpt_dir checkpoints\tobacco_act_gpu --obs_keys task --batch_size 32 --num_epochs 400 --chunk_size 20 --hidden_dim 64 --dim_feedforward 256 --enc_layers 1 --dec_layers 2 --nheads 4 --latent_dim 8 --dropout 0 --lr 0.0003 --kl_weight 0.1 --samples_per_episode 64 --cpu_threads 2 --device cuda
```

Training outputs are saved in the specified checkpoint directory and include `policy_best.ckpt`, `policy_last.ckpt`, data normalization statistics, configuration, training history and loss curves.  
`--obs_keys task` uses task state and target information and does **not** include camera images, joint proprioception or force feedback. The training command **must** be written as `python -m act_tobacco_leaf.train`; the project has no package-level entry point for `act_tobacco_leaf`, so `.train` cannot be omitted.

## Inference and Evaluation

Replace the checkpoint directory in the examples below with the directory actually used by the training command. Use `--device cpu` when CUDA is not available.

```powershell
python infer.py --ckpt_dir checkpoints\tobacco_act_cpu --device cpu --agg-k 0 --onscreen_render
```

GPU inference (requires a CUDA-enabled PyTorch build):

```powershell
python infer.py --ckpt_dir checkpoints\tobacco_act_gpu --device cuda --agg-k 0 --onscreen_render
```

Inference by default uses a near-contact tolerance of 0.01 m (1 cm); this can be changed with `--near-contact-tolerance`. In the results:

- `success` – current evaluation criterion that uses near-contact and near-contact coverage.
- `strict_success` – retains the actual press-plate / knife contact forces and the original trajectory-error / coverage thresholds stored in the checkpoint.
- `press_contact_fraction` / `knife_contact_fraction` – fraction of actual physical contact.
- `press_proximity_fraction` / `knife_proximity_fraction` – fraction of time spent inside the near-contact tolerance.
- `coverage` / `strict_coverage` – near-contact coverage and original contact-constrained coverage, respectively.

Therefore `success=true` does **not** mean that the knife produced an actual contact force at every covered location. When evaluating, please also inspect the strict criterion and both sets of contact metrics.
