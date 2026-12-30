# No-image ACT for the dual-arm tobacco task

The collector is unchanged. This package learns its 12 actuator position
commands, which already contain bias and velocity feedforward compensation.
Inference applies the predictions directly to the same position servos.

## Train

Use current version-2 HDF5 demonstrations. Old data, locked leaves, mixed
physics/controller settings, invalid values, and incompatible observation shapes
are rejected. Success filtering is enabled by default.

```powershell
python -m act_tobacco_leaf.train --dataset_dir tobacco_leaf_dataset --ckpt_dir checkpoints\tobacco_noimg_act_v2 --batch_size 8 --num_epochs 200
```

Choose a fresh checkpoint directory for each experiment. Existing runs are not
overwritten. Model defaults are 128 hidden channels, 2 encoder and 3 decoder
layers, a 16-dimensional latent, and 50 future control samples (1 second for the
current 0.02 second action interval).

The default observation is 99 values: both arms' qpos/qvel, leaf pose, physical
vein points, current/next targets, progress, phase, and wrist force. Add
`contact_force` through `--obs_keys` if experimenting with that input; inference
supports it too. Feature order and shapes are saved with the run.

`--obs_keys task` selects leaf pose, vein points, current/next targets, progress,
and phase (69 values). This provides a baseline without dependence on expert
joint/force states; it has no proprioceptive or force feedback. The current
13-demonstration experiments and exact trained configurations are documented in
`output/TOBACCO_ACT_V2_RESULTS.md`. The best tested task-observation checkpoint
executes the complete sequence with substantial contact, but has not passed all
of the original strict physical success thresholds.

Episodes are split before fitting normalization, and each episode is cached in
memory. `--samples_per_episode 32` gives 32 time-stratified random starts per
training episode per epoch. With 13 episodes and a 20% validation split, this is
320 starts / 40 updates per epoch at batch size 8 (8,000 updates in 200 epochs).
The seed and epoch determine sampling reproducibly. Validation uses fixed time
grid points and phase boundaries; `--val_stride 10` controls its density.

The loss is coordinate-mean masked L1 + KL weight * summed latent KL +
`--prior_loss_weight` * zero-latent prediction L1. Direct supervision of the
zero-latent branch reduces the training/deployment mismatch. Evaluation uses
posterior mean rather than random posterior sampling. `policy_best.ckpt` is
selected by **zero-latent chunk L1 + first-action L1** on fixed validation states.
This is an offline criterion; final model selection still needs closed-loop
contact/trajectory evaluation. Metrics, actual update count, split episode IDs,
source HDF5 hashes, and the simulation contract are saved in `history.json`,
`config.json`, and `dataset_stats.pkl`.

L1 now averages across the 12 action coordinates. Its numerical value and KL
tradeoff differ from the old implementation; retrain rather than comparing old
and new loss curves directly. `--kl_weight` defaults to 1 and can be tuned.

## Infer and evaluate

```powershell
python infer.py --ckpt_dir checkpoints\tobacco_noimg_act_v2 --ckpt_name policy_best.ckpt --onscreen_render
python infer.py --ckpt_dir checkpoints\tobacco_noimg_act_v2 --num_episodes 5 --seed 100 --metrics_path output\tobacco_eval.json
```

Inference reads control interval, episode schedule, contact/solver settings,
randomization range, target offsets, and success thresholds from the training
metadata. It settles for 200 physical steps and restores home arm positions just
as collection does, without calling the scripted expert or IK planner. Targets
are attached to the leaf's local frame; leaf pose and physical vein observations
are refreshed at each control update. `mj_forward` refreshes body/site/sensor
state after integration. No extra gravity compensation is added to predictions.

Default execution predicts every recorded control interval and averages
predictions covering the same future instant. It retains at most one trained
chunk horizon of predictions. `--agg-k 0.1` weights newer predictions more;
`0` averages equally. Compare closed-loop performance before selecting it.
To execute consecutive actions from one prediction, use:

```powershell
python infer.py --ckpt_dir checkpoints\tobacco_noimg_act_v2 --no-temporal-agg --execute-chunk 5
```

Without aggregation, `--execute-chunk 1` replans at every control interval.
The control interval must match training; partial rollouts via `--steps` keep
the original phase/progress clock and never count as a complete task.

Evaluation uses contact-qualified coverage (excluding the elevated approach
point), actual press/knife contact fractions, maximum press force, trajectory
errors, leaf drift, and collisions throughout the entire episode. Success
requires the recorded thresholds and a completed rollout. `--lock-leaf` is for
debugging and always disqualifies success. New runs recover the unrecorded
`press_wrist3_offset` from the first recorded home qpos; the initial v2 training
runs use the collector default `pi/2` as a compatibility fallback.

These policies retain the collector's fixed task clock. More demonstrations or
state-dependent phase transitions may be necessary for robust responses to
unseen initial states, delays, and contact failures. A low offline validation
error alone does not prove a successful physical rollout.

## Checks

```powershell
python -m unittest act_tobacco_leaf.test_pipeline -v
python -c "from act_tobacco_leaf.test_pipeline import replay_expert; replay_expert()"
```

The first command checks training-only normalization, disjoint episode splits,
deterministic validation, correct masked loss, tail padding, sampling, temporal
aggregation, and control interval enforcement. The second replays recorded
50 Hz expert commands through the new inference loop, checking that the initial
observation matches the recorded one and reporting physical contact metrics.
This replay is a control-contract check; it is not a learned-policy result.
