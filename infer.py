#!/usr/bin/env python3
"""Execute learned ACT commands with the demonstration's control contract."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from act_tobacco_leaf.dataset import flatten_obs_value, load_norm_stats
from act_tobacco_leaf.policy import TobaccoACTPolicy
from record_tobacco_episodes import (
    collection_targets, compensated_position_command, configure_collection_physics,
    configure_viewer, concat_arm_q, concat_arm_qvel, count_inter_arm_collisions,
    get_leaf_pose, leaf_contact_forces, next_targets_for_index, phase_and_progress,
    randomize_leaf_pose, randomized_vein_points, reset_scene, target_index_for_step,
)
from test_tobacco_model import (
    MODEL_PATH, VEIN_SITES, body_pos, clamp_to_ctrl_range, lock_freejoint_pose,
    obj_id, sensor_vec, set_arm_ctrl, set_arm_qpos,
)


def load_policy(ckpt_dir, ckpt_name, device):
    with open(os.path.join(ckpt_dir, 'config.json'), 'r') as stream:
        config = json.load(stream)
    stats = load_norm_stats(os.path.join(ckpt_dir, 'dataset_stats.pkl'))
    if config.get('format_version') != 2 or 'dataset_metadata' not in stats:
        raise ValueError('This checkpoint predates the validated data contract. Retrain in a new --ckpt_dir.')
    policy_config = dict(config['policy_config'])
    if policy_config['obs_keys'] != stats['obs_keys'] or config['dataset_metadata'] != stats['dataset_metadata']:
        raise ValueError('Checkpoint config and normalization statistics do not match')
    if policy_config['obs_dim'] != stats['obs_dim'] or policy_config['action_dim'] != stats['action_dim']:
        raise ValueError('Checkpoint observation/action dimensions do not match statistics')
    for key in ('obs_std', 'action_std'):
        if not np.isfinite(stats[key]).all() or np.any(stats[key] <= 0):
            raise ValueError('Invalid normalization standard deviation: ' + key)
    policy = TobaccoACTPolicy(policy_config).to(device)
    path = os.path.join(ckpt_dir, ckpt_name)
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    policy.load_state_dict(state)
    policy.eval()
    return policy, policy_config, stats


def make_obs(model, data, robot0, robot1, leaf_pose, vein_points, knife_targets,
             target_idx, phase, progress, next_target_horizon, obs_keys):
    values = {
        'qpos': concat_arm_q(data, robot0, robot1),
        'qvel': concat_arm_qvel(data, robot0, robot1),
        'leaf_pose': leaf_pose, 'vein_points': vein_points,
        'current_target': knife_targets[target_idx],
        'next_targets': next_targets_for_index(knife_targets, target_idx, next_target_horizon),
        'progress': [progress], 'phase': [phase],
        'force': np.concatenate([sensor_vec(model, data, 'robot0:eef_force'),
                                 sensor_vec(model, data, 'robot1:knife_tip_force')]),
        'contact_force': leaf_contact_forces(model, data),
    }
    return np.concatenate([flatten_obs_value(key, values[key]) for key in obs_keys])


def predict_action_chunk(policy, obs, norm_stats, device):
    if obs.shape != norm_stats['obs_mean'].shape or not np.isfinite(obs).all():
        raise ValueError('Invalid inference observation shape/values')
    obs = (obs - norm_stats['obs_mean']) / norm_stats['obs_std']
    with torch.inference_mode():
        pred = policy(torch.from_numpy(obs.astype(np.float32)).unsqueeze(0).to(device))[0].cpu().numpy()
    actions = pred * norm_stats['action_std'] + norm_stats['action_mean']
    if actions.ndim != 2 or actions.shape[1] != 12 or not np.isfinite(actions).all():
        raise RuntimeError('Policy produced invalid actuator commands')
    return actions


def aggregate_predictions(predictions, policy_step, agg_k):
    if not predictions:
        raise ValueError('No predictions cover current control step')
    issue_steps = np.asarray([p[0] for p in predictions], dtype=np.float64)
    actions = np.asarray([p[1] for p in predictions])
    log_weights = -float(agg_k) * (policy_step - issue_steps)
    weights = np.exp(log_weights - log_weights.max())
    return np.sum(actions * (weights / weights.sum())[:, None], axis=0)


def point_to_ellipsoid_distance(point, radii):
    """Return Euclidean distance from a point to an axis-aligned ellipsoid."""
    point = np.asarray(point, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if (point.shape != (3,) or radii.shape != (3,) or not np.isfinite(point).all()
            or not np.isfinite(radii).all() or np.any(radii <= 0)):
        raise ValueError('Expected a 3D point and positive ellipsoid radii')
    if np.sum((point / radii) ** 2) <= 1.0:
        return 0.0

    radii_squared = radii ** 2

    def surface_error(lagrange_multiplier):
        return np.sum((radii * point / (radii_squared + lagrange_multiplier)) ** 2) - 1.0

    lower, upper = 0.0, max(1.0, float(np.linalg.norm(point) * np.max(radii)))
    while surface_error(upper) > 0.0:
        upper *= 2.0
    for _ in range(60):
        middle = (lower + upper) / 2.0
        if surface_error(middle) > 0.0:
            lower = middle
        else:
            upper = middle
    closest = radii_squared * point / (radii_squared + upper)
    return float(np.linalg.norm(point - closest))


def resolve_episode_args(args, stats, model):
    meta = stats['dataset_metadata']
    if getattr(args, 'near_contact_tolerance', None) is None:
        args.near_contact_tolerance = 0.01
    if getattr(args, 'coverage_error', None) is None:
        args.coverage_error = args.near_contact_tolerance
    if not np.isclose(model.opt.timestep, meta['mujoco_timestep'], rtol=0, atol=1e-12):
        raise ValueError('Scene timestep differs from training demonstrations')
    defaults = {
        'infer_every': meta['record_every'], 'steps': meta['steps'],
        'leaf_xy_noise': meta['leaf_xy_noise'], 'leaf_yaw_noise_deg': meta['leaf_yaw_noise_deg'],
        'vein_y_noise': meta['vein_y_noise'], 'vein_z_noise': meta['vein_z_noise'],
        'next_target_horizon': meta['next_target_horizon'], 'press_clearance': meta['press_clearance'],
        'knife_contact_offset': meta['knife_contact_offset'],
        'press_wrist3_offset': meta.get('press_wrist3_offset', np.pi / 2),
    }
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if args.infer_every != meta['record_every']:
        raise ValueError('--infer-every must match recorded action interval {}'.format(meta['record_every']))
    if args.next_target_horizon != meta['next_target_horizon']:
        raise ValueError('--next-target-horizon must match training observation shape')
    if args.steps <= 0 or args.steps > meta['steps']:
        raise ValueError('--steps must be positive and at most the trained episode length')
    if args.vein_y_noise != 0 or args.vein_z_noise != 0:
        raise ValueError('Vein noise must be zero; targets must follow physical sites')
    if args.agg_k < 0 or args.execute_chunk <= 0:
        raise ValueError('Require nonnegative aggregation decay and a valid execution chunk')
    if args.coverage_error <= 0 or args.near_contact_tolerance <= 0 or args.next_target_horizon <= 0:
        raise ValueError('Require positive proximity tolerances and target horizon')
    if args.leaf_xy_noise < 0 or args.leaf_yaw_noise_deg < 0:
        raise ValueError('Leaf randomization magnitudes must be nonnegative')
    return meta


def run_episode(model, data, policy, policy_config, norm_stats, args, rng, viewer=None):
    meta = resolve_episode_args(args, norm_stats, model)
    if args.execute_chunk > policy_config['num_queries']:
        raise ValueError('--execute-chunk cannot exceed the trained chunk size')
    configure_collection_physics(model, meta['contact_timeconst'])
    model.opt.cone = meta['solver_cone']
    model.opt.iterations = meta['solver_iterations']
    model.opt.tolerance = meta['solver_tolerance']
    robot0, robot1, home0, home1, _ = reset_scene(
        model, data, rng, 0.0, 0.0, args.press_wrist3_offset)
    randomize_leaf_pose(model, data, rng, args.leaf_xy_noise, np.deg2rad(args.leaf_yaw_noise_deg))
    # Match the collector's settling, then its restoration of arm positions.
    for _ in range(200):
        for arm, home in ((robot0, home0), (robot1, home1)):
            set_arm_ctrl(data, arm, compensated_position_command(model, data, arm, home))
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    leaf_ref = get_leaf_pose(model, data).copy()
    points = randomized_vein_points(model, data, rng, args.vein_y_noise, args.vein_z_noise)
    knife_targets = collection_targets(model, data, points, args.press_clearance, args.knife_contact_offset)[2]
    leaf_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'tobacco_leaf')
    leaf_geom_id = obj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'leaf_body')
    leaf_radii = model.geom_size[leaf_geom_id].copy()
    local_targets = (knife_targets - data.xpos[leaf_id]).dot(data.xmat[leaf_id].reshape(3, 3))
    vein_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in VEIN_SITES]
    for arm, home in ((robot0, home0), (robot1, home1)):
        set_arm_qpos(data, arm, home)
        set_arm_ctrl(data, arm, home)
    mujoco.mj_forward(model, data)
    initial_leaf_pos = body_pos(model, data, 'tobacco_leaf')
    pending = deque(maxlen=policy_config['num_queries'])
    cached_chunk, chunk_issue_step = None, 0
    errors, covered = [], set()
    max_drift = max_press_force = 0.0
    collision_peak = press_steps = knife_steps = trace_steps = executed_steps = 0
    press_near_steps = knife_near_steps = 0
    strict_covered = set()
    inference_calls = 0
    last_print = 0.0
    action = np.concatenate([home0, home1])
    for step in range(args.steps):
        if viewer is not None and not viewer.is_running():
            break
        started = time.perf_counter()
        policy_step = step // args.infer_every
        phase, progress = phase_and_progress(step, meta['steps'])
        target_idx = target_index_for_step(step, knife_targets)
        if step % args.infer_every == 0:
            current_targets = local_targets.dot(data.xmat[leaf_id].reshape(3, 3).T) + data.xpos[leaf_id]
            obs = make_obs(model, data, robot0, robot1, get_leaf_pose(model, data),
                           data.site_xpos[vein_ids].copy(), current_targets, target_idx,
                           phase, progress, args.next_target_horizon, policy_config['obs_keys'])
            if args.temporal_agg or cached_chunk is None or policy_step - chunk_issue_step >= args.execute_chunk:
                cached_chunk = predict_action_chunk(policy, obs, norm_stats, args.device)
                chunk_issue_step = policy_step
                inference_calls += 1
                if args.temporal_agg:
                    pending.append((policy_step, cached_chunk))
            if args.temporal_agg:
                predictions = [(issued, chunk[policy_step - issued]) for issued, chunk in pending
                               if 0 <= policy_step - issued < len(chunk)]
                action = aggregate_predictions(predictions, policy_step, args.agg_k)
            else:
                action = cached_chunk[policy_step - chunk_issue_step].copy()
            # Predictions already include servo bias/feedforward. Do not compensate twice.
            action[:6] = clamp_to_ctrl_range(model, robot0, action[:6])
            action[6:] = clamp_to_ctrl_range(model, robot1, action[6:])
        set_arm_ctrl(data, robot0, action[:6])
        set_arm_ctrl(data, robot1, action[6:])
        mujoco.mj_step(model, data)
        if args.lock_leaf:
            lock_freejoint_pose(model, data, 'leaf_free', leaf_ref)
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError('Simulation became nonfinite')
        collision_peak = max(collision_peak, count_inter_arm_collisions(model, data))
        contacts = leaf_contact_forces(model, data)
        max_press_force = max(max_press_force, float(contacts[0]))
        if phase == 2:
            target = local_targets[target_idx].dot(data.xmat[leaf_id].reshape(3, 3).T) + data.xpos[leaf_id]
            err = float(np.linalg.norm(data.site_xpos[robot1.site_id] - target))
            leaf_rotation = data.xmat[leaf_id].reshape(3, 3)
            press_local = (data.site_xpos[robot0.site_id] - data.xpos[leaf_id]).dot(leaf_rotation)
            press_gap = point_to_ellipsoid_distance(press_local, leaf_radii)
            errors.append(err)
            trace_steps += 1
            press_steps += int(contacts[0] > 0.05)
            knife_steps += int(contacts[1] > 0.01)
            press_near_steps += int(press_gap <= args.near_contact_tolerance)
            knife_near_steps += int(err <= args.near_contact_tolerance)
            if err <= args.coverage_error:
                covered.add(target_idx)
            if err <= meta['success_max_trace_error'] and contacts[1] > 0.01:
                strict_covered.add(target_idx)
        max_drift = max(max_drift, float(np.linalg.norm(body_pos(model, data, 'tobacco_leaf')[:2] - initial_leaf_pos[:2])))
        executed_steps = step + 1
        if viewer is not None:
            viewer.sync()
            delay = model.opt.timestep - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)
        now = time.perf_counter()
        if args.print_every > 0 and now - last_print >= args.print_every:
            last_print = now
            print('\rstep={} phase={} coverage={:.3f} drift={:.4f}m'.format(
                step, phase, len(covered) / (len(knife_targets) - 1), max_drift), end='', flush=True)
    print()
    metrics = {
        'mean_trace_error': float(np.mean(errors)) if errors else None,
        'max_trace_error': float(np.max(errors)) if errors else None,
        'p95_trace_error': float(np.percentile(errors, 95)) if errors else None,
        'max_leaf_drift': max_drift,
        'coverage': len(covered) / float(len(knife_targets) - 1),
        'strict_coverage': len(strict_covered) / float(len(knife_targets) - 1),
        'inter_arm_collisions': collision_peak,
        'press_contact_fraction': press_steps / max(1, trace_steps),
        'knife_contact_fraction': knife_steps / max(1, trace_steps),
        'press_proximity_fraction': press_near_steps / max(1, trace_steps),
        'knife_proximity_fraction': knife_near_steps / max(1, trace_steps),
        'near_contact_tolerance': args.near_contact_tolerance,
        'coverage_error_tolerance': args.coverage_error,
        'success_contact_basis': 'proximity',
        'max_press_contact_force': max_press_force,
        'executed_steps': executed_steps, 'inference_calls': inference_calls,
        'completed': executed_steps == meta['steps'], 'lock_leaf': args.lock_leaf,
    }
    metrics['strict_success'] = bool(metrics['completed'] and not args.lock_leaf and errors
        and collision_peak == 0 and max(errors) <= meta['success_max_trace_error']
        and max_drift <= meta['success_max_leaf_drift'] and metrics['strict_coverage'] >= meta['success_min_coverage']
        and metrics['press_contact_fraction'] >= meta['min_press_contact']
        and metrics['knife_contact_fraction'] >= meta['min_knife_contact']
        and max_press_force <= meta['max_press_force'])
    metrics['success'] = bool(metrics['completed'] and not args.lock_leaf and errors
        and collision_peak == 0 and max(errors) <= args.near_contact_tolerance
        and max_drift <= meta['success_max_leaf_drift'] and metrics['coverage'] >= meta['success_min_coverage']
        and metrics['press_proximity_fraction'] >= meta['min_press_contact']
        and metrics['knife_proximity_fraction'] >= meta['min_knife_contact']
        and max_press_force <= meta['max_press_force'])
    return metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', default=os.path.join('checkpoints', 'tobacco_noimg_act_v2'))
    parser.add_argument('--ckpt_name', default='policy_best.ckpt')
    parser.add_argument('--model_path', default=str(Path(__file__).resolve().parent / MODEL_PATH))
    parser.add_argument('--steps', type=int, help='Optional partial rollout; task clock retains the training schedule')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_episodes', type=int, default=1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cpu_threads', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--onscreen_render', action='store_true')
    parser.add_argument('--lock-leaf', action='store_true', help='Debug only; locked rollouts never count as success')
    parser.add_argument('--infer-every', type=int, help='Must equal the recorded action interval')
    parser.add_argument('--no-temporal-agg', dest='temporal_agg', action='store_false')
    parser.set_defaults(temporal_agg=True)
    parser.add_argument('--execute-chunk', type=int, default=1, help='Number of actions before replanning without aggregation')
    parser.add_argument('--agg-k', type=float, default=0.1)
    parser.add_argument('--print-every', type=float, default=0.5)
    for name in ('leaf-xy-noise', 'leaf-yaw-noise-deg', 'vein-y-noise', 'vein-z-noise',
                 'press-clearance', 'knife-contact-offset', 'press-wrist3-offset', 'coverage-error'):
        parser.add_argument('--' + name, type=float, default=None, help='Default: training metadata')
    parser.add_argument('--next-target-horizon', type=int, default=None)
    parser.add_argument('--near-contact-tolerance', type=float, default=0.01,
                        help='Distance threshold for proximity-based success (metres)')
    parser.add_argument('--metrics_path', help='Write per-episode metrics as JSON')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_episodes <= 0 or args.cpu_threads <= 0:
        raise ValueError('Episode count and CPU threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    args.device = torch.device(args.device)
    policy, config, stats = load_policy(args.ckpt_dir, args.ckpt_name, args.device)
    checkpoint_path = Path(args.ckpt_dir) / args.ckpt_name
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    results = []
    for episode in range(args.num_episodes):
        # Fresh model prevents contact/pose state leaking between episodes.
        model = mujoco.MjModel.from_xml_path(args.model_path)
        data = mujoco.MjData(model)
        rng = np.random.default_rng(args.seed + episode)
        if args.onscreen_render:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                configure_viewer(viewer)
                metrics = run_episode(model, data, policy, config, stats, args, rng, viewer)
        else:
            metrics = run_episode(model, data, policy, config, stats, args, rng)
        metrics['seed'] = args.seed + episode
        metrics.update(checkpoint=str(checkpoint_path), checkpoint_sha256=checkpoint_hash,
                       temporal_agg=args.temporal_agg, agg_k=args.agg_k,
                       execute_chunk=args.execute_chunk)
        results.append(metrics)
        print('Episode metrics: ' + json.dumps(metrics, allow_nan=False))
    print('Success: {}/{}'.format(sum(m['success'] for m in results), len(results)))
    if args.metrics_path:
        path = Path(args.metrics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as stream:
            json.dump(results, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
