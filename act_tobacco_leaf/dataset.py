"""Cached demonstrations, training-only normalization and fixed validation."""
import hashlib
import os
import pickle
import re
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DEFAULT_OBS_KEYS = ['qpos', 'qvel', 'leaf_pose', 'vein_points', 'current_target',
                    'next_targets', 'progress', 'phase', 'force']
SUPPORTED_OBS_KEYS = DEFAULT_OBS_KEYS + ['contact_force']
TASK_OBS_KEYS = ['leaf_pose', 'vein_points', 'current_target', 'next_targets', 'progress', 'phase']
METADATA_KEYS = [
    'collector_version', 'controller', 'action_space', 'mujoco_timestep',
    'record_every', 'dt', 'steps', 'next_target_horizon', 'lock_leaf',
    'contact_timeconst', 'solver_cone', 'solver_iterations', 'solver_tolerance',
    'press_clearance', 'knife_contact_offset', 'leaf_xy_noise', 'leaf_yaw_noise_deg',
    'vein_y_noise', 'vein_z_noise', 'min_press_contact', 'min_knife_contact',
    'max_press_force', 'success_max_trace_error', 'success_max_leaf_drift',
    'success_min_coverage',
]


def find_episode_files(dataset_dir, only_success=True):
    files = []
    for name in os.listdir(dataset_dir):
        match = re.fullmatch(r'episode_(\d+)\.hdf5', name)
        if match is None:
            continue
        path = os.path.join(dataset_dir, name)
        with h5py.File(path, 'r') as root:
            if only_success and not bool(root.attrs.get('success', False)):
                continue
        files.append((int(match.group(1)), path))
    return sorted(files)


def flatten_obs_value(name, value):
    value = np.asarray(value, dtype=np.float32)
    return (value / 3.0 if name == 'phase' else value).reshape(-1)


def make_obs_vector(root, timestep, obs_keys):
    return np.concatenate([flatten_obs_value(k, root['observations/' + k][timestep]) for k in obs_keys])


def read_episode(path, obs_keys):
    with h5py.File(path, 'r') as root:
        actions = root['action'][()].astype(np.float32)
        if actions.ndim != 2 or actions.shape[1] != 12 or len(actions) == 0:
            raise ValueError('{}: expected nonempty (T, 12) actions'.format(path))
        parts, shapes = [], {}
        for key in obs_keys:
            values = root['observations/' + key][()].astype(np.float32)
            if len(values) != len(actions):
                raise ValueError('{}: observation/action lengths differ'.format(path))
            shapes[key] = list(values.shape[1:])
            if key == 'phase':
                values = values / 3.0
            parts.append(values.reshape(len(actions), -1))
        obs = np.concatenate(parts, axis=1)
        if not np.isfinite(obs).all() or not np.isfinite(actions).all():
            raise ValueError('{}: nonfinite observations/actions'.format(path))
        metadata = {}
        for key in METADATA_KEYS:
            if key not in root.attrs:
                raise ValueError('{}: missing {}; use current collector data'.format(path, key))
            value = root.attrs[key]
            metadata[key] = value.item() if isinstance(value, np.generic) else value
        # The collector restores this joint to its exact home angle before t=0,
        # but does not store the CLI setting as an attribute.
        metadata['press_wrist3_offset'] = float(root['observations/qpos'][0, 5])
        if metadata['collector_version'] != 2 or metadata['controller'] != 'position_servo_bias_and_velocity_feedforward_in_action':
            raise ValueError('{}: unsupported controller/version'.format(path))
        if metadata['action_space'] != 'joint_position' or metadata['lock_leaf']:
            raise ValueError('{}: require position commands and a free leaf'.format(path))
        if metadata['steps'] <= 5600 or metadata['record_every'] <= 0:
            raise ValueError('{}: invalid episode schedule'.format(path))
        if len(actions) != int(np.ceil(metadata['steps'] / metadata['record_every'])):
            raise ValueError('{}: record count does not match schedule'.format(path))
        if not np.isclose(metadata['dt'], metadata['mujoco_timestep'] * metadata['record_every']):
            raise ValueError('{}: inconsistent action timestep'.format(path))
        if metadata['vein_y_noise'] != 0 or metadata['vein_z_noise'] != 0:
            raise ValueError('{}: labels must follow physical vein sites'.format(path))
        expected_shapes = dict(qpos=[12], qvel=[12], leaf_pose=[7], vein_points=[9, 3],
                               current_target=[3], next_targets=[metadata['next_target_horizon'], 3],
                               progress=[1], phase=[1], force=[6], contact_force=[2])
        if any(shapes[key] != expected_shapes[key] for key in obs_keys):
            raise ValueError('{}: observation feature shapes do not match the inference contract'.format(path))
    return {'obs': obs, 'actions': actions, 'obs_shapes': shapes, 'metadata': metadata}


def get_obs_dim(dataset_dir, obs_keys, only_success=True):
    files = find_episode_files(dataset_dir, only_success)
    if not files:
        raise RuntimeError('No usable episode files in ' + str(dataset_dir))
    return read_episode(files[0][1], obs_keys)['obs'].shape[1]


def compute_norm_stats(dataset_dir, obs_keys, only_success=True, episode_files=None, episodes=None):
    files = find_episode_files(dataset_dir, only_success) if episode_files is None else episode_files
    if not files:
        raise RuntimeError('No episodes for normalization')
    if episodes is None:
        episodes = [read_episode(path, obs_keys) for _, path in files]
    obs = np.concatenate([e['obs'] for e in episodes]).astype(np.float64)
    actions = np.concatenate([e['actions'] for e in episodes]).astype(np.float64)
    return {
        'obs_mean': obs.mean(0).astype(np.float32),
        'obs_std': np.maximum(obs.std(0), 1e-2).astype(np.float32),
        'action_mean': actions.mean(0).astype(np.float32),
        'action_std': np.maximum(actions.std(0), 1e-2).astype(np.float32),
        'obs_keys': list(obs_keys), 'obs_dim': obs.shape[1], 'action_dim': actions.shape[1],
        'obs_shapes': episodes[0]['obs_shapes'],
    }


class TobaccoLeafDataset(Dataset):
    def __init__(self, episode_files, obs_keys, norm_stats, chunk_size,
                 samples_per_episode=32, validation=False, val_stride=10, seed=1, episodes=None):
        self.episode_files = list(episode_files)
        self.obs_keys = list(obs_keys)
        self.norm_stats = norm_stats
        self.chunk_size = int(chunk_size)
        self.samples_per_episode = int(samples_per_episode)
        self.validation, self.seed, self.epoch = validation, int(seed), 0
        if not self.episode_files or min(self.chunk_size, self.samples_per_episode, val_stride) <= 0:
            raise ValueError('Dataset split and sampling sizes must be nonempty/positive')
        self.episodes = episodes if episodes is not None else [read_episode(p, obs_keys) for _, p in self.episode_files]
        self.fixed_samples = []
        if validation:
            for i, episode in enumerate(self.episodes):
                starts = set(range(0, len(episode['actions']), val_stride))
                starts.add(len(episode['actions']) - 1)
                if 'phase' in self.obs_keys:
                    offset = int(sum(np.prod(norm_stats['obs_shapes'][k]) for k in self.obs_keys[:self.obs_keys.index('phase')]))
                    starts.update((np.flatnonzero(np.diff(episode['obs'][:, offset])) + 1).tolist())
                self.fixed_samples.extend((i, t) for t in sorted(starts))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.fixed_samples) if self.validation else len(self.episodes) * self.samples_per_episode

    def __getitem__(self, index):
        if self.validation:
            episode_idx, start = self.fixed_samples[index]
        else:
            episode_idx, sample_idx = divmod(index, self.samples_per_episode)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            length = len(self.episodes[episode_idx]['actions'])
            start = min(length - 1, int((sample_idx + rng.random()) * length / self.samples_per_episode))
        episode = self.episodes[episode_idx]
        obs = (episode['obs'][start] - self.norm_stats['obs_mean']) / self.norm_stats['obs_std']
        actions = episode['actions'][start:start + self.chunk_size]
        padded = np.zeros((self.chunk_size, actions.shape[1]), dtype=np.float32)
        padded[:len(actions)] = (actions - self.norm_stats['action_mean']) / self.norm_stats['action_std']
        return torch.from_numpy(obs), torch.from_numpy(padded), torch.from_numpy(np.arange(self.chunk_size) >= len(actions))


def make_dataloaders(dataset_dir, batch_size_train, batch_size_val, chunk_size,
                     obs_keys=None, val_ratio=0.2, only_success=True, seed=1,
                     samples_per_episode=32, val_stride=10):
    obs_keys = list(DEFAULT_OBS_KEYS if obs_keys is None else obs_keys)
    if not obs_keys or len(set(obs_keys)) != len(obs_keys) or any(k not in SUPPORTED_OBS_KEYS for k in obs_keys):
        raise ValueError('Observation keys must be unique supported keys: ' + str(SUPPORTED_OBS_KEYS))
    if not 0 < val_ratio < 1:
        raise ValueError('val_ratio must be between 0 and 1')
    files = find_episode_files(dataset_dir, only_success)
    if len(files) < 2:
        raise RuntimeError('Need at least 2 usable episodes; found {}'.format(len(files)))
    episodes = [read_episode(path, obs_keys) for _, path in files]
    for item, (_, path) in zip(episodes, files):
        if item['metadata'] != episodes[0]['metadata'] or item['obs_shapes'] != episodes[0]['obs_shapes']:
            raise ValueError('{}: inconsistent physics, schedule or observation schema'.format(path))
    order = np.random.default_rng(seed).permutation(len(files))
    val_count = min(len(files) - 1, max(1, int(round(len(files) * val_ratio))))
    train_idx, val_idx = order[val_count:], order[:val_count]
    train_files, val_files = [files[i] for i in train_idx], [files[i] for i in val_idx]
    train_eps, val_eps = [episodes[i] for i in train_idx], [episodes[i] for i in val_idx]
    stats = compute_norm_stats(dataset_dir, obs_keys, episode_files=train_files, episodes=train_eps)
    stats['dataset_metadata'] = episodes[0]['metadata']
    stats['train_episode_ids'], stats['val_episode_ids'] = [i for i, _ in train_files], [i for i, _ in val_files]
    stats['episode_sha256'] = {}
    for episode_id, path in files:
        with open(path, 'rb') as stream:
            stats['episode_sha256'][str(episode_id)] = hashlib.sha256(stream.read()).hexdigest()
    train = TobaccoLeafDataset(train_files, obs_keys, stats, chunk_size, samples_per_episode, seed=seed, episodes=train_eps)
    val = TobaccoLeafDataset(val_files, obs_keys, stats, chunk_size, validation=True, val_stride=val_stride, episodes=val_eps)
    train_loader = DataLoader(train, batch_size=batch_size_train, shuffle=True, num_workers=0,
                              pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val, batch_size=batch_size_val, shuffle=False, num_workers=0,
                            pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(seed + 1))
    return train_loader, val_loader, stats


def save_norm_stats(norm_stats, path):
    with open(path, 'wb') as stream:
        pickle.dump(norm_stats, stream)


def load_norm_stats(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)
