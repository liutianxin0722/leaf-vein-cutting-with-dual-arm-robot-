"""Regression checks for data isolation, deployment loss and physical replay."""
import argparse
from pathlib import Path
import unittest

import numpy as np
import torch

from act_tobacco_leaf.dataset import DEFAULT_OBS_KEYS, make_dataloaders, read_episode
from act_tobacco_leaf.policy import TobaccoACTPolicy
from act_tobacco_leaf.train import run_epoch

ROOT = Path(__file__).resolve().parents[1]


class InferenceMetricTests(unittest.TestCase):
    def test_point_to_ellipsoid_distance(self):
        import infer
        radii = np.array([0.20, 0.09, 0.001])
        self.assertEqual(infer.point_to_ellipsoid_distance([0, 0, 0], radii), 0.0)
        self.assertAlmostEqual(infer.point_to_ellipsoid_distance([0, 0, 0.006], radii), 0.005, places=8)
        self.assertAlmostEqual(infer.point_to_ellipsoid_distance([0.21, 0, 0], radii), 0.01, places=8)


class ACTRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.train, cls.val, cls.stats = make_dataloaders(
            str(ROOT / 'tobacco_leaf_dataset'), 8, 8, 20, samples_per_episode=4, val_stride=100)
        cls.config = dict(obs_dim=cls.stats['obs_dim'], action_dim=12, num_queries=20,
                          hidden_dim=32, dim_feedforward=64, enc_layers=1, dec_layers=1,
                          nheads=4, latent_dim=4, dropout=0.0, kl_weight=1.0)

    def test_normalization_uses_only_training_episodes(self):
        expected = np.concatenate([e['obs'] for e in self.train.dataset.episodes]).astype(np.float64).mean(0)
        np.testing.assert_allclose(self.stats['obs_mean'], expected, rtol=1e-6, atol=1e-6)
        self.assertFalse(set(self.stats['train_episode_ids']) & set(self.stats['val_episode_ids']))

    def test_sampling_validation_and_padding(self):
        ds = self.train.dataset
        ds.set_epoch(0)
        first = ds[0][0].clone()
        ds.set_epoch(1)
        self.assertFalse(torch.equal(first, ds[0][0]))
        val = self.val.dataset
        sample = val[len(val) - 1]
        self.assertTrue(torch.equal(sample[0], val[len(val) - 1][0]))
        self.assertEqual((~sample[2]).sum().item(), 1)
        self.assertTrue(torch.equal(sample[1][1:], torch.zeros_like(sample[1][1:])))
        episode = val.episodes[-1]
        expected = (episode['actions'][-1] - self.stats['action_mean']) / self.stats['action_std']
        np.testing.assert_allclose(sample[1][0], expected)

    def test_validation_matches_deployment_and_does_not_consume_rng(self):
        policy = TobaccoACTPolicy(self.config)
        rng_before = torch.random.get_rng_state().clone()
        first = run_epoch(policy, self.val, None, 'cpu', False)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        second = run_epoch(policy, self.val, None, 'cpu', False)
        self.assertEqual(first, second)

    def test_padding_cannot_change_loss_or_posterior(self):
        policy = TobaccoACTPolicy(self.config).eval()
        obs, actions, pad = self.val.dataset[len(self.val.dataset) - 1]
        obs, actions, pad = obs[None], actions[None], pad[None]
        changed = actions.clone()
        changed[pad] = 100.0
        with torch.no_grad():
            a = policy(obs, actions, pad)
            b = policy(obs, changed, pad)
        for key in a:
            torch.testing.assert_close(a[key], b[key])

    def test_coordinate_mean_and_prior_loss(self):
        policy = TobaccoACTPolicy(self.config)
        for p in policy.parameters():
            p.data.zero_()
        obs = torch.zeros(2, self.config['obs_dim'])
        actions = torch.ones(2, 20, 12)
        mask = torch.zeros(2, 20, dtype=torch.bool)
        out = policy(obs, actions, mask)
        self.assertAlmostEqual(out['l1'].item(), 1.0)
        self.assertAlmostEqual(out['prior_l1'].item(), 1.0)
        out['loss'].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None))

    def test_time_aggregation_and_contract(self):
        import infer
        action = infer.aggregate_predictions([(0, np.zeros(12)), (1, np.ones(12))], 1, 1.0)
        np.testing.assert_allclose(action, np.ones(12) / (1 + np.exp(-1)))
        args = argparse.Namespace(infer_every=1, agg_k=0.1, execute_chunk=1)
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'base_robot/scene.xml'))
        with self.assertRaisesRegex(ValueError, 'recorded action interval'):
            infer.resolve_episode_args(args, self.stats, model)

    def test_partial_rollout_keeps_task_clock_and_executes_chunk(self):
        import infer
        import mujoco
        class ConstantPolicy(torch.nn.Module):
            def forward(self, obs):
                home = np.array([0.15, -1.70, 1.80, -1.35, -1.57, np.pi / 2,
                                 0.20, -1.70, 1.80, -1.35, -1.57, 0.0], dtype=np.float32)
                action = (home - self_stats['action_mean']) / self_stats['action_std']
                return torch.from_numpy(np.tile(action, (1, 20, 1)))
        self_stats = self.stats
        args = argparse.Namespace(steps=40, agg_k=0.1, execute_chunk=2,
                                  temporal_agg=False, lock_leaf=False, print_every=0, device='cpu')
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'base_robot/scene.xml'))
        result = infer.run_episode(model, mujoco.MjData(model), ConstantPolicy(),
                                  dict(obs_keys=DEFAULT_OBS_KEYS, num_queries=20),
                                  self.stats, args, np.random.default_rng(0))
        self.assertEqual(result['inference_calls'], 2)
        self.assertIsNone(result['max_trace_error'])
        self.assertFalse(result['completed'])
        self.assertFalse(result['success'])


def replay_expert():
    """Replay recorded 50 Hz controls; no IK/scripted policy is used in rollout."""
    import infer
    import mujoco
    train, val, stats = make_dataloaders(str(ROOT / 'tobacco_leaf_dataset'), 8, 8, 50)
    episode = read_episode(str(ROOT / 'tobacco_leaf_dataset/episode_0.hdf5'), DEFAULT_OBS_KEYS)
    class RecordedPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.step = 0
            self.first_obs = None
        def forward(self, obs):
            if self.first_obs is None:
                self.first_obs = obs[0].cpu().numpy()
            indices = np.minimum(np.arange(self.step, self.step + 50), len(episode['actions']) - 1)
            actions = (episode['actions'][indices] - stats['action_mean']) / stats['action_std']
            self.step += 1
            return torch.from_numpy(actions)[None]
    policy = RecordedPolicy()
    args = argparse.Namespace(agg_k=0.1, execute_chunk=1, temporal_agg=False,
                              lock_leaf=False, print_every=0, device='cpu')
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'base_robot/scene.xml'))
    metrics = infer.run_episode(model, mujoco.MjData(model), policy,
                               dict(obs_keys=DEFAULT_OBS_KEYS, num_queries=50),
                               stats, args, np.random.default_rng(0))
    expected_obs = (episode['obs'][0] - stats['obs_mean']) / stats['obs_std']
    print('Initial observation max normalized difference:', np.max(np.abs(policy.first_obs - expected_obs)))
    print('Recorded command replay:', metrics)
    np.testing.assert_allclose(policy.first_obs, expected_obs, atol=1e-4, rtol=1e-4)
    assert metrics['completed'] and metrics['inference_calls'] == 650
    return metrics


if __name__ == '__main__':
    unittest.main()
