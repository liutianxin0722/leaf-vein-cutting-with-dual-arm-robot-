"""Train no-image ACT with reproducible validation of the deployment path."""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .dataset import DEFAULT_OBS_KEYS, TASK_OBS_KEYS, make_dataloaders, save_norm_stats
from .policy import TobaccoACTPolicy


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(policy, loader, optimizer, device, train):
    policy.train(train)
    totals, denominators = {}, {}
    for obs, actions, is_pad in loader:
        obs, actions, is_pad = obs.to(device), actions.to(device), is_pad.to(device)
        with torch.set_grad_enabled(train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            output = policy(obs, actions, is_pad)
            if not all(torch.isfinite(value).all() for value in output.values()):
                raise RuntimeError('Nonfinite loss; inspect data/model before continuing')
            if train:
                output['loss'].backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        for key, value in output.items():
            weight = (~is_pad).sum().item() if key in ('l1', 'prior_l1') else len(obs)
            totals[key] = totals.get(key, 0.0) + value.detach().item() * weight
            denominators[key] = denominators.get(key, 0) + weight
    result = {k: totals[k] / denominators[k] for k in totals}
    result['loss'] = result['l1'] + policy.kl_weight * result['kl'] + policy.prior_loss_weight * result['prior_l1']
    return result


def save_training_curves(train_history, val_history, ckpt_dir):
    for key in train_history[0]:
        plt.figure()
        plt.plot([m[key] for m in train_history], label='train')
        plt.plot([m[key] for m in val_history], label='val')
        plt.xlabel('epoch')
        plt.ylabel(key)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(ckpt_dir, 'train_val_{}.png'.format(key)))
        plt.close()


def parse_obs_keys(text):
    presets = {'default': DEFAULT_OBS_KEYS, 'task': TASK_OBS_KEYS}
    if text.strip().lower() in presets:
        return list(presets[text.strip().lower()])
    return [k.strip() for k in text.split(',') if k.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--ckpt_dir', required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--chunk_size', type=int, default=50)
    parser.add_argument('--kl_weight', type=float, default=1.0)
    parser.add_argument('--prior_loss_weight', type=float, default=1.0)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--dim_feedforward', type=int, default=512)
    parser.add_argument('--enc_layers', type=int, default=2)
    parser.add_argument('--dec_layers', type=int, default=3)
    parser.add_argument('--nheads', type=int, default=8)
    parser.add_argument('--latent_dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--samples_per_episode', type=int, default=32)
    parser.add_argument('--val_stride', type=int, default=10)
    parser.add_argument('--obs_keys', default='default')
    parser.add_argument('--include_failed', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cpu_threads', type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if min(args.num_epochs, args.batch_size, args.chunk_size, args.samples_per_episode, args.val_stride, args.cpu_threads) <= 0:
        parser.error('Epochs, batch/chunk/sample sizes, stride and CPU threads must be positive')
    if args.lr <= 0 or args.kl_weight < 0 or args.prior_loss_weight < 0:
        parser.error('Require positive lr and nonnegative loss weights')
    if min(args.hidden_dim, args.nheads, args.enc_layers, args.dec_layers,
           args.dim_feedforward, args.latent_dim) <= 0:
        parser.error('Model dimensions and layer counts must be positive')
    if args.hidden_dim % args.nheads or args.hidden_dim % 2:
        parser.error('hidden_dim must be even and divisible by nheads')
    if os.path.exists(os.path.join(args.ckpt_dir, 'config.json')):
        parser.error('Checkpoint directory already contains a run; choose a new --ckpt_dir')
    torch.set_num_threads(args.cpu_threads)
    set_seed(args.seed)
    obs_keys = parse_obs_keys(args.obs_keys)
    train_loader, val_loader, stats = make_dataloaders(
        args.dataset_dir, args.batch_size, args.batch_size, args.chunk_size, obs_keys,
        args.val_ratio, not args.include_failed, args.seed, args.samples_per_episode, args.val_stride)
    policy_config = {key: getattr(args, key) for key in (
        'kl_weight', 'prior_loss_weight', 'hidden_dim', 'dim_feedforward',
        'enc_layers', 'dec_layers', 'nheads', 'latent_dim', 'dropout')}
    policy_config.update(obs_dim=stats['obs_dim'], action_dim=stats['action_dim'],
                         num_queries=args.chunk_size, obs_keys=obs_keys)
    config = dict(vars(args), format_version=2, policy_config=policy_config,
                  dataset_metadata=stats['dataset_metadata'], obs_shapes=stats['obs_shapes'],
                  train_episode_ids=stats['train_episode_ids'], val_episode_ids=stats['val_episode_ids'],
                  episode_sha256=stats['episode_sha256'], checkpoint_metric='prior_l1 + first_l1')
    device = torch.device(args.device)
    policy = TobaccoACTPolicy(policy_config).to(device)
    optimizer = policy.configure_optimizers(args.lr)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    save_norm_stats(stats, os.path.join(args.ckpt_dir, 'dataset_stats.pkl'))
    with open(os.path.join(args.ckpt_dir, 'config.json'), 'w') as stream:
        json.dump(config, stream, indent=2)
    print('Episodes train/val: {}/{}; samples per epoch: {}/{}; optimizer steps per epoch: {}'.format(
        len(train_loader.dataset.episodes), len(val_loader.dataset.episodes),
        len(train_loader.dataset), len(val_loader.dataset), len(train_loader)))
    print('Obs/action: {}/{}; action dt: {}; parameters: {}; device: {}'.format(
        stats['obs_dim'], stats['action_dim'], stats['dataset_metadata']['dt'],
        sum(p.numel() for p in policy.parameters()), device))
    best_score, best_epoch = float('inf'), -1
    train_history, val_history = [], []
    for epoch in tqdm(range(args.num_epochs)):
        train_loader.dataset.set_epoch(epoch)
        train_metrics = run_epoch(policy, train_loader, optimizer, device, True)
        val_metrics = run_epoch(policy, val_loader, optimizer, device, False)
        train_history.append(train_metrics)
        val_history.append(val_metrics)
        score = val_metrics['prior_l1'] + val_metrics['first_l1']
        if score < best_score:
            best_score, best_epoch = score, epoch
            torch.save(policy.state_dict(), os.path.join(args.ckpt_dir, 'policy_best.ckpt'))
        if epoch % 10 == 0 or epoch == args.num_epochs - 1:
            print('epoch {} train={:.5f} | val prior={:.5f} first={:.5f} posterior={:.5f} KL={:.5f}'.format(
                epoch, train_metrics['loss'], val_metrics['prior_l1'], val_metrics['first_l1'], val_metrics['l1'], val_metrics['kl']))
        torch.save(policy.state_dict(), os.path.join(args.ckpt_dir, 'policy_last.ckpt'))
        with open(os.path.join(args.ckpt_dir, 'history.json'), 'w') as stream:
            json.dump(dict(train=train_history, val=val_history, best_epoch=best_epoch,
                           best_score=best_score, optimizer_steps=(epoch + 1) * len(train_loader)), stream, indent=2)
    save_training_curves(train_history, val_history, args.ckpt_dir)
    print('Best deployment validation score {:.6f} at epoch {}'.format(best_score, best_epoch))


if __name__ == '__main__':
    main()
