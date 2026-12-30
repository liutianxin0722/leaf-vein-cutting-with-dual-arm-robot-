import torch
from torch import nn
import torch.nn.functional as F

from .model import TobaccoACTModel


def kl_divergence(mu, logvar):
    if mu is None or logvar is None:
        return torch.tensor(0.0, device="cpu")
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()


class TobaccoACTPolicy(nn.Module):
    """无图像 ACT 策略封装。

    输入:
        config: 训练配置字典，至少包含 obs_dim、action_dim、num_queries。
            obs_dim 是拼接后的结构化观测维度；
            action_dim 是双臂关节位置命令维度，这里为 12；
            num_queries 对应 ACT 的 chunk_size，即一次预测多少个未来动作。

    作用:
        这一层负责把 TobaccoACTModel 的输出包装成训练所需的 loss 字典。
        训练时输入 obs + 未来 action chunk，模型按 CVAE/ACT 方式重建动作；
        推理时只输入 obs，模型直接输出未来 action chunk。
    """

    def __init__(self, config):
        super().__init__()
        # KL 权重控制 CVAE latent 分布约束强度；值越大，latent 越接近标准正态先验。
        self.kl_weight = float(config.get("kl_weight", 10.0))
        self.prior_loss_weight = float(config.get("prior_loss_weight", 1.0))
        # TobaccoACTModel 是真正的 Transformer/CVAE 主体，Policy 只做 loss 和优化器封装。
        self.model = TobaccoACTModel(
            obs_dim=config["obs_dim"],
            action_dim=config["action_dim"],
            num_queries=config["num_queries"],
            hidden_dim=config.get("hidden_dim", 256),
            dim_feedforward=config.get("dim_feedforward", 1024),
            enc_layers=config.get("enc_layers", 4),
            dec_layers=config.get("dec_layers", 6),
            nheads=config.get("nheads", 8),
            latent_dim=config.get("latent_dim", 32),
            dropout=config.get("dropout", 0.1),
        )

    def configure_optimizers(self, lr, weight_decay=1e-4):
        """创建训练优化器。

        输入:
            lr: 学习率。
            weight_decay: AdamW 权重衰减，用于轻微正则化网络参数。

        返回:
            torch.optim.AdamW 优化器。
        """
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(self, obs, actions=None, is_pad=None):
        """前向计算。

        输入:
            obs: (B, obs_dim)，已归一化的结构化观测。
            actions: 训练时为 (B, chunk_size, action_dim)，已归一化的专家动作；
                推理时为 None。
            is_pad: (B, chunk_size)，True 表示该时间步是补零 padding，不参与动作重建 loss。

        返回:
            推理时: pred_actions，形状为 (B, chunk_size, action_dim)，仍处在归一化动作空间。
            训练时: 包含 loss、l1、kl 的字典。
        """
        if actions is not None and is_pad is None:
            is_pad = torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
        pred_actions, mu, logvar = self.model(obs, actions, is_pad)

        # 推理阶段没有专家动作，直接返回模型预测的未来动作 chunk。
        if actions is None:
            return pred_actions

        # 训练阶段只在非 padding 的未来动作上计算重建误差。
        loss_mask = (~is_pad).unsqueeze(-1).float()
        l1 = F.l1_loss(pred_actions, actions, reduction="none")
        l1 = (l1 * loss_mask).sum() / (loss_mask.sum() * actions.shape[-1]).clamp(min=1.0)

        # KL 项约束 encoder 得到的 latent 分布，便于推理时使用零 latent/先验 latent。
        kl = kl_divergence(mu, logvar).to(obs.device)
        # Explicitly supervise the same z=0 path used by the controller.
        latent = obs.new_zeros((obs.shape[0], self.model.latent_dim))
        prior_actions = self.model.decode(obs, latent)
        prior_l1 = ((prior_actions - actions).abs() * loss_mask).sum() / (
            loss_mask.sum() * actions.shape[-1]).clamp(min=1.0)
        first_l1 = (prior_actions[:, 0] - actions[:, 0]).abs().mean()
        loss = l1 + self.kl_weight * kl + self.prior_loss_weight * prior_l1
        return {
            "loss": loss,
            "l1": l1,
            "kl": kl,
            "prior_l1": prior_l1,
            "first_l1": first_l1,
        }
