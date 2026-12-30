import torch
from torch import nn

from .position_encoding import get_sinusoid_encoding_table


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class TobaccoACTModel(nn.Module):
    """No-image ACT-style conditional VAE with a Transformer decoder.

    During training, the encoder sees the future action chunk and produces a
    latent skill variable. The decoder receives the structured observation and
    latent variable, then predicts a future action chunk.
    """

    def __init__(
        self,
        obs_dim,
        action_dim,
        num_queries,
        hidden_dim=256,
        dim_feedforward=1024,
        enc_layers=4,
        dec_layers=6,
        nheads=8,
        latent_dim=32,
        dropout=0.1,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_queries = int(num_queries)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)

        self.obs_proj = nn.Linear(obs_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.encoder_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.register_buffer(
            "encoder_pos",
            get_sinusoid_encoding_table(num_queries + 2, hidden_dim),
            persistent=False,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=enc_layers)
        self.latent_head = nn.Linear(hidden_dim, latent_dim * 2)

        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.memory_type = nn.Parameter(torch.randn(1, 2, hidden_dim) * 0.02)
        self.query_embed = nn.Parameter(torch.randn(1, num_queries, hidden_dim) * 0.02)
        self.register_buffer(
            "query_pos",
            get_sinusoid_encoding_table(num_queries, hidden_dim),
            persistent=False,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)
        self.action_head = nn.Linear(hidden_dim, action_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.encoder_cls, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, obs, actions, is_pad=None):
        batch_size = obs.shape[0]
        cls = self.encoder_cls.expand(batch_size, -1, -1)
        obs_token = self.obs_proj(obs).unsqueeze(1)
        action_tokens = self.action_proj(actions)
        tokens = torch.cat([cls, obs_token, action_tokens], dim=1)
        tokens = tokens + self.encoder_pos[:, : tokens.shape[1]]

        if is_pad is None:
            padding_mask = None
        else:
            prefix = torch.zeros((batch_size, 2), dtype=torch.bool, device=obs.device)
            padding_mask = torch.cat([prefix, is_pad], dim=1)

        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        latent_params = self.latent_head(encoded[:, 0])
        mu, logvar = torch.chunk(latent_params, 2, dim=-1)
        return mu, logvar

    def decode(self, obs, latent):
        batch_size = obs.shape[0]
        obs_token = self.obs_proj(obs).unsqueeze(1)
        latent_token = self.latent_proj(latent).unsqueeze(1)
        memory = torch.cat([obs_token, latent_token], dim=1) + self.memory_type
        queries = self.query_embed.expand(batch_size, -1, -1) + self.query_pos
        decoded = self.decoder(tgt=queries, memory=memory)
        return self.action_head(decoded)

    def forward(self, obs, actions=None, is_pad=None):
        if actions is not None:
            mu, logvar = self.encode(obs, actions, is_pad)
            latent = reparameterize(mu, logvar) if self.training else mu
        else:
            batch_size = obs.shape[0]
            mu = logvar = None
            latent = torch.zeros((batch_size, self.latent_dim), dtype=obs.dtype, device=obs.device)
        pred_actions = self.decode(obs, latent)
        return pred_actions, mu, logvar
