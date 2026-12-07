"""Action Chunking with Transformers (ACT) in Flax NNX.

From Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost
Hardware" (2023):

* A CVAE encoder reads ``[CLS, state, action chunk]`` and outputs a latent
  ``z`` (only during training; at inference ``z = 0``).
* A ResNet backbone turns each camera into a grid of tokens with 2D
  sinusoidal positions.
* A transformer encoder mixes ``[z, state, image tokens]``; a decoder with
  ``chunk_size`` learned queries cross-attends to it and predicts the chunk.
* Loss: L1 on non-padded actions plus ``kl_weight`` times the KL term.
"""

from __future__ import annotations

import math
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrobot.policies.act.config import ACTConfig
from jaxrobot.policies.normalize import Normalizer
from jaxrobot.policies.resnet import Frozen, ResNet

Batch = Mapping[str, jax.Array]


def sinusoidal_1d(num_positions: int, dim: int) -> np.ndarray:
    """Standard transformer sinusoidal table, shape ``(num_positions, dim)``."""
    pos = np.arange(num_positions)[:, None]
    hid = np.arange(dim)[None, :]
    angle = pos / np.power(10000, 2 * (hid // 2) / dim)
    table = np.where(hid % 2 == 0, np.sin(angle), np.cos(angle))
    return table.astype(np.float32)


def sinusoidal_2d(height: int, width: int, dim: int, temperature: float = 10000.0) -> jax.Array:
    """DETR-style 2D position embedding, shape ``(height * width, dim)``."""
    half = dim // 2
    eps, scale = 1e-6, 2 * math.pi
    y = jnp.arange(1, height + 1, dtype=jnp.float32)[:, None].repeat(width, 1)
    x = jnp.arange(1, width + 1, dtype=jnp.float32)[None, :].repeat(height, 0)
    y = y / (height + eps) * scale
    x = x / (width + eps) * scale
    dim_t = temperature ** (2 * (jnp.arange(half) // 2) / half)
    px = x[..., None] / dim_t
    py = y[..., None] / dim_t
    px = jnp.stack([jnp.sin(px[..., 0::2]), jnp.cos(px[..., 1::2])], axis=-1).reshape(height, width, -1)
    py = jnp.stack([jnp.sin(py[..., 0::2]), jnp.cos(py[..., 1::2])], axis=-1).reshape(height, width, -1)
    return jnp.concatenate([py, px], axis=-1).reshape(height * width, dim)


def _activation(name: str):
    return {"relu": nnx.relu, "gelu": nnx.gelu, "glu": nnx.glu}[name]


class EncoderLayer(nnx.Module):
    def __init__(self, cfg: ACTConfig, rngs: nnx.Rngs):
        d = cfg.dim_model
        self.self_attn = nnx.MultiHeadAttention(
            cfg.n_heads, d, dropout_rate=cfg.dropout, broadcast_dropout=False, decode=False, deterministic=False, rngs=rngs
        )
        self.linear1 = nnx.Linear(d, cfg.dim_feedforward, rngs=rngs)
        self.linear2 = nnx.Linear(cfg.dim_feedforward, d, rngs=rngs)
        self.norm1 = nnx.LayerNorm(d, rngs=rngs)
        self.norm2 = nnx.LayerNorm(d, rngs=rngs)
        self.dropout = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.dropout1 = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.dropout2 = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.act = _activation(cfg.feedforward_activation)
        self.pre_norm = cfg.pre_norm

    def __call__(self, x, pos, mask=None):
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x + pos
        x = skip + self.dropout1(self.self_attn(q, k, x, mask=mask))
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(self.act(self.linear1(x))))
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x


class Encoder(nnx.Module):
    def __init__(self, cfg: ACTConfig, num_layers: int, rngs: nnx.Rngs):
        self.layers = nnx.List([EncoderLayer(cfg, rngs) for _ in range(num_layers)])
        self.norm = nnx.LayerNorm(cfg.dim_model, rngs=rngs) if cfg.pre_norm else None

    def __call__(self, x, pos, mask=None):
        for layer in self.layers:
            x = layer(x, pos, mask)
        return self.norm(x) if self.norm is not None else x


class DecoderLayer(nnx.Module):
    def __init__(self, cfg: ACTConfig, rngs: nnx.Rngs):
        d = cfg.dim_model
        mha = lambda: nnx.MultiHeadAttention(
            cfg.n_heads, d, dropout_rate=cfg.dropout, broadcast_dropout=False, decode=False, deterministic=False, rngs=rngs
        )
        self.self_attn = mha()
        self.cross_attn = mha()
        self.linear1 = nnx.Linear(d, cfg.dim_feedforward, rngs=rngs)
        self.linear2 = nnx.Linear(cfg.dim_feedforward, d, rngs=rngs)
        self.norm1 = nnx.LayerNorm(d, rngs=rngs)
        self.norm2 = nnx.LayerNorm(d, rngs=rngs)
        self.norm3 = nnx.LayerNorm(d, rngs=rngs)
        self.dropout = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.dropout1 = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.dropout2 = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.dropout3 = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.act = _activation(cfg.feedforward_activation)
        self.pre_norm = cfg.pre_norm

    def __call__(self, x, enc, query_pos, enc_pos):
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x + query_pos
        x = skip + self.dropout1(self.self_attn(q, k, x))
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.cross_attn(x + query_pos, enc + enc_pos, enc)
        x = skip + self.dropout2(x)
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = self.linear2(self.dropout(self.act(self.linear1(x))))
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x


class Decoder(nnx.Module):
    def __init__(self, cfg: ACTConfig, rngs: nnx.Rngs):
        self.layers = nnx.List([DecoderLayer(cfg, rngs) for _ in range(cfg.n_decoder_layers)])
        self.norm = nnx.LayerNorm(cfg.dim_model, rngs=rngs)

    def __call__(self, x, enc, query_pos, enc_pos):
        for layer in self.layers:
            x = layer(x, enc, query_pos, enc_pos)
        return self.norm(x)


class ACT(nnx.Module):
    """The ACT network on normalized inputs. See ``ACTPolicy`` for the full policy."""

    def __init__(self, cfg: ACTConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        d = cfg.dim_model
        self.rngs = rngs  # the "noise" stream samples the CVAE latent

        if cfg.use_vae:
            self.vae_cls = nnx.Embed(1, d, rngs=rngs)
            self.vae_state_proj = nnx.Linear(cfg.state_dim, d, rngs=rngs) if cfg.state_key else None
            self.vae_action_proj = nnx.Linear(cfg.action_dim, d, rngs=rngs)
            self.vae_encoder = Encoder(cfg, cfg.n_vae_encoder_layers, rngs)
            self.vae_latent_proj = nnx.Linear(d, 2 * cfg.latent_dim, rngs=rngs)
            n_vae = 1 + (1 if cfg.state_key else 0) + cfg.chunk_size
            self.vae_pos = Frozen(jnp.asarray(sinusoidal_1d(n_vae, d)))

        if cfg.camera_keys:
            self.backbone = ResNet(
                cfg.vision_backbone, rngs=rngs,
                replace_final_stride_with_dilation=cfg.replace_final_stride_with_dilation,
            )
            self.img_proj = nnx.Conv(ResNet.out_channels, d, (1, 1), rngs=rngs)
        self.latent_proj = nnx.Linear(cfg.latent_dim, d, rngs=rngs)
        self.state_proj = nnx.Linear(cfg.state_dim, d, rngs=rngs) if cfg.state_key else None
        self.env_state_proj = nnx.Linear(cfg.env_state_dim, d, rngs=rngs) if cfg.env_state_key else None
        n_1d = 1 + (1 if cfg.state_key else 0) + (1 if cfg.env_state_key else 0)
        self.enc_1d_pos = nnx.Embed(n_1d, d, rngs=rngs)
        self.encoder = Encoder(cfg, cfg.n_encoder_layers, rngs)
        self.decoder = Decoder(cfg, rngs)
        self.dec_pos = nnx.Embed(cfg.chunk_size, d, rngs=rngs)
        self.action_head = nnx.Linear(d, cfg.action_dim, rngs=rngs)

    def __call__(self, batch: Batch):
        """Returns ``(actions (B, chunk, A), (mu, log_sigma_x2) or None)``.

        The CVAE posterior is used when ``use_vae`` is on and the batch holds
        actions, i.e. during training. Otherwise the latent is zero.
        """
        cfg = self.cfg
        d = cfg.dim_model
        B = jax.tree.leaves(dict(batch))[0].shape[0]
        state = batch[cfg.state_key] if cfg.state_key else None

        latent_params = None
        if cfg.use_vae and cfg.action_key in batch:
            actions = batch[cfg.action_key]
            tokens = [jnp.broadcast_to(self.vae_cls.embedding[...][None], (B, 1, d))]
            if state is not None:
                tokens.append(self.vae_state_proj(state)[:, None])
            tokens.append(self.vae_action_proj(actions))
            x = jnp.concatenate(tokens, axis=1)
            n_prefix = x.shape[1] - cfg.chunk_size
            pad = batch.get(f"{cfg.action_key}_is_pad")
            if pad is None:
                pad = jnp.zeros((B, cfg.chunk_size), bool)
            key_pad = jnp.concatenate([jnp.zeros((B, n_prefix), bool), pad], axis=1)
            mask = (~key_pad)[:, None, None, :]
            out = self.vae_encoder(x, self.vae_pos[...][None], mask)[:, 0]
            latent_params = self.vae_latent_proj(out)
            mu = latent_params[:, : cfg.latent_dim]
            log_sigma_x2 = latent_params[:, cfg.latent_dim :]
            eps = jax.random.normal(self.rngs.noise(), mu.shape, mu.dtype)
            z = mu + jnp.exp(log_sigma_x2 / 2) * eps
            latent_params = (mu, log_sigma_x2)
        else:
            z = jnp.zeros((B, cfg.latent_dim), jnp.float32)

        tokens = [self.latent_proj(z)[:, None]]
        if state is not None:
            tokens.append(self.state_proj(state)[:, None])
        if cfg.env_state_key:
            tokens.append(self.env_state_proj(batch[cfg.env_state_key])[:, None])
        pos = [jnp.broadcast_to(self.enc_1d_pos.embedding[...][None], (B, len(tokens), d))]

        if cfg.camera_keys:
            imgs = jnp.stack([batch[k] for k in cfg.camera_keys], axis=1)  # (B, N, H, W, C)
            n_cam = imgs.shape[1]
            feats = self.img_proj(self.backbone(imgs.reshape((B * n_cam,) + imgs.shape[2:])))
            h, w = feats.shape[1:3]
            tokens.append(feats.reshape(B, n_cam * h * w, d))
            p2d = jnp.tile(sinusoidal_2d(h, w, d), (n_cam, 1)).astype(feats.dtype)
            pos.append(jnp.broadcast_to(p2d[None], (B, n_cam * h * w, d)))

        enc_in = jnp.concatenate(tokens, axis=1)
        enc_pos = jnp.concatenate(pos, axis=1)
        enc_out = self.encoder(enc_in, enc_pos)

        query_pos = self.dec_pos.embedding[...][None]
        dec_in = jnp.zeros((B, cfg.chunk_size, d), enc_out.dtype)
        dec_out = self.decoder(dec_in, enc_out, query_pos, enc_pos)
        return self.action_head(dec_out), latent_params


class ACTPolicy(nnx.Module):
    """ACT plus input/output normalization.

    ``compute_loss`` takes a raw batch from ``RobotDataset`` (with an action
    chunk from ``delta_timestamps``); ``predict_action_chunk`` takes a raw
    observation batch and returns unnormalized actions.
    """

    def __init__(
        self,
        cfg: ACTConfig,
        stats: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        shapes, modes = {}, {}
        if cfg.state_key:
            shapes[cfg.state_key], modes[cfg.state_key] = (cfg.state_dim,), cfg.normalization["state"]
        if cfg.env_state_key:
            shapes[cfg.env_state_key], modes[cfg.env_state_key] = (cfg.env_state_dim,), cfg.normalization["state"]
        for k in cfg.camera_keys:
            shapes[k], modes[k] = (3,), cfg.normalization["visual"]
        shapes[cfg.action_key], modes[cfg.action_key] = (cfg.action_dim,), cfg.normalization["action"]
        self.normalizer = Normalizer(shapes, modes, stats)
        self.model = ACT(cfg, rngs=rngs)

    @property
    def input_keys(self) -> tuple[str, ...]:
        cfg = self.cfg
        return tuple(k for k in (cfg.state_key, cfg.env_state_key, *cfg.camera_keys) if k)

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """Keys of a dataset item that ``compute_loss`` reads."""
        a = self.cfg.action_key
        return (*self.input_keys, a, f"{a}_is_pad")

    def _normalize_inputs(self, batch: Batch) -> dict:
        return {k: self.normalizer.normalize(k, jnp.asarray(batch[k], jnp.float32)) for k in self.input_keys}

    def compute_loss(self, batch: Batch):
        cfg = self.cfg
        inputs = self._normalize_inputs(batch)
        target = self.normalizer.normalize(cfg.action_key, jnp.asarray(batch[cfg.action_key], jnp.float32))
        inputs[cfg.action_key] = target
        pad_key = f"{cfg.action_key}_is_pad"
        pad = batch.get(pad_key)
        pad = jnp.zeros(target.shape[:2], bool) if pad is None else jnp.asarray(pad, bool)
        inputs[pad_key] = pad

        pred, latent = self.model(inputs)
        l1 = (jnp.abs(target - pred) * (~pad)[..., None]).mean()
        metrics = {"l1_loss": l1}
        loss = l1
        if latent is not None:
            mu, log_sigma_x2 = latent
            kld = (-0.5 * (1 + log_sigma_x2 - mu**2 - jnp.exp(log_sigma_x2))).sum(-1).mean()
            metrics["kld_loss"] = kld
            loss = l1 + cfg.kl_weight * kld
        metrics["loss"] = loss
        return loss, metrics

    def predict_action_chunk(self, batch: Batch) -> jax.Array:
        """Raw observations -> unnormalized actions ``(B, chunk_size, action_dim)``.

        Call ``policy.eval()`` first so dropout is off.
        """
        pred, _ = self.model(self._normalize_inputs(batch))
        return self.normalizer.unnormalize(self.cfg.action_key, pred)


def make_optimizer(policy: ACTPolicy, cfg: ACTConfig | None = None) -> nnx.Optimizer:
    """AdamW with a separate learning rate for the vision backbone, plus grad clipping."""
    cfg = cfg or policy.cfg

    def labels(params):
        def label(path, _):
            return "backbone" if any(getattr(k, "key", None) == "backbone" for k in path) else "rest"

        return jax.tree_util.tree_map_with_path(label, params)

    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.multi_transform(
            {
                "backbone": optax.adamw(cfg.optimizer_lr_backbone, weight_decay=cfg.optimizer_weight_decay),
                "rest": optax.adamw(cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay),
            },
            labels,
        ),
    )
    return nnx.Optimizer(policy, tx, wrt=nnx.Param)
