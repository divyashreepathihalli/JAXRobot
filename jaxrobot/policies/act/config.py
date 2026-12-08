"""ACT configuration. Defaults follow the ACT paper (Zhao et al., 2023)."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class ACTConfig:
    # Inputs / outputs. Shapes exclude the batch axis; images are (H, W, C).
    state_key: str | None = "observation.state"
    state_dim: int = 14
    env_state_key: str | None = None
    env_state_dim: int = 0
    camera_keys: tuple[str, ...] = ("observation.images.top",)
    action_key: str = "action"
    action_dim: int = 14
    # Camera frames are resized to this (height, width) before the policy sees
    # them, in training data and at run time. None keeps the native size.
    image_size: tuple[int, int] | None = None

    # Action chunking.
    chunk_size: int = 100
    n_action_steps: int = 100

    # Vision backbone.
    vision_backbone: str = "resnet18"
    replace_final_stride_with_dilation: bool = False

    # Transformer.
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # One decoder layer is enough in practice and keeps inference cheap.
    n_decoder_layers: int = 1

    # CVAE.
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4
    kl_weight: float = 10.0

    # Training.
    dropout: float = 0.1
    optimizer_lr: float = 1e-5
    optimizer_lr_backbone: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    grad_clip_norm: float = 10.0

    # Normalization: feature -> "mean_std" | "min_max" | "identity".
    normalization: dict[str, str] = field(
        default_factory=lambda: {"visual": "mean_std", "state": "mean_std", "action": "mean_std"}
    )

    def __post_init__(self):
        self.camera_keys = tuple(self.camera_keys)
        if self.image_size is not None:
            self.image_size = tuple(self.image_size)
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps must be <= chunk_size")
        if not (self.camera_keys or self.env_state_key or self.state_key):
            raise ValueError("ACT needs at least one input: a camera, robot state or environment state")

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ACTConfig":
        return cls(**json.loads(text))

    @classmethod
    def from_dataset(cls, dataset, **overrides) -> "ACTConfig":
        """Fills input/output shapes from a ``RobotDataset``'s features."""
        f = dataset.features
        kw = dict(
            state_key="observation.state" if "observation.state" in f else None,
            state_dim=f["observation.state"].shape[0] if "observation.state" in f else 0,
            env_state_key="observation.environment_state" if "observation.environment_state" in f else None,
            env_state_dim=(
                f["observation.environment_state"].shape[0] if "observation.environment_state" in f else 0
            ),
            camera_keys=tuple(dataset.camera_keys),
            action_dim=f["action"].shape[0],
            image_size=getattr(dataset, "image_size", None),
        )
        kw.update(overrides)
        return cls(**kw)
