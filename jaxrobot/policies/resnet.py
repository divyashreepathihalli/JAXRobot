"""ResNet-18/34 vision backbone in Flax NNX (NHWC), with frozen batch norm.

ACT uses a ResNet-18 trunk with frozen batch norm: batch-norm statistics and
affine terms stay fixed and only conv weights train. ``load_torchvision_weights``
loads ImageNet weights from a torchvision ``state_dict`` (as numpy arrays).
"""

from __future__ import annotations

from typing import Mapping

import jax.numpy as jnp
import numpy as np
from flax import nnx


class Frozen(nnx.Variable):
    """A non-trainable variable: saved in checkpoints, skipped by the optimizer."""


class FrozenBatchNorm(nnx.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        self.scale = Frozen(jnp.ones(num_features))
        self.bias = Frozen(jnp.zeros(num_features))
        self.mean = Frozen(jnp.zeros(num_features))
        self.var = Frozen(jnp.ones(num_features))
        self.eps = eps

    def __call__(self, x):
        scale = self.scale[...] * jnp.reciprocal(jnp.sqrt(self.var[...] + self.eps))
        return x * scale + (self.bias[...] - self.mean[...] * scale)


def _conv(cin, cout, k, stride, rngs, dilation=1):
    pad = dilation * (k // 2)
    return nnx.Conv(
        cin, cout, (k, k), strides=(stride, stride), padding=((pad, pad), (pad, pad)),
        kernel_dilation=(dilation, dilation), use_bias=False, rngs=rngs,
    )


class BasicBlock(nnx.Module):
    def __init__(self, cin: int, cout: int, stride: int, rngs: nnx.Rngs, dilation: int = 1):
        self.conv1 = _conv(cin, cout, 3, stride, rngs, dilation)
        self.bn1 = FrozenBatchNorm(cout)
        self.conv2 = _conv(cout, cout, 3, 1, rngs, dilation)
        self.bn2 = FrozenBatchNorm(cout)
        if stride != 1 or cin != cout:
            self.down_conv = _conv(cin, cout, 1, stride, rngs)
            self.down_bn = FrozenBatchNorm(cout)
        else:
            self.down_conv = None
            self.down_bn = None

    def __call__(self, x):
        y = nnx.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.down_conv is not None:
            x = self.down_bn(self.down_conv(x))
        return nnx.relu(x + y)


_LAYERS = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}


class ResNet(nnx.Module):
    """ResNet trunk returning the final feature map ``(B, H/32, W/32, 512)``."""

    out_channels = 512

    def __init__(self, name: str = "resnet18", *, rngs: nnx.Rngs, replace_final_stride_with_dilation: bool = False):
        if name not in _LAYERS:
            raise ValueError(f"unsupported backbone {name!r}; choose from {list(_LAYERS)}")
        self.conv1 = nnx.Conv(3, 64, (7, 7), strides=(2, 2), padding=((3, 3), (3, 3)), use_bias=False, rngs=rngs)
        self.bn1 = FrozenBatchNorm(64)
        layers = []
        cin = 64
        for i, (n, cout) in enumerate(zip(_LAYERS[name], (64, 128, 256, 512))):
            stride = 1 if i == 0 else 2
            dilation = 1
            if i == 3 and replace_final_stride_with_dilation:
                stride, dilation = 1, 2
            blocks = []
            for j in range(n):
                blocks.append(BasicBlock(cin, cout, stride if j == 0 else 1, rngs, dilation))
                cin = cout
            layers.append(nnx.List(blocks))
        self.layers = nnx.List(layers)

    def __call__(self, x):
        x = nnx.relu(self.bn1(self.conv1(x)))
        x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-jnp.inf)
        x = nnx.max_pool(x, (3, 3), strides=(2, 2))
        for blocks in self.layers:
            for block in blocks:
                x = block(x)
        return x


def load_torchvision_weights(model: ResNet, state_dict: Mapping[str, np.ndarray]) -> None:
    """Copies a torchvision ResNet ``state_dict`` (numpy values) into ``model``.

    Example::

        import torchvision
        sd = torchvision.models.resnet18(weights="IMAGENET1K_V1").state_dict()
        load_torchvision_weights(backbone, {k: v.numpy() for k, v in sd.items()})
    """

    def conv(dst: nnx.Conv, key: str):
        w = np.asarray(state_dict[key])  # (out, in, kh, kw) -> (kh, kw, in, out)
        dst.kernel[...] = jnp.asarray(w.transpose(2, 3, 1, 0))

    def bn(dst: FrozenBatchNorm, prefix: str):
        dst.scale[...] = jnp.asarray(state_dict[f"{prefix}.weight"])
        dst.bias[...] = jnp.asarray(state_dict[f"{prefix}.bias"])
        dst.mean[...] = jnp.asarray(state_dict[f"{prefix}.running_mean"])
        dst.var[...] = jnp.asarray(state_dict[f"{prefix}.running_var"])

    conv(model.conv1, "conv1.weight")
    bn(model.bn1, "bn1")
    for li, blocks in enumerate(model.layers):
        for bi, block in enumerate(blocks):
            p = f"layer{li + 1}.{bi}"
            conv(block.conv1, f"{p}.conv1.weight")
            bn(block.bn1, f"{p}.bn1")
            conv(block.conv2, f"{p}.conv2.weight")
            bn(block.bn2, f"{p}.bn2")
            if block.down_conv is not None:
                conv(block.down_conv, f"{p}.downsample.0.weight")
                bn(block.down_bn, f"{p}.downsample.1")
