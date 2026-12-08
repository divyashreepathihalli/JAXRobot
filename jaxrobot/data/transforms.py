"""Image transforms shared by training data and live observations.

Use the same function on both sides so a policy sees identical inputs in
training and at run time.
"""

from __future__ import annotations

import numpy as np


def resize_image(img: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    """Resizes ``(..., H, W, C)`` images to ``size = (height, width)``.

    Integer downscale factors use exact block averaging (fast, no extra
    dependency); anything else uses Pillow's bilinear filter. The dtype is kept.
    """
    if size is None:
        return img
    img = np.asarray(img)
    h, w = img.shape[-3:-1]
    th, tw = size
    if (h, w) == (th, tw):
        return img
    if h % th == 0 and w % tw == 0:
        fh, fw = h // th, w // tw
        x = img.reshape(img.shape[:-3] + (th, fh, tw, fw, img.shape[-1])).astype(np.float32)
        x = x.mean(axis=(-4, -2))
        return np.round(x).astype(img.dtype) if img.dtype == np.uint8 else x.astype(img.dtype)
    from PIL import Image

    flat = img.reshape((-1, h, w, img.shape[-1]))
    out = []
    for im in flat:
        if im.dtype == np.uint8:
            out.append(np.asarray(Image.fromarray(im).resize((tw, th), Image.BILINEAR)))
        else:
            chans = [np.asarray(Image.fromarray(im[..., c].astype(np.float32), mode="F").resize((tw, th), Image.BILINEAR))
                     for c in range(im.shape[-1])]
            out.append(np.stack(chans, -1).astype(im.dtype))
    return np.stack(out).reshape(img.shape[:-3] + (th, tw, img.shape[-1]))
