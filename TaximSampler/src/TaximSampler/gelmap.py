"""Utilities for generating synthetic gelmaps."""

from __future__ import annotations

import numpy as np


def create_gelmap(
    height: int,
    width: int,
    *,
    size: float = 1.0,
    falloff_power: float = 1.0,
    profile_blend: float = 0.0,
    min_value: float = 0.0,
    max_value: float = 1.0,
    invert: bool = False,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Create a centered oval gelmap fitted to the output image.

    The oval inherits its aspect ratio from ``width / height``. Its normalized
    radial distance is therefore the same at the horizontal and vertical image
    edges, avoiding directional or diagonal artifacts.

    Parameters
    ----------
    height, width:
        Output array size. These dimensions also define the oval's aspect ratio.
    size:
        Finite, non-negative oval size. At ``1``, the oval reaches ``min_value`` at
        the image boundaries. Smaller values reach ``min_value`` sooner and
        leave a wider constant border. Values above ``1`` extend the oval
        beyond the image while preserving its x/y falloff proportions. A value
        of ``0`` returns a map filled with ``min_value`` (or ``max_value`` when
        inverted).
    falloff_power:
        Controls how quickly values fall away from the center. Higher values
        produce a smaller high-value region; values below one broaden it.
    profile_blend:
        Blend between a linear radial profile (``0``) and a cosine radial
        profile (``1``). Increasing the blend makes the falloff more gradual.
    min_value, max_value:
        Value range of the returned map.
    invert:
        If true, make the center lowest and the outer area highest.
    dtype:
        Output dtype.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if not np.isfinite(size) or size < 0.0:
        raise ValueError("size must be finite and non-negative")
    if falloff_power <= 0.0:
        raise ValueError("falloff_power must be positive")
    if not 0.0 <= profile_blend <= 1.0:
        raise ValueError("profile_blend must be between 0.0 and 1.0")
    if max_value < min_value:
        raise ValueError("max_value must be greater than or equal to min_value")

    if size == 0.0:
        terminal_value = max_value if invert else min_value
        return np.full((height, width), terminal_value, dtype=dtype)

    # Coordinates are normalized independently by the image half-width and
    # half-height. A Euclidean circle in this normalized coordinate system is
    # an axis-aligned oval in image space whose proportions match the image.
    yy, xx = np.indices((height, width), dtype=np.float64)
    center_y = (height - 1.0) / 2.0
    center_x = (width - 1.0) / 2.0
    radius_y = max(center_y, 0.5) * size
    radius_x = max(center_x, 0.5) * size
    radial_distance = np.hypot(
        (xx - center_x) / radius_x,
        (yy - center_y) / radius_y,
    )

    distance_clipped = np.clip(radial_distance, 0.0, 1.0)
    linear_profile = 1.0 - distance_clipped
    cosine_profile = np.cos(0.5 * np.pi * distance_clipped)
    profile = (
        (1.0 - profile_blend) * linear_profile
        + profile_blend * cosine_profile
    )
    gelmap = profile**falloff_power

    # Make the terminal value exact rather than relying on floating-point
    # evaluation of cos(pi / 2).
    gelmap[radial_distance >= 1.0] = 0.0
    if invert:
        gelmap = 1.0 - gelmap

    gelmap = min_value + (max_value - min_value) * gelmap
    return gelmap.astype(dtype, copy=False)


__all__ = ["create_gelmap"]
