"""
normal_to_displacement_tile_sharp.py

Approximate displacement reconstruction from a tangent-space normal map with:
- tile/seam-friendly handling
- multiband height reconstruction
- optional sharpening of highest-frequency bands only
- 16-bit output
- extra emphasis of band_0 / finest wood-grain-like detail

Dependencies:
    pip install numpy pillow opencv-python

Usage:
    python normal_to_displacement_tile_sharp.py input_normal.png output_height.png

Example:
    python normal_to_displacement_tile_sharp.py horse_normal.png horse_disp_tile.png \
        --invert-y \
        --sigmas 0.75 1.5 3.0 6.0 12.0 \
        --weights 3.0 2.0 1.2 0.8 0.5 \
        --band0-boost 2.0 \
        --sharpen-high-bands 2 \
        --sharpen-amount 1.25 \
        --clip-percentile 0.05 \
        --save-debug
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from norm2tex.timing import timed, print_timings, reset_timings


def gaussian_blur(image: np.ndarray, sigma: float, tile_safe: bool = True) -> np.ndarray:
    if sigma <= 0.0:
        return image.copy()

    kernel_size = max(3, int(round(sigma * 6.0 + 1.0)) | 1)
    source = np.ascontiguousarray(image, dtype=np.float32)

    if not tile_safe:
        return cv2.GaussianBlur(
            source,
            ksize=(kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT,
        )

    radius = kernel_size // 2
    padded = np.pad(
        source,
        ((radius, radius), (radius, radius), *([(0, 0)] if source.ndim == 3 else [])),
        mode="wrap",
    )
    blurred = cv2.GaussianBlur(
        padded,
        ksize=(kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_CONSTANT,
    )
    return blurred[radius:-radius, radius:-radius]


def load_normal_map(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def save_grayscale_16bit(path: str, image: np.ndarray) -> None:
    image = np.clip(image, 0.0, 1.0)
    out = (image * 65535.0 + 0.5).astype(np.uint16)
    Image.fromarray(out, mode="I;16").save(path)


def normalize_vectors(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def foreground_mask_from_rgb(
    rgb: np.ndarray,
    background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tolerance: float = 1.0 / 255.0,
) -> np.ndarray:
    background = np.asarray(background_color, dtype=np.float32)
    if background.shape != (3,):
        raise ValueError("background_color must contain exactly three RGB channels")
    return np.any(np.abs(rgb[..., :3] - background) > tolerance, axis=-1)


def rgb_to_tangent_normals(
    rgb: np.ndarray,
    invert_y: bool = False,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    normals = rgb * 2.0 - 1.0
    if invert_y:
        normals[..., 1] *= -1.0
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != rgb.shape[:2]:
            raise ValueError("valid_mask must match the normal map height and width")
        normals[~mask] = (0.0, 0.0, 1.0)
    return normalize_vectors(normals)


def normals_to_gradients(
    normals: np.ndarray,
    nz_min: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    nx = normals[..., 0]
    ny = normals[..., 1]
    nz = normals[..., 2]

    nz_safe = np.where(np.abs(nz) < nz_min, np.sign(nz) * nz_min, nz)
    nz_safe = np.where(nz_safe == 0.0, nz_min, nz_safe)

    dx = -nx / nz_safe
    dy = -ny / nz_safe
    return dx.astype(np.float32), dy.astype(np.float32)


def poisson_integrate_fft(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """
    Periodic/tile-safe Poisson integration in the Fourier domain.

    This is naturally compatible with tiling textures because the FFT assumes
    periodic boundaries.
    """
    h, w = dx.shape

    div = np.zeros_like(dx, dtype=np.float32)
    div[:, :-1] += dx[:, :-1]
    div[:, 1:] -= dx[:, :-1]
    div[:-1, :] += dy[:-1, :]
    div[1:, :] -= dy[:-1, :]
    # https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html
    div_hat = np.fft.fft2(div)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    denom = (
        2.0 * np.cos(2.0 * np.pi * xx / w)
        + 2.0 * np.cos(2.0 * np.pi * yy / h)
        - 4.0
    ).astype(np.float32)

    height_hat = np.zeros_like(div_hat, dtype=np.complex64)
    mask = denom != 0.0
    height_hat[mask] = div_hat[mask] / denom[mask]
    height_hat[0, 0] = 0.0
    # https://numpy.org/doc/stable/reference/generated/numpy.fft.ifft2.html
    return np.fft.ifft2(height_hat).real.astype(np.float32)


def robust_normalize(
    image: np.ndarray,
    clip_percentile: float = 0.05,
    valid_mask: np.ndarray | None = None,
    invalid_fill_value: float = 0.5,
) -> np.ndarray:
    values = image
    mask: np.ndarray | None = None
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != image.shape:
            raise ValueError("valid_mask must match the image shape")
        values = image[mask]
        if values.size == 0:
            return np.full_like(image, invalid_fill_value, dtype=np.float32)

    if clip_percentile > 0.0:
        lo = np.percentile(values, clip_percentile)
        hi = np.percentile(values, 100.0 - clip_percentile)
    else:
        lo = float(values.min())
        hi = float(values.max())

    normalized = np.zeros_like(image, dtype=np.float32)
    if hi <= lo:
        if mask is not None:
            normalized[~mask] = invalid_fill_value
        return normalized

    image = np.clip(image, lo, hi)
    normalized = ((image - lo) / (hi - lo)).astype(np.float32)
    if mask is not None:
        normalized[~mask] = invalid_fill_value
    return normalized


def smooth_normals(
    normals: np.ndarray,
    sigma: float,
    tile_safe: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    mask: np.ndarray | None = None
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != normals.shape[:2]:
            raise ValueError("valid_mask must match the normal map height and width")

    if sigma <= 0.0:
        smoothed = normals.copy()
        if mask is not None:
            smoothed[~mask] = (0.0, 0.0, 1.0)
        return smoothed

    if mask is None:
        blurred = gaussian_blur(normals, sigma=sigma, tile_safe=tile_safe)
    else:
        mask_float = mask.astype(np.float32)
        weighted = gaussian_blur(
            normals * mask_float[..., None],
            sigma=sigma,
            tile_safe=tile_safe,
        )
        weights = gaussian_blur(mask_float, sigma=sigma, tile_safe=tile_safe)
        blurred = weighted / np.maximum(weights[..., None], 1e-8)
        blurred[weights <= 1e-8] = normals[weights <= 1e-8]
        blurred[~mask] = (0.0, 0.0, 1.0)
    return normalize_vectors(blurred)


def reconstruct_height_from_normals(
    normals: np.ndarray,
    sigma: float,
    tile_safe: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    smoothed = smooth_normals(
        normals,
        sigma=sigma,
        tile_safe=tile_safe,
        valid_mask=valid_mask,
    )
    dx, dy = normals_to_gradients(smoothed)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        dx_mask = np.zeros_like(mask)
        dy_mask = np.zeros_like(mask)
        dx_mask[:, :-1] = mask[:, :-1] & mask[:, 1:]
        dy_mask[:-1, :] = mask[:-1, :] & mask[1:, :]
        dx = np.where(dx_mask, dx, 0.0).astype(np.float32)
        dy = np.where(dy_mask, dy, 0.0).astype(np.float32)
    return poisson_integrate_fft(dx, dy)


def reconstruct_sharp_height_map(
    normals: np.ndarray,
    base_sigma: float = 0.35,
    coarse_sigma: float = 1.1,
    coarse_weight: float = 0.2,
    sharpen_amount: float = 0.35,
    sharpen_sigma: float = 0.7,
    tile_safe: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Reconstruct a sharper height field from a tangent-space normal map.

    The older multiband reconstruction can exaggerate band-pass responses,
    which shows up as double peaks around individual bumps. This path instead
    integrates the normals once at a fine scale, mixes in a small amount of a
    coarser integration for stability, and only sharpens the final height map.
    """
    fine = reconstruct_height_from_normals(
        normals,
        sigma=base_sigma,
        tile_safe=tile_safe,
        valid_mask=valid_mask,
    )

    if coarse_weight > 0.0 and coarse_sigma > base_sigma:
        coarse = reconstruct_height_from_normals(
            normals,
            sigma=coarse_sigma,
            tile_safe=tile_safe,
            valid_mask=valid_mask,
        )
        combined = ((1.0 - coarse_weight) * fine + coarse_weight * coarse).astype(np.float32)
    else:
        combined = fine.astype(np.float32)

    if sharpen_amount != 0.0:
        combined = unsharp_mask_band(
            combined,
            sigma=sharpen_sigma,
            amount=sharpen_amount,
            tile_safe=tile_safe,
        ).astype(np.float32)

    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        combined = np.where(mask, combined, 0.0).astype(np.float32)

    return combined


def unsharp_mask_band(
    band: np.ndarray,
    sigma: float,
    amount: float,
    tile_safe: bool = True,
) -> np.ndarray:
    """
    Sharpen a detail band only.
    """
    if amount == 0.0:
        return band

    blurred = gaussian_blur(band, sigma=sigma, tile_safe=tile_safe)
    detail = band - blurred
    return band + amount * detail


def optional_edge_blend_to_tile(image: np.ndarray, border: int) -> np.ndarray:
    """
    Optional helper for non-perfectly tiling sources.

    Blends opposite edges toward each other over 'border' pixels so the final
    result tiles more gracefully. Leave border=0 to disable.
    """
    if border <= 0:
        return image

    out = image.copy()
    h, w = out.shape

    border = min(border, h // 2, w // 2)
    if border <= 0:
        return out

    # Left-right blend
    for x in range(border):
        t = (x + 1) / (border + 1)
        a = out[:, x].copy()
        b = out[:, w - border + x].copy()
        mix1 = (1.0 - t) * a + t * b
        mix2 = t * a + (1.0 - t) * b
        out[:, x] = mix1
        out[:, w - border + x] = mix2

    # Top-bottom blend
    for y in range(border):
        t = (y + 1) / (border + 1)
        a = out[y, :].copy()
        b = out[h - border + y, :].copy()
        mix1 = (1.0 - t) * a + t * b
        mix2 = t * a + (1.0 - t) * b
        out[y, :] = mix1
        out[h - border + y, :] = mix2

    return out


def multiband_height_reconstruction(
    normals: np.ndarray,
    sigmas: list[float],
    weights: list[float],
    tile_safe: bool,
    sharpen_high_bands: int,
    sharpen_amount: float,
    sharpen_sigma: float,
    band0_boost: float,
    edge_blend_border: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Build multiband heights:
        H0, H1, H2, ...
        band_i = H_i - H_{i+1}
        base   = H_last

    Then optionally sharpen only the highest-frequency bands, and allow an
    extra emphasis on band_0.
    """
    if len(sigmas) != len(weights):
        raise ValueError("sigmas and weights must have the same length")
    if len(sigmas) < 2:
        raise ValueError("Need at least two sigmas for multiband reconstruction")

    with timed("sigmas"):
        sigmas = sorted(sigmas)
        heights = [
            reconstruct_height_from_normals(
                normals,
                sigma=s,
                tile_safe=tile_safe,
                valid_mask=valid_mask,
            )
            for s in sigmas
        ]

    with timed("bands"):
        bands: list[np.ndarray] = []
        for i in range(len(heights) - 1):
            band = heights[i] - heights[i + 1]
            bands.append(band)

        base = heights[-1]
        bands.append(base)

    with timed("sharpen"):
        # Optional sharpening of highest-frequency bands only.
        # bands[0] is the finest band.
        max_sharp = min(sharpen_high_bands, len(bands) - 1)
        for i in range(max_sharp):
            bands[i] = unsharp_mask_band(
                bands[i],
                sigma=sharpen_sigma,
                amount=sharpen_amount,
                tile_safe=tile_safe,
            )

    with timed("misc"):
        # Optional extra boost to band_0 specifically.
        bands[0] *= band0_boost

        combined = np.zeros_like(bands[0], dtype=np.float32)
        for band, weight in zip(bands, weights):
            combined += weight * band

        if edge_blend_border > 0:
            combined = optional_edge_blend_to_tile(combined, edge_blend_border)

        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            combined = np.where(mask, combined, 0.0).astype(np.float32)
            heights = [
                np.where(mask, height, 0.0).astype(np.float32)
                for height in heights
            ]
            bands = [np.where(mask, band, 0.0).astype(np.float32) for band in bands]

    return combined, heights, bands
