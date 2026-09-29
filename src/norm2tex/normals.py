from __future__ import annotations

from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import trimesh
from numba import njit

import norm2tex.normal2height as normal2height
from norm2tex.timing import timed

class BUMP_DIRECTION(Enum):
    TOWARDS_SENSOR = 1
    AWAY_FROM_SENSOR = 2
    ZERO_CENTERED = 3


def _reconstruct_normalized_height_by_island(
    normals: np.ndarray,
    valid_mask: np.ndarray,
    clip_percentile: float,
    fine_sigma: float,
    coarse_sigma: float,
    coarse_weight: float,
    sharpen_amount: float,
    sharpen_sigma: float,
) -> np.ndarray:
    """
    Reconstruct and normalize each edge-connected UV island independently.
    """
    mask_u8 = np.asarray(valid_mask, dtype=np.uint8)
    normalized = np.full(valid_mask.shape, 0.5, dtype=np.float32)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8,
        connectivity=4,
    )

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area <= 0:
            continue

        island_mask = labels[y : y + h, x : x + w] == label
        island_normals = normals[y : y + h, x : x + w].copy()
        island_normals[~island_mask] = (0.0, 0.0, 1.0)

        height = normal2height.reconstruct_sharp_height_map(
            normals=island_normals,
            base_sigma=fine_sigma,
            coarse_sigma=coarse_sigma,
            coarse_weight=coarse_weight,
            tile_safe=False,
            sharpen_amount=sharpen_amount,
            sharpen_sigma=sharpen_sigma,
            valid_mask=island_mask,
        )
        island_normalized = normal2height.robust_normalize(
            height,
            clip_percentile=clip_percentile,
            valid_mask=island_mask,
            invalid_fill_value=0.5,
        )

        output_cutout = normalized[y : y + h, x : x + w]
        output_cutout[island_mask] = island_normalized[island_mask]

    return normalized


def approximate_height_map_from_normal_map(
    normal_map_path: str | Path,
    invert_y: bool = False,
    background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    background_tolerance: float = 1.0 / 255.0,
    bump_direction: BUMP_DIRECTION = BUMP_DIRECTION.ZERO_CENTERED,
    clip_percentile: float = 0.05,
    fine_sigma: float = 0.35,
    coarse_sigma: float = 1.1,
    coarse_weight: float = 0.2,
    sharpen_amount: float = 0.35,
    sharpen_sigma: float = 0.7,
) -> np.ndarray:
    """
    Approximate a pseudo-height map from a tangent-space normal map using the
    sharper reconstruction helpers implemented in `normal2height.py`.

    Pixels matching `background_color` are treated as unused UV space. They are
    excluded from reconstruction statistics and returned as neutral height.

    The default path favors a direct integration of the normal field because
    the older multiband reconstruction tended to create edge-like double peaks
    around compact woven bumps.
    """
    rgb = normal2height.load_normal_map(str(normal_map_path))
    valid_mask = normal2height.foreground_mask_from_rgb(
        rgb,
        background_color=background_color,
        tolerance=background_tolerance,
    )
    normals = normal2height.rgb_to_tangent_normals(
        rgb,
        invert_y=invert_y,
        valid_mask=valid_mask,
    )
    normalized = _reconstruct_normalized_height_by_island(
        normals=normals,
        valid_mask=valid_mask,
        clip_percentile=clip_percentile,
        fine_sigma=fine_sigma,
        coarse_sigma=coarse_sigma,
        coarse_weight=coarse_weight,
        sharpen_amount=sharpen_amount,
        sharpen_sigma=sharpen_sigma,
    )
    if bump_direction == BUMP_DIRECTION.ZERO_CENTERED:
        return (normalized * 2.0 - 1.0).astype(np.float32)
    else:
        factor = 1.0
        if bump_direction == BUMP_DIRECTION.TOWARDS_SENSOR:
            factor = -1.0
        elif bump_direction == BUMP_DIRECTION.AWAY_FROM_SENSOR:
            factor = 1.0
        else:
            raise ValueError(f"Invalid bump_direction: {bump_direction}")
        return (factor * normalized).astype(np.float32)


def pseudo_height_to_uint8_image(
    pseudo_height: np.ndarray,
) -> np.ndarray:
    height = np.asarray(pseudo_height, dtype=np.float32)
    finite = height[np.isfinite(height)]
    if finite.size == 0:
        normalized = np.zeros_like(height, dtype=np.float32)
    else:
        min_v = float(finite.min())
        max_v = float(finite.max())
        if min_v >= 0.0 and max_v <= 1.0:
            # One-sided bump maps (e.g. AWAY_FROM_SENSOR) already live in [0, 1].
            normalized = np.clip(height, 0.0, 1.0)
        else:
            # Zero-centered maps typically live in [-1, 1].
            normalized = np.clip((height + 1.0) * 0.5, 0.0, 1.0)
    return (normalized * 255.0 + 0.5).astype(np.uint8)


def save_pseudo_height_debug_png(
    normal_map_path: str | Path,
    output_path: str | Path,
    invert_y: bool = False,
    save_side_by_side: bool = False,
) -> np.ndarray:
    """
    Reconstruct a pseudo-height map from a normal map and save it as a PNG.
    """
    pseudo_height = approximate_height_map_from_normal_map(
        normal_map_path=normal_map_path,
        invert_y=invert_y,
    )
    pseudo_img = pseudo_height_to_uint8_image(pseudo_height)

    # if save_side_by_side:
    #     normal_bgr = cv2.imread(str(normal_map_path), cv2.IMREAD_COLOR)
    #     if normal_bgr is None:
    #         raise FileNotFoundError(f"Could not read normal map '{normal_map_path}'.")
    #     pseudo_bgr = cv2.cvtColor(pseudo_img, cv2.COLOR_GRAY2BGR)
    #     combined = np.hstack((normal_bgr, pseudo_bgr))
    #     cv2.imwrite(str(output_path), combined)
    # else:
    #     cv2.imwrite(str(output_path), pseudo_img)

    return pseudo_height


@njit(cache=True)
def _rasterize_face_index_barycentrics_numba(us, vs, zs, h_r, w_r):
    zbuf = np.full((h_r, w_r), -np.inf, dtype=np.float32)
    face_map = np.full((h_r, w_r), -1, dtype=np.int32)
    bary_map = np.zeros((h_r, w_r, 3), dtype=np.float32)

    n_faces = us.shape[0]
    for f_idx in range(n_faces):
        u0, u1, u2 = us[f_idx, 0], us[f_idx, 1], us[f_idx, 2]
        v0, v1, v2 = vs[f_idx, 0], vs[f_idx, 1], vs[f_idx, 2]
        z0, z1, z2 = zs[f_idx, 0], zs[f_idx, 1], zs[f_idx, 2]

        if z0 >= 0.0 and z1 >= 0.0 and z2 >= 0.0:
            continue

        umin = int(np.floor(min(u0, u1, u2)))
        umax = int(np.ceil(max(u0, u1, u2)))
        vmin = int(np.floor(min(v0, v1, v2)))
        vmax = int(np.ceil(max(v0, v1, v2)))

        if umax < 0 or umin >= w_r or vmax < 0 or vmin >= h_r:
            continue

        if umin < 0:
            umin = 0
        if umax > w_r - 1:
            umax = w_r - 1
        if vmin < 0:
            vmin = 0
        if vmax > h_r - 1:
            vmax = h_r - 1

        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if denom == 0.0:
            continue
        inv_denom = 1.0 / denom

        for v in range(vmin, vmax + 1):
            py = v + 0.5
            for u in range(umin, umax + 1):
                px = u + 0.5

                w0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * inv_denom
                w1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * inv_denom
                w2 = 1.0 - w0 - w1

                if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    if z < 0.0 and z > zbuf[v, u]:
                        zbuf[v, u] = z
                        face_map[v, u] = f_idx
                        bary_map[v, u, 0] = w0
                        bary_map[v, u, 1] = w1
                        bary_map[v, u, 2] = w2

    for y in range(h_r):
        for x in range(w_r):
            if zbuf[y, x] == -np.inf:
                zbuf[y, x] = np.inf

    return zbuf, face_map, bary_map


@njit(cache=True)
def _overlay_from_face_map_numba(
    face_map,
    bary_map,
    zbuf,
    uv_tris,
    normal_tris,
    pseudo_height,
    bump_scale_mm,
    pixmm,
    rotation_sensor,
):
    h_r, w_r = face_map.shape
    tex_h, tex_w = pseudo_height.shape
    displaced_height = np.zeros((h_r, w_r), dtype=np.float32)

    for y in range(h_r):
        for x in range(w_r):
            f_idx = face_map[y, x]
            if f_idx < 0:
                continue

            z = zbuf[y, x]
            if not np.isfinite(z):
                continue

            w0 = bary_map[y, x, 0]
            w1 = bary_map[y, x, 1]
            w2 = bary_map[y, x, 2]

            u = (
                w0 * uv_tris[f_idx, 0, 0]
                + w1 * uv_tris[f_idx, 1, 0]
                + w2 * uv_tris[f_idx, 2, 0]
            )
            v = (
                w0 * uv_tris[f_idx, 0, 1]
                + w1 * uv_tris[f_idx, 1, 1]
                + w2 * uv_tris[f_idx, 2, 1]
            )

            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0

            tx = u * (tex_w - 1)
            ty = v * (tex_h - 1)
            x0 = int(np.floor(tx))
            y0 = int(np.floor(ty))
            x1 = x0 + 1
            y1 = y0 + 1
            if x1 >= tex_w:
                x1 = tex_w - 1
            if y1 >= tex_h:
                y1 = tex_h - 1

            dx = tx - x0
            dy = ty - y0
            v00 = pseudo_height[y0, x0]
            v10 = pseudo_height[y0, x1]
            v01 = pseudo_height[y1, x0]
            v11 = pseudo_height[y1, x1]
            top = (1.0 - dx) * v00 + dx * v10
            bottom = (1.0 - dx) * v01 + dx * v11
            sampled_height = (1.0 - dy) * top + dy * bottom
            sampled_displacement_mm = sampled_height * bump_scale_mm

            nx_object = (
                w0 * normal_tris[f_idx, 0, 0]
                + w1 * normal_tris[f_idx, 1, 0]
                + w2 * normal_tris[f_idx, 2, 0]
            )
            ny_object = (
                w0 * normal_tris[f_idx, 0, 1]
                + w1 * normal_tris[f_idx, 1, 1]
                + w2 * normal_tris[f_idx, 2, 1]
            )
            nz_object = (
                w0 * normal_tris[f_idx, 0, 2]
                + w1 * normal_tris[f_idx, 1, 2]
                + w2 * normal_tris[f_idx, 2, 2]
            )
            nrm = np.sqrt(
                nx_object * nx_object
                + ny_object * ny_object
                + nz_object * nz_object
            )
            if nrm > 1e-8:
                nz_sensor = (
                    rotation_sensor[2, 0] * nx_object
                    + rotation_sensor[2, 1] * ny_object
                    + rotation_sensor[2, 2] * nz_object
                ) / nrm
            else:
                continue

            displaced_z = z + sampled_displacement_mm * nz_sensor
            # Keep the overlay rasterization fixed at the already-covered
            # sensor pixel. Lateral x/y displacement can open holes on curved
            # surfaces when neighboring samples diverge across the raster.
            if displaced_z < 0.0:
                displaced_height[y, x] = -displaced_z / pixmm

    return displaced_height


def _heightmap_from_zbuf(zbuf: np.ndarray, pixmm: float) -> np.ndarray:
    height = np.zeros_like(zbuf, dtype=np.float32)
    valid = np.isfinite(zbuf) & (zbuf < 0.0)
    height[valid] = -zbuf[valid] / np.float32(pixmm)
    return height


def _merge_displaced_height(
    base: np.ndarray,
    displaced_height: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base = np.asarray(base, dtype=np.float32)
    displaced_valid = displaced_height > 0.0

    height_map_bumpy = base.copy()
    height_map_bumpy[displaced_valid] = displaced_height[displaced_valid]
    overlay = height_map_bumpy - base
    return height_map_bumpy, overlay


def normal_map_to_height_overlay(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    pseudo_height: np.ndarray,
    sTo: np.ndarray,
    image_shape: tuple[int, int],
    pixmm: float,
    bump_scale_mm: float = 0.05,
    supersample: int = 1,
    uv_tris_cache: np.ndarray | None = None,
    normal_tris_cache: np.ndarray | None = None,
    vertices_h_cache: np.ndarray | None = None,
    faces_cache: np.ndarray | None = None,
    return_zbuf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    
    if uv_tris_cache is None and len(uvs) != len(mesh.vertices):
        raise ValueError(
            "Expected one UV per mesh vertex. "
            f"Got {len(uvs)} UVs for {len(mesh.vertices)} vertices."
        )

    h_img, w_img = image_shape
    ss = max(1, int(supersample))
    h_r = h_img * ss
    w_r = w_img * ss
    bump_scale_mm = np.float32(bump_scale_mm)
    with timed("hm_transform_vertices"):
        if vertices_h_cache is None:
            vertices_mm = np.asarray(mesh.vertices, dtype=np.float32) * np.float32(1000.0)
            vertices_h = np.concatenate(
                (vertices_mm, np.ones((len(vertices_mm), 1), dtype=np.float32)),
                axis=1,
            )
        else:
            vertices_h = np.asarray(vertices_h_cache, dtype=np.float32)
        sTo32 = np.asarray(sTo, dtype=np.float32)
        vertices_sensor = (sTo32 @ vertices_h.T).T[:, :3]
        rotation_sensor = sTo32[:3, :3]

    with timed("hm_setup_faces"):
        if faces_cache is None:
            faces = mesh.faces.astype(np.int32, copy=False)
        else:
            faces = np.asarray(faces_cache, dtype=np.int32)
        tris = vertices_sensor[faces]
        if uv_tris_cache is None:
            uv_tris = np.asarray(uvs, dtype=np.float32)[faces]
        else:
            uv_tris = np.asarray(uv_tris_cache, dtype=np.float32)

        if normal_tris_cache is None:
            vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
            normal_tris = vertex_normals[faces]
        else:
            normal_tris = np.asarray(normal_tris_cache, dtype=np.float32)
        us = tris[..., 0] / np.float32(pixmm) * np.float32(ss) + np.float32(w_r * 0.5)
        vs = tris[..., 1] / np.float32(pixmm) * np.float32(ss) + np.float32(h_r * 0.5)
        zs = tris[..., 2].astype(np.float32, copy=False)

    with timed("hm_rasterize"):
        zbuf, face_map, bary_map = _rasterize_face_index_barycentrics_numba(
            us.astype(np.float32, copy=False),
            vs.astype(np.float32, copy=False),
            zs,
            h_r,
            w_r,
        )

    with timed("hm_resolve_texture"):
        displaced_height = _overlay_from_face_map_numba(
            face_map,
            bary_map,
            zbuf,
            np.ascontiguousarray(uv_tris, dtype=np.float32),
            np.ascontiguousarray(normal_tris, dtype=np.float32),
            np.ascontiguousarray(pseudo_height, dtype=np.float32),
            bump_scale_mm,
            np.float32(pixmm),
            np.ascontiguousarray(rotation_sensor, dtype=np.float32),
        )
        if ss > 1:
            # Collapse the supersampled height field with max pooling so any
            # covered subpixel keeps the coarse pixel occupied. Area averaging
            # mixes valid heights with zero background and can shrink the contact
            # footprint after the gel-map intersection step.
            displaced_height = displaced_height.reshape(h_img, ss, w_img, ss).max(axis=(1, 3))

    if return_zbuf:
        return displaced_height, zbuf
    return displaced_height


def rasterize_and_apply_uv_normals(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    pseudo_height: np.ndarray,
    sTo: np.ndarray,
    image_shape: tuple[int, int],
    pixmm: float,
    bump_scale_mm: float = 0.05,
    uv_tris_cache: np.ndarray | None = None,
    normal_tris_cache: np.ndarray | None = None,
    vertices_h_cache: np.ndarray | None = None,
    faces_cache: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize base and UV-displaced heights in one native-resolution pass."""
    displaced_height, zbuf = normal_map_to_height_overlay(
        mesh=mesh,
        uvs=uvs,
        pseudo_height=pseudo_height,
        sTo=sTo,
        image_shape=image_shape,
        pixmm=pixmm,
        bump_scale_mm=bump_scale_mm,
        supersample=1,
        uv_tris_cache=uv_tris_cache,
        normal_tris_cache=normal_tris_cache,
        vertices_h_cache=vertices_h_cache,
        faces_cache=faces_cache,
        return_zbuf=True,
    )
    with timed("hm_erode_merge"):
        base = _heightmap_from_zbuf(zbuf, pixmm)
        height_map_bumpy, overlay = _merge_displaced_height(base, displaced_height)
    return height_map_bumpy, overlay, zbuf


def apply_uv_normals(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    pseudo_height: np.ndarray,
    height_map: np.ndarray,
    sTo: np.ndarray,
    pixmm: float,
    bump_scale_mm: float = 0.05,
    supersample: int = 1,
    uv_tris_cache: np.ndarray | None = None,
    normal_tris_cache: np.ndarray | None = None,
    vertices_h_cache: np.ndarray | None = None,
    faces_cache: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    displaced_height = normal_map_to_height_overlay(
        mesh=mesh,
        uvs=uvs,
        pseudo_height=pseudo_height,
        sTo=sTo,
        image_shape=height_map.shape,
        pixmm=pixmm,
        bump_scale_mm=bump_scale_mm,
        supersample=supersample,
        uv_tris_cache=uv_tris_cache,
        normal_tris_cache=normal_tris_cache,
        vertices_h_cache=vertices_h_cache,
        faces_cache=faces_cache,
    )
    with timed("hm_erode_merge"):
        return _merge_displaced_height(height_map, displaced_height)
