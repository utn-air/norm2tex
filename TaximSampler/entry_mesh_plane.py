import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from TaximSampler.Primitives.xml import generate_mjcf_meshfile_xml
from TaximSampler.Primitives.mesh_proc import (
    build_trimesh_from_mujoco_mesh, 
    get_sampling_points_mesh_box,
    get_sampling_points_mesh_plane,
    get_sampling_points_sphere,
)
from TaximSampler.sample_taxim import sample
from TaximSampler.wds_tar_writer import TarWriterWrapper

import mujoco
import numpy as np
import os

SCRIPT_DIR = Path(__file__).resolve().parent
# primitive_key = "box"
# heights = [0.1, 0.05, 0.01, 0.005, 0.002]
# widths = [0.1, 0.05, 0.01, 0.005, 0.002]
# lengths = [0.1, 0.05, 0.01, 0.005, 0.002]
def make_mesh_data(mesh_path, normal_map_path, label=None, output_dir=None, val=False, bump_scale=0.1, mesh_type="plane", num_points=8):
    (
        header_text,
        asset_text,
        asset_closer,
        worldbody_text,
        targetbody_text,
        targetbody_closer,
        worldbody_closer,
        misc_text,
        mujoco_closer,
    ) = generate_mjcf_meshfile_xml(mesh_path, global_cam_count=0)
    xml = (
        header_text
        + asset_text
        + asset_closer
        + worldbody_text
        + targetbody_text
        + targetbody_closer
        + worldbody_closer
        + misc_text
        + mujoco_closer
    )
    OUTPUT_DIR = output_dir if output_dir is not None else SCRIPT_DIR / "dataset"
    xml = '\n'.join(xml)
    mj_files_dir = SCRIPT_DIR / "mj_files"
    mj_files_dir.mkdir(parents=True, exist_ok=True)
    xml_path = mj_files_dir / f"{Path(mesh_path).stem}.xml"
    with open(xml_path, "w") as f:
        f.write(xml)
    xml_path = str(xml_path) # sanitize in case of Path object
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"target_visual")
    mesh = build_trimesh_from_mujoco_mesh(model, geom_id)
    # Calculate the world->geom transform and apply it to the mesh vertices
    geom_pos = data.geom_xpos[geom_id]
    geom_mat = data.geom_xmat[geom_id]
    geom_mat = geom_mat.reshape(3, 3) # Need to check if col major or row major
    geom_T = np.eye(4)
    geom_T[:3, :3] = geom_mat
    geom_T[:3, 3] = geom_pos
    mesh.apply_transform(geom_T)

    # Reshape geom_mat to 3x3
    debug = False
    if num_points == 1:
        print("WARNING: Debug mode!")
        debug = True

    if mesh_type == "plane":
        print("Plane type mesh selected, using plane sampling strategy.")
        fp, fn = get_sampling_points_mesh_plane(mesh, num_points=num_points)
        touch_pen_threshold = 0.003
        wiggle_range = (-2.0, 2.0) if not debug else (-0.1, 0.1)
        wiggle_steps = 3 if not debug else 1
    elif mesh_type == "box":
        print("Box type mesh selected, using box sampling strategy.")
        fp, fn = get_sampling_points_mesh_box(mesh, num_points=num_points)
        touch_pen_threshold = 0.003
        wiggle_range = (-2.0, 2.0) if not debug else (-0.1, 0.1)
        wiggle_steps = 3 if not debug else 1
    elif mesh_type == "sphere":
        print("Sphere type mesh selected, using sphere sampling strategy.")
        fp, fn = get_sampling_points_sphere(mesh, num_points=num_points)
        touch_pen_threshold = 0.002
        wiggle_range = (-10.0, 10.0) if not debug else (-0.1, 0.1)# for smooth class
        # wiggle_range = (-3.0, 3.0) if not debug else (-0.1, 0.1)
        # wiggle_steps = 3 if not debug else 1
        wiggle_steps = 5 if not debug else 1# for smooth class

    x_range = (-0.003, 0.003) # gelsight OFR: (-0.005, 0.005)
    y_range = (-0.0045, 0.0045) # gelsight OFR: (-0.0075, 0.0075)
    if not val:
        face_params = {
            'translate': False,
            'x_range': x_range,
            'y_range': y_range,
            'translate_steps': 1,
            'wiggle': True,
            'wiggle_range': wiggle_range,
            'wiggle_steps': wiggle_steps,
            'rotate_steps': 4,
            'rotate_range': (0, 90)
        }
        suffix='train'
    else:
        # Val face params
        face_params = {
            'translate': False,
            'x_range': x_range,
            'y_range': y_range,
            'translate_steps': 1,
            'wiggle': True, 
            'wiggle_range': (-3.0, 3.0),
            'wiggle_steps': 3,
            'rotate_steps': 2,
            'rotate_range': (0, 90)
        }
        suffix='val'

    # Extract random key if "uv" is present
    from random import choices 
    from string import ascii_lowercase, digits
    random_key = mesh_path[-15:-7] if "uv" in mesh_path else ''.join(choices(ascii_lowercase + digits, k=8))
    tar_writer = TarWriterWrapper(
        data_path=OUTPUT_DIR,
        tar_suffix=suffix,
        obj_name=f"{mesh_type}_{label}_{random_key}",
    )

    offset = 0.05
    point_tpl = (fp, )
    normal_tpl = (fn, )
    params_tpl = (face_params, )
    normal_map_path = None if normal_map_path == "" else str(SCRIPT_DIR / "mj_files" / "assets" / normal_map_path)
    from norm2tex.normals import BUMP_DIRECTION
    TAXIM_FILES_DIR = SCRIPT_DIR / "taxim_files"
    for points, normals, params in zip(point_tpl, normal_tpl, params_tpl):
        sample(
            tar_writer=tar_writer,
            xml=str(xml_path),
            centers = points,
            normals = normals,
            digit_body="digit_mod",
            digit_nc_geoms=["digit_body"],
            digit_pad="digit_pad",
            target_body="target",
            target_geom="target_visual",
            target_mesh_name="target_mesh",
            normal_map_path=normal_map_path,
            tacto_site="tacto_pad",
            touch_pen_threshold=touch_pen_threshold,
            offset=offset,
            offset_step=0.0005,
            **params,
            visualize=False,
            label=label,
            bg_file=f"{TAXIM_FILES_DIR}/rl_bg_set_n2t.npz", # bg_set_n2t.npz",
            gelmap_file=f"{TAXIM_FILES_DIR}/gelmap_alt.npy",
            cycle_bg=True,
            texture_bump_scale_mm=bump_scale,
            texture_bump_direction=BUMP_DIRECTION.AWAY_FROM_SENSOR
        )
    tar_writer.wrap_up()

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("-mp", "--mesh_path", type=str, default="", help="Path to the mesh file")
    argparser.add_argument("-np", "--normal_map_path", type=str, default="", help="Path to the normal map file")
    argparser.add_argument("-l", "--label", type=str, default=None, help="Label to include in the sample dict")
    argparser.add_argument("-bs", "--bump_scale", type=float, default=0.1, help="Scale of the bump texture in mm")
    argparser.add_argument("--val", action='store_true', help="Whether to generate validation data")
    argparser.add_argument("-mt", "--mesh_type", type=str, default="plane", help="Type of the mesh to generate (plane, box, sphere, capsule)")
    argparser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR / "dataset"),
        help="Directory to save the generated data",
    )
    argparser.add_argument("--num_points", type=int, default=8, help="Number of sampling points on the mesh")
    args = argparser.parse_args()
    

    make_mesh_data(args.mesh_path, args.normal_map_path, args.label, args.output_dir, val=args.val, bump_scale=args.bump_scale, mesh_type=args.mesh_type, num_points=args.num_points)
