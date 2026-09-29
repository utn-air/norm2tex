# Adapted from the mujoco-taxim normal-map example.
# Original copyright (c) 2021 CMURoboTouch; licensed under MIT.
# See the sibling mujoco-taxim/LICENSE file for the license text.

import argparse
import logging
from pathlib import Path

import mujoco as mj

import glfw
from math import pi
import numpy as np 

# Taxim imports 
from TaximSensor import TaximSensor
from norm2tex.normals import BUMP_DIRECTION
np.set_printoptions(precision=3, suppress=True)
CURRENT_DIR = Path(__file__).resolve().parent
CONTROL_INCREMENT = 0.0005  # Amount to move joints per keypress

SCENE_ROOT = CURRENT_DIR / "normal_xml"
DEFAULT_SCENE = SCENE_ROOT / "touch_playground_rot.xml"
DEFAULT_NORMAL_MAP = SCENE_ROOT / "assets" / "target_objs" / "box_wood_normal.png"
CAN_XYZ_LIM = 0.012

qpos_holder = {
    "xx": 0.0,
    "yy": 0.0,
    "zz": 0.0,
}


def key_callback(window, key, scancode, action, mods):
    """
    GLFW key callback to interactively control joint positions.
    """
    if action != glfw.PRESS and action != glfw.REPEAT:
        return  # Ignore key releases

    elif key == glfw.KEY_R:
        qpos_holder["xx"] = min(qpos_holder["xx"] + CONTROL_INCREMENT, CAN_XYZ_LIM)
    elif key == glfw.KEY_F:
        qpos_holder["xx"] = max(qpos_holder["xx"] - CONTROL_INCREMENT, -CAN_XYZ_LIM)
    elif key == glfw.KEY_W:
        qpos_holder["yy"] = min(qpos_holder["yy"] + CONTROL_INCREMENT, CAN_XYZ_LIM)
    elif key == glfw.KEY_S:
        qpos_holder["yy"] = max(qpos_holder["yy"] - CONTROL_INCREMENT, -CAN_XYZ_LIM)
    elif key == glfw.KEY_D:
        qpos_holder["zz"] = min(qpos_holder["zz"] + CONTROL_INCREMENT, CAN_XYZ_LIM)
    elif key == glfw.KEY_A:
        qpos_holder["zz"] = max(qpos_holder["zz"] - CONTROL_INCREMENT, -CAN_XYZ_LIM)
    elif key == glfw.KEY_J:
        data.qpos[model.joint("master_joint_x").qposadr] += (pi/20)
    elif key == glfw.KEY_K:
        data.qpos[model.joint("master_joint_y").qposadr] += (pi/20)
    elif key == glfw.KEY_L:
        data.qpos[model.joint("master_joint_z").qposadr] += (pi/20)


log = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the interactive MuJoCo + Taxim normal-map demo."
    )
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE,
                        help="MJCF scene XML (default: bundled touch playground).")
    parser.add_argument("--normal-map", type=Path, default=DEFAULT_NORMAL_MAP,
                        help="Baked tangent-space normal PNG for the target mesh.")
    parser.add_argument("--no-normal-map", action="store_true",
                        help="Render the target without the norm2tex normal-map bump.")
    parser.add_argument("--background", type=Path, default=None,
                        help="Optional Taxim background .npz containing an 'f0' array.")
    parser.add_argument("--background-index", type=int, default=0,
                        help="Background frame index (default: 0).")
    parser.add_argument("--gelmap", type=Path, default=None,
                        help="Optional calibrated gel-map .npy file.")
    parser.add_argument("--sensor-type", choices=("digit", "gelsight_r1.5"), default="digit",
                        help="Sensor calibration to use (default: digit).")
    parser.add_argument("--raster-backend", choices=("cpu", "cuda"), default="cuda",
                        help="Rasterizer backend. CUDA automatically falls back to CPU if unavailable.")
    parser.add_argument("--cuda-device", type=int, default=0,
                        help="CUDA device index when using the CUDA backend (default: 0).")
    parser.add_argument("--bump-scale-mm", type=float, default=0.5,
                        help="Normal-map bump scale in millimeters (default: 0.5).")
    parser.add_argument(
        "--bump-direction",
        choices=tuple(direction.name.lower() for direction in BUMP_DIRECTION),
        default="away_from_sensor",
        help="Interpretation of normal-map height direction (default: away_from_sensor).",
    )
    parser.add_argument("--no-preprocess-background", action="store_true",
                        help="Disable Taxim's background blur preprocessing.")
    return parser.parse_args()


def main():
    
    # For allowing keyboard input in the viewer
    global model, data, camera, scene
    
    #--------------#
    # MuJoCo Setup #
    #--------------#
    args = parse_args()
    scene_file = args.scene.expanduser().resolve()
    if not scene_file.is_file():
        raise FileNotFoundError(f"Scene XML not found: {scene_file}")
    for option_name, optional_path in (("--background", args.background), ("--gelmap", args.gelmap)):
        if optional_path is not None and not optional_path.expanduser().is_file():
            raise FileNotFoundError(f"{option_name} file not found: {optional_path}")

    normal_map_path = None
    if not args.no_normal_map:
        normal_map_path = args.normal_map.expanduser().resolve()
        if not normal_map_path.is_file():
            raise FileNotFoundError(f"Normal map not found: {normal_map_path}")

    model = mj.MjModel.from_xml_path(str(scene_file))
    data = mj.MjData(model)
    model.opt.timestep = 0.001
    mj.mj_step(model, data) # step to initialize object poses
    
    #--------------------#
    # Taxim Sensor Setup #
    #--------------------#

    sim = TaximSensor(
        sensor_type=args.sensor_type,
        bg_file=str(args.background.expanduser().resolve()) if args.background else None,
        bg_index=args.background_index,
        gelmap_file=str(args.gelmap.expanduser().resolve()) if args.gelmap else None,
        resize=None,
        preprocess_bg=not args.no_preprocess_background,
        texture_bump_scale_mm=args.bump_scale_mm,
        raster_backend=args.raster_backend,
        cuda_device=args.cuda_device,
    )
    print(f"Taxim raster backend: {sim.raster_backend}")
    bump_direction = BUMP_DIRECTION[args.bump_direction.upper()]
    # For the sensor to work, the desired object in mujoco needs to be added.
    sim.add_geom_mujoco("can_geom", 
                        model=model, 
                        data=data, 
                        mesh_name="can_mesh", 
                        normal_map_path=str(normal_map_path) if normal_map_path else None,
                        texture_map_direction=bump_direction,
                        )

    # Additionally, the site that acts as the surface of the sensor needs to be added.
    # The site should align with the surface of the sensor, as Taxim determines which part to render using the site's xy-plane.
    sim.add_camera_mujoco("left_tacto_pad", model, data)
    sim.set_sensor_pad_geom("finger_1_left_0")


    #----------------------------#
    # MuJoCo Visualization Setup #
    #----------------------------#
    # Create GLFW window
    if not glfw.init():
       raise Exception("Failed to initialize GLFW")
    window = glfw.create_window(1200, 800, "MuJoCo Interactive Viewer", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")

    glfw.make_context_current(window)
    glfw.set_key_callback(window, key_callback)
    options = mj.MjvOption()
    scene = mj.MjvScene(model, maxgeom=1000)
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "master")

    while not glfw.window_should_close(window):
        # step simulation of mujoco model
        data.qpos[model.joint("xx").qposadr] = qpos_holder['xx']
        data.qpos[model.joint("yy").qposadr] = qpos_holder['yy']
        data.qpos[model.joint("zz").qposadr] = qpos_holder['zz']
        mj.mj_step(model, data)
        # Optionally, you can cycle through the background images.
        # sim.change_bg((sim.bg_index + 1) % sim.bg_len)
        sim.render_taxim(model, 
                         data, 
                         shadow=True, # add shadow to rendered image?
                         get_depth=True, # Return depth image?
                         img_noise_sigma=5, # Gaussian noise to add to the rgb image 
                         pcn_add_noise=False, # Add noise to the returned point cloud-normal?
                         visualize=True, # visualize the render? 
                         cycle_bg=False) # cycle through the background image after every render?

        # Render the scene
        viewport_width, viewport_height = glfw.get_framebuffer_size(window)
        mj.mjv_updateScene(
            model, data, options, None, camera, mj.mjtCatBit.mjCAT_ALL.value, scene
        )
        mj.mjr_render(mj.MjrRect(0, 0, viewport_width, viewport_height), scene, context)

        glfw.swap_buffers(window)
        glfw.poll_events()

if __name__ == "__main__":
    main()
