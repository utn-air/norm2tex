
import numpy as np
from pathlib import Path

def generate_mjcf_primitive_xml(primitive, params=None, size="", target_body_name="target"):
    """
    Generates the MJCF XML text for the given mesh path.
    Returns several lists of strings representing different sections of the XML.
    After making the necessary edits, the sections can be combined to form the complete XML.
    The XML (specifically, meshdir) assumes that the xml is located in the same directory as the 'assets' folder.
    Parameters:
    - primitive: The type of primitive to generate (e.g., "box", "sphere").
    - size: Size parameters for the primitive
    - builtin: Builtin parameter for the primitive as seen in MJCF documentation
    Returns:
    - header_text: List of strings for the header section of the XML.
    - asset_text: List of strings for the asset section of the XML. New assets can be appended to this list.
    - asset_closer: A single-element list with '  </asset>' to close the asset section.
    - worldbody_text: List of strings for the worldbody section of the XML. New bodies can be appended to this list.
    - worldbody_closer: A list with global camera lines and '  </worldbody>' to close the worldbody section.
    - misc_text: List of strings for any miscellaneous sections of the XML, e.g. actuators, sensors, etc.
    - mujoco_closer: A single-element list with '</mujoco>' to close the entire XML.
    """
    # Check if there is a corresponding .png file, which would be the texture
    # texture_path = mesh_path.with_suffix(".png")
    # has_texture = texture_path.is_file()
    # if has_texture:
    #     print(f"Found texture file for mesh: {texture_path.name}")
    #     mj_texture_path = str(texture_path).split("assets/")[-1]
    builtin_types =[
        "hemisphere",
        "cone",
        "supersphere",
        "supertorus",
        "wedge",
        "plate"
    ]
    geom_types = [
        "box",
        "sphere",
        "cylinder",
        "ellipsoid",
        "capsule",
        "plane",
    ]
    global_cam_height = 0.2
    global_cam_radius = 0.4
    global_cam_count = 3
    delta_pi = 2*np.pi / global_cam_count
    global_cam_angles = [i * delta_pi for i in range(global_cam_count)]
    global_cam_x = [global_cam_radius * np.cos(a) for a in global_cam_angles]
    global_cam_y = [global_cam_radius * np.sin(a) for a in global_cam_angles]
    # Basic header, modify compiler/option/visual as needed
    header_text = [
        f'<mujoco model="{primitive}_scene">',
        '  <compiler angle="radian" coordinate="local" assetdir="assets"/>',
        '  <option gravity="0 0 -9.81"/>',
        '  <extension>',
        '    <plugin plugin="mujoco.sensor.touch_grid" />',
        '  </extension>',
        '  <visual> ',
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0" />',
        '    <rgba haze="0.15 0.25 0.35 1" />',
        '    <global azimuth="120" elevation="-20" />',
        '  </visual>',
        '  <default>',
        '    <default class="target">',
        '      <default class="visual">',
        '        <geom type="mesh" group="2" contype="0" conaffinity="0"/>',
        '      </default>',
        '      <default class="collision">',
        '        <geom type="mesh" group="3" mass="0" density="0"/>',
        '      </default>',
        '    </default>',
        '  </default>',
    ]

    # Append new assets to this
    asset_text = [
        '  <asset>',
        # '    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="512" height="3072" />',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0 0 0" rgb2="0 0 0" markrgb="0.8 0.8 0.8" width="300" height="300" />',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0" />',
        '    <material name="black" rgba=".2 .2 .2 1" />',
        '    <material name="grey" specular="0.0" shininess="0.0" rgba="0.6471 0.6471 0.6471 1"/>',
        '    <mesh name="digit_pad" file="digit/digit_pad.stl"/>',
        '    <mesh name="digit_pad_site_reference" file="digit/digit_pad_site_reference.stl"/>',
        '    <mesh name="digit_body" file="digit/digit_body.stl"/>',
        '    <texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0" width="32" height="512"/>',
        '    <texture name="body" type="cube" builtin="flat" mark="cross" width="128" height="128" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" markrgb="1 1 1"/>',
        '    <material name="body" texture="body" texuniform="true" rgba="0.8 0.6 .4 1"/>',
        '    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>',
        '    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>',
    ]
    if primitive in builtin_types and params is None:
        raise ValueError(f"Primitive '{primitive}' requires 'params' argument.")
    if primitive in geom_types and params is not None:
        print('Warning: params argument is ignored for geom types.')
    if primitive not in builtin_types and primitive not in geom_types:
        raise ValueError(f"Primitive '{primitive}' is not a recognized builtin or geom type.")
    
    if primitive in builtin_types:
        asset_text.append(f'    <mesh builtin="{primitive}" scale="{size}" params="{params}" name="target_mesh"/>')
    # if has_texture:
    #     asset_text.append(f'    <texture type="2d" name="{mesh_name}_tex" file="{mj_texture_path}"/>')
    #     asset_text.append(f'    <material name="{mesh_name}_mat" texture="{mesh_name}_tex" specular="0.2" shininess="0.1"/>')
    asset_closer = ['  </asset>',]

    # Append new bodies to this
    worldbody_text = [
        '  <worldbody>',
        '    <geom name="floor" size="0 0 .05" pos="0 0 -1" type="plane" material="grid" condim="3"/>',
        '    <light pos="0.5 0.5 1" dir="-0.5 -0.5 -1" directional="true" />',
        '    <body name="digit_mod" pos="0 0 1" euler="0 0 0">',
        '      <joint type="free" name="digit_mod_joint"/>',
        '      <geom type="mesh" mesh="digit_pad" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_pad_site_reference" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_body" material="black" class="visual"/>',
        '      <geom type="mesh" name="digit_pad" mesh="digit_pad" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <geom type="mesh" name="digit_body" mesh="digit_body" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <site name="tacto_pad" pos="0 0 0.01299" euler="0 0 -1.5708"/>',
        '      <camera name="tacto_cam" pos="0 0 0" euler="3.1416 0 0"/>',
        '    </body>',
    ]
    # '    <site name="tacto_pad" pos="0 -0.001469 -0.004681" euler="0 3.1416 3.1416"/>', - Tacto version
    # if has_texture:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" material="{mesh_name}_mat" class="visual"/>'
    # else:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    if primitive in builtin_types:
        targetgeom_line = f'      <geom type="mesh" name="{target_body_name}_visual" mesh="target_mesh" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
        targetcol_line = f'      <geom type="mesh" name="{target_body_name}_collision" mesh="target_mesh" rgba="0.9 0.2 0.2 1.0" class="collision"/>'
    elif primitive in geom_types:
        targetgeom_line = f'      <geom type="{primitive}" name="{target_body_name}_visual" size="{size}" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
        targetcol_line = f'      <geom type="{primitive}" name="{target_body_name}_collision" size="{size}" rgba="0.9 0.2 0.2 1.0" class="collision"/>'
    targetbody_text = [
        f'    <body name="{target_body_name}">',
        targetgeom_line,
        targetcol_line,
    ]

    targetbody_closer = [
        '    </body>',
    ]
    worldbody_closer = []
    for i in range(global_cam_count):
        worldbody_closer.append(
            f'  <camera name="global_cam{i+1}" pos="{global_cam_x[i]:.6f} {global_cam_y[i]:.6f} {global_cam_height}" mode="targetbody" target="{target_body_name}"/>'
        )
    worldbody_closer.append('  </worldbody>')

    misc_text = []

    mujoco_closer = [
        '</mujoco>'
    ]
    return header_text, asset_text, asset_closer, worldbody_text, targetbody_text, targetbody_closer, worldbody_closer, misc_text, mujoco_closer


def generate_mjcf_doublering_xml(param_inner=None, param_outer=None, target_body_name="target"):
    """
    Generates the MJCF XML text for the given mesh path.
    Returns several lists of strings representing different sections of the XML.
    After making the necessary edits, the sections can be combined to form the complete XML.
    The XML (specifically, meshdir) assumes that the xml is located in the same directory as the 'assets' folder.
    Parameters:
    - primitive: The type of primitive to generate (e.g., "box", "sphere").
    - size: Size parameters for the primitive
    - builtin: Builtin parameter for the primitive as seen in MJCF documentation
    Returns:
    - header_text: List of strings for the header section of the XML.
    - asset_text: List of strings for the asset section of the XML. New assets can be appended to this list.
    - asset_closer: A single-element list with '  </asset>' to close the asset section.
    - worldbody_text: List of strings for the worldbody section of the XML. New bodies can be appended to this list.
    - worldbody_closer: A list with global camera lines and '  </worldbody>' to close the worldbody section.
    - misc_text: List of strings for any miscellaneous sections of the XML, e.g. actuators, sensors, etc.
    - mujoco_closer: A single-element list with '</mujoco>' to close the entire XML.
    """
    # Check if there is a corresponding .png file, which would be the texture
    # texture_path = mesh_path.with_suffix(".png")
    # has_texture = texture_path.is_file()
    # if has_texture:
    #     print(f"Found texture file for mesh: {texture_path.name}")
    #     mj_texture_path = str(texture_path).split("assets/")[-1]
    primitive = "supertorus"
    global_cam_height = 0.2
    global_cam_radius = 0.4
    global_cam_count = 3
    delta_pi = 2*np.pi / global_cam_count
    global_cam_angles = [i * delta_pi for i in range(global_cam_count)]
    global_cam_x = [global_cam_radius * np.cos(a) for a in global_cam_angles]
    global_cam_y = [global_cam_radius * np.sin(a) for a in global_cam_angles]
    # Basic header, modify compiler/option/visual as needed
    header_text = [
        f'<mujoco model="{primitive}_scene">',
        '  <compiler angle="radian" coordinate="local" assetdir="assets"/>',
        '  <option gravity="0 0 -9.81"/>',
        '  <extension>',
        '    <plugin plugin="mujoco.sensor.touch_grid" />',
        '  </extension>',
        '  <visual> ',
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0" />',
        '    <rgba haze="0.15 0.25 0.35 1" />',
        '    <global azimuth="120" elevation="-20" />',
        '  </visual>',
        '  <default>',
        '    <default class="target">',
        '      <default class="visual">',
        '        <geom type="mesh" group="2" contype="0" conaffinity="0"/>',
        '      </default>',
        '      <default class="collision">',
        '        <geom type="mesh" group="3" mass="0" density="0"/>',
        '      </default>',
        '    </default>',
        '  </default>',
    ]

    # Append new assets to this
    asset_text = [
        '  <asset>',
        # '    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="512" height="3072" />',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0 0 0" rgb2="0 0 0" markrgb="0.8 0.8 0.8" width="300" height="300" />',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0" />',
        '    <material name="black" rgba=".2 .2 .2 1" />',
        '    <material name="grey" specular="0.0" shininess="0.0" rgba="0.6471 0.6471 0.6471 1"/>',
        '    <mesh name="digit_pad" file="digit/digit_pad.stl"/>',
        '    <mesh name="digit_pad_site_reference" file="digit/digit_pad_site_reference.stl"/>',
        '    <mesh name="digit_body" file="digit/digit_body.stl"/>',
        '    <texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0" width="32" height="512"/>',
        '    <texture name="body" type="cube" builtin="flat" mark="cross" width="128" height="128" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" markrgb="1 1 1"/>',
        '    <material name="body" texture="body" texuniform="true" rgba="0.8 0.6 .4 1"/>',
        '    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>',
        '    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>',
    ]
    
    # params in the order size, mr, sq1, sq2
    inner_size = ' '.join((str(param_inner[0]), str(param_inner[0]), str(param_inner[0])))
    inner_params = ' '.join(str(p) for p in param_inner[1:])
    outer_size = ' '.join((str(param_outer[0]), str(param_outer[0]), str(param_outer[0])))
    outer_params = ' '.join(str(p) for p in param_outer[1:])
    asset_text.append(f'    <mesh builtin="{primitive}" scale="{inner_size}" params="{inner_params}" name="target_mesh_inner"/>')
    asset_text.append(f'    <mesh builtin="{primitive}" scale="{outer_size}" params="{outer_params}" name="target_mesh_outer"/>')
    # if has_texture:
    #     asset_text.append(f'    <texture type="2d" name="{mesh_name}_tex" file="{mj_texture_path}"/>')
    #     asset_text.append(f'    <material name="{mesh_name}_mat" texture="{mesh_name}_tex" specular="0.2" shininess="0.1"/>')
    asset_closer = ['  </asset>',]

    # Append new bodies to this
    worldbody_text = [
        '  <worldbody>',
        '    <geom name="floor" size="0 0 .05" pos="0 0 -1" type="plane" material="grid" condim="3"/>',
        '    <light pos="0.5 0.5 1" dir="-0.5 -0.5 -1" directional="true" />',
        '    <body name="digit_mod" pos="0 0 1" euler="0 0 0">',
        '      <joint type="free" name="digit_mod_joint"/>',
        '      <geom type="mesh" mesh="digit_pad" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_pad_site_reference" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_body" material="black" class="visual"/>',
        '      <geom type="mesh" name="digit_pad" mesh="digit_pad" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <geom type="mesh" name="digit_body" mesh="digit_body" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <site name="tacto_pad" pos="0 0 0.01299" euler="0 0 -1.5708"/>',
        '      <camera name="tacto_cam" pos="0 0 0" euler="3.1416 0 0"/>',
        '    </body>',
    ]
    # '    <site name="tacto_pad" pos="0 -0.001469 -0.004681" euler="0 3.1416 3.1416"/>', - Tacto version
    # if has_texture:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" material="{mesh_name}_mat" class="visual"/>'
    # else:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    inner_targetgeom_line = f'      <geom type="mesh" name="{target_body_name}_visual_inner" mesh="target_mesh_inner" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    outer_targetgeom_line = f'      <geom type="mesh" name="{target_body_name}_visual_outer" mesh="target_mesh_outer" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    inner_targetcol_line = f'      <geom type="mesh" name="{target_body_name}_collision_inner" mesh="target_mesh_inner" rgba="0.9 0.2 0.2 1.0" class="collision"/>'
    outer_targetcol_line = f'      <geom type="mesh" name="{target_body_name}_collision_outer" mesh="target_mesh_outer" rgba="0.9 0.2 0.2 1.0" class="collision"/>'
    targetbody_text = [
        f'    <body name="{target_body_name}">',
        inner_targetgeom_line,
        outer_targetgeom_line,
        inner_targetcol_line,
        outer_targetcol_line,
    ]

    targetbody_closer = [
        '    </body>',
    ]
    worldbody_closer = []
    for i in range(global_cam_count):
        worldbody_closer.append(
            f'  <camera name="global_cam{i+1}" pos="{global_cam_x[i]:.6f} {global_cam_y[i]:.6f} {global_cam_height}" mode="targetbody" target="{target_body_name}"/>'
        )
    worldbody_closer.append('  </worldbody>')

    misc_text = []

    mujoco_closer = [
        '</mujoco>'
    ]
    return header_text, asset_text, asset_closer, worldbody_text, targetbody_text, targetbody_closer, worldbody_closer, misc_text, mujoco_closer

def generate_mjcf_meshfile_xml(mesh_path, target_body_name="target", quat=[1,0,0,0], scale=[1,1,1], global_cam_count=3):
    """
    Generates the MJCF XML text for the given mesh path.
    Returns several lists of strings representing different sections of the XML.
    After making the necessary edits, the sections can be combined to form the complete XML.
    The XML (specifically, meshdir) assumes that the xml is located in the same directory as the 'assets' folder.
    Parameters:
    - primitive: The type of primitive to generate (e.g., "box", "sphere").
    - size: Size parameters for the primitive
    - builtin: Builtin parameter for the primitive as seen in MJCF documentation
    Returns:
    - header_text: List of strings for the header section of the XML.
    - asset_text: List of strings for the asset section of the XML. New assets can be appended to this list.
    - asset_closer: A single-element list with '  </asset>' to close the asset section.
    - worldbody_text: List of strings for the worldbody section of the XML. New bodies can be appended to this list.
    - worldbody_closer: A list with global camera lines and '  </worldbody>' to close the worldbody section.
    - misc_text: List of strings for any miscellaneous sections of the XML, e.g. actuators, sensors, etc.
    - mujoco_closer: A single-element list with '</mujoco>' to close the entire XML.
    """
    # Check if there is a corresponding .png file, which would be the texture
    # texture_path = mesh_path.with_suffix(".png")
    # has_texture = texture_path.is_file()
    # if has_texture:
    #     print(f"Found texture file for mesh: {texture_path.name}")
    #     mj_texture_path = str(texture_path).split("assets/")[-1]
    primitive = "supertorus"
    global_cam_height = 0.2
    global_cam_radius = 0.4
    delta_pi = 2*np.pi / global_cam_count if global_cam_count > 0 else 0
    global_cam_angles = [i * delta_pi for i in range(global_cam_count)]
    global_cam_x = [global_cam_radius * np.cos(a) for a in global_cam_angles]
    global_cam_y = [global_cam_radius * np.sin(a) for a in global_cam_angles]
    # Basic header, modify compiler/option/visual as needed
    header_text = [
        f'<mujoco model="{primitive}_scene">',
        '  <compiler angle="radian" coordinate="local" assetdir="assets"/>',
        '  <option gravity="0 0 -9.81"/>',
        '  <extension>',
        '    <plugin plugin="mujoco.sensor.touch_grid" />',
        '  </extension>',
        '  <visual> ',
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0" />',
        '    <rgba haze="0.15 0.25 0.35 1" />',
        '    <global azimuth="120" elevation="-20" />',
        '  </visual>',
        '  <default>',
        '    <default class="target">',
        '      <default class="visual">',
        '        <geom type="mesh" group="2" contype="0" conaffinity="0"/>',
        '      </default>',
        '      <default class="collision">',
        '        <geom type="mesh" group="3" mass="0" density="0"/>',
        '      </default>',
        '    </default>',
        '  </default>',
    ]

    # Append new assets to this
    asset_text = [
        '  <asset>',
        # '    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="512" height="3072" />',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0 0 0" rgb2="0 0 0" markrgb="0.8 0.8 0.8" width="300" height="300" />',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0" />',
        '    <material name="black" rgba=".2 .2 .2 1" />',
        '    <material name="grey" specular="0.0" shininess="0.0" rgba="0.6471 0.6471 0.6471 1"/>',
        '    <mesh name="digit_pad" file="digit/digit_pad.stl"/>',
        '    <mesh name="digit_pad_site_reference" file="digit/digit_pad_site_reference.stl"/>',
        '    <mesh name="digit_body" file="digit/digit_body.stl"/>',
        '    <texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0" width="32" height="512"/>',
        '    <texture name="body" type="cube" builtin="flat" mark="cross" width="128" height="128" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" markrgb="1 1 1"/>',
        '    <material name="body" texture="body" texuniform="true" rgba="0.8 0.6 .4 1"/>',
        '    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>',
        '    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>',
        f'    <mesh name="target_mesh" scale="{scale[0]} {scale[1]} {scale[2]}" file="{mesh_path}"/>',
    ]
    
    asset_closer = ['  </asset>',]

    # Append new bodies to this
    worldbody_text = [
        '  <worldbody>',
        '    <geom name="floor" size="0 0 .05" pos="0 0 -1" type="plane" material="grid" condim="3"/>',
        '    <light pos="0.5 0.5 1" dir="-0.5 -0.5 -1" directional="true" />',
        '    <body name="digit_mod" pos="0 0 1" euler="0 0 0">',
        '      <joint type="free" name="digit_mod_joint"/>',
        '      <geom type="mesh" mesh="digit_pad" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_pad_site_reference" material="grey" class="visual"/>',
        '      <geom type="mesh" mesh="digit_body" material="black" class="visual"/>',
        '      <geom type="mesh" name="digit_pad" mesh="digit_pad" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <geom type="mesh" name="digit_body" mesh="digit_body" rgba="0.9 0.9 0.9 0.5" class="collision"/>',
        '      <site name="tacto_pad" pos="0 0 0.01299" euler="0 0 -1.5708"/>',
        '      <camera name="tacto_cam" pos="0 0 0" euler="3.1416 0 0"/>',
        '    </body>',
    ]
    # '    <site name="tacto_pad" pos="0 -0.001469 -0.004681" euler="0 3.1416 3.1416"/>', - Tacto version
    # if has_texture:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" material="{mesh_name}_mat" class="visual"/>'
    # else:
    #     targetbody_line = f'    <geom type="mesh" name="{target_body_name}_visual" mesh="{mesh_name}" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    targetgeom_line = f'      <geom type="mesh" name="{target_body_name}_visual"   quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}" mesh="target_mesh" rgba="0.9 0.2 0.2 1.0" class="visual"/>'
    targetcol_line = f'      <geom type="mesh" name="{target_body_name}_collision" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}" mesh="target_mesh" rgba="0.9 0.2 0.2 1.0" class="collision"/>'
    targetbody_text = [
        f'    <body name="{target_body_name}">',
        targetgeom_line,
        targetcol_line,
    ]

    targetbody_closer = [
        '    </body>',
    ]
    worldbody_closer = []
    for i in range(global_cam_count):
        worldbody_closer.append(
            f'  <camera name="global_cam{i+1}" pos="{global_cam_x[i]:.6f} {global_cam_y[i]:.6f} {global_cam_height}" mode="targetbody" target="{target_body_name}"/>'
        )
    worldbody_closer.append('  </worldbody>')

    misc_text = []

    mujoco_closer = [
        '</mujoco>'
    ]
    return header_text, asset_text, asset_closer, worldbody_text, targetbody_text, targetbody_closer, worldbody_closer, misc_text, mujoco_closer