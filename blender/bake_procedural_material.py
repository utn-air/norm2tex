from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import an OBJ, apply a procedural material from a .blend file, "
        "smart-unwrap it, and bake color + normal maps."
    )
    parser.add_argument("--obj", required=True, help="Path to the OBJ mesh to import.")
    parser.add_argument(
        "--blend",
        required=True,
        help="Path to the .blend file that contains the procedural material.",
    )
    parser.add_argument(
        "--material-config",
        required=True,
        help="Path to a JSON file describing the material name and parameters.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where baked textures will be written.",
    )
    parser.add_argument(
        "--uv-angle-limit",
        type=float,
        default=66.0,
        help="Smart UV Project angle limit in degrees. Default: 66",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=512,
        help="Cycles render samples for baking. Default: 512",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Square texture size in pixels. Default: 512",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=32,
        help="Bake margin in pixels. Default: 16",
    )
    parser.add_argument(
        "--smart-margin",
        type=float,
        default=0.15,
        help="Smart UV project's margin parameter."
    )
    parser.add_argument(
        "--normal-background-color",
        type=parse_rgba_argument,
        default=(0, 0, 0, 1.0),
        help=(
            "Initial fill color for the normal image before baking. "
            "Accepts #RRGGBB, #RRGGBBAA, or comma-separated 0-1 floats. "
            "Default: 0,0,0,1.0"
        ),
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional suffix to append to output file names.",
    )
    return parser.parse_args(argv)


def load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Material config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Material config must contain a JSON object: {path}")
    return loaded


def load_material_config(path: Path) -> tuple[str, dict[str, object]]:
    config = load_json(path)
    material_name = config.get("material")
    parameters = config.get("parameters")

    if not isinstance(material_name, str) or not material_name:
        raise ValueError("Material config must define a non-empty 'material' string")
    if not isinstance(parameters, dict):
        raise ValueError("Material config must define a 'parameters' mapping")

    return material_name, dict(parameters)


def rgba_from_hex(value: str) -> tuple[float, float, float, float]:
    text = value.strip().lstrip("#")
    if len(text) == 6:
        text += "FF"
    if len(text) != 8:
        raise ValueError(f"Expected #RRGGBBAA or #RRGGBB, got {value!r}")
    channels = [int(text[i : i + 2], 16) / 255.0 for i in range(0, 8, 2)]
    return tuple(channels)  # type: ignore[return-value]


def parse_rgba_argument(value: str) -> tuple[float, float, float, float]:
    text = value.strip()
    if text.startswith("#"):
        try:
            return rgba_from_hex(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    parts = [part.strip() for part in text.split(",")]
    if len(parts) not in (3, 4):
        raise argparse.ArgumentTypeError(
            "Expected #RRGGBBAA, #RRGGBB, or comma-separated R,G,B[,A]"
        )

    try:
        channels = [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Color channels must be numeric values between 0 and 1"
        ) from exc

    if any(channel < 0.0 or channel > 1.0 for channel in channels):
        raise argparse.ArgumentTypeError(
            "Color channels must be numeric values between 0 and 1"
        )
    if len(channels) == 3:
        channels.append(1.0)
    return tuple(channels)  # type: ignore[return-value]


def normalize_parameter_value(value: object) -> object:
    if isinstance(value, str) and value.startswith("#"):
        return rgba_from_hex(value)
    return value


def cleanup_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for block in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.node_groups,
        bpy.data.cameras,
        bpy.data.lights,
    ):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def append_material(blend_path: Path, material_name: str) -> bpy.types.Material:
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    existing = bpy.data.materials.get(material_name)
    if existing is not None:
        return existing

    material_dir = f"{blend_path}/Material/"
    bpy.ops.wm.append(
        directory=material_dir,
        filename=material_name,
        link=False,
    )

    material = bpy.data.materials.get(material_name)
    if material is None:
        raise RuntimeError(
            f"Material {material_name!r} could not be appended from {blend_path}"
        )
    return material


def import_obj(obj_path: Path) -> bpy.types.Object:
    if not obj_path.exists():
        raise FileNotFoundError(f"OBJ file not found: {obj_path}")

    existing_names = set(bpy.data.objects.keys())
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(
            filepath=str(obj_path),
            forward_axis="X",
            up_axis="Z",
        )
    else:
        bpy.ops.import_scene.obj(
            filepath=str(obj_path),
            axis_forward="X",
            axis_up="Z",
        )
    new_objects = [
        obj for obj in bpy.context.selected_objects if obj.name not in existing_names
    ]
    mesh_objects = [obj for obj in new_objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError(f"No mesh object was imported from {obj_path}")
    if len(mesh_objects) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in mesh_objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objects[0]
        bpy.ops.object.join()
        return bpy.context.view_layer.objects.active
    return mesh_objects[0]


def set_active_object(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def assign_material(obj: bpy.types.Object, material: bpy.types.Material) -> None:
    if obj.data.materials:
        obj.data.materials[0] = material
        for index in range(1, len(obj.data.materials)):
            obj.data.materials[index] = material
    else:
        obj.data.materials.append(material)


def find_group_node(
    material: bpy.types.Material, group_name: str
) -> bpy.types.ShaderNodeGroup:
    if not material.use_nodes or material.node_tree is None:
        raise RuntimeError(f"Material {material.name!r} does not use shader nodes")

    for node in material.node_tree.nodes:
        if node.type == "GROUP" and node.node_tree is not None:
            if node.name == group_name or node.node_tree.name == group_name:
                return node

    for node in material.node_tree.nodes:
        if node.type == "GROUP":
            return node

    raise RuntimeError(
        f"No group node was found in material {material.name!r} to set parameters"
    )


def apply_group_inputs(
    material: bpy.types.Material, group_name: str, params: dict[str, object]
) -> None:
    group_node = find_group_node(material, group_name)
    for socket_name, raw_value in params.items():
        socket = group_node.inputs.get(socket_name)
        if socket is None:
            raise RuntimeError(
                f"Group input {socket_name!r} was not found on material {material.name!r}"
            )
        socket.default_value = normalize_parameter_value(raw_value)


def ensure_uvs(obj: bpy.types.Object, angle_limit_degrees: float, island_margin: float) -> None:
    set_active_object(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(angle_limit_degrees),
        island_margin=island_margin,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def configure_cycles(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.render.bake.margin = 16
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.target = "IMAGE_TEXTURES"


def configure_cycles_device() -> str:
    scene = bpy.context.scene
    preferences = bpy.context.preferences.addons["cycles"].preferences

    compute_backends = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
    enabled_backend: str | None = None

    for backend in compute_backends:
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
        except TypeError:
            continue

        gpu_devices = [device for device in preferences.devices if device.type != "CPU"]
        if gpu_devices:
            for device in preferences.devices:
                device.use = device.type != "CPU"
            scene.cycles.device = "GPU"
            enabled_backend = backend
            break

    if enabled_backend is None:
        try:
            preferences.compute_device_type = "NONE"
            preferences.get_devices()
        except TypeError:
            pass
        for device in getattr(preferences, "devices", []):
            device.use = device.type == "CPU"
        scene.cycles.device = "CPU"
        return "CPU"

    return enabled_backend


def prepare_image(
    name: str,
    size: int,
    is_data: bool,
    generated_color: tuple[float, float, float, float] | None = None,
) -> bpy.types.Image:
    image = bpy.data.images.new(
        name=name,
        width=size,
        height=size,
        alpha=True,
        float_buffer=False,
        is_data=is_data,
    )
    if generated_color is None:
        generated_color = (
            (0.5, 0.5, 1.0, 1.0) if is_data else (0.0, 0.0, 0.0, 1.0)
        )
    image.generated_color = generated_color
    if is_data:
        image.colorspace_settings.name = "Non-Color"
    else:
        image.colorspace_settings.name = "sRGB"
    return image


def attach_bake_node(
    material: bpy.types.Material, image: bpy.types.Image
) -> bpy.types.ShaderNodeTexImage:
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.select = True
    material.node_tree.nodes.active = node
    return node


def remove_node(material: bpy.types.Material, node: bpy.types.Node) -> None:
    material.node_tree.nodes.remove(node)


def save_image(image: bpy.types.Image, output_path: Path) -> None:
    image.filepath_raw = str(output_path)
    image.file_format = "PNG"
    image.save()


def export_processed_obj(obj: bpy.types.Object, output_path: Path) -> None:
    set_active_object(obj)
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=str(output_path),
            export_selected_objects=True,
            export_materials=False,
            forward_axis="X",
            up_axis="Z",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=str(output_path),
            use_selection=True,
            use_materials=False,
            axis_forward="X",
            axis_up="Z",
        )


def bake_color(
    obj: bpy.types.Object,
    material: bpy.types.Material,
    image: bpy.types.Image,
    margin: int,
) -> None:
    set_active_object(obj)
    bake_node = attach_bake_node(material, image)
    scene = bpy.context.scene
    scene.render.bake.margin = margin
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE")
    remove_node(material, bake_node)


def bake_normal(
    obj: bpy.types.Object,
    material: bpy.types.Material,
    image: bpy.types.Image,
    margin: int,
) -> None:
    set_active_object(obj)
    bake_node = attach_bake_node(material, image)
    scene = bpy.context.scene
    scene.render.bake.margin = margin
    scene.render.bake.use_clear = False
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
    remove_node(material, bake_node)


def sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def main(argv: list[str]) -> None:
    args = parse_args(argv)

    obj_path = Path(args.obj).expanduser().resolve()
    blend_path = Path(args.blend).expanduser().resolve()
    material_config_path = Path(args.material_config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    material_name, material_params = load_material_config(material_config_path)

    cleanup_scene()
    configure_cycles(args.samples)
    compute_device = configure_cycles_device()

    material = append_material(blend_path, material_name).copy()
    material.name = f"{material_name}_instance"
    assignable_material_name = material.name
    apply_group_inputs(material, material_name, material_params)

    obj = import_obj(obj_path)
    obj.name = sanitize_name(obj_path.stem)
    assign_material(obj, material)
    ensure_uvs(obj, args.uv_angle_limit, args.smart_margin)

    args.suffix = f"_{sanitize_name(args.suffix)}" if args.suffix else ""
    base_name = f"{sanitize_name(obj.name)}_{sanitize_name(material_name)}{args.suffix}"
    color_image = prepare_image(f"{base_name}_color", args.image_size, is_data=False)
    normal_image = prepare_image(
        f"{base_name}_normal",
        args.image_size,
        is_data=True,
        generated_color=args.normal_background_color,
    )

    bake_color(obj, material, color_image, args.margin)
    bake_normal(obj, material, normal_image, args.margin)

    color_path = output_dir / f"{base_name}_color.png"
    normal_path = output_dir / f"{base_name}_normal.png"
    obj_path_out = output_dir / f"{base_name}_uv.obj"
    save_image(color_image, color_path)
    save_image(normal_image, normal_path)
    export_processed_obj(obj, obj_path_out)

    print(f"Imported OBJ: {obj_path}")
    print(f"Material config: {material_config_path}")
    print(f"Applied material: {assignable_material_name}")
    print(f"Cycles device: {compute_device}")
    print(f"Exported UV mesh: {obj_path_out}")
    print(f"Saved color map: {color_path}")
    print(f"Saved normal map: {normal_path}")


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    main(argv)
