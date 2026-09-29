""" 
Copy of bake material for generating data for the Reinforcement Learning evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from random import choice
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
NORM2TEX_ROOT = Path(__file__).resolve().parents[1]
# Blender params
DEFAULT_BAKE_SCRIPT = NORM2TEX_ROOT / "blender" / "bake_procedural_material.py"
DEFAULT_BLEND_FILE = NORM2TEX_ROOT / "blender" / "woodProjection.blend"
DEFAULT_MATERIAL_CONFIG = NORM2TEX_ROOT / "blender" / "fabric.json"
DEFAULT_LABEL = "fabric"
DEFAULT_CONFIG: dict[str, Any] = {
    "obj": NORM2TEX_ROOT
        / "grasp_assets"
        / "box"
        / "assets"
        / "box.obj",
    "output_dir": NORM2TEX_ROOT
        / "TaximSampler"
        / "mj_files"
        / "assets",

    "config": DEFAULT_MATERIAL_CONFIG,
    "blend": DEFAULT_BLEND_FILE,
    "bake_script": DEFAULT_BAKE_SCRIPT,
    "blender_bin": os.environ.get("BLENDER_BIN", "blender"),
    "uv_angle_limit": 66.0,
    "samples": 64,
    "image_size": 512,
    "margin": 32,
    "smart_margin": 0.10,
    "normal_background_color": "0,0,0,1.0",
    "keep_temp": False,
    "overrides": {},
}

# TactoSampler params
DEFAULT_SAMPLE_SCRIPT = NORM2TEX_ROOT / "TaximSampler" / "entry_mesh_plane.py"
DEFAULT_SAMPLE_CONFIG: dict[str, Any] = {
    "sample_script": DEFAULT_SAMPLE_SCRIPT,
    "mp": "",
    "np": "",
    "bs": 0.1,
    "num_points": 8,
    "mesh_type": "plane",
    "val": False,
    "label": DEFAULT_LABEL,
    "max_workers": min(32, os.cpu_count() or 1),
}

def get_mesh_type_from_config(config: dict[str, Any]) -> str:
    if config.get("mesh_type"):
        return str(config["mesh_type"])

    obj_path = config["mp"]
    if "sphere" in str(obj_path):
        return "sphere"
    if "box" in str(obj_path):
        return "box"
    if "plane" in str(obj_path):
        return "plane"

    raise ValueError(f"Could not determine mesh type from obj path: {obj_path}")


def resolve_bake_obj_path(base_obj_path: Path, mesh_type: str) -> Path:
    if mesh_type == "sphere":
        sphere_size = "100"
        sphere_path = Path(str(base_obj_path).replace("box.obj", f"sphere_{sphere_size}.obj"))
        if not sphere_path.exists():
            return Path(str(base_obj_path).replace("box.obj", f"sphere.obj"))
        return sphere_path
    return Path(str(base_obj_path).replace("box.obj", f"{mesh_type}.obj"))


def load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return loaded


def build_temp_config(base_config_path: Path, overrides: dict[str, Any]) -> Path:
    config = load_json_object(base_config_path)
    parameters = config.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError(f"Config file is missing a 'parameters' object: {base_config_path}")

    merged_parameters = dict(parameters)
    merged_parameters.update(overrides)
    config["parameters"] = merged_parameters

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"{base_config_path.stem}_",
        suffix=".json",
        delete=False,
    ) as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
        return Path(handle.name)


def extract_temp_config_suffix(base_config_path: Path, temp_config_path: Path) -> str:
    expected_prefix = f"{base_config_path.stem}_"
    temp_stem = temp_config_path.stem
    if temp_stem.startswith(expected_prefix):
        return temp_stem[len(expected_prefix) :]
    return temp_stem


def sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def build_blender_command(
    config: dict[str, Any], temp_config_path: Path, temp_suffix: str
) -> list[str]:
    return [
        str(config["blender_bin"]),
        "--background",
        "--python",
        str(Path(config["bake_script"]).expanduser().resolve()),
        "--",
        "--obj",
        str(Path(config["obj"]).expanduser().resolve()),
        "--blend",
        str(Path(config["blend"]).expanduser().resolve()),
        "--material-config",
        str(temp_config_path),
        "--output-dir",
        str(Path(config["output_dir"]).expanduser().resolve()),
        "--uv-angle-limit",
        str(config["uv_angle_limit"]),
        "--samples",
        str(config["samples"]),
        "--image-size",
        str(config["image_size"]),
        "--margin",
        str(config["margin"]),
        "--normal-background-color",
        str(config["normal_background_color"]),
        "--suffix",
        temp_suffix,
    ]


def build_sample_command(config: dict[str, Any]) -> list[str]:
    mesh_type = get_mesh_type_from_config(config)
    command = [
        "python",
        str(config["sample_script"]),
        "-mp",
        str(config["mp"]),
        "-np",
        str(config["np"]),
        "-l",
        str(config["label"]),
        "--mesh_type",
        mesh_type,
        "-bs",
        str(config.get("bump_scale", 0.1)),
        "--num_points",
        str(config.get("num_points", 8)),
        "--output_dir",
        str(Path(config["sample_script"]).resolve().parent / "dataset" / "rl_train_raw")
    ]
    if config.get("val", False):
        command.append("--val")
    return command


def build_bake_output_paths(config: dict[str, Any], temp_suffix: str) -> dict[str, Path]:
    obj_path = Path(config["obj"]).expanduser().resolve()
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    material_name = load_json_object(Path(config["config"]).expanduser().resolve())["material"]
    if not isinstance(material_name, str) or not material_name:
        raise ValueError("Material config must define a non-empty 'material' string")

    suffix = f"_{sanitize_name(temp_suffix)}" if temp_suffix else ""
    base_name = f"{sanitize_name(obj_path.stem)}_{sanitize_name(material_name)}{suffix}"
    return {
        "obj": output_dir / f"{base_name}_uv.obj",
        "normal": output_dir / f"{base_name}_normal.png",
    }


def prepare_smooth_output(config: dict[str, Any], mesh_type: str) -> dict[str, Path]:
    """Stage an unmodified mesh using the filename pattern expected by the sampler."""
    source_obj_path = Path(config["obj"]).expanduser().resolve()
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    while True:
        key = uuid.uuid4().hex[:8]
        output_obj_path = output_dir / f"{sanitize_name(mesh_type)}_smooth_{key}_uv.obj"
        if not output_obj_path.exists():
            break

    shutil.copy2(source_obj_path, output_obj_path)
    return {
        "obj": output_obj_path,
        # An empty name tells entry_mesh_plane.py not to load a normal map.
        "normal": Path(""),
    }


def run_sample(config: dict[str, Any], mesh_path: Path, normal_map_path: Path, bump_scale: float, num_points: int) -> int:
    sample_config = dict(DEFAULT_SAMPLE_CONFIG)
    sample_config.update(config.get("sample", {}))
    sample_config["mp"] = mesh_path.name
    sample_config["np"] = normal_map_path.name
    sample_config["bump_scale"] = bump_scale
    sample_config["num_points"] = num_points

    command = build_sample_command(sample_config)
    print("Running sample command:")
    print(" ".join(command))
    completed = subprocess.run(command, check=False, cwd=str(Path(sample_config["sample_script"]).resolve().parent))
    return completed.returncode


def run_bake(config: dict[str, Any]) -> tuple[int, dict[str, Path] | None]:
    base_config_path = Path(config["config"]).expanduser().resolve()
    overrides = dict(config.get("overrides", {}))
    keep_temp = bool(config.get("keep_temp", False))

    temp_config_path = build_temp_config(base_config_path, overrides)
    temp_suffix = extract_temp_config_suffix(base_config_path, temp_config_path)
    output_paths = build_bake_output_paths(config, temp_suffix)
    command = build_blender_command(config, temp_config_path, temp_suffix)

    print(f"Base config: {base_config_path}")
    print(f"Temporary config: {temp_config_path}")
    print(f"Output suffix: {temp_suffix}")
    print(f"Applied overrides: {json.dumps(overrides, sort_keys=True)}")
    print("Running Blender command:")
    print(" ".join(command))

    try:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode, None
        return completed.returncode, output_paths
    finally:
        if keep_temp:
            print(f"Kept temporary config: {temp_config_path}")
        else:
            temp_config_path.unlink(missing_ok=True)

def build_iteration_config_kwarg(
    base_config: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    iteration_config = dict(base_config)
    iteration_config["overrides"] = dict(base_config.get("overrides", {}))
    iteration_config["sample"] = dict(base_config.get("sample", {}))

    for k,v in overrides.items():
        iteration_config["overrides"][k] = v
    return iteration_config

def run_samples_parallel(config: dict[str, Any], bake_outputs: list[dict[str, Path]], bump_scales: list[float], num_points: int) -> int:
    if not bake_outputs:
        return 0

    if bump_scales is None:
        print("No bump scales provided, defaulting to 0.2 for all samples")
        bump_scales = [0.2] * len(bake_outputs)
    sample_config = dict(DEFAULT_SAMPLE_CONFIG)
    sample_config.update(config.get("sample", {}))
    max_workers = int(sample_config.get("max_workers", 1))

    print(f"Running {len(bake_outputs)} sampling jobs with up to {max_workers} workers")
    futures = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for output_paths, bump_scale in zip(bake_outputs, bump_scales):
            future = executor.submit(
                run_sample,
                config,
                output_paths["obj"],
                output_paths["normal"],
                bump_scale,
                num_points
            )
            futures[future] = output_paths

        for future in as_completed(futures):
            output_paths = futures[future]
            exit_code = future.result()
            if exit_code != 0:
                print(
                    "Sample process failed for "
                    f"{output_paths['obj'].name} / {output_paths['normal'].name} "
                    f"with exit code {exit_code}"
                )
                return exit_code

    return 0

def get_overrides_for_fabric(mesh_type: str):
    overrides = []
    bump_scales = []

    # Settings for glasses
    thread_count = 1
    thickness = -0.4
    noise_bump = 0.2
    weave_bump = 0.8
    thread_noise = [85]
    #scales = [0.28, 0.3, 0.32] if mesh_type == "sphere" else [0.55, 0.6, 0.65]
    scales = [0.8, 0.85, 0.9] if mesh_type == "sphere" else [0.55, 0.6, 0.65]
    weave24_strength = [0.7, 1]
    thread_x_falloff = 2
    thread_y_falloff = 1.6
    fabric_bump_noise_factor = [0, 0.1] if mesh_type == "sphere" else [0.6, 0.9]
    # Build overrides 
    for scale in scales:
        for ws in weave24_strength:
            for tn in thread_noise:
                for fbnf in fabric_bump_noise_factor:
                    overrides.append({
                        "ThreadCount": thread_count,
                        "ThreadThickness": thickness,
                        "NoiseBumpStrength": noise_bump,
                        "WeaveBumpStrength": weave_bump,
                        "ThreadNoise": tn,
                        "ThreadXFalloff": thread_x_falloff,
                        "ThreadYFalloff": thread_y_falloff,
                        "Weave2Strength": ws,
                        "Weave4Strength": ws,
                        "Scale": scale,
                        "FabricBumpNoiseFactor": fbnf
                    })
                    bump_scales.append(0.15)
    return overrides, bump_scales

def get_overrides_for_wood(mesh_type:str):
    overrides = []
    bump_scales = []

    # 0.3 scale for sphere seems pretty good, zero noise since it makes it look too much like rock
    scale = [1] if mesh_type == "sphere" else [1] # 0.5 for plane, 1 for sphere seems to be a good starting point but might need to be adjusted
    noise_scale_factor = [1] if mesh_type == "sphere" else [1]#, 0.8, 1]#[1,2,3]
    voronoi_a = [2.4,6]#[3.2, 6]#[6,3,2]
    voronoi_b = [3.5,18]#,6,7,13]#[13,18,25]
    knot_scale = [250] if mesh_type == "sphere" else [2000] #[40,20]
    knot_bump_strength = [0]
    y_rot = 1.571 if mesh_type == "sphere" else 0
    x_scale = [20] if mesh_type == "sphere" else [10]
    seed = [0,0.8, 1.6]#,3,4,5,6,7,8,9]
    grain_lacunarity = [2] if mesh_type == "sphere" else [1.8]
    for s in scale:
        for ns in noise_scale_factor:
            for vb in voronoi_b:
                for va in voronoi_a:
                    for ks in knot_scale:
                        for kbs in knot_bump_strength:
                            for xs in x_scale:
                                for sd in seed:
                                    for gl in grain_lacunarity:
                                        override = {
                                            "Scale": s,
                                            "NoiseScaleA": ns*3.5,
                                            "NoiseScaleB": ns*2.5,
                                            "VoronoiA": va,
                                            "VoronoiB": vb,
                                            "KnotScale": ks,
                                            "NoiseDetail": 9,
                                            "KnotBumpStrength": kbs,
                                            "WoodBumpStrength": 0.5,
                                            "NoiseBumpStrength": 0.0,
                                            "YRotation": y_rot,
                                            "XScale": xs,
                                            "Seed": sd,
                                            "GrainLacunarity": gl
                                        }
                                        overrides.append(override)
                                        bump_scales.append(0.5)
    return overrides, bump_scales


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--mesh-type",
        type=str,
        default="box",
        choices=("plane", "box", "sphere"),
        help="mesh type",
    )
    argparser.add_argument(
        "--material-type",
        type=str,
        default="fabric",
        choices=("fabric", "wood", "smooth"),
        help="material type",
    )
    argparser.add_argument(
        "--generate-training-data",
        action="store_true",
        help="generate training data",
    )
    argparser.add_argument(
        "--num-points",
        type=int,
        default=8,
        help="number of sampling points",
    )

    argparser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help=(
            "number of independent sampling jobs to run for smooth material "
            "(jobs are limited to max_workers concurrently)"
        ),
    )

    args = argparser.parse_args()
    if args.repeat < 1:
        argparser.error("--repeat must be at least 1")

    mesh_type = args.mesh_type
    material_type = args.material_type
    
    config = dict(DEFAULT_CONFIG)
    config["image_size"] = 2048
    config["overrides"] = dict(DEFAULT_CONFIG["overrides"])
    config["sample"] = dict(DEFAULT_SAMPLE_CONFIG)
    config['sample']['label'] = material_type
    config["sample"]["mesh_type"] = mesh_type
    config['obj'] = resolve_bake_obj_path(Path(config['obj']), mesh_type)
    config['config'] = Path(str(config['config']).replace('fabric.json', f'{material_type}.json'))
    bake_outputs: list[dict[str, Path]] = []

    if material_type == "fabric":
        overrides, bump_scales = get_overrides_for_fabric(mesh_type)
    elif material_type == "wood":
        overrides, bump_scales = get_overrides_for_wood(mesh_type)
    else:
        bump_scales = [0.0] * args.repeat

    if material_type == "smooth":
        for _ in range(args.repeat):
            output_paths = prepare_smooth_output(config, mesh_type)
            bake_outputs.append(output_paths)
            print(f"Skipping bake for smooth material; staged mesh: {output_paths['obj']}")
    else:
        for override in overrides:
            iteration_config = build_iteration_config_kwarg(
                config,
                overrides=override,
            )
            print(override)
            exit_code, output_paths = run_bake(iteration_config)
            if exit_code != 0:
                print(f"Blender process exited with code {exit_code}. Stopping further runs.")
                raise SystemExit(exit_code)
            if output_paths is not None:
                bake_outputs.append(output_paths)
            
    if args.generate_training_data:
        sample_exit_code = run_samples_parallel(config, bake_outputs, bump_scales, num_points=args.num_points)
        if sample_exit_code != 0:
            raise SystemExit(sample_exit_code)

    raise SystemExit(0)
