# norm2tex

<img src="./imgs/fig1.png" alt="drawing" width="600"/>

[![arXiv](https://shields.io)](https://arxiv.org/abs/2609.25398v1)

`norm2tex` converts baked tangent-space normal maps into pseudo-height data, which can be used by a tactile simulator that uses depth map as a core part of their rendering pipeline, such as Taxim. This repository includes an interactive MuJoCo example and scripts for generating training data.

As the pipeline was developed for Taxim, we provide the corresponding Taxim package; we will soon add additional wrappers for more modern tactile simulators like Tacchi soon!

## Install from the workspace

Use the same Python environment for all three packages. The sibling `mujoco-taxim` checkout must be on the **`norm2tex` branch**; that branch contains the TaximSensor integration that calls norm2tex. Check the branch, then install the local checkout first:

From the workspace root:

```
# install mujoco-taxim first
git clone https://github.com/utn-air/mujoco-taxim.git && cd mujoco-taxim && git checkout norm2tex && cd ..
python -m pip install -e ./mujoco-taxim
# now install norm2tex
python -m pip install -e ./norm2tex
```

Install the sampler separately when you want to run the material baking/data-generation scripts:

```powershell
python -m pip install -e ./norm2tex/TaximSampler
```

We provide our data generation script under `TaximSampler`, which randomly samples contacts on a given mesh (box, plane, sphere) plus local pose perturbations to generative a large number of tactile simulation data. It is used by `scripts/run_bake_material.py` (used for generating our classifier data) and `scripts/run_bake_material_rl.py` (used for our RL experiment). 

## Interactive normal-map example

Run the example from the workspace root:

```=
python ./norm2tex/examples/normal_map_test.py
```

The bundled scene and normal map are used by default. The target's color texture is specified in the MJCF scene. `--normal-map` selects its baked tangent-space normal PNG, which norm2tex converts to pseudo-height data. The renderer looks for a corresponding depth image beside the normal map (for example, `box_fabric_depth.png` for `box_fabric_normal.png`); if it is absent, the height map is generated from the normal map and saved there. Use `--no-normal-map` to run without this texture bump.

Useful options:

```text
--scene PATH                 MJCF scene XML
--normal-map PATH            Baked tangent-space normal PNG
--no-normal-map              Disable normal-map bump processing
--sensor-type {digit,gelsight_r1.5}
--background PATH             Optional Taxim .npz file containing an `f0` array
--background-index N          Select a frame from the background data
--gelmap PATH                 Optional calibrated 480 x 640 .npy gel map
--raster-backend {cuda,cpu}   CUDA is the default; unavailable CUDA falls back to CPU
--cuda-device N               CUDA device index (default 0)
--bump-scale-mm VALUE         Normal-map bump scale (default 0.5)
--bump-direction NAME         towards_sensor, away_from_sensor, or zero_centered
--no-preprocess-background    Disable background blur preprocessing
```

For example, to choose a different map and force CPU rasterization:

```powershell
python ./norm2tex/examples/normal_map_test.py `
  --normal-map ./path/to/object_normal.png `
  --raster-backend cpu
```

The CUDA raster backend requires a compatible NVIDIA driver and CuPy installation. The `mujoco-taxim` project provides a `cuda12` extra for CUDA 12 environments:

```
python -m pip install -e "./mujoco-taxim[cuda12]"
```
If CUDA is unavailable, it will fall back to CPU-based rendering.

The viewer controls move the simulated target: **R/F** move on X, **W/S** on Y, **D/A** on Z, and **J/K/L** rotate around the three axes. We offer "wood" and "fabric" as two examples, but it is easy to make new ones or add your custom model with corresponding UV-mapped normal map for quick visualization.

## Blender material baking and data generation

The `scripts/run_bake_material*.py` workflows call Blender in background mode. Install Blender and set `BLENDER_BIN` to the **Blender application executable**:

```
# e.g. on Windows Powershell
$env:BLENDER_BIN = 'C:\path\to\blender.exe'
```

This setting applies to the current PowerShell session. With Blender, `mujoco-taxim` on its `norm2tex` branch, `norm2tex`, and `TaximSampler` installed, run a workflow such as:

```
python ./norm2tex/scripts/run_bake_material.py --mesh-type plane --material-type fabric --generate-training-data
```

The runner's configured source mesh and Blender assets must exist before starting. Generated mesh and normal-map files are placed under `TaximSampler/mj_files/assets`; sampled WebDataset archives are written below the selected output directory. The RL variant is `scripts/run_bake_material_rl.py`.

If this work was helpful, please consider citing us:
```
@misc{bien2026norm2texaugmentingvisuotactilesimulations,
      title={Norm2Tex: Augmenting Visuo-Tactile Simulations with Texture}, 
      author={Seongjin Bien and Débora Oliveira Makowski and Roberto Calandra and Florian Walter and Wolfram Burgard},
      year={2026},
      eprint={2609.25398},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2609.25398}, 
}
```