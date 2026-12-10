import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from spaghetti.hair.head import HEAD_GRID_NAME

# Inputs of a hair run: the given files of the scene folder, and the derived files of the cache folder.
REPOSITORY = Path(__file__).resolve().parents[2]  # root of the repository
GENERAL_CONFIG = REPOSITORY / "configs" / "hair" / "general.yml"  # config of the general reconstruction of the guides
HEAD_MESH_NAME = "head_normalized.obj"   # head mesh of the scene folder
MASK_FOLDER = "masks"                    # mask folder of the scene folder
SCALP_FOLDER = "scalp"                   # scalp patch, optional FLAME head and FLAME regions of the scene folder
FLAME_MASKS_NAME = "FLAME_masks.pkl"     # vertex ids of the FLAME regions, in the scalp folder
START_POINTS_NAME = "start_points.pt"    # derived files of the cache folder
ORIENTATION_NAME = "orientation"
GENERAL_NAME = "general"
GUIDES_NAME = "guides.pt"
MVS_NAME = "mvs"
GUIDES_MVS_NAME = "guides_mvs.pt"
# Arguments of calc_orients: the argparse defaults of calc_orientation_maps.py of Gaussian Haircut.
ORIENTATION_ARGUMENTS = (0.4, 10, 1, 180, 1, 1, 1, 64)  # DoG sigmas, frequencies, filters, sigmas x, y, offsets, patch


# Cache folder of a run: cache_dir, else cache/<dataset>/<scene name> under the repository root.
def cache_folder(args) -> Path:
    if args.cache_dir:
        return Path(args.cache_dir)
    return REPOSITORY.joinpath("cache", *Path(args.src).parts[-2:])


# Head grid of a run: head_guard_grid_v1.pt of mask_dir when it exists, else the file of the cache folder.
def head_grid_file(args) -> Path:
    given = Path(args.mask_dir) / HEAD_GRID_NAME
    return given if given.is_file() else cache_folder(args) / HEAD_GRID_NAME


# Write a file or folder with write(temporary path), then rename it to path.
def write_atomic(path: Path, write) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(temporary)
    os.replace(temporary, path)


# Path of a derived file: the given path, else the cached file; write(path) makes the cached file when it is absent.
def derived_file(step: str, given: str, cached: Path, write) -> str:
    start = time.perf_counter()
    if given:
        path, state = Path(given), "given"
    elif cached.exists():
        path, state = cached, "loaded"
    else:
        cached.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(cached, write)
        path, state = cached, "computed"
    print(f"[inputs] {step}: {state} {path} ({time.perf_counter() - start:.1f} s)", flush=True)
    return str(path)


# 8-bit image over white of an RGBA image: rint(rgb alpha / 255 + 255 (1 - alpha / 255)).
def image_over_white(path: Path) -> np.ndarray:
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    alpha = rgba[..., 3:4].astype(np.float64)
    return np.rint(rgba[..., :3].astype(np.float64) * alpha / 255.0 + 255.0 * (1.0 - alpha / 255.0)).astype(np.uint8)


# Gabor orientation maps of the training views over white: angles/<view>.png (degrees) and vars/<view>.npy.
def write_orientation_maps(scene: Path, folder: Path) -> None:
    from spaghetti.hair.orientation import calc_orients
    with open(scene / "transforms_train.json") as handle:
        frames = json.load(handle)["frames"]
    extension = "" if Path(frames[0]["file_path"]).suffix else ".png"
    (folder / "angles").mkdir(parents=True)
    (folder / "vars").mkdir()
    for frame in frames:
        path = scene / (frame["file_path"] + extension)
        angles, variances, _ = calc_orients(image_over_white(path), *ORIENTATION_ARGUMENTS)
        Image.fromarray(angles.astype(np.uint8)).save(folder / "angles" / f"{path.stem}.png")
        np.save(folder / "vars" / f"{path.stem}.npy", variances.astype(np.float16))


# Folder of the general reconstruction of the guides; train.py trains it with configs/hair/general.yml unless it is done.
def general_reconstruction(scene: str, cache: Path) -> Path:
    start = time.perf_counter()
    folder = cache / GENERAL_NAME
    done = (folder / "checkpoints" / "latest.pt").is_file() and (folder / "eval.json").is_file()
    if not done:
        subprocess.run([sys.executable, str(REPOSITORY / "train.py"), "--config", str(GENERAL_CONFIG),
                        "--src", scene, "--dst", str(folder)], check=True)
    print(f"[inputs] general reconstruction: {'loaded' if done else 'computed'} {folder} "
          f"({time.perf_counter() - start:.1f} s)", flush=True)
    return folder


# Resolve the inputs of a hair run in args: the paths of the scene folder, then the derived files, computed into the cache.
def prepare_inputs(args) -> None:
    scene, cache = Path(args.src), cache_folder(args)
    args.cache_dir = str(cache)
    args.head_mesh_file = args.head_mesh_file or str(scene / HEAD_MESH_NAME)
    args.mask_dir = args.mask_dir or str(scene / MASK_FOLDER)
    head_mesh, masks, scalp = Path(args.head_mesh_file), Path(args.mask_dir), scene / SCALP_FOLDER

    # Write the start points of the scalp cut.
    def write_start_points(path):
        from spaghetti.hair.scalp import scalp_start_points
        torch.save(scalp_start_points(scene, head_mesh, masks, scalp, args.start_point_count), path)

    # Write the signed distance grid of the head.
    def write_head_grid(path):
        from spaghetti.hair.head_grid import head_distance_grid
        torch.save(head_distance_grid(head_mesh, scalp / FLAME_MASKS_NAME), path)

    # Write the raw mesh of COLMAP and its hair vote.
    def write_mvs(path):
        from spaghetti.hair.mvs import write_mvs_folder
        write_mvs_folder(scene, masks, path, args.colmap)

    # Write the guide strands of the general reconstruction or of the raw mesh.
    def write_guides(path):
        if mvs_start:
            from spaghetti.hair.mvs import mvs_guide_strands
            guides = mvs_guide_strands(source, scene, masks, Path(maps), head_grid_file(args), head_mesh,
                                       Path(args.start_points_file))
        else:
            from spaghetti.hair.guides import guide_strands
            guides = guide_strands(source / "checkpoints" / "latest.pt", scene, masks, head_grid_file(args), head_mesh,
                                   Path(args.start_points_file))
        torch.save(guides, path)

    mvs_start = args.guide_start == "mvs"
    cached_guides = cache / (GUIDES_MVS_NAME if mvs_start else GUIDES_NAME)
    args.start_points_file = derived_file("start points", args.start_points_file, cache / START_POINTS_NAME,
                                          write_start_points)
    guides_given = bool(args.guide_strands_file) or cached_guides.exists()
    if args.head_projection == "on" or not guides_given:
        grid = masks / HEAD_GRID_NAME
        derived_file("head grid", str(grid) if grid.is_file() else "", cache / HEAD_GRID_NAME, write_head_grid)
    maps = ""
    if args.orientation == "on" or (mvs_start and not guides_given):
        maps = derived_file("orientation maps", args.orientation_maps, cache / ORIENTATION_NAME,
                            lambda path: write_orientation_maps(scene, path))
    args.orientation_maps = maps if args.orientation == "on" else ""
    source = None
    if not guides_given:
        source = (Path(derived_file("MVS raw mesh", "", cache / MVS_NAME, write_mvs)) if mvs_start
                  else general_reconstruction(args.src, cache))
    args.guide_strands_file = derived_file("guide strands", args.guide_strands_file, cached_guides, write_guides)
