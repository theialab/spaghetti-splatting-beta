import json
import math
import numpy as np
import torch
from pathlib import Path
from PIL import Image

from scene.cameras import Camera
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
from scene.dataset_readers import readColmapCameras
from spaghetti.args import SYNTHETIC_START_HALF_WIDTH, SYNTHETIC_START_POINTS
from utils.graphics_utils import focal2fov

from tqdm import tqdm

SH_C0 = 0.28209479177387814          # degree-0 spherical harmonic constant of 3DGS

# Convert a Camera to the view dict of the training loop.
def _cam_info_to_dict(cam, image_name):
    return {
        "image":            cam.original_image,
        "view_matrix":      cam.world_view_transform,
        "proj_matrix":      cam.full_proj_transform,
        "FoVx":             cam.FoVx,
        "FoVy":             cam.FoVy,
        "scaling_modifier": 1.0,
        "campos":           cam.camera_center,
        "img_height":       cam.image_height,
        "img_width":        cam.image_width,
        "frame_id":         image_name,
    }


# Convert an RGB PIL image to a [3, H, W] tensor in [0, 1].
def _pil_rgb_tensor(image):
    pixels = np.array(image).astype(np.float32) / 255.0
    if pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError(
            f"expected an RGB image, got shape {pixels.shape}")
    return torch.from_numpy(np.ascontiguousarray(pixels[..., :3])).permute(2, 0, 1)


# Convert an RGB PIL image, or an RGBA PIL image composited over black, to a float32 [3, H, W] tensor, without 8-bit quantization.
def _pil_rgba_over_black_tensor(image):
    if image.mode not in ("RGB", "RGBA"):
        raise ValueError(f"expected an RGB or RGBA image, got mode {image.mode}")
    pixels = np.array(image).astype(np.float32) / 255.0
    rgb = pixels[..., :3] * pixels[..., 3:4] if image.mode == "RGBA" else pixels
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)


# Load sparse/0/points3D.ply or .bin; return None when neither file exists.
def load_colmap_pcd(scene_path):
    from scene.colmap_loader import read_points3D_binary
    from scene.dataset_readers import BasicPointCloud, fetchPly

    sparse_dir = Path(scene_path) / "sparse" / "0"
    ply_path = sparse_dir / "points3D.ply"
    bin_path = sparse_dir / "points3D.bin"

    if not ply_path.exists():
        if not bin_path.exists():
            return None
        xyz, rgb, _ = read_points3D_binary(str(bin_path))
        # Write no PLY cache: the source dataset must not change.
        pcd = BasicPointCloud(
            points=xyz,
            colors=rgb.astype(np.float32) / 255.0,
            normals=np.zeros_like(xyz),
        )
    else:
        pcd = fetchPly(str(ply_path))

    return pcd


# The 3DGS random start of a synthetic scene, in memory, drawn in float32 from the run seed.
def synthetic_random_pcd(seed: int, half_width: float = SYNTHETIC_START_HALF_WIDTH):
    from scene.dataset_readers import BasicPointCloud

    generator = np.random.default_rng(seed)
    count = SYNTHETIC_START_POINTS
    xyz = (generator.random((count, 3), dtype=np.float32) * np.float32(2 * half_width)
           - np.float32(half_width))
    shs = generator.random((count, 3), dtype=np.float32) / np.float32(255.0)
    # 3DGS stores the start in a PLY with 8-bit colours and reads it back.
    rgb = ((shs * np.float32(SH_C0) + np.float32(0.5))
           * np.float32(255.0)).astype(np.uint8)
    return BasicPointCloud(
        points=xyz,
        colors=rgb.astype(np.float32) / np.float32(255.0),
        normals=np.zeros((count, 3), dtype=np.float32),
    )


# Load one split of a Mip-NeRF 360 scene from sparse/0 and a downsampled image folder.
def _load_mipnerf360_scene(split, args, default_images):
    images_subfolder = getattr(args, "images", None) or default_images
    scene_path = Path(args.src).resolve()
    sparse_dir = scene_path / "sparse" / "0"
    images_dir = scene_path / images_subfolder

    if not sparse_dir.exists():
        raise FileNotFoundError(f"No COLMAP output at {sparse_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"No images folder at {images_dir}")

    cam_extrinsics = read_extrinsics_binary(str(sparse_dir / "images.bin"))
    cam_intrinsics = read_intrinsics_binary(str(sparse_dir / "cameras.bin"))

    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        images_folder=str(images_dir),
    )

    cam_infos = sorted(cam_infos_unsorted, key=lambda c: c.image_name)

    # Every llffhold-th view is a test view; llffhold 0 puts every view in both splits.
    llffhold = getattr(args, "llffhold", 8)
    if llffhold == 0:
        selected = cam_infos
    elif split == "train":
        selected = [c for i, c in enumerate(cam_infos) if i % llffhold != 0]
    else:  # "test"
        selected = [c for i, c in enumerate(cam_infos) if i % llffhold == 0]

    training_data = []
    print("Processing cameras and images:")
    for i, cam_info in tqdm(enumerate(selected), total=len(selected)):
        image_tensor = _pil_rgb_tensor(cam_info.image)

        cam = Camera(
            colmap_id=i,
            R=cam_info.R, T=cam_info.T,
            FoVx=cam_info.FovX, FoVy=cam_info.FovY,
            image=image_tensor,
            image_name=cam_info.image_name,
            uid=i,
        )
        training_data.append(_cam_info_to_dict(cam, cam_info.image_name))

    return training_data


def load_indoors_scene(split, args):
    return _load_mipnerf360_scene(split, args, default_images="images_2")


def load_outdoors_scene(split, args):
    return _load_mipnerf360_scene(split, args, default_images="images_4")


# Load a split of a scene in the Blender format from transforms_{split}.json, with 8-bit RGBA composites over white.
def load_blender_scene(split, args):
    scene_path = Path(args.src).resolve()
    transforms_path = scene_path / f"transforms_{split}.json"
    with open(transforms_path) as f:
        contents = json.load(f)
    frames = contents["frames"]
    camera_keys = ("fl_x", "fl_y", "cx", "cy")
    key_counts = {sum(key in frame for key in camera_keys) for frame in frames}
    if len(key_counts) > 1 or key_counts - {0, len(camera_keys)}:
        raise ValueError(
            f"{transforms_path}: give all of {camera_keys} in each frame, "
            "or give none of them in any frame")
    per_view_cameras = key_counts == {len(camera_keys)}
    if not per_view_cameras:
        fov_x = contents["camera_angle_x"]
    extension = "" if Path(frames[0]["file_path"]).suffix else ".png"

    training_data = []
    for i, frame in enumerate(frames):
        image_path = scene_path / (frame["file_path"] + extension)

        # Change the camera axes of c2w from OpenGL (Y up, Z back) to COLMAP (Y down, Z forward).
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])  # the CUDA code (glm) reads R transposed
        T = w2c[:3, 3]

        rgba_u8 = np.array(Image.open(image_path).convert("RGBA"))
        rgba = rgba_u8 / 255.0
        alpha = rgba[:, :, 3:4]
        rgb = rgba[:, :, :3] * alpha + np.ones(3) * (1 - alpha)
        rgb_u8 = np.array(rgb * 255.0, dtype=np.uint8)
        height, width = rgb_u8.shape[:2]
        if per_view_cameras:
            # fl_x, fl_y, cx and cy are in pixels; the top-left pixel centre is at (0, 0).
            fov_x = focal2fov(frame["fl_x"], width)
            fov_y = focal2fov(frame["fl_y"], height)
            principal_point = (frame["cx"], frame["cy"])
        else:
            focal = width / (2 * math.tan(fov_x / 2))
            fov_y = focal2fov(focal, height)
            principal_point = None

        cam = Camera(
            colmap_id=i,
            R=R, T=T,
            FoVx=fov_x, FoVy=fov_y,
            image=_pil_rgb_tensor(Image.fromarray(rgb_u8)),
            image_name=image_path.stem,
            uid=i,
            principal_point=principal_point,
        )
        training_data.append(_cam_info_to_dict(cam, image_path.stem))
    return training_data


# Load a Fuzzy split: RGB images (or RGBA images over black) and optional no-loss weights.
def load_fuzzy_scene(split, args):
    images_subfolder = getattr(args, "images", None) or "images_4_masked"
    scene_path = Path(args.src).resolve()
    sparse_dir = scene_path / "sparse" / "0"
    images_dir = scene_path / images_subfolder
    noloss_subfolder = getattr(args, "noloss_masks", None)

    if not sparse_dir.exists():
        raise FileNotFoundError(f"No COLMAP output at {sparse_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"No images folder at {images_dir}")

    cam_extrinsics = read_extrinsics_binary(str(sparse_dir / "images.bin"))
    cam_intrinsics = read_intrinsics_binary(str(sparse_dir / "cameras.bin"))
    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        images_folder=str(images_dir),
    )
    cam_infos = sorted(cam_infos_unsorted, key=lambda c: c.image_name)

    if split == "train":
        selected = [c for i, c in enumerate(cam_infos) if i % 8 != 0]
    else:  # "test"
        selected = [c for i, c in enumerate(cam_infos) if i % 8 == 0]

    training_data = []
    print("Processing cameras and images:")
    for i, cam_info in tqdm(enumerate(selected), total=len(selected)):
        # FoVx comes from the vertical focal length and the width of the loaded image.
        width, height = cam_info.image.size
        focal_y = height / (2 * math.tan(cam_info.FovY / 2))

        cam = Camera(
            colmap_id=i,
            R=cam_info.R, T=cam_info.T,
            FoVx=focal2fov(focal_y, width), FoVy=cam_info.FovY,
            image=_pil_rgba_over_black_tensor(cam_info.image),
            image_name=cam_info.image_name,
            uid=i,
        )
        entry = _cam_info_to_dict(cam, cam_info.image_name)
        if noloss_subfolder is not None:
            entry["loss_weight"] = _noloss_weight(
                scene_path / noloss_subfolder / f"{cam_info.image_name}.png",
                entry["image"])
        training_data.append(entry)

    return training_data


# Return the [H, W] loss weight of one view: 0 where the no-loss mask PNG is 255, else 1.
def _noloss_weight(path, image):
    if not path.is_file():
        raise FileNotFoundError(f"No no-loss mask at {path}")
    mask = np.array(Image.open(path))
    if mask.shape != tuple(image.shape[1:]):
        raise ValueError(
            f"the no-loss mask {path} has the shape {mask.shape}, but the "
            f"image has the size {tuple(image.shape[1:])}")
    weight = torch.from_numpy((mask != 255).astype(np.float32))
    return weight.to(image.device)


_SCENE_LOADERS = {
    "indoors":   load_indoors_scene,
    "outdoors":  load_outdoors_scene,
    "blender":   load_blender_scene,
    "fuzzy":     load_fuzzy_scene,
}


def load_scene(scene_type, split, args):
    return _SCENE_LOADERS[scene_type](split, args)

