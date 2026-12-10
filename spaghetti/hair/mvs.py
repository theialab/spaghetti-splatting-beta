import collections
import math
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from spaghetti.hair.guides import (
    CELL_MM, DOWN, GRAPH_K, HAIR_VOTE_SHARE, KEEP_COS, LOOKUP_CHUNK, MASK_THRESHOLD, SIGN_SEED, SIGN_TRIALS,
    SMOOTH_PASSES, SMOOTH_RADIUS_SIGMAS, SMOOTH_SIGMA_MM, VOXEL_MM, XI_MAX, cell_centres, connect_components,
    global_sign, gravity_flip, hair_mask, knn_edges, orient_points, project_points, smooth_directions, traced_guides,
    training_cameras, voxelize)
from spaghetti.hair.head import head_grid_lookup, load_head_grid, load_obj
from spaghetti.hair.head_grid import inside_mesh
from spaghetti.hair.inputs import image_over_white
from spaghetti.hair.regularizers import orientation_confidence
from spaghetti.hair.strands import UNITS_PER_MM

# MVS start of Dr.Hair: a raw mesh of COLMAP from the known cameras, its hair vote, then oriented points of the Gabor maps.
SIFT_MAX_IMAGE_SIZE = 1200           # SIFT at the full image width
AUTO_SOURCE_COUNT = 20               # source views of a view, as "__auto__, 20" of COLMAP; also the fallback count
AUTO_MIN_TRIANGULATION_ANGLE_DEG = 1.0  # PatchMatchStereo.min_triangulation_angle of COLMAP
AUTO_ANGLE_PERCENTILE = 75.0         # percentile of the triangulation angles of two views in COLMAP
FALLBACK_DEPTH_RANGE = (6.0, 11.0)   # depth range of a view without source views: camera distance 8.5 -+ scene radius 2.5
PMVS_OPTION = "option-all"           # option file of the PMVS workspace of image_undistorter
DEPTH_TOL_MM = 2.0                   # a view sees a point within this distance of the depth of the raw mesh
MERGE_VOXEL_MM = 1.0                 # the hair pixels of all views merge in voxels of this size
N_EFF_MIN = 3.0                      # an oriented point needs this effective number of views
RAW_MESH_NAME = "raw_mesh.ply"       # raw mesh in the MVS folder
HAIR_VOTE_NAME = "raw_mesh_hair_vote.npz"  # hair flags of the raw-mesh vertices in the MVS folder


# Run one COLMAP command with its output in log; an exit code other than 0 stops the run.
def run_colmap(colmap: str, step: str, arguments: list, log: Path) -> None:
    command = [colmap, step, *[str(argument) for argument in arguments]]
    with open(log, "w") as handle:
        handle.write(" ".join(command) + "\n")
        handle.flush()
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    if result.returncode != 0:
        raise RuntimeError(f"colmap {step} exited with {result.returncode}; see {log}")


# Shortest text of a float that reads back to the same value.
def number(value) -> str:
    return repr(float(value))


# COLMAP quaternion (qw, qx, qy, qz) of a rotation matrix.
def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


# Images (image id, name, camera id) and the camera id of a COLMAP database.
def database_images(database: Path):
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    images = connection.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
    camera_id = connection.execute("SELECT camera_id FROM cameras").fetchall()[0][0]
    connection.close()
    return images, camera_id


# Text model of the known camera and the known pose of each image, with no point.
def write_known_model(path: Path, images, camera_id: int, K, width: int, height: int, poses: dict) -> None:
    path.mkdir()
    with open(path / "cameras.txt", "w") as handle:
        handle.write(f"{camera_id} PINHOLE {width} {height} {number(K[0, 0])} {number(K[1, 1])} "
                     f"{number(K[0, 2])} {number(K[1, 2])}\n")
    with open(path / "images.txt", "w") as handle:
        for image_id, name, image_camera_id in images:
            rotation, centre = poses[Path(name).stem]
            q = rotmat2qvec(rotation)
            t = -rotation @ centre
            handle.write(f"{image_id} {' '.join(number(v) for v in q)} {' '.join(number(v) for v in t)} "
                         f"{image_camera_id} {name}\n\n")
    (path / "points3D.txt").write_text("")


# Triangulation angle of a point seen from two camera centres, as COLMAP computes it.
def triangulation_angle(centre1, centre2, point) -> float:
    baseline2 = sum((a - b) ** 2 for a, b in zip(centre1, centre2))
    ray1 = sum((p - c) ** 2 for p, c in zip(point, centre1))
    ray2 = sum((p - c) ** 2 for p, c in zip(point, centre2))
    denominator = 2.0 * math.sqrt(ray1 * ray2)
    if denominator == 0.0:
        return 0.0
    angle = math.acos(min(max((ray1 + ray2 - baseline2) / denominator, -1.0), 1.0))
    return min(angle, math.pi - angle)


# Possible source views {view: {view: shared point count}} of each view of a sparse model, as "__auto__" of COLMAP.
def possible_sources(model_path: Path) -> dict:
    import pycolmap
    model = pycolmap.Reconstruction(str(model_path))
    names = {image_id: Path(image.name).stem for image_id, image in model.images.items()}
    centres = {}
    for image_id, image in model.images.items():
        pose = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        rotation = pose.rotation.matrix()
        centres[image_id] = tuple(float(v) for v in -rotation.T @ np.asarray(pose.translation))
    shared = collections.defaultdict(collections.Counter)
    angles = collections.defaultdict(lambda: collections.defaultdict(list))
    for point in model.points3D.values():
        track = [element.image_id for element in point.track.elements]
        xyz = tuple(float(v) for v in point.xyz)
        for i in range(len(track)):
            for j in range(i):
                first, second = track[i], track[j]
                if first == second:
                    continue
                angle = triangulation_angle(centres[first], centres[second], xyz)
                shared[first][second] += 1
                shared[second][first] += 1
                angles[first][second].append(angle)
                angles[second][first].append(angle)
    minimum = math.radians(AUTO_MIN_TRIANGULATION_ANGLE_DEG)
    return {name: {names[other]: count for other, count in shared[image_id].items()
                   if np.percentile(angles[image_id][other], AUTO_ANGLE_PERCENTILE) >= minimum}
            for image_id, name in names.items()}


# First count items of std::partial_sort of libstdc++ with the comparator greater; ties keep the order of COLMAP.
def colmap_partial_sort(items, count: int, greater):
    values = list(items)

    # Move value up from hole to its place in the heap.
    def push_heap(hole: int, top: int, value) -> None:
        parent = (hole - 1) // 2
        while hole > top and greater(values[parent], value):
            values[hole] = values[parent]
            hole = parent
            parent = (hole - 1) // 2
        values[hole] = value

    # Move value down from hole in a heap of length items.
    def adjust_heap(hole: int, length: int, value) -> None:
        top = hole
        child = hole
        while child < (length - 1) // 2:
            child = 2 * (child + 1)
            if greater(values[child], values[child - 1]):
                child -= 1
            values[hole] = values[child]
            hole = child
        if (length & 1) == 0 and child == (length - 2) // 2:
            child = 2 * (child + 1)
            values[hole] = values[child - 1]
            hole = child - 1
        push_heap(hole, top, value)

    # Move the top of the heap to result and the item at result into the heap.
    def pop_heap(last: int, result: int) -> None:
        value = values[result]
        values[result] = values[0]
        adjust_heap(0, last, value)

    if count >= 2:
        parent = (count - 2) // 2
        while True:
            adjust_heap(parent, count, values[parent])
            if parent == 0:
                break
            parent -= 1
    for index in range(count, len(values)):
        if greater(values[index], values[0]):
            pop_heap(count, index)
    last = count
    while last > 1:
        last -= 1
        pop_heap(last, last)
    return values[:count]


# AUTO_SOURCE_COUNT training views with the smallest angle between the camera viewing axes (ties: by name).
def fallback_sources(view: str, names, rotations) -> list:
    axes = rotations[:, 2, :]
    index = names.index(view)
    angle = np.degrees(np.arccos(np.clip(axes @ axes[index], -1.0, 1.0)))
    order = sorted((j for j in range(len(names)) if j != index), key=lambda j: (angle[j], names[j]))
    return [names[j] for j in order[:AUTO_SOURCE_COUNT]]


# Views of the PMVS workspace in the order of its images (bundle.rd.out.list.txt).
def pmvs_order(pmvs: Path) -> list:
    return [Path(line.strip()).stem for line in (pmvs / "bundle.rd.out.list.txt").read_text().splitlines()
            if line.strip()]


# Source lists of the PMVS workspace (vis.dat, patch-match configurations); returns the views without source views.
def write_source_lists(pmvs: Path, possible: dict, names, rotations) -> list:
    order = pmvs_order(pmvs)
    index = {name: position for position, name in enumerate(order)}
    image = {name: f"{position:08d}.jpg" for position, name in enumerate(order)}
    lists = {}
    for name in order:
        ordered = sorted(possible[name].items(), key=lambda pair: index[pair[0]])
        chosen = colmap_partial_sort(ordered, min(len(ordered), AUTO_SOURCE_COUNT),
                                     lambda first, second: first[1] > second[1])
        lists[name] = [other for other, _ in chosen]
    fallback = sorted(name for name in order if not lists[name])
    for name in fallback:
        lists[name] = fallback_sources(name, names, rotations)
    (pmvs / "vis.dat").rename(pmvs / "vis.dat.colmap")
    with open(pmvs / "vis.dat", "w") as handle:
        handle.write(f"VISDATA\n{len(order)}\n")
        for position, name in enumerate(order):
            handle.write(f"{position} {len(lists[name])} {' '.join(str(index[s]) for s in lists[name])}\n")

    # Configuration lines of patch_match_stereo: the image and its source images.
    def config(views) -> str:
        return "".join(f"{image[view]}\n{', '.join(image[s] for s in lists[view])}\n" for view in views)
    (pmvs / "patch-match_auto.cfg").write_text(config([name for name in order if name not in fallback]))
    (pmvs / "patch-match_fallback.cfg").write_text(config(fallback))
    return fallback


# Raw mesh of COLMAP from the training images over white and the known cameras: SIFT, MVS, fusion and Delaunay mesh.
def colmap_raw_mesh(scene: Path, folder: Path, colmap: str) -> None:
    names, K, rotations, centres, (width, height) = training_cameras(scene)
    images, logs, sparse = folder / "images", folder / "logs", folder / "sparse"
    for directory in (images, logs, sparse):
        directory.mkdir(parents=True)
    for name in names:
        Image.fromarray(image_over_white(scene / "train" / f"{name}.png")).save(images / f"{name}.png")
    database = sparse / "database.db"
    camera = ",".join(number(value) for value in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    run_colmap(colmap, "feature_extractor", [
        "--database_path", database, "--image_path", images, "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "PINHOLE", "--ImageReader.camera_params", camera,
        "--SiftExtraction.use_gpu", "1", "--SiftExtraction.max_image_size", str(SIFT_MAX_IMAGE_SIZE)],
        logs / "feature_extractor.log")
    run_colmap(colmap, "exhaustive_matcher", ["--database_path", database, "--SiftMatching.use_gpu", "1"],
               logs / "exhaustive_matcher.log")
    image_rows, camera_id = database_images(database)
    write_known_model(sparse / "known", image_rows, camera_id, K, width, height,
                      {name: (rotations[i], centres[i]) for i, name in enumerate(names)})
    (sparse / "triangulated").mkdir()
    run_colmap(colmap, "point_triangulator", [
        "--database_path", database, "--image_path", images, "--input_path", sparse / "known",
        "--output_path", sparse / "triangulated"], logs / "point_triangulator.log")
    undistorted, dense = folder / "undistorted", folder / "dense"
    run_colmap(colmap, "image_undistorter", [
        "--image_path", images, "--input_path", sparse / "triangulated", "--output_path", undistorted,
        "--output_type", "COLMAP", "--copy_policy", "soft-link"], logs / "image_undistorter.log")
    run_colmap(colmap, "image_undistorter", [
        "--image_path", images, "--input_path", sparse / "triangulated", "--output_path", dense,
        "--output_type", "PMVS"], logs / "image_undistorter_pmvs.log")
    pmvs = dense / "pmvs"
    fallback = write_source_lists(pmvs, possible_sources(undistorted / "sparse"), names, rotations)
    # The depth ranges of the views with source views come from the sparse points of bundle.rd.out.
    common = ["--workspace_path", pmvs, "--workspace_format", "PMVS", "--pmvs_option_name", PMVS_OPTION,
              "--PatchMatchStereo.geom_consistency", "true"]
    run_colmap(colmap, "patch_match_stereo", [*common, "--config_path", pmvs / "patch-match_auto.cfg"],
               logs / "patch_match_stereo.log")
    if fallback:
        run_colmap(colmap, "patch_match_stereo", [
            *common, "--config_path", pmvs / "patch-match_fallback.cfg",
            "--PatchMatchStereo.depth_min", number(FALLBACK_DEPTH_RANGE[0]),
            "--PatchMatchStereo.depth_max", number(FALLBACK_DEPTH_RANGE[1])], logs / "patch_match_stereo_fallback.log")
    stereo = pmvs / f"stereo-{PMVS_OPTION}"
    missing = [name for position, name in enumerate(pmvs_order(pmvs))
               if not all((stereo / kind / f"{position:08d}.jpg.geometric.bin").is_file()
                          for kind in ("depth_maps", "normal_maps"))]
    if missing:
        raise RuntimeError(f"patch_match_stereo gave no geometric depth map for the views {missing}")
    # Without bundle.rd.out, stereo_fusion reads the neighbour views of vis.dat.
    (pmvs / "bundle.rd.out").rename(pmvs / "bundle.rd.out.patch_match")
    run_colmap(colmap, "stereo_fusion", [
        "--workspace_path", pmvs, "--workspace_format", "PMVS", "--pmvs_option_name", PMVS_OPTION,
        "--input_type", "geometric", "--output_path", folder / "fused.ply"], logs / "stereo_fusion.log")
    delaunay = folder / "delaunay"
    delaunay.mkdir()
    shutil.copytree(undistorted / "sparse", delaunay / "sparse")
    (delaunay / "fused.ply").symlink_to(Path("..") / "fused.ply")
    (delaunay / "fused.ply.vis").symlink_to(Path("..") / "fused.ply.vis")
    run_colmap(colmap, "delaunay_mesher", [
        "--input_path", delaunay, "--input_type", "dense", "--output_path", folder / RAW_MESH_NAME],
        logs / "delaunay_mesher.log")


# Vertices [V, 3] float64 and triangles [F, 3] int64 of a PLY mesh (Open3D).
def read_raw_mesh(path: Path):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)


# Ray-casting scene of Open3D (Embree, CPU) of a triangle mesh, in float32.
def raycasting_scene(vertices: np.ndarray, faces: np.ndarray):
    import open3d as o3d
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    return rays


# Camera-z depth [H, W], face ids and barycentric uv of one ray through each pixel centre of a view.
def cast_view(rays, K, rotation, centre, width: int, height: int) -> dict:
    import open3d as o3d
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    camera_dirs = np.stack(((xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)), axis=-1)
    world_dirs = camera_dirs @ rotation            # each direction: R_c2w d = R_w2c^T d
    origins = np.broadcast_to(centre, world_dirs.shape)
    hits = rays.cast_rays(o3d.core.Tensor(np.concatenate((origins, world_dirs), axis=-1).astype(np.float32)))
    return {"depth": hits["t_hit"].numpy(), "ids": hits["primitive_ids"].numpy(),
            "uvs": hits["primitive_uvs"].numpy()}


# Hair flags [V] of the raw-mesh vertices: a vertex is hair when most of the views that see it see hair there.
def mesh_hair_vote(vertices: np.ndarray, faces: np.ndarray, scene: Path, masks: Path) -> np.ndarray:
    rays = raycasting_scene(vertices, faces)
    names, K, rotations, centres, (width, height) = training_cameras(scene)
    tolerance = DEPTH_TOL_MM * UNITS_PER_MM
    seeing = np.zeros(len(vertices), dtype=np.int16)
    over_hair = np.zeros(len(vertices), dtype=np.int16)
    for index, name in enumerate(names):
        depth = cast_view(rays, K, rotations[index], centres[index], width, height)["depth"]
        mask = hair_mask(masks, name, width, height)
        z, px, py, inside = project_points(vertices, K, rotations[index], centres[index], width, height)
        sees = inside.copy()
        sees[inside] = np.abs(z[inside] - depth[py[inside], px[inside]]) <= tolerance
        seeing += sees
        over_hair += sees & (mask[py, px] >= MASK_THRESHOLD)
    return (seeing > 0) & (over_hair >= HAIR_VOTE_SHARE * seeing)


# MVS folder of a scene: the raw mesh of COLMAP and the hair vote of its vertices.
def write_mvs_folder(scene: Path, masks: Path, folder: Path, colmap: str) -> None:
    colmap_raw_mesh(scene, folder, colmap)
    vertices, faces = read_raw_mesh(folder / RAW_MESH_NAME)
    if len(faces) == 0:
        raise RuntimeError(f"the raw mesh {folder / RAW_MESH_NAME} has no face")
    np.savez(folder / HAIR_VOTE_NAME, hair=mesh_hair_vote(vertices, faces, scene, masks))


# 3D points [N, 3], at the rendered depth, of the hair pixels of one view whose raw-mesh hit lies on the hair region.
def hair_pixel_points(hits: dict, faces: np.ndarray, hair: np.ndarray, mask: np.ndarray, K: np.ndarray,
                      rotation: np.ndarray, centre: np.ndarray) -> np.ndarray:
    depth = hits["depth"]
    hit = np.isfinite(depth)
    uv = hits["uvs"][hit].astype(np.float64)
    weights = np.stack((1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]), axis=-1)
    region = np.zeros(depth.shape, dtype=bool)
    region[hit] = hair[faces[hits["ids"][hit].astype(np.int64), np.argmax(weights, axis=-1)]]
    rows, cols = np.nonzero(region & (mask >= MASK_THRESHOLD))
    camera = np.stack(((cols + 0.5 - K[0, 2]) / K[0, 0], (rows + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(rows))),
                      axis=1) * depth[rows, cols].astype(np.float64)[:, None]
    return centre + camera @ rotation               # each row: c + R_w2c^T (z d_camera)


# One point at the mean of the samples of each voxel; the grid starts at the minimum corner of the samples.
def merge_points(samples: np.ndarray, voxel: float) -> np.ndarray:
    keys = np.floor((samples - samples.min(axis=0)) / voxel).astype(np.int64)
    flat = np.ravel_multi_index(tuple(keys.T), tuple(keys.max(axis=0) + 1))
    _, member, counts = np.unique(flat, return_inverse=True, return_counts=True)
    member = member.reshape(-1)
    return np.stack([np.bincount(member, weights=samples[:, axis], minlength=len(counts)) for axis in range(3)],
                    axis=1) / counts[:, None]


# Gabor angle [H, W] (degrees, uint8) and confidence [H, W] (float32) of the orientation maps of one view.
def view_orientation_maps(folder: Path, name: str, width: int, height: int):
    angle = np.asarray(Image.open(folder / "angles" / f"{name}.png"))
    variance = np.load(folder / "vars" / f"{name}.npy")
    if angle.dtype != np.uint8 or angle.shape != (height, width) or variance.shape != (height, width):
        raise ValueError(f"{folder}: the maps of {name} are not 8-bit angles and variances of {width} x {height} pixels")
    return angle, orientation_confidence(torch.from_numpy(np.asarray(variance)).float()).numpy()


# Image direction t = (sin phi, cos phi) [N, 2] of Gabor angles phi (degrees), u right and v down.
def gabor_direction(phi_deg) -> np.ndarray:
    phi = np.radians(np.asarray(phi_deg, dtype=np.float64))
    return np.stack((np.sin(phi), np.cos(phi)), axis=-1)


# Pixel coordinates q [N, 2] of the points (OpenCV axes, origin at the image corner).
def image_coordinates(points: np.ndarray, K: np.ndarray, rotation: np.ndarray, centre: np.ndarray) -> np.ndarray:
    uvw = ((points - centre) @ rotation.T) @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


# Unit normal [N, 3] (world axes) of the plane of the camera centre and the image line through q along t.
def plane_normals(q: np.ndarray, t: np.ndarray, K: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    K_inv = np.linalg.inv(K)
    ones = np.ones((len(q), 1))
    r1 = np.concatenate((q, ones), axis=1) @ K_inv.T
    r2 = np.concatenate((q + t, ones), axis=1) @ K_inv.T
    normals = np.cross(r1, r2) @ rotation          # each row: R_v^T (r1 x r2)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


# Sums M = sum_v w_v n_v n_v^T, sum_v w_v and sum_v w_v^2 of the plane normals of each point.
class PlaneSums:

    def __init__(self, count: int):
        self.M = np.zeros((count, 3, 3))
        self.weight = np.zeros(count)
        self.weight_sq = np.zeros(count)

    # Add the normals and weights of one view; ids do not repeat.
    def add(self, ids: np.ndarray, normals: np.ndarray, weights: np.ndarray) -> None:
        self.M[ids] += weights[:, None, None] * normals[:, :, None] * normals[:, None, :]
        self.weight[ids] += weights
        self.weight_sq[ids] += weights ** 2


# Direction o [P, 3] (the eigenvector of the smallest eigenvalue of M) and n_eff = (sum w)^2 / sum w^2 [P] of each point.
def solve_planes(sums: PlaneSums):
    _, vectors = np.linalg.eigh(sums.M)
    n_eff = np.zeros(len(sums.weight))
    seen = sums.weight_sq > 0.0
    n_eff[seen] = sums.weight[seen] ** 2 / sums.weight_sq[seen]
    return vectors[:, :, 0], n_eff


# Oriented points [P, 3] (positions, directions; float64) of the MVS start: plane solve of the Gabor maps, then the sign.
def mvs_oriented_points(vertices, faces, hair, scene: Path, masks: Path, maps: Path):
    rays = raycasting_scene(vertices, faces)
    names, K, rotations, centres, (width, height) = training_cameras(scene)
    tolerance = DEPTH_TOL_MM * UNITS_PER_MM
    depths, hair_masks, samples = {}, {}, []
    for index, name in enumerate(names):
        hits = cast_view(rays, K, rotations[index], centres[index], width, height)
        depths[name], hair_masks[name] = hits["depth"], hair_mask(masks, name, width, height)
        samples.append(hair_pixel_points(hits, faces, hair, hair_masks[name], K, rotations[index], centres[index]))
    points = merge_points(np.concatenate(samples), MERGE_VOXEL_MM * UNITS_PER_MM)
    sums = PlaneSums(len(points))
    for index, name in enumerate(names):
        depth, mask = depths[name], hair_masks[name]
        z, px, py, inside = project_points(points, K, rotations[index], centres[index], width, height)
        sees = inside.copy()
        sees[inside] = np.abs(z[inside] - depth[py[inside], px[inside]]) <= tolerance
        sees[sees] = mask[py[sees], px[sees]] >= MASK_THRESHOLD
        ids = np.flatnonzero(sees)
        angle, confidence = view_orientation_maps(maps, name, width, height)
        q = image_coordinates(points[ids], K, rotations[index], centres[index])
        normals = plane_normals(q, gabor_direction(angle[py[ids], px[ids]]), K, rotations[index])
        sums.add(ids, normals, confidence[py[ids], px[ids]].astype(np.float64))
    directions, n_eff = solve_planes(sums)
    kept_ids = np.flatnonzero(n_eff >= N_EFF_MIN)
    if len(kept_ids) == 0:
        raise ValueError(f"no oriented point is seen by {N_EFF_MIN} effective views")
    positions = points[kept_ids]
    smoothed = smooth_directions(positions, directions[kept_ids], SMOOTH_SIGMA_MM * UNITS_PER_MM,
                                 SMOOTH_RADIUS_SIGMAS * SMOOTH_SIGMA_MM * UNITS_PER_MM, SMOOTH_PASSES)
    member, voxel_positions, voxel_directions = voxelize(positions, smoothed, VOXEL_MM * UNITS_PER_MM)
    edges = connect_components(voxel_positions, knn_edges(voxel_positions, GRAPH_K))
    signs = gravity_flip(global_sign(voxel_directions, edges, SIGN_TRIALS, XI_MAX, SIGN_SEED), voxel_directions, DOWN)
    oriented, keep = orient_points(smoothed, member, voxel_directions, signs, KEEP_COS)
    return points[kept_ids[keep]], oriented[keep]


# Omega of the MVS start: the cells inside the raw mesh and outside the head whose nearest raw-mesh vertex is hair.
def mesh_omega(dims, origin: np.ndarray, cell: float, vertices, faces, hair, head_grid: dict) -> np.ndarray:
    total = int(np.prod(dims))
    tree = cKDTree(vertices)
    candidates = []
    for start in range(0, total, LOOKUP_CHUNK):
        flat = np.arange(start, min(total, start + LOOKUP_CHUNK))
        centres = cell_centres(flat, dims, origin, cell)
        distance, _ = head_grid_lookup(head_grid, torch.from_numpy(centres.astype(np.float32)))
        outside = distance.numpy() > 0.0
        _, nearest = tree.query(centres[outside], k=1, workers=-1)
        candidates.append(flat[outside][hair[nearest]])
    candidates = np.concatenate(candidates)
    inside = inside_mesh(vertices, faces, cell_centres(candidates, dims, origin, cell))
    omega = np.zeros(total, dtype=bool)
    omega[candidates[inside]] = True
    return omega


# Guide strands of the MVS start from the raw mesh and the hair vote of folder.
@torch.no_grad()
def mvs_guide_strands(folder: Path, scene: Path, masks: Path, maps: Path, head_grid_path: Path, head_mesh: Path,
                      start_points_path: Path) -> dict:
    vertices, faces = read_raw_mesh(folder / RAW_MESH_NAME)
    hair = np.load(folder / HAIR_VOTE_NAME)["hair"].astype(bool)
    points = mvs_oriented_points(vertices, faces, hair, scene, masks, maps)
    cell = CELL_MM * UNITS_PER_MM
    origin = vertices.min(axis=0)
    dims = np.floor((vertices.max(axis=0) - origin) / cell).astype(np.int64) + 1
    omega = mesh_omega(dims, origin, cell, vertices, faces, hair, load_head_grid(head_grid_path, "cpu"))
    start_points = torch.load(start_points_path, map_location="cpu", weights_only=True)
    return traced_guides(omega, points, dims, origin, cell, load_obj(head_mesh, torch.float64), start_points,
                         np.float64, True)
