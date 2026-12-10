"""Convert a hair model of Cem Yuksel and the woman head to the frame of the GeomHair head prior.

Usage:
    python tools/hair/convert_yuksel.py --hair wCurly.hair --head woman.obj --prior head_prior.obj \
        --flame_masks FLAME_masks.pkl --dst <folder>

The folder gets strands.ply and head.obj (metres) for make_scene.py, and flame_head.obj: head_prior.obj registered
on the woman head, in the frame of the scene.
"""
import argparse
import math
import pickle
import struct
import warnings
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from make_scene import POINTS_PER_STRAND, normalize, read_obj, write_normalized_obj

# (x, y, z) of head_prior.obj = (y, z, x) of woman.obj. The rotation has no fit: the hair keeps its gravity direction.
WOMAN_TO_PRIOR = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
HEAD_GROUP, EYE_GROUP = "Hatun_Kafa", "Goz_Sol"  # name prefixes of the head group and the eye groups of woman.obj
CRANIUM_FRACTION = 0.3               # the cranium is the head above eye level + this fraction of (top - eye level)
ICP_START_SCALE = 0.00325            # metres per unit of woman.obj at the start of the ICP
ICP_MAX_ITERATIONS = 5000
ICP_TOLERANCE = 1e-9                 # the ICP stops when the RMS move of the cranium in one iteration is below this (m)
STIFFNESS_WEIGHTS = (100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5)  # weights of the non-rigid ICP, in this order
NICP_MAX_ITERATIONS = 10             # largest number of iterations for one stiffness weight
NICP_TOLERANCE = 1e-5                # the iterations of one stiffness weight stop below this RMS move (m)
NICP_GAMMA = 1.0                     # weight of the translation in the stiffness term
MAX_NORMAL_ANGLE_DEG = 60.0          # the non-rigid ICP rejects a correspondence above this normal angle
MAX_DISTANCE_M = 0.020               # the non-rigid ICP rejects a correspondence above this distance (m)


# Points [P, 3] float32 and point counts [N] of the strands of a .hair file; point 0 of a strand is its root.
def read_hair(path):
    data = Path(path).read_bytes()
    if data[:4] != b"HAIR":
        raise ValueError(f"{path} does not start with HAIR")
    strand_count, point_count, bits, default_segments = struct.unpack("<IIII", data[4:20])
    if not bits & 2:
        raise ValueError(f"{path} has no points array")
    offset = 128
    if bits & 1:
        segments = np.frombuffer(data, "<u2", strand_count, offset).astype(np.int64)
        offset += 2 * strand_count
    else:
        segments = np.full(strand_count, default_segments, np.int64)
    points = np.frombuffer(data, "<f4", 3 * point_count, offset).reshape(point_count, 3).copy()
    offset += 12 * point_count
    # The thickness, transparency and colour arrays follow when their bits are set.
    offset += sum(size * point_count for bit, size in ((4, 4), (8, 4), (16, 12)) if bits & bit)
    counts = segments + 1
    if offset != len(data) or int(counts.sum()) != point_count:
        raise ValueError(f"{path}: the arrays do not agree with the header")
    return points, counts


# Write the points [n, 3] as a binary little-endian PLY file with float x, y, z.
def write_ply_points(path, points) -> None:
    data = np.ascontiguousarray(points, dtype="<f4")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(data)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    with open(path, "xb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())


# Write the v records (%.17g, the exact float64 values) and the f records of a triangle mesh.
def write_obj(path, vertices, faces) -> None:
    with open(path, "x") as handle:
        np.savetxt(handle, np.asarray(vertices, np.float64), fmt="v %.17g %.17g %.17g")
        np.savetxt(handle, np.asarray(faces, np.int64) + 1, fmt="f %d %d %d")


# Unit normal of each face; the winding of the face sets the sign.
def face_normals(vertices, faces):
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


# Area-weighted unit normal of each vertex.
def vertex_normals(vertices, faces):
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals = np.zeros_like(vertices)
    for j in range(3):
        np.add.at(normals, faces[:, j], n)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


# Closest points on a triangle mesh; the float32 scene holds the vertices minus their mean.
class Surface:

    # Face normals and the raycasting scene of the mesh (vertices [n, 3], faces [m, 3]).
    def __init__(self, vertices, faces):
        self.offset = np.asarray(vertices, np.float64).mean(0)
        self.face_normals = face_normals(np.asarray(vertices, np.float64), np.asarray(faces, np.int64))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(np.asarray(vertices, np.float64) - self.offset, np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))

    # Closest points [n, 3] float64, their face ids [n] and the distances [n] of the points [n, 3].
    def closest(self, points):
        points = np.asarray(points, np.float64)
        result = self.scene.compute_closest_points(
            o3d.core.Tensor(np.ascontiguousarray(points - self.offset, np.float32)))
        closest = result["points"].numpy().astype(np.float64) + self.offset
        return closest, result["primitive_ids"].numpy().astype(np.int64), np.linalg.norm(points - closest, axis=1)


# Scale s and translation t that minimize sum |s x + t - y|^2 (Umeyama 1991 without the rotation).
def scale_translation(x, y):
    mean_x, mean_y = x.mean(0), y.mean(0)
    centred = x - mean_x
    s = float((centred * (y - mean_y)).sum() / (centred ** 2).sum())
    return s, mean_y - s * mean_x


# ICP of the points [n, 3] onto the surface with a fixed rotation: scale and translation from (s, t).
def scale_translation_icp(points, surface, s, t):
    moved = s * points + t
    iteration = 0
    for iteration in range(1, ICP_MAX_ITERATIONS + 1):
        target, _, _ = surface.closest(moved)
        step_s, step_t = scale_translation(moved, target)
        s, t = step_s * s, step_s * t + step_t
        new = s * points + t
        move = float(np.sqrt(((new - moved) ** 2).sum(1).mean()))
        moved = new
        if move < ICP_TOLERANCE:
            break
    return s, t, iteration


# Points [m, 3] of the polyline p [n, 3]: the points of p, and on each segment k equal steps (k from the largest piece).
def pad_polyline(p, m):
    p = np.asarray(p, np.float64)
    n = len(p)
    if not 2 <= n <= m:
        raise ValueError(f"a strand has {n} points; the padding needs 2 to {m} points")
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    k = np.zeros(n - 1, np.int64)
    for _ in range(m - n):
        k[np.argmax(length / (k + 1))] += 1
    segment = np.repeat(np.arange(n - 1), k + 1)
    j = np.arange(m - 1) - np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)
    w = (j / (k + 1)[segment])[:, None]
    q = np.empty((m, 3))
    q[:-1] = p[segment] + w * (p[segment + 1] - p[segment])
    q[-1] = p[-1]
    return q


# pad_polyline on each strand of the points [P, 3] with the point counts [N]: [N, m, 3] float64.
def pad_strands(points, counts, m):
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    padded = np.empty((len(counts), m, 3))
    for i, (start, n) in enumerate(zip(starts, counts)):
        padded[i] = pad_polyline(points[start:start + n], m)
    return padded


# Optimal-step non-rigid ICP (Amberg, Romdhani and Vetter, CVPR 2007) of the template (vertices, faces) onto the target.
def nonrigid_icp(vertices, faces, target_vertices, target_faces):
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    # Coordinates (v - c) / L: c the mean and L the bounding-box diagonal of the template.
    c = vertices.mean(0)
    diagonal = float(np.linalg.norm(vertices.max(0) - vertices.min(0)))
    template = (vertices - c) / diagonal
    target = Surface((np.asarray(target_vertices, np.float64) - c) / diagonal, target_faces)
    n = len(template)
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    incidence = sp.csr_matrix((np.tile([1.0, -1.0], len(edges)), (np.repeat(np.arange(len(edges)), 2), edges.ravel())),
                              shape=(len(edges), n))
    weighted = sp.kron(incidence, sp.diags([1.0, 1.0, 1.0, NICP_GAMMA]), format="csr")
    stiffness = (weighted.T @ weighted).tocsc()
    d = sp.csr_matrix((np.hstack([template, np.ones((n, 1))]).ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))),
                      shape=(n, 4 * n))
    x = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    moved = d @ x
    cos_max = math.cos(math.radians(MAX_NORMAL_ANGLE_DEG))
    for alpha in STIFFNESS_WEIGHTS:
        for _ in range(NICP_MAX_ITERATIONS):
            target_points, face_ids, distance = target.closest(moved)
            agree = (vertex_normals(moved, faces) * target.face_normals[face_ids]).sum(1) >= cos_max
            w = ((distance <= MAX_DISTANCE_M / diagonal) & agree).astype(np.float64)
            a = (alpha ** 2) * stiffness + (d.T @ sp.diags(w) @ d).tocsc()
            x = spla.spsolve(a, d.T @ (w[:, None] * target_points), permc_spec="MMD_AT_PLUS_A")
            new = d @ x
            move = float(np.sqrt(((new - moved) ** 2).sum(1).mean())) * diagonal
            moved = new
            if move < NICP_TOLERANCE:
                break
    return moved * diagonal + c


# Pair each FLAME eyeball with the woman eye part on the same side (sign of x); the pairs must be one to one.
def match_eyeballs(flame_means: dict, part_centres: dict) -> dict:
    pairs = {}
    for name, mean in flame_means.items():
        same = [part for part, centre in part_centres.items() if np.sign(centre[0]) == np.sign(mean[0]) != 0]
        if len(same) != 1:
            raise ValueError(f"{name}: {len(same)} woman eye parts have the same sign of x")
        pairs[name] = same[0]
    if len(set(pairs.values())) != len(pairs):
        raise ValueError(f"two FLAME eyeballs pair with one woman eye part: {pairs}")
    return pairs


# Write strands.ply, head.obj and flame_head.obj of a Yuksel hair model to a new or empty folder.
def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a Yuksel hair model and the woman head to the GeomHair frame")
    parser.add_argument("--hair", type=Path, required=True, help="hair model (.hair), for example wCurly.hair")
    parser.add_argument("--head", type=Path, required=True, help="woman.obj")
    parser.add_argument("--prior", type=Path, required=True, help="head_prior.obj of GeomHair (FLAME topology, metres)")
    parser.add_argument("--flame_masks", type=Path, required=True, help="FLAME_masks.pkl (the eyeball vertices)")
    parser.add_argument("--dst", type=Path, required=True, help="new or empty output folder")
    options = parser.parse_args()
    if options.dst.exists() and any(options.dst.iterdir()):
        raise SystemExit(f"{options.dst} is not empty")
    hair_points, counts = read_hair(options.hair)
    woman, woman_faces, groups = read_obj(options.head)
    prior, prior_faces, _ = read_obj(options.prior)
    with open(options.flame_masks, "rb") as handle, warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.VisibleDeprecationWarning)
        masks = {key: np.asarray(value, np.int64) for key, value in pickle.load(handle, encoding="latin1").items()}
    head_faces = np.char.startswith(groups, HEAD_GROUP)
    part_names = sorted(set(groups[np.char.startswith(groups, EYE_GROUP)].tolist()))
    if len(part_names) != 2:
        raise SystemExit(f"{options.head}: {len(part_names)} eye parts {part_names}; the conversion needs 2")
    head_ids = np.unique(woman_faces[head_faces])

    # Similarity: the fixed rotation, then an ICP of the woman cranium onto head_prior.obj without the eyeballs.
    rotated = woman @ WOMAN_TO_PRIOR.T
    part_ids = {name: np.unique(woman_faces[groups == name]) for name in part_names}
    part_centres = {name: 0.5 * (rotated[ids].min(0) + rotated[ids].max(0)) for name, ids in part_ids.items()}
    eye_middle = 0.5 * (part_centres[part_names[0]] + part_centres[part_names[1]])
    top = float(rotated[head_ids, 1].max())
    level = eye_middle[1] + CRANIUM_FRACTION * (top - eye_middle[1])
    cranium = head_ids[rotated[head_ids, 1] > level]
    eyeball = np.zeros(len(prior), bool)
    eyeball[masks["left_eyeball"]] = True
    eyeball[masks["right_eyeball"]] = True
    prior_head_faces = ~eyeball[prior_faces].any(1)
    flame_eye_middle = 0.5 * (prior[masks["left_eyeball"]].mean(0) + prior[masks["right_eyeball"]].mean(0))
    start = flame_eye_middle - ICP_START_SCALE * eye_middle
    s, t, iterations = scale_translation_icp(rotated[cranium], Surface(prior, prior_faces[prior_head_faces]),
                                             ICP_START_SCALE, start)
    print(f"similarity: {s * 1e3:.5f} mm per unit after {iterations} ICP iterations")

    # Points of woman.obj in metres, in the frame of head_prior.obj.
    def to_metres(v):
        return s * (np.asarray(v, np.float64) @ WOMAN_TO_PRIOR.T) + t

    strands = pad_strands(to_metres(hair_points), counts, POINTS_PER_STRAND).astype(np.float32)
    head = to_metres(woman)
    print(f"strands: {len(counts)} strands of {POINTS_PER_STRAND} points")

    # Registration: non-rigid ICP of the vertices out of the eyeballs; each eyeball moves to the eye part of its side.
    template = np.flatnonzero(~eyeball)
    local = np.full(len(prior), -1, np.int64)
    local[template] = np.arange(len(template))
    registered = prior.copy()
    registered[template] = nonrigid_icp(prior[template], local[prior_faces[prior_head_faces]], head,
                                        woman_faces[head_faces])
    centres = {name: 0.5 * (head[ids].min(0) + head[ids].max(0)) for name, ids in part_ids.items()}
    flame_means = {name: prior[masks[name]].mean(0) for name in ("left_eyeball", "right_eyeball")}
    for name, part in match_eyeballs(flame_means, centres).items():
        registered[masks[name]] += centres[part] - flame_means[name]

    options.dst.mkdir(parents=True, exist_ok=True)
    write_ply_points(options.dst / "strands.ply", strands.reshape(-1, 3))
    write_obj(options.dst / "head.obj", head, woman_faces)
    write_normalized_obj(options.dst / "flame_head.obj", normalize(registered), prior_faces)
    print(f"wrote {options.dst}: strands.ply, head.obj, flame_head.obj")


if __name__ == "__main__":
    main()
