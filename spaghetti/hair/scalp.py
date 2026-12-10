import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from spaghetti.hair.head import load_obj
from spaghetti.hair.strands import UNITS_PER_MM

# Scalp cut of Gaussian Haircut (extract_non_visible_head_scalp.py) on the scalp patch of Neural Haircut.
SCALP_PATCH_VERTICES = "new_scalp_vertex_idx.pth"  # FLAME vertex ids of the scalp patch, in the scalp folder
SCALP_PATCH_FACES = "new_scalp_faces.pth"          # faces of the scalp patch in patch vertex ids, in the scalp folder
CUT_MESH_NAME = "flame_head.obj"     # optional FLAME head of the scalp folder; the cut runs on it when it exists
HAIR_PROBABILITY_MIN = 0.5           # a patch vertex stays when its hair probability is above this value
SEEN_FRACTION_MIN = 0.1              # or when fewer than this fraction of the training views see it
MASK_DILATION = 5                    # side of the square that dilates the hair and body masks, in pixels
TRANSFER_DISTANCE = 3.0 * UNITS_PER_MM  # a head face takes a kept face of the cut mesh at most this far from its centroid
TIE_TOLERANCE = 1e-9                 # two faces tie when their distances differ by at most this value
SAMPLER_SEED = 0                     # seed of the sampling by area
# Symmetric vertices of the scalp patch: one kept flag for each pair of lists, then for each pair of vertices.
SYMMETRIC_LISTS = (
    ([327, 304, 286, 264, 247, 235], [94, 114, 140, 156, 184, 201]),
    ([236, 251, 271, 294, 309, 329], [197, 179, 155, 138, 112, 92]),
    ([336, 315, 298, 277, 253, 237], [87, 111, 136, 154, 171, 194]),
    ([238, 255, 284, 301, 324, 343], [191, 165, 152, 125, 108, 84]),
    ([354, 330, 305, 285, 258, 239], [79, 99, 118, 144, 159, 189]),
)
SYMMETRIC_PAIRS = tuple(zip(
    [414, 419, 425, 426, 422, 424, 421, 412, 417, 428, 433, 434, 429, 420, 410, 402,
     403, 409, 415, 432, 437, 435, 423, 411, 398, 393, 387],
    [17, 15, 12, 10, 13, 8, 5, 19, 16, 9, 3, 4, 11, 18, 23, 31,
     27, 24, 20, 7, 0, 1, 22, 28, 36, 43, 47]))


# Coverage [H, W] in dtype of a 16-bit mask PNG (value / 65535) with the given shape (H, W).
def read_mask(path, shape, dtype=np.float64) -> np.ndarray:
    raw = np.asarray(Image.open(path))
    if raw.dtype != np.uint16 or raw.shape != tuple(shape):
        raise ValueError(f"{path} is not a 16-bit mask of {shape[1]} x {shape[0]} pixels")
    return raw.astype(dtype) / 65535.0


# Closest point [P, F, 3] to each point p [P, 1, 3] on each triangle (a, b, c) [1, F, 3] (Ericson 2005, section 5.1.5).
def closest_points_on_triangles(p, a, b, c):
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    # Ericson tests the regions in the order A, B, AB, C, AC, BC; each torch.where overrides the earlier ones.
    denom = va + vb + vc
    q = (a + ab * (vb / denom)[..., None] + ac * (vc / denom)[..., None])
    q_bc = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None]
    q_ac = a + ac * (d2 / (d2 - d6))[..., None]
    q_ab = a + ab * (d1 / (d1 - d3))[..., None]
    q = torch.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], q_bc, q)
    q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], q_ac, q)
    q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c.expand_as(q), q)
    q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], q_ab, q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b.expand_as(q), q)
    q = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a.expand_as(q), q)
    return q


# Nearest face [H, W] (-1 where none) at each pixel centre; uv [V, 2] (pixels, origin at the image corner) and depth [V].
def zbuffer_faces(uv: torch.Tensor, depth: torch.Tensor, faces: torch.Tensor, width: int, height: int) -> torch.Tensor:
    corners = uv[faces]                                                       # [F, 3, 2]
    x0 = torch.ceil(corners[..., 0].min(1).values - 0.5).clamp(0, width).long()
    x1 = torch.floor(corners[..., 0].max(1).values - 0.5).clamp(-1, width - 1).long()
    y0 = torch.ceil(corners[..., 1].min(1).values - 0.5).clamp(0, height).long()
    y1 = torch.floor(corners[..., 1].max(1).values - 0.5).clamp(-1, height - 1).long()
    nx, ny = (x1 - x0 + 1).clamp(min=0), (y1 - y0 + 1).clamp(min=0)
    count = nx * ny
    face_id = torch.repeat_interleave(torch.arange(len(faces)), count)
    local = torch.arange(int(count.sum())) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
    px = x0[face_id] + local % nx[face_id]
    py = y0[face_id] + local // nx[face_id]
    p = torch.stack([px + 0.5, py + 0.5], dim=-1).double()
    a, b, c = corners[face_id, 0], corners[face_id, 1], corners[face_id, 2]

    # z component of the cross product of 2D vectors [N, 2].
    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    area = cross(b - a, c - a)
    ok = area != 0
    area = torch.where(ok, area, torch.ones_like(area))
    w0, w1, w2 = cross(b - p, c - p) / area, cross(c - p, a - p) / area, cross(a - p, b - p) / area
    inside = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    f = faces[face_id]
    z = 1.0 / (w0 / depth[f[:, 0]] + w1 / depth[f[:, 1]] + w2 / depth[f[:, 2]])
    pixel = (py * width + px)[inside]
    # Key: the float32 bits of the depth (positive floats keep their order as integers), then the face id.
    key = (z[inside].float().view(torch.int32).long() << 32) | face_id[inside]
    best = torch.full((height * width,), torch.iinfo(torch.int64).max, dtype=torch.int64)
    best.scatter_reduce_(0, pixel, key, reduce="amin")
    hit = best != torch.iinfo(torch.int64).max
    return torch.where(hit, best & 0xFFFFFFFF, torch.full_like(best, -1)).view(height, width)


# Focal lengths and principal point (fx, fy, px, py) of a training frame, in pixels from the image corner.
def frame_intrinsics(meta: dict, frame: dict, width: int, height: int):
    if "fl_x" in frame:
        return float(frame["fl_x"]), float(frame["fl_y"]), float(frame["cx"]) + 0.5, float(frame["cy"]) + 0.5
    focal = width / (2.0 * math.tan(meta["camera_angle_x"] / 2.0))
    return focal, focal, 0.5 * width, 0.5 * height


# Pixel coordinates [V, 2] and depths [V] of the points under a camera with Blender axes (camera_to_world [4, 4]).
def project_vertices(points: np.ndarray, camera_to_world: np.ndarray, fx: float, fy: float, px: float, py: float):
    world_to_camera = np.linalg.inv(camera_to_world)
    x = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = -x[:, 2]
    uv = np.stack([px + fx * x[:, 0] / depth, py - fy * x[:, 1] / depth], axis=1)
    return torch.from_numpy(uv), torch.from_numpy(depth)


# Dilation of a binary uint8 mask by a MASK_DILATION x MASK_DILATION square.
def dilate(mask: np.ndarray) -> np.ndarray:
    return maximum_filter(mask, size=MASK_DILATION, mode="constant", cval=0)


# Number of training views that see each vertex, and that see it on a skin pixel; and the number of views.
def vertex_visibility(scene: Path, masks: Path, vertices: np.ndarray, faces: np.ndarray):
    meta = json.loads((scene / "transforms_train.json").read_text())
    frames = meta["frames"]
    width, height = Image.open(scene / (frames[0]["file_path"] + ".png")).size
    face_tensor = torch.from_numpy(faces)
    seen = torch.zeros(len(vertices), dtype=torch.float32)
    on_skin = torch.zeros(len(vertices), dtype=torch.float32)
    for frame in frames:
        hair = read_mask(masks / "hair" / (frame["file_path"] + ".png"), (height, width))
        head = read_mask(masks / "head" / (frame["file_path"] + ".png"), (height, width))
        body_region = dilate(((head + hair) >= 0.5).astype(np.uint8))
        hair_region = dilate((hair >= 0.5).astype(np.uint8))
        skin = torch.from_numpy(
            np.clip(body_region.astype(np.float32) - hair_region.astype(np.float32), 0, 1) > 0)
        uv, depth = project_vertices(vertices, np.asarray(frame["transform_matrix"], np.float64),
                                     *frame_intrinsics(meta, frame, width, height))
        if float(depth.min()) <= 0.1:
            raise ValueError(f"the head mesh is not in front of the camera of {frame['file_path']}")
        face = zbuffer_faces(uv, depth, face_tensor, width, height)
        visible = face >= 0
        seen[torch.unique(face_tensor[torch.unique(face[visible])])] += 1.0
        on_skin[torch.unique(face_tensor[torch.unique(face[visible & skin])])] += 1.0
    return seen, on_skin, len(frames)


# Face ids of the mesh that hold the faces of the scalp patch, with the same orientation.
def patch_face_ids(faces: np.ndarray, patch_vertices: np.ndarray, patch_faces: np.ndarray) -> np.ndarray:
    key = {tuple(sorted(face)): index for index, face in enumerate(faces.tolist())}
    face_ids = np.array([key[tuple(sorted(face))] for face in patch_vertices[patch_faces].tolist()])
    rotations = [{tuple(np.roll(faces[index], k)) for k in range(3)} for index in face_ids]
    if (len(set(face_ids.tolist())) != len(patch_faces)
            or not all(tuple(face) in rotation for face, rotation in zip(patch_vertices[patch_faces], rotations))):
        raise ValueError("the scalp patch does not map to distinct faces of the mesh with the same orientation")
    return face_ids


# Patch faces that keep all three vertices: hair probability rule, then symmetry, of Gaussian Haircut.
def kept_patch_faces(seen, on_skin, views: int, patch_vertices, patch_faces, face_ids) -> np.ndarray:
    hair_probability = 1 - on_skin / seen
    keep = torch.logical_or(hair_probability > HAIR_PROBABILITY_MIN, seen / views < SEEN_FRACTION_MIN)
    keep = keep[torch.from_numpy(patch_vertices)].clone()
    for first, second in SYMMETRIC_LISTS:
        value = min(keep[first].amin(), keep[second].amin())
        keep[first] = value
        keep[second] = value
    for first, second in SYMMETRIC_PAIRS:
        value = min(keep[first], keep[second])
        keep[first] = value
        keep[second] = value
    return face_ids[keep.numpy()[patch_faces].all(axis=1)]


# Point-face pairs (point ids, face ids, distances) with a distance of at most radius.
def pairs_within(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, radius: float, chunk: int = 2048):
    corners = vertices[faces]                                                 # [F, 3, 3]
    centroid = corners.mean(axis=1)
    reach = np.linalg.norm(corners - centroid[:, None], axis=-1).max(axis=1)
    tree = cKDTree(centroid)
    point_ids, face_ids, distances = [], [], []
    for start in range(0, len(points), chunk):
        p = np.asarray(points[start:start + chunk], np.float64)
        near = tree.query_ball_point(p, radius + float(reach.max()) + TIE_TOLERANCE)
        pid = np.repeat(np.arange(len(p)), [len(n) for n in near])
        fid = np.fromiter(itertools.chain.from_iterable(near), np.int64, len(pid))
        ok = np.linalg.norm(p[pid] - centroid[fid], axis=1) <= radius + reach[fid] + TIE_TOLERANCE
        pid, fid = pid[ok], fid[ok]
        q = torch.from_numpy(p[pid])
        a, b, c = (torch.from_numpy(corners[fid, k]) for k in range(3))
        distance = (closest_points_on_triangles(q, a, b, c) - q).norm(dim=-1).numpy()
        within = distance <= radius
        point_ids.append(pid[within] + start)
        face_ids.append(fid[within])
        distances.append(distance[within])
    return np.concatenate(point_ids), np.concatenate(face_ids), np.concatenate(distances)


# Faces of the head mesh whose centroid has its closest point on the cut mesh on a kept face, at most radius away.
def transfer_faces(head_vertices, head_faces, cut_vertices, cut_faces, kept: np.ndarray, radius: float) -> np.ndarray:
    pid, fid, distance = pairs_within(head_vertices[head_faces].mean(axis=1), cut_vertices, cut_faces,
                                      radius + TIE_TOLERANCE)
    nearest = np.full(len(head_faces), np.inf)
    np.minimum.at(nearest, pid, distance)
    kept_mask = np.zeros(len(cut_faces), bool)
    kept_mask[kept] = True
    on_kept = np.zeros(len(head_faces), bool)
    on_kept[pid[kept_mask[fid] & (distance <= nearest[pid] + TIE_TOLERANCE)]] = True
    return np.nonzero(on_kept & (nearest <= radius))[0]


# count samples by area on the faces face_ids: face ids [count] and barycentric weights [count, 3] (float64).
def sample_by_area(vertices: np.ndarray, faces: np.ndarray, face_ids: np.ndarray, count: int, seed: int):
    area = 0.5 * np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                         vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    generator = torch.Generator().manual_seed(seed)
    pick = torch.multinomial(torch.from_numpy(area[face_ids]), count, replacement=True, generator=generator)
    r = torch.rand(count, 2, generator=generator, dtype=torch.float64)
    s1 = torch.sqrt(r[:, 0])
    bary = torch.stack([1.0 - s1, s1 * (1.0 - r[:, 1]), s1 * r[:, 1]], dim=1)
    return torch.from_numpy(np.asarray(face_ids))[pick], bary


# Start points ("tri", "bary") on the head mesh and the kept faces: the scalp cut, then the sampling by area.
@torch.no_grad()
def scalp_start_points(scene: Path, head_mesh: Path, masks: Path, scalp: Path, count: int) -> dict:
    cut_mesh = scalp / CUT_MESH_NAME
    use_cut_mesh = cut_mesh.is_file()
    vertices, faces = (value.numpy() for value in load_obj(cut_mesh if use_cut_mesh else head_mesh, torch.float64))
    patch_vertices = torch.load(scalp / SCALP_PATCH_VERTICES, map_location="cpu", weights_only=True).long().numpy()
    patch_faces = torch.load(scalp / SCALP_PATCH_FACES, map_location="cpu", weights_only=True).long().numpy()
    face_ids = patch_face_ids(faces, patch_vertices, patch_faces)
    seen, on_skin, views = vertex_visibility(scene, masks, vertices, faces)
    kept = kept_patch_faces(seen, on_skin, views, patch_vertices, patch_faces, face_ids)
    if use_cut_mesh:
        head_vertices, head_faces = (value.numpy() for value in load_obj(head_mesh, torch.float64))
        kept = transfer_faces(head_vertices, head_faces, vertices, faces, kept, TRANSFER_DISTANCE)
        if len(kept) == 0:
            raise ValueError(f"no face of {head_mesh} lies on a kept scalp face of {cut_mesh}")
        vertices, faces = head_vertices, head_faces
    tri, bary = sample_by_area(vertices, faces, kept, count, SAMPLER_SEED)
    return {"tri": tri, "bary": bary.float(), "meta": {"kept_face_ids": kept.tolist()}}
