import heapq
import itertools
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from spaghetti.checkpoint import quaternion_frame_x_axis
from spaghetti.hair.head import head_grid_lookup, load_head_grid, load_obj
from spaghetti.hair.scalp import closest_points_on_triangles, read_mask
from spaghetti.hair.strands import STRAND_HULL_CARVE_VIEWS, UNITS_PER_MM, start_point_positions
from spaghetti.scene import compact_joint_vertices

# Guide strands of Dr.Hair from a general reconstruction: hair segments, oriented points, then a direction field.
MASK_THRESHOLD = 0.5                 # a pixel is hair (or foreground, for the sum of the masks) at this mask value or more
HAIR_VOTE_SHARE = 0.5                # a hair segment is over hair in at least this share of the views that see it
LENGTH_FLOOR_MM = 2.0                # a shorter hair segment gives no oriented point
# Oriented points: smoothing, then the global sign of Dr.Hair on a voxel graph.
SMOOTH_SIGMA_MM = 2.0                # standard deviation s of the smoothing kernel
SMOOTH_RADIUS_SIGMAS = 3.0           # the smoothing reads the points nearer than this many s
SMOOTH_PASSES = 2                    # passes of the smoothing
SMOOTH_BLOCK = 20_000                # query points of one block of the smoothing
VOXEL_MM = 3.0                       # voxel size of the global sign
GRAPH_K = 8                          # nearest voxels of each voxel in the graph
SIGN_TRIALS = 100                    # spanning trees of the global sign
XI_MAX = 0.2                         # each tree scales the edge weights by 1 + xi, xi uniform in [0, XI_MAX]
SIGN_SEED = 0                        # seed of xi
KEEP_COS = math.cos(math.radians(30.0))  # a point leaves when its line is more than 30 deg from the line of its voxel
DOWN = (0.0, -1.0, 0.0)              # down direction of the scene frame
# Direction field on a grid: the Laplace equation between the oriented points and the scalp, then traces from the roots.
CELL_MM = 2.0                        # cell size of the field grid
OMEGA, POINT_CELL, SCALP_CELL, DEFINED = 1, 2, 4, 8  # class bits: hair domain, oriented points, scalp, defined field
FACE_OFFSETS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
SOR_OMEGA = 1.8                      # relaxation factor of the red-black SOR
SOR_TOLERANCE = 1e-5                 # a component stops when the largest change of one sweep is below this value
SOR_MAX_SWEEPS = 5000                # largest number of sweeps of one component
NORM_GUARD = 1e-3                    # a cell with |f| below this value has no field
SCALP_TIE = 1e-6                     # two faces tie as the closest face when their distances differ by at most this value
GUIDE_STRANDS = 653                  # roots of the guide strands, by farthest-point sampling (Dr.Hair)
FPS_SEED = 0                         # seed of the first root of the farthest-point sampling
STEP_MM = 1.0                        # step of the traces (RK2)
MAX_LENGTH_MM = 600.0                # a trace stops at this length
MIN_LENGTH_MM = 1.0                  # a shorter trace gives no guide strand
SEGMENT_MM = 11.0                    # a guide strand of length L takes max(1, round(L / 11 mm)) segments
LOOKUP_CHUNK = 2_000_000             # cell centres of one lookup in the head grid


# Training views in OpenCV axes: names, K [3, 3], world-to-camera rotations [N, 3, 3], centres [N, 3] (float64), size.
def training_cameras(scene: Path):
    with open(scene / "transforms_train.json") as handle:
        data = json.load(handle)
    names = [Path(frame["file_path"]).name for frame in data["frames"]]
    with Image.open(scene / "train" / f"{names[0]}.png") as image:
        width, height = image.size
    focal = width / (2.0 * math.tan(data["camera_angle_x"] / 2.0))
    K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    rotations, centres = [], []
    for frame in data["frames"]:
        camera_to_world = np.array(frame["transform_matrix"], dtype=np.float64)
        rotations.append((camera_to_world[:3, :3] @ np.diag([1.0, -1.0, -1.0])).T)
        centres.append(camera_to_world[:3, 3])
    return names, K, np.stack(rotations), np.stack(centres), (width, height)


# Training views of training_cameras with the cameras in float32.
def training_cameras_float32(scene: Path):
    names, K, rotations, centres, size = training_cameras(scene)
    return names, K.astype(np.float32), rotations.astype(np.float32), centres.astype(np.float32), size


# Camera depth [N], pixel (x, y) [N] that holds the projection of each point, and true where it projects inside the image.
def project_points(points, K, rotation, centre, width: int, height: int):
    camera = (points - centre) @ rotation.T
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * camera[:, 0] / z + K[0, 2]
        v = K[1, 1] * camera[:, 1] / z + K[1, 2]
    inside = (z > 0.0) & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    px = np.zeros(len(z), dtype=np.int64)
    py = np.zeros(len(z), dtype=np.int64)
    px[inside] = np.floor(u[inside]).astype(np.int64)
    py[inside] = np.floor(v[inside]).astype(np.int64)
    return z, px, py, inside


# Hair mask (float64) of a training view.
def hair_mask(masks: Path, name: str, width: int, height: int) -> np.ndarray:
    return read_mask(masks / "hair" / "train" / f"{name}.png", (height, width))


# Head mask (float32) of a training view.
def head_mask(masks: Path, name: str, width: int, height: int) -> np.ndarray:
    return read_mask(masks / "head" / "train" / f"{name}.png", (height, width), np.float32)


# Rendered endpoints [rows, 2, 3] of the segments of a checkpoint model: each held endpoint is the mean of its vertex.
def rendered_endpoints(model: dict) -> torch.Tensor:
    midpoint = model["seg_mid"]
    extent = F.softplus(model["seg_half_length"]) * quaternion_frame_x_axis(model["quat_nn"][:, 0])
    private = torch.stack((midpoint - extent, midpoint + extent), dim=1)
    vertex = compact_joint_vertices(model["joint_vertex"])
    held = int((vertex >= 0).sum())
    vertex_count = int(vertex.max()) + 1 if held else 0
    if held - vertex_count == 0:
        return private
    flat_vertex = vertex.reshape(-1)
    positions = torch.nonzero(flat_vertex >= 0, as_tuple=True)[0]
    vertices = flat_vertex[positions]
    degree = torch.bincount(vertices, minlength=vertex_count)
    flat = private.reshape(-1, 3)
    sums = flat.new_zeros(degree.shape[0], 3).index_add(0, vertices, flat.index_select(0, positions))
    mean = sums / degree.to(flat.dtype).clamp_min(1.0)[:, None]
    return flat.index_copy(0, positions, mean.index_select(0, vertices)).reshape(private.shape)


# True at the points seen by a training view and over hair in at least HAIR_VOTE_SHARE of the views that see them.
def hair_vote(points: np.ndarray, scene: Path, masks: Path) -> np.ndarray:
    names, K, rotations, centres, (width, height) = training_cameras_float32(scene)
    seeing = np.zeros(len(points), dtype=np.int64)
    over_hair = np.zeros(len(points), dtype=np.int64)
    for index, name in enumerate(names):
        mask = hair_mask(masks, name, width, height).astype(np.float32)
        _, px, py, inside = project_points(points, K, rotations[index], centres[index], width, height)
        seeing += inside
        over_hair += inside & (mask[py, px] >= MASK_THRESHOLD)
    return (seeing > 0) & (over_hair.astype(np.float32) >= HAIR_VOTE_SHARE * seeing.astype(np.float32))


# Active segments of a checkpoint: midpoints, directions, lengths (mm), hair (outside the head, hair vote) and kept (hair, 2 mm).
@torch.no_grad()
def hair_segments(checkpoint: Path, scene: Path, masks: Path, head_grid: dict) -> dict:
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    rows = torch.nonzero(model["active_mask"]).squeeze(1)
    endpoints = rendered_endpoints(model)[rows].float().numpy()               # [N, 2, 3]
    midpoint = endpoints.mean(axis=1)
    length = np.linalg.norm(endpoints[:, 1] - endpoints[:, 0], axis=1)
    positive = length > 0.0
    direction = np.full((len(endpoints), 3), np.nan, dtype=np.float32)
    direction[positive] = (endpoints[positive, 1] - endpoints[positive, 0]) / length[positive, None]
    distance, _ = head_grid_lookup(head_grid, torch.from_numpy(midpoint.astype(np.float32)))
    hair = (distance.numpy() > 0.0) & hair_vote(midpoint, scene, masks) & positive
    return {"midpoint": midpoint, "direction": direction, "length_mm": length / UNITS_PER_MM, "hair": hair,
            "kept": hair & (length >= LENGTH_FLOOR_MM * UNITS_PER_MM)}


# Eigenvector of the largest eigenvalue of each symmetric [3, 3] tensor.
def principal_directions(tensors: np.ndarray) -> np.ndarray:
    _, vectors = np.linalg.eigh(tensors)
    return vectors[:, :, 2]


# Line directions after the smoothing passes: the principal direction of sum exp(-d^2 / 2 sigma^2) o o^T within radius.
def smooth_directions(positions, directions, sigma: float, radius: float, passes: int, block: int = SMOOTH_BLOCK):
    count = len(positions)
    tree = cKDTree(positions)
    current = directions.copy()
    for _ in range(passes):
        outer = (current[:, :, None] * current[:, None, :]).reshape(count, 9)
        tensors = np.empty((count, 9))
        for start in range(0, count, block):
            stop = min(count, start + block)
            pairs = cKDTree(positions[start:stop]).sparse_distance_matrix(tree, radius, output_type="ndarray")
            kernel = sp.csr_matrix((np.exp(-pairs["v"] ** 2 / (2.0 * sigma ** 2)), (pairs["i"], pairs["j"])),
                                   shape=(stop - start, count))
            tensors[start:stop] = kernel @ outer
        current = principal_directions(tensors.reshape(count, 3, 3))
    return current


# Voxel of each point [P], and the mean position [N, 3] and principal direction [N, 3] of each voxel (lexicographic order).
def voxelize(positions, directions, size: float):
    origin = positions.min(axis=0)
    keys = np.floor((positions - origin) / size).astype(np.int64)
    voxel_keys, member = np.unique(keys, axis=0, return_inverse=True)
    member = member.reshape(-1)
    count = len(voxel_keys)
    sizes = np.bincount(member, minlength=count).astype(np.float64)
    means = np.stack([np.bincount(member, weights=positions[:, axis], minlength=count) for axis in range(3)],
                     axis=1) / sizes[:, None]
    outer = (directions[:, :, None] * directions[:, None, :]).reshape(-1, 9)
    tensors = np.stack([np.bincount(member, weights=outer[:, entry], minlength=count) for entry in range(9)],
                       axis=1).reshape(count, 3, 3)
    return member, means, principal_directions(tensors)


# Undirected edges [E, 2] (i < j, unique) of the k nearest neighbours of each position.
def knn_edges(positions: np.ndarray, k: int) -> np.ndarray:
    count = len(positions)
    if count < 2:
        return np.zeros((0, 2), dtype=np.int64)
    query = min(k + 1, count)
    _, neighbours = cKDTree(positions).query(positions, k=query)
    neighbours = neighbours.reshape(count, query)
    other = neighbours != np.arange(count)[:, None]
    other &= np.cumsum(other, axis=1) <= k
    rows = np.repeat(np.arange(count), query)[other.reshape(-1)]
    columns = neighbours.reshape(-1)[other.reshape(-1)]
    return np.unique(np.sort(np.stack((rows, columns), axis=1), axis=1), axis=0)


# Edges plus the shortest edge between two components, in the order of Kruskal's algorithm, until one component remains.
def connect_components(positions: np.ndarray, edges: np.ndarray) -> np.ndarray:
    count = len(positions)
    adjacency = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    components, labels = connected_components(adjacency, directed=False)
    if components == 1:
        return edges
    members = [np.flatnonzero(labels == label) for label in range(components)]
    candidates = []
    for a in range(components):
        tree = cKDTree(positions[members[a]])
        for b in range(a + 1, components):
            distance, nearest = tree.query(positions[members[b]], k=1)
            best = int(np.argmin(distance))
            candidates.append((float(distance[best]), a, b, int(members[a][nearest[best]]), int(members[b][best])))
    candidates.sort()
    parent = list(range(components))

    # Root of the component of x, with path halving.
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    added = []
    for _, a, b, i, j in candidates:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b
            added.append((min(i, j), max(i, j)))
    return np.concatenate((edges, np.array(added, dtype=np.int64)), axis=0)


# (neighbour, edge id) lists of each voxel for the undirected edges [E, 2].
def adjacency_lists(count: int, edges: np.ndarray) -> list:
    adjacency = [[] for _ in range(count)]
    for edge, (i, j) in enumerate(edges.tolist()):
        adjacency[i].append((j, edge))
        adjacency[j].append((i, edge))
    return adjacency


# Visit order and tree edge of each voxel of the minimum spanning tree of Prim from start (ties: the lower heap entry).
def prim_tree(adjacency: list, weights: np.ndarray, start: int = 0):
    count = len(adjacency)
    weight = weights.tolist()
    in_tree = [False] * count
    tree_edge = [-1] * count
    order = []
    heap = [(0.0, start, -1, -1)]
    while heap:
        _, node, _, edge = heapq.heappop(heap)
        if in_tree[node]:
            continue
        in_tree[node] = True
        tree_edge[node] = edge
        order.append(node)
        for other, other_edge in adjacency[node]:
            if not in_tree[other]:
                heapq.heappush(heap, (weight[other_edge], other, node, other_edge))
    if len(order) != count:
        raise ValueError(f"the voxel graph is not connected: the tree reaches {len(order)} of {count} voxels")
    return order, tree_edge


# Signs s with s = 1 at the first voxel and s_j = s_i sign(o_i . o_j) along each tree edge (sign(0) = 1).
def propagate_signs(order, tree_edge, edges: np.ndarray, cosines: np.ndarray) -> np.ndarray:
    signs = np.zeros(len(order), dtype=np.int64)
    signs[order[0]] = 1
    for node in order[1:]:
        i, j = edges[tree_edge[node]]
        other = i if j == node else j
        signs[node] = signs[other] if cosines[tree_edge[node]] >= 0.0 else -signs[other]
    return signs


# Voxel signs of the best of the random spanning trees: the largest sum of s_i s_j (o_i . o_j) over the edges.
def global_sign(directions: np.ndarray, edges: np.ndarray, trials: int, xi_max: float, seed: int) -> np.ndarray:
    cosines = (directions[edges[:, 0]] * directions[edges[:, 1]]).sum(axis=1)
    base = 1.0 - np.abs(cosines)
    adjacency = adjacency_lists(len(directions), edges)
    rng = np.random.default_rng(seed)
    best_signs, best_score = None, None
    for _ in range(trials):
        weights = base * (1.0 + rng.uniform(0.0, xi_max, size=len(edges)))
        order, tree_edge = prim_tree(adjacency, weights, start=0)
        signs = propagate_signs(order, tree_edge, edges, cosines)
        score = float((signs[edges[:, 0]] * signs[edges[:, 1]] * cosines).sum())
        if best_signs is None or score > best_score:
            best_signs, best_score = signs, score
    return best_signs


# Signs flipped once when sum s_i (o_i . down) < 0.
def gravity_flip(signs: np.ndarray, directions: np.ndarray, down) -> np.ndarray:
    total = float((signs * (directions @ np.asarray(down, dtype=np.float64))).sum())
    return -signs if total < 0.0 else signs


# Directions signed as their voxel (o <- sign(o . s o_vox) o), and true where |o . o_vox| >= keep_cos.
def orient_points(directions, member, voxel_directions, voxel_signs, keep_cos: float):
    cosines = (directions * voxel_directions[member]).sum(axis=1)
    flip = np.where(cosines * voxel_signs[member] >= 0.0, 1.0, -1.0)
    return directions * flip[:, None], np.abs(cosines) >= keep_cos


# Oriented points of the kept segments: positions [P, 3] and signed unit directions [P, 3] (float32).
def oriented_points(segments: dict):
    kept = segments["kept"]
    positions = segments["midpoint"][kept].astype(np.float32)
    directions = segments["direction"][kept].astype(np.float32)
    if len(positions) == 0:
        raise ValueError("the general reconstruction has no hair segment of 2 mm or more")
    smoothed = smooth_directions(positions, directions, SMOOTH_SIGMA_MM * UNITS_PER_MM,
                                 SMOOTH_RADIUS_SIGMAS * SMOOTH_SIGMA_MM * UNITS_PER_MM, SMOOTH_PASSES).astype(np.float32)
    member, voxel_positions, voxel_directions = voxelize(positions, smoothed, VOXEL_MM * UNITS_PER_MM)
    voxel_positions, voxel_directions = voxel_positions.astype(np.float32), voxel_directions.astype(np.float32)
    edges = connect_components(voxel_positions, knn_edges(voxel_positions, GRAPH_K))
    signs = gravity_flip(global_sign(voxel_directions, edges, SIGN_TRIALS, XI_MAX, SIGN_SEED), voxel_directions, DOWN)
    oriented, keep = orient_points(smoothed, member, voxel_directions, signs, KEEP_COS)
    return positions[keep], oriented.astype(np.float32)[keep]


# Laplace field f [X, Y, Z, 3] by red-black SOR: fixed cells hold fixed_values, the other cells give zero flux.
def solve_field(unknown: np.ndarray, fixed: np.ndarray, fixed_values: np.ndarray) -> np.ndarray:
    dims = np.array(unknown.shape)
    allowed_flat = np.flatnonzero(unknown | fixed)
    compact = np.full(int(np.prod(dims)), -1, dtype=np.int64)
    compact[allowed_flat] = np.arange(len(allowed_flat))
    sentinel = len(allowed_flat)
    values = np.zeros((sentinel + 1, 3))
    fixed_flat = np.flatnonzero(fixed)
    values[compact[fixed_flat]] = fixed_values.reshape(-1, 3)[fixed_flat]
    unknown_flat = np.flatnonzero(unknown)
    ijk = np.stack(np.unravel_index(unknown_flat, tuple(dims)), axis=1)
    neighbours = np.full((len(unknown_flat), 6), sentinel, dtype=np.int64)
    for column, offset in enumerate(FACE_OFFSETS):
        other = ijk + offset
        inside = np.all((other >= 0) & (other < dims), axis=1)
        target = compact[np.ravel_multi_index(tuple(other[inside].T), tuple(dims))]
        rows = np.flatnonzero(inside)[target >= 0]
        neighbours[rows, column] = target[target >= 0]
    counts = (neighbours < sentinel).sum(axis=1)
    colour = ijk.sum(axis=1) % 2
    ids = compact[unknown_flat]
    groups = []
    for parity in (0, 1):
        select = (colour == parity) & (counts > 0)
        groups.append((ids[select], neighbours[select], counts[select].astype(np.float64)))
    sweeps = np.zeros(3, dtype=np.int64)
    active = np.ones(3, dtype=bool)
    while active.any():
        components = np.flatnonzero(active)
        change = np.zeros(len(components))
        for group_ids, group_neighbours, group_counts in groups:
            if len(group_ids) == 0:
                continue
            old = values[group_ids][:, components]
            mean = values[group_neighbours][:, :, components].sum(axis=1) / group_counts[:, None]
            new = (1.0 - SOR_OMEGA) * old + SOR_OMEGA * mean
            change = np.maximum(change, np.abs(new - old).max(axis=0))
            values[group_ids[:, None], components[None, :]] = new
        sweeps[components] += 1
        active[components] = (change >= SOR_TOLERANCE) & (sweeps[components] < SOR_MAX_SWEEPS)
    field = np.zeros(tuple(dims) + (3,))
    field.reshape(-1, 3)[allowed_flat] = values[:sentinel]
    return field


# Unit field f / |f| on the allowed cells with |f| >= NORM_GUARD (0 elsewhere), and these defined cells.
def normalize_field(field: np.ndarray, allowed: np.ndarray):
    norm = np.linalg.norm(field, axis=-1)
    defined = allowed & (norm >= NORM_GUARD)
    out = np.zeros_like(field)
    out[defined] = field[defined] / norm[defined][:, None]
    return out, defined


# Cell classes and the unit field of a grid, with the lookups of the traces.
class GridField:

    def __init__(self, origin, cell: float, classes: np.ndarray, field: np.ndarray):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.cell = float(cell)
        self.classes = classes
        self.field = field
        self.dims = np.array(classes.shape)

    # Class bits of the cell of each point; 0 outside the grid.
    def classes_at(self, points: np.ndarray) -> np.ndarray:
        index = np.floor((points - self.origin) / self.cell).astype(np.int64)
        inside = np.all((index >= 0) & (index < self.dims), axis=1)
        out = np.zeros(len(points), dtype=np.uint8)
        out[inside] = self.classes[tuple(index[inside].T)]
        return out

    # Trilinear unit field at each point [N, 3] over the defined corners, and true where a defined corner has weight.
    def direction(self, points: np.ndarray):
        x = (points - self.origin) / self.cell - 0.5
        base = np.floor(x).astype(np.int64)
        fraction = x - base
        total = np.zeros((len(points), 3))
        weight = np.zeros(len(points))
        for corner in itertools.product((0, 1), repeat=3):
            index = base + np.array(corner)
            inside = np.all((index >= 0) & (index < self.dims), axis=1)
            use = np.zeros(len(points), dtype=bool)
            use[inside] = (self.classes[tuple(index[inside].T)] & DEFINED) > 0
            corner_weight = np.where(use, np.prod(np.where(np.array(corner) == 1, fraction, 1.0 - fraction),
                                                  axis=1), 0.0)
            values = np.zeros((len(points), 3))
            values[use] = self.field[tuple(index[use].T)]
            total += corner_weight[:, None] * values
            weight += corner_weight
        ok = weight > 0.0
        vector = np.zeros((len(points), 3))
        vector[ok] = total[ok] / weight[ok][:, None]
        norm = np.linalg.norm(vector[ok], axis=1)
        if (norm == 0.0).any():
            raise ValueError("the interpolated field is the zero vector at a trace point")
        vector[ok] /= norm[:, None]
        return vector, ok


# Traces [G, limit_steps, 3] and step counts [G] in dtype: RK2 steps until a step leaves the domain or turns back.
def trace_guides(field: GridField, roots: np.ndarray, first_directions: np.ndarray, step: float, limit_steps: int,
                 dtype, stop_at_points: bool):
    count = len(roots)
    step = dtype(step)
    domain = OMEGA | SCALP_CELL | (0 if stop_at_points else POINT_CELL)
    points = np.full((count, limit_steps, 3), np.nan, dtype=dtype)
    points[:, 0] = roots
    steps = np.zeros(count, dtype=np.int64)
    current = np.array(roots, dtype=dtype)
    previous = np.zeros((count, 3), dtype=dtype)
    active = np.ones(count, dtype=bool)
    k = 0
    while active.any():
        ids = np.flatnonzero(active)
        if k == 0:
            move = np.asarray(first_directions, dtype=dtype)[ids]
        else:
            k1, ok1 = field.direction(current[ids])
            midpoint = current[ids] + 0.5 * step * k1.astype(dtype)
            k2, ok2 = field.direction(midpoint)
            no_corner = ~ok1 | ~ok2
            active[ids[no_corner]] = False
            ids, move = ids[~no_corner], k2[~no_corner].astype(dtype)
        candidate = current[ids] + step * move
        classes = field.classes_at(candidate)
        leaves = (classes & domain) == 0
        if stop_at_points:
            leaves |= ((classes & POINT_CELL) > 0) & ((classes & SCALP_CELL) == 0)
        turns = (((candidate - current[ids]) * previous[ids]).sum(axis=1) < 0.0) if k > 0 else np.zeros(len(ids), bool)
        failed = leaves | turns | (steps[ids] + 1 >= limit_steps)
        active[ids[failed]] = False
        accept = ids[~failed]
        previous[accept] = candidate[~failed] - current[accept]
        current[accept] = candidate[~failed]
        steps[accept] += 1
        points[accept, steps[accept]] = current[accept]
        k += 1
    return points, steps


# Segment count n = max(1, round(L / SEGMENT_MM)) of a guide strand of length L (mm).
def segment_count(length_mm: float) -> int:
    return max(1, int(round(length_mm / SEGMENT_MM)))


# segments + 1 points at the arclengths j L / segments of a polyline.
def resample_polyline(points: np.ndarray, segments: int) -> np.ndarray:
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    targets = np.linspace(0.0, arc[-1], segments + 1)
    return np.stack([np.interp(targets, arc, points[:, axis]) for axis in range(3)], axis=1)


# Indices of count points by farthest-point sampling from first (Euclidean; ties: the lowest index).
def farthest_point_sampling(points: np.ndarray, count: int, first: int) -> np.ndarray:
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = first
    distance = np.linalg.norm(points - points[first], axis=1)
    for index in range(1, count):
        chosen[index] = int(np.argmax(distance))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[index]], axis=1))
    return chosen


# Closest face [N] of each point (ties within SCALP_TIE: the lowest index) and its distance [N], in float64.
def closest_faces(points, vertices: torch.Tensor, faces: torch.Tensor, chunk: int = 512):
    p_all = torch.as_tensor(points).to(torch.float64).cpu()
    vertices, faces = vertices.to(torch.float64).cpu(), faces.cpu()
    a, b, c = (vertices[faces[:, k]][None] for k in range(3))
    face_ids, distances = [], []
    for start in range(0, p_all.shape[0], chunk):
        p = p_all[start:start + chunk, None]
        distance = (closest_points_on_triangles(p, a, b, c) - p).norm(dim=-1)
        nearest = distance.min(dim=1).values
        tied = distance <= nearest[:, None] + SCALP_TIE
        face_ids.append(tied.to(torch.uint8).argmax(dim=1))
        distances.append(nearest)
    return torch.cat(face_ids), torch.cat(distances)


# Unit normal (v1 - v0) x (v2 - v0) [N, 3] of the closest face of each point, in float64.
def closest_face_normals(points, vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    face_ids, _ = closest_faces(points, vertices, faces)
    corners = vertices.double()[faces[face_ids]]
    return F.normalize(torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=-1), dim=-1)


# Scalp boundary direction of Dr.Hair, normalize(n + d min(n . d + 1, 1)), of each unit normal n, in float64.
def scalp_boundary_directions(normals: torch.Tensor, down=DOWN) -> torch.Tensor:
    n = normals.double()
    d = torch.as_tensor(down, dtype=torch.float64, device=n.device)
    weight = torch.clamp(n @ d + 1.0, max=1.0)
    return F.normalize(n + weight[:, None] * d, dim=-1)


# Centres [N, 3] of the cells with the given flat indices, in the dtype of origin.
def cell_centres(flat: np.ndarray, dims, origin: np.ndarray, cell: float) -> np.ndarray:
    index = np.stack(np.unravel_index(flat, tuple(dims)), axis=1).astype(origin.dtype)
    return origin + (index + 0.5) * origin.dtype.type(cell)


# Flat indices of the cells outside the head that fewer than STRAND_HULL_CARVE_VIEWS training views see over the background.
def hull_cells(dims, origin, cell: float, head_grid: dict, masks: Path, scene: Path) -> np.ndarray:
    total = int(np.prod(dims))
    outside = np.zeros(total, dtype=bool)
    for start in range(0, total, LOOKUP_CHUNK):
        flat = np.arange(start, min(total, start + LOOKUP_CHUNK))
        distance, _ = head_grid_lookup(head_grid, torch.from_numpy(cell_centres(flat, dims, origin, cell)))
        outside[flat] = distance.numpy() > 0.0
    candidates = np.flatnonzero(outside)
    centres = cell_centres(candidates, dims, origin, cell)
    names, K, rotations, camera_centres, (width, height) = training_cameras_float32(scene)
    background = np.zeros(len(candidates), dtype=np.int64)
    for index, name in enumerate(names):
        coverage = hair_mask(masks, name, width, height).astype(np.float32) + head_mask(masks, name, width, height)
        _, px, py, inside = project_points(centres, K, rotations[index], camera_centres[index], width, height)
        background += inside & (coverage[py, px] < MASK_THRESHOLD)
    return candidates[background < STRAND_HULL_CARVE_VIEWS]


# Flat indices of the cells that hold oriented points, and f = normalize(sum of their directions).
def point_cells(positions, directions, dims, origin, cell: float):
    index = np.floor((positions - origin) / cell).astype(np.int64)
    flat = np.ravel_multi_index(tuple(index.T), tuple(dims))
    cells, member = np.unique(flat, return_inverse=True)
    sums = np.stack([np.bincount(member.reshape(-1), weights=directions[:, axis], minlength=len(cells))
                     for axis in range(3)], axis=1)
    norm = np.linalg.norm(sums, axis=1)
    if (norm == 0.0).any():
        raise ValueError("the directions of the oriented points of a cell sum to zero")
    return cells, sums / norm[:, None]


# Flat indices of the cells within one cell of the kept scalp faces, and f = the scalp boundary direction there.
def scalp_cells(dims, origin, cell: float, head_vertices: torch.Tensor, head_faces: torch.Tensor, kept_faces):
    kept = head_faces[torch.as_tensor(kept_faces)]
    corners = head_vertices[kept].reshape(-1, 3).numpy()
    low = np.floor((corners.min(axis=0) - cell - origin) / cell).astype(np.int64) - 1
    high = np.floor((corners.max(axis=0) + cell - origin) / cell).astype(np.int64) + 1
    low, high = np.maximum(low, 0), np.minimum(high, dims - 1)
    axes = [np.arange(low[axis], high[axis] + 1) for axis in range(3)]
    ijk = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    centres = origin + (ijk + 0.5) * cell
    face, distance = closest_faces(torch.from_numpy(centres), head_vertices, kept)
    select = (distance <= cell).numpy()
    corner_points = head_vertices.double()[kept[face[torch.from_numpy(select)]]]      # [S, 3, 3]
    centre_points = torch.from_numpy(centres[select])[:, None]
    closest = closest_points_on_triangles(centre_points, corner_points[:, None, 0], corner_points[:, None, 1],
                                          corner_points[:, None, 2])[:, 0]
    values = scalp_boundary_directions(closest_face_normals(closest, head_vertices, head_faces), DOWN).numpy()
    return np.ravel_multi_index(tuple(ijk[select].T), tuple(dims)), values


# Kept scalp faces of a start points file; every start point must lie on a kept face.
def kept_scalp_faces(start_points: dict) -> np.ndarray:
    kept_faces = np.array(start_points["meta"]["kept_face_ids"], dtype=np.int64)
    if not set(np.unique(start_points["tri"].numpy()).tolist()) <= set(kept_faces.tolist()):
        raise ValueError("a start point lies on a face that is not a kept scalp face of the start points file")
    return kept_faces


# Guide strands (vertices [V, 3] float32, offsets [G + 1]) of the field in Omega between the oriented points and the scalp.
@torch.no_grad()
def traced_guides(omega: np.ndarray, points, dims, origin: np.ndarray, cell: float, head_mesh, start_points: dict,
                  dtype, stop_at_points: bool) -> dict:
    head_vertices, head_faces = head_mesh
    shape, total = tuple(dims), int(np.prod(dims))
    point_flat, point_values = point_cells(*points, dims, origin, cell)
    scalp_flat, scalp_values = scalp_cells(dims, origin, cell, head_vertices, head_faces, kept_scalp_faces(start_points))
    classes = np.zeros(total, dtype=np.uint8)
    classes[omega] |= OMEGA
    classes[point_flat] |= POINT_CELL
    classes[scalp_flat] |= SCALP_CELL
    fixed_values = np.zeros((total, 3), dtype=dtype)
    fixed_values[point_flat] = point_values.astype(dtype)
    fixed_values[scalp_flat] = scalp_values.astype(dtype)     # the scalp wins where a cell holds both
    fixed = (classes & (POINT_CELL | SCALP_CELL)) > 0
    unknown = omega & ~fixed
    field = solve_field(unknown.reshape(shape), fixed.reshape(shape), fixed_values.reshape(shape + (3,)))
    field, defined = normalize_field(field.astype(dtype), (unknown | fixed).reshape(shape))
    classes = classes.reshape(shape)
    classes[defined] |= DEFINED
    # Roots: farthest-point sampling of the start points; each trace starts along the scalp boundary direction.
    positions = start_point_positions(start_points, head_mesh, torch.float64).numpy().astype(dtype)
    first = int(np.random.default_rng(FPS_SEED).integers(len(positions)))
    roots = positions[farthest_point_sampling(positions, GUIDE_STRANDS, first)]
    first_directions = scalp_boundary_directions(
        closest_face_normals(torch.from_numpy(roots), head_vertices, head_faces), DOWN).numpy().astype(dtype)
    traces, steps = trace_guides(GridField(origin, cell, classes, field), roots, first_directions,
                                 STEP_MM * UNITS_PER_MM, int(round(MAX_LENGTH_MM / STEP_MM)), dtype, stop_at_points)
    lengths_mm = steps.astype(dtype) * STEP_MM
    kept = lengths_mm >= MIN_LENGTH_MM
    if not kept.any():
        raise ValueError("no guide trace is 1 mm or longer")
    polylines = [resample_polyline(traces[index, :steps[index] + 1], segment_count(float(lengths_mm[index])))
                 .astype(dtype) for index in np.flatnonzero(kept)]
    vertices = np.concatenate(polylines).astype(np.float32)
    offsets = np.concatenate(([0], np.cumsum([len(line) for line in polylines]))).astype(np.int64)
    if not np.array_equal(vertices[offsets[:-1]], roots[kept].astype(np.float32)):
        raise ValueError("vertex 0 of a guide strand is not its root")
    return {"vertices": torch.from_numpy(vertices), "offsets": torch.from_numpy(offsets)}


# Guide strands of the segment-field start: Omega is the hull cells whose nearest segment midpoint is a hair segment.
@torch.no_grad()
def field_guides(segments: dict, points, scene: Path, masks: Path, head_grid: dict, head_mesh: Path,
                 start_points: dict) -> dict:
    midpoint, length_mm = segments["midpoint"].astype(np.float32), segments["length_mm"].astype(np.float32)
    hair = segments["hair"]
    head = load_obj(head_mesh, torch.float64)
    cell = CELL_MM * UNITS_PER_MM
    box = np.concatenate((midpoint[hair], head[0].float().numpy()))
    origin = box.min(axis=0)
    dims = np.floor((box.max(axis=0) - origin) / cell).astype(np.int64) + 1
    hull = hull_cells(dims, origin, cell, head_grid, masks, scene)
    positive = length_mm > 0.0
    _, nearest = cKDTree(midpoint[positive]).query(cell_centres(hull, dims, origin, cell), k=1, workers=-1)
    omega = np.zeros(int(np.prod(dims)), dtype=bool)
    omega[hull[hair[positive][nearest]]] = True
    return traced_guides(omega, points, dims, origin, cell, head, start_points, np.float32, False)


# Guide strands of a scene from the checkpoint of its general reconstruction.
def guide_strands(checkpoint: Path, scene: Path, masks: Path, head_grid_path: Path, head_mesh: Path,
                  start_points_path: Path) -> dict:
    head_grid = load_head_grid(head_grid_path, "cpu")
    segments = hair_segments(checkpoint, scene, masks, head_grid)
    start_points = torch.load(start_points_path, map_location="cpu", weights_only=True)
    return field_guides(segments, oriented_points(segments), scene, masks, head_grid, head_mesh, start_points)
