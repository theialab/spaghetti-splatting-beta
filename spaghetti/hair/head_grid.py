import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch
import warp as wp

from spaghetti.hair.head import load_obj

# Signed distance grid of the head: d < 0 inside the head component, closed by a fan at each boundary loop.
GRID_SIZE = 256                      # samples of the grid on each axis
GRID_MARGIN = 0.1                    # margin of the grid box on each side, as a fraction of the head extent
GRID_DELTA = 0.0359                  # 4 mm in scene units, stored in the grid file
FLAME_VERTEX_COUNT = 5023            # vertices of a FLAME head mesh
FLAME_COMPONENT_SIZES = [3931, 546, 546]  # vertices of the FLAME head component and of the two eyeballs
NECK_LOOP_EDGES = 30                 # edges of the neck loop of the FLAME head component
MOUTH_LOOP_EDGES = 32                # edges of the mouth loop of the FLAME head component
QUERY_CHUNK = 4_000_000              # points of one Warp launch


# Face ids and vertex mask of the largest connected component, and the vertex counts of all components (descending).
def head_component(vertices: np.ndarray, faces: np.ndarray):
    i = faces[:, [0, 1, 2]].reshape(-1)
    j = faces[:, [1, 2, 0]].reshape(-1)
    adjacency = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(vertices), len(vertices)))
    _, label = csgraph.connected_components(adjacency, directed=False)
    sizes = np.bincount(label)
    head = int(np.argmax(sizes))
    return np.nonzero(label[faces[:, 0]] == head)[0], label == head, sorted(sizes.tolist(), reverse=True)


# Directed edges (a, b) in face order and the face count of the undirected edge of each, and of each undirected edge.
def edge_counts(faces: np.ndarray):
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    return directed, counts[inverse.reshape(-1)], counts


# Boundary loops of a mesh, each an array of directed edges (a, b) in the face order of each edge.
def boundary_loops(faces: np.ndarray) -> list:
    directed, count, _ = edge_counts(faces)
    boundary = directed[count == 1]
    following = {int(a): int(b) for a, b in boundary}
    if len(following) != len(boundary):
        raise ValueError("a boundary vertex of the head mesh has two outgoing boundary edges")
    loops, seen = [], set()
    for start in following:
        if start in seen:
            continue
        loop, a = [], start
        while a not in seen:
            seen.add(a)
            loop.append((a, following[a]))
            a = following[a]
        if a != start:
            raise ValueError("a boundary loop of the head mesh does not close")
        loops.append(np.array(loop, np.int64))
    return loops


# Mesh closed by a fan from each loop to the centroid of its vertices; the fans keep the orientation of the faces.
def close_loops(vertices: np.ndarray, faces: np.ndarray, loops: list):
    centroids = [vertices[loop[:, 0]].mean(0)[None] for loop in loops]
    fans = [np.stack([loop[:, 1], loop[:, 0], np.full(len(loop), len(vertices) + k)], axis=1)
            for k, loop in enumerate(loops)]
    closed_vertices = np.concatenate([vertices] + centroids)
    closed_faces = np.concatenate([faces] + fans)
    directed, _, counts = edge_counts(closed_faces)
    volume = float(np.einsum("ij,ij->i", closed_vertices[closed_faces[:, 0]],
                             np.cross(closed_vertices[closed_faces[:, 1]], closed_vertices[closed_faces[:, 2]])).sum() / 6.0)
    if not ((counts == 2).all() and len(np.unique(directed, axis=0)) == len(directed) and volume > 0):
        raise ValueError("the fans do not close the head component into an oriented closed mesh")
    return closed_vertices, closed_faces


# Signed distance to a closed mesh with the fast winding number (accuracy 2, inside above 0.5).
@wp.kernel
def _signed_distance_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), distance: wp.array(dtype=float)):
    i = wp.tid()
    p = points[i]
    query = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, 2.0, 0.5)
    closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    distance[i] = query.sign * wp.length(p - closest)


# Nearest face of an open mesh.
@wp.kernel
def _nearest_face_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), face: wp.array(dtype=int)):
    i = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, points[i], 1.0e6)
    face[i] = query.face


# Inside flag of a closed mesh with the fast winding number (accuracy 2, inside above 0.5).
@wp.kernel
def _inside_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), inside: wp.array(dtype=wp.int32)):
    i = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh, points[i], 1.0e6, 2.0, 0.5)
    if query.sign < 0.0:
        inside[i] = 1


# Warp mesh of the vertices and faces on the CPU, in float32.
def warp_mesh(vertices: np.ndarray, faces: np.ndarray, winding: bool):
    return wp.Mesh(points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device="cpu"),
                   indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32, device="cpu"),
                   support_winding_number=winding)


# Values [N] of a Warp kernel at the points [N, 3], in chunks of QUERY_CHUNK points.
def warp_query(kernel, mesh, points: np.ndarray, dtype, out_dtype) -> np.ndarray:
    out = np.empty(len(points), out_dtype)
    for start in range(0, len(points), QUERY_CHUNK):
        chunk = wp.array(np.ascontiguousarray(points[start:start + QUERY_CHUNK], np.float32), dtype=wp.vec3,
                         device="cpu")
        values = wp.zeros(len(chunk), dtype=dtype, device="cpu")
        wp.launch(kernel, dim=len(chunk), inputs=[mesh.id, chunk, values], device="cpu")
        out[start:start + QUERY_CHUNK] = values.numpy()
    return out


# True where the points [N, 3] lie inside the mesh (fast winding number of Warp on the CPU, float32).
def inside_mesh(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
    wp.config.quiet = True
    wp.init()
    return warp_query(_inside_kernel, warp_mesh(vertices, faces, winding=True), points, wp.int32, np.int32) > 0


# Grid points [GRID_SIZE^3, 3] in the order d[iz, iy, ix], over the box of the vertices with GRID_MARGIN; and the box.
def grid_points(vertices: np.ndarray):
    lower, upper = vertices.min(0), vertices.max(0)
    box_min, box_max = lower - GRID_MARGIN * (upper - lower), upper + GRID_MARGIN * (upper - lower)
    axes = [np.linspace(box_min[k], box_max[k], GRID_SIZE) for k in range(3)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3), box_min, box_max


# Flags [F] of the faces with a vertex in the FLAME region "neck" or "boundary" of FLAME_masks.pkl.
def neck_faces(vertex_count: int, faces: np.ndarray, flame_masks: Path) -> np.ndarray:
    with open(flame_masks, "rb") as handle:
        regions = pickle.load(handle, encoding="latin1")
    neck = np.zeros(vertex_count, bool)
    neck[np.asarray(regions["neck"])] = True
    neck[np.asarray(regions["boundary"])] = True
    return neck[faces].any(axis=1)


# Head grid: signed distance d [Z, Y, X] to the closed head component and neck flags n of the nearest face (FLAME only).
def head_distance_grid(head_mesh: Path, flame_masks: Path) -> dict:
    wp.config.quiet = True
    wp.init()
    vertices, faces = (value.numpy() for value in load_obj(head_mesh, torch.float64))
    flame = len(vertices) == FLAME_VERTEX_COUNT
    head_ids, head_vertices, sizes = head_component(vertices, faces)
    head_faces = faces[head_ids]
    loops = boundary_loops(head_faces)
    if flame:
        if sizes != FLAME_COMPONENT_SIZES or sorted(len(loop) for loop in loops) != [NECK_LOOP_EDGES, MOUTH_LOOP_EDGES]:
            raise ValueError(f"{head_mesh} has the FLAME vertex count but not the FLAME components and loops")
        loops = [next(loop for loop in loops if len(loop) == edges) for edges in (NECK_LOOP_EDGES, MOUTH_LOOP_EDGES)]
    closed = warp_mesh(*close_loops(vertices, head_faces, loops), winding=True)
    points, box_min, box_max = grid_points(vertices[head_vertices])
    distance = warp_query(_signed_distance_kernel, closed, points, float, np.float32)
    neck = np.zeros(len(points), np.uint8)
    if flame:
        nearest = warp_query(_nearest_face_kernel, warp_mesh(vertices, head_faces, winding=False), points, int, np.int64)
        neck = neck_faces(len(vertices), head_faces, flame_masks)[nearest].astype(np.uint8)
    shape = (GRID_SIZE,) * 3
    return {"d": torch.from_numpy(distance.reshape(shape)), "n": torch.from_numpy(neck.reshape(shape)),
            "bbox_min": torch.from_numpy(box_min), "bbox_max": torch.from_numpy(box_max), "delta": GRID_DELTA}
