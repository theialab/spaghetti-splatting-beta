import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spaghetti.args import AA3D_CLIP_W_MIN
from spaghetti.hair.strands import STRAND_LENGTH_SCALE, UNITS_PER_MM

ORIENTATION_VAR_FLOOR = 1e-7         # confidence w = 1 / ((var / pi^2)^2 + this value), as in Gaussian Haircut
DIRECTION_EPS = 0.25                 # epsilon of the direction colour, in px^2
JOINT_ANGLE_GUARD = 1e-12            # added to |t x t'|^2 in the turning angle
JOINT_MIN_LENGTH = 2.0 * STRAND_LENGTH_SCALE  # a vertex with a shorter segment takes no turning angle loss
# Direction loss of nearby strands: a field of the directions of the well-seen segments of other strands.
DIRECTION_MIN_LENGTH = 2.0 * STRAND_LENGTH_SCALE  # a shorter segment takes no part in the field or the loss
DIRECTION_SOURCE_PERCENT = 30        # the sources are this share of the segments, by exposure
DIRECTION_RADIUS = 5.0 * UNITS_PER_MM  # a neighbour midpoint lies nearer than this radius R
DIRECTION_NEIGHBOURS = 256           # largest number of neighbours of one segment
DIRECTION_SUPPORT_MIN = 1.0          # a target needs the support W >= this value
DIRECTION_COHERENCE_MIN = 0.25       # a target needs the coherence c >= this value
DIRECTION_QUERY_START = 64           # first number of nearest sources of a k-d tree query
DIRECTION_QUERY_ENTRIES = 1 << 21    # largest number of listed sources in one query
DIRECTION_EIGH_BATCH = 1 << 16       # matrices of one batched eigen-solve


# Integer ratio k of the render size to the orientation map size, both (height, width).
def orientation_factor(render_size, map_size) -> int:
    height, width = (int(value) for value in render_size)
    map_height, map_width = (int(value) for value in map_size)
    factor = height // map_height if map_height > 0 else 0
    if factor < 1 or (factor * map_height, factor * map_width) != (height, width):
        raise ValueError(
            f"the render size {width} x {height} is not an integer multiple of "
            f"the orientation map size {map_width} x {map_height}")
    return factor


# Confidence w = 1 / ((var / pi^2)^2 + ORIENTATION_VAR_FLOOR) of the Gabor variances (float32 tensor).
def orientation_confidence(variance: torch.Tensor) -> torch.Tensor:
    return 1.0 / ((variance / math.pi ** 2) ** 2 + ORIENTATION_VAR_FLOOR)


# Add the orientation target to each view: angle theta_g (units of pi), weight w M and the sum of the weights.
def attach_orientation_maps(entries: list, folder) -> None:
    from PIL import Image
    start_point = Path(folder)
    for entry in entries:
        frame = str(entry["frame_id"])
        angle = np.array(Image.open(start_point / "angles" / f"{frame}.png"))
        variance = torch.from_numpy(np.load(start_point / "vars" / f"{frame}.npy")).float()
        hair = entry["mask_hair"].detach().float().cpu()
        factor = orientation_factor(hair.shape, angle.shape)
        confidence = orientation_confidence(variance)
        hair_map = (F.avg_pool2d(hair[None, None], factor)[0, 0] >= 0.5).float()
        weight = confidence * hair_map
        device = entry["image"].device
        entry["orient_angle"] = (torch.from_numpy(angle).float() / 180.0).to(device)
        entry["orient_weight"] = weight.to(device)
        entry["orient_norm"] = float(weight.sum())


# Sum of the squared turning angles at the strand vertices; joints [J, 3] hold the vertices (a, b, c).
def squared_turning_angles(positions: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
    first = positions[joints[:, 1]] - positions[joints[:, 0]]
    second = positions[joints[:, 2]] - positions[joints[:, 1]]
    with torch.no_grad():
        kept = torch.nonzero(
            (first.norm(dim=-1) >= JOINT_MIN_LENGTH)
            & (second.norm(dim=-1) >= JOINT_MIN_LENGTH), as_tuple=True)[0]
    first, second = first[kept], second[kept]
    tangent = first / first.norm(dim=-1, keepdim=True)
    following = second / second.norm(dim=-1, keepdim=True)
    cross = torch.linalg.cross(tangent, following, dim=-1)
    angle = torch.atan2(torch.sqrt((cross * cross).sum(dim=-1) + JOINT_ANGLE_GUARD),
                        (tangent * following).sum(dim=-1))
    return angle.square().sum()


# Direction field of the candidate segments: sources, candidates, targets and the principal direction e1.
@torch.no_grad()
def direction_field(midpoints: np.ndarray, tangents: np.ndarray, strands: np.ndarray,
                    exposures: np.ndarray, device="cpu") -> dict:
    from scipy.spatial import cKDTree
    count = int(exposures.shape[0])
    source_count = (DIRECTION_SOURCE_PERCENT * count + 99) // 100
    # lexsort sorts by the last key first: the exposure (descending), then the position.
    order = np.lexsort((np.arange(count), -exposures))
    sources = np.zeros(count, dtype=bool)
    sources[order[:source_count]] = True
    source_ids = np.nonzero(sources)[0]
    candidates = np.nonzero(~sources)[0]
    tensor = torch.zeros(candidates.size, 3, 3, dtype=torch.float32)
    if source_ids.size > 0 and candidates.size > 0:
        tree = cKDTree(midpoints[source_ids])
        pending, k = np.arange(candidates.size), DIRECTION_QUERY_START
        while pending.size > 0:
            step = max(1, DIRECTION_QUERY_ENTRIES // k)
            unfinished = []
            for start in range(0, pending.size, step):
                segments = pending[start:start + step]
                query = candidates[segments]
                distance, index = tree.query(midpoints[query], k=k,
                                             distance_upper_bound=DIRECTION_RADIUS, workers=-1)
                found = index < source_ids.size
                neighbour = source_ids[np.where(found, index, 0)]
                other = found & (strands[neighbour] != strands[query][:, None])
                # A query is complete when it lists every source nearer than R, the neighbour cap, or every source.
                complete = ((~found[:, -1]) | (other.sum(axis=1) >= DIRECTION_NEIGHBOURS)
                            | (k >= source_ids.size))
                kept = (other & (np.cumsum(other, axis=1) <= DIRECTION_NEIGHBOURS))[complete]
                radius = np.where(kept, distance[complete].astype(np.float32),
                                  0.0) / DIRECTION_RADIUS
                weight = np.where(kept, (1.0 - radius * radius) ** 2, 0.0)
                direction = torch.from_numpy(np.ascontiguousarray(
                    tangents[neighbour[complete]], dtype=np.float32))
                weighted = torch.from_numpy(weight)[..., None] * direction
                tensor[torch.from_numpy(segments[complete])] = torch.bmm(
                    weighted.transpose(1, 2), direction)
                unfinished.append(segments[~complete])
            pending = np.concatenate(unfinished)
            k *= 4
    tensor = tensor.to(device)
    support = tensor.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    values, vectors = [], []
    for start in range(0, tensor.shape[0], DIRECTION_EIGH_BATCH):
        # eigh sorts the eigenvalues in ascending order.
        solution = torch.linalg.eigh(tensor[start:start + DIRECTION_EIGH_BATCH])
        values.append(solution.eigenvalues)
        vectors.append(solution.eigenvectors[..., 2])
    values = torch.cat(values) if values else tensor.new_zeros(0, 3)
    principal = torch.cat(vectors) if vectors else tensor.new_zeros(0, 3)
    positive = support > 0.0
    coherence = torch.where(positive, (values[:, 2] - values[:, 1])
                            / torch.where(positive, support, torch.ones_like(support)),
                            torch.zeros_like(support))
    return {"sources": torch.from_numpy(sources).to(device),
            "candidates": torch.from_numpy(candidates).to(device), "e1": principal,
            "targets": (support >= DIRECTION_SUPPORT_MIN) & (coherence >= DIRECTION_COHERENCE_MIN)}


# Sum over the target segments of lbar (1 - |t . e1|), with the length lbar detached.
def direction_misalignment(positions: torch.Tensor, vertex_ids: torch.Tensor,
                           e1: torch.Tensor) -> torch.Tensor:
    difference = positions[vertex_ids[:, 1]] - positions[vertex_ids[:, 0]]
    with torch.no_grad():
        kept = torch.nonzero(difference.norm(dim=-1) >= DIRECTION_MIN_LENGTH, as_tuple=True)[0]
    difference = difference[kept]
    length = difference.norm(dim=-1)
    tangent = difference / length[:, None]
    return (length.detach() * (1.0 - (tangent * e1[kept]).sum(dim=-1).abs())).sum()


# Direction render, strand joints and direction field of the hair scene.
class StrandRegularizers:

    # Direction image C [3, H, W] over black: the doubled-angle colour of each strand segment.
    def render_direction(self, entry) -> torch.Tensor:
        segment_points, col_r, col_r_b = self._build_seg_tensors(
            campos=entry["campos"], colors="direction", view=entry)
        color, _aux = self._rasterize(
            entry, segment_points, col_r, col_r_b,
            background=segment_points.new_zeros(3))
        return color

    # Direction colours [n, 3] of the staged segments; a head primitive takes (0, 0, 0).
    def _direction_colors(self, verts: torch.Tensor, segments, view) -> torch.Tensor:
        strand = self.segment_strand[segments] >= 0
        projection = view["proj_matrix"].to(device=verts.device, dtype=verts.dtype)
        hom = F.pad(verts, (0, 1), value=1.0) @ projection                  # [n, 2, 4]
        w = hom[..., 3].detach()
        # Only the segments in front of the near limit take a colour, so the division adds no inf.
        kept = torch.nonzero(
            strand & (w > AA3D_CLIP_W_MIN).all(dim=1) & torch.isfinite(w).all(dim=1),
            as_tuple=True)[0]
        colors = verts.new_zeros(int(verts.shape[0]), 3)
        if kept.numel() == 0:
            return colors
        hom = hom[kept]
        half_size = hom.new_tensor([0.5 * float(view["img_width"]),
                                    0.5 * float(view["img_height"])])
        pixel = hom[..., :2] / hom[..., 3:4] * half_size                    # [k, 2, 2]
        d = pixel[:, 1] - pixel[:, 0]
        d_u, d_v = d[:, 0], d[:, 1]
        denominator = d_u * d_u + d_v * d_v + DIRECTION_EPS
        values = torch.stack(((d_u * d_u - d_v * d_v) / denominator,
                              2.0 * d_u * d_v / denominator,
                              torch.ones_like(d_u)), dim=-1)
        return colors.index_put((kept,), values)

    # Joints [J, 3] of the strands: the vertices of two consecutive active segments.
    @torch.no_grad()
    def strand_joints(self) -> torch.Tensor:
        segments = torch.nonzero(
            (self.segment_strand >= 0) & self.active_mask & (self.segment_next >= 0),
            as_tuple=True)[0]
        following = self.segment_next[segments]
        ids = self.segment_vertex_ids
        return torch.stack((ids[segments, 0], ids[segments, 1], ids[following, 1]), dim=1)

    # Build the direction field from the active strand segments; _direction_field holds the targets and e1.
    @torch.no_grad()
    def update_direction_field(self) -> None:
        positions = self.strand_vertices.detach()
        device = positions.device
        segments = torch.nonzero(
            (self.segment_strand >= 0) & self.active_mask, as_tuple=True)[0]
        ids = self.segment_vertex_ids[segments]
        ids_cpu = ids.cpu()
        first = positions[ids[:, 0]].float().cpu()
        second = positions[ids[:, 1]].float().cpu()
        difference = second - first
        length = difference.norm(dim=-1)
        taking = length >= DIRECTION_MIN_LENGTH
        ema = self.strand_vertex_ema[:, 3].float().cpu()
        exposure = 0.5 * (ema[ids_cpu[:, 0]] + ema[ids_cpu[:, 1]])
        field = direction_field(
            (0.5 * (first + second))[taking].numpy(),
            (difference[taking] / length[taking, None]).numpy(),
            self.segment_strand[segments].cpu()[taking].numpy(),
            exposure[taking].numpy(), device=device)
        taking = taking.to(device)
        part = segments[taking]
        targets = field["candidates"][field["targets"]]
        self._direction_field = {"segments": part[targets],
                                 "e1": field["e1"][field["targets"]].to(positions.dtype)}
