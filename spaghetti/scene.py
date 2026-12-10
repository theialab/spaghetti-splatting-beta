from __future__ import annotations
import contextlib
import functools
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from spaghetti_rasterizer import (
    BetaExtent, Kernel, SpaghettiRasterizationSettings, SpaghettiRasterizer,
    fused_point_reference_payload, fused_point_reference_visibility,
)
from spaghetti.svoronoi_eval import eval_svoronoi_reference_color
from spaghetti.dataset import (
    load_scene, load_colmap_pcd, synthetic_random_pcd)
from spaghetti.checkpoint import (
    _quaternion_multiply,
    canonicalize_quaternion_scale_tangent_axis,
    half_length_to_softplus_latent,
    initialize_shared_rotation_frame,
    point_limit_to_midpoint_direction_length,
    quaternion_frame_x_axis,
    softplus_latent_to_half_length,
)
from spaghetti.args import (
    AA3D_CLIP_W_MIN, AA_2D_PX_BETA, BETA_B_MAX, BETA_B_MIN,
    DBS_SVORONOI_PERIOD, DENSITY_PEAK_ALPHA, FREEZE_ITERATION,
    NERF_SYNTHETIC_CAMERA_RADIUS,
    NUM_POINTS_PER_PRIMITIVE, POLYLINE_ALIGNED_ANGLE, POLYLINE_ALIGNED_KERNEL,
    POLYLINE_ALIGNED_OVERLAP, POLYLINE_ALIGNED_TURN,
    POLYLINE_ATTRACT_LENGTH_FRACTION, POLYLINE_CONTINUATION_GAP,
    POLYLINE_DET_FLOOR, POLYLINE_END_WEIGHT, POLYLINE_FACING_COS,
    POLYLINE_FACING_MIN_GAP, POLYLINE_KERNEL_AGREE, POLYLINE_KERNEL_MERGE,
    POLYLINE_MATCH_GAP, POLYLINE_MAX_NEIGHBOURS_PER_POINT, POLYLINE_MIN_ALPHA,
    POLYLINE_MIN_LENGTH_RATIO, POLYLINE_SEARCH_MARGIN,
    POLYLINE_SIDE_OFFSET_FRACTION, POLYLINE_STAGGERED_DISTANCE,
    POSITION_LR_MAX_STEPS, SEGMENT_POSE_INIT_HALF_LENGTH,
    SEGMENT_POSE_MAX_HALF_LENGTH, SIGMA, SYNTHETIC_START_HALF_WIDTH,
    VISIBILITY_PREFILTER_PIXEL_PAD,
    VISIBILITY_PREFILTER_SCALE, VISIBLE_SVORONOI_SITE_COUNT,
)

# Error of a checkpoint or a config of the Gaussian kernel.
GAUSSIAN_KERNEL_ERROR = ("the checkpoint or the config uses the Gaussian kernel; "
                         "this repository holds only the Beta kernel")


# Cyclic column order [N, 3] that starts at the kernel axis with the largest |R^T (B - A)|.
def _along_axis_order(
        point_a: torch.Tensor, point_b: torch.Tensor,
        rotation: torch.Tensor) -> torch.Tensor:
    local_direction = torch.einsum(
        "ni,nij->nj", (point_b - point_a).detach(), rotation.detach())
    along = local_direction.abs().argmax(dim=-1)
    offsets = torch.arange(3, device=along.device)
    return (along[:, None] + offsets[None, :]) % 3


# Unit quaternion and scales of the frame whose column 0 is the along axis of order.
def _along_frame(
        quaternion: torch.Tensor, scales: torch.Tensor,
        order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    unit = F.normalize(quaternion, dim=-1, eps=1e-12)
    permutations = unit.new_tensor((
        (1.0, 0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5, 0.5),
        (0.5, -0.5, -0.5, -0.5),
    ))
    frame = _quaternion_multiply(unit, permutations[order[:, 0]])
    return frame, scales.gather(1, order)


# Orthonormal basis [P, 3, 2] of the plane perpendicular to each normal; a zero normal gives 0.
def _plane_basis(normal: torch.Tensor) -> torch.Tensor:
    helper = F.one_hot(normal.abs().argmin(dim=-1), 3).to(normal.dtype)
    first = F.normalize(torch.linalg.cross(normal, helper, dim=-1), dim=-1)
    second = torch.linalg.cross(normal, first, dim=-1)
    return torch.stack((first, second), dim=-1)


# Rotate vectors [P, 3, k] by the smallest rotation that takes source to target (Rodrigues).
def _rotate_by_smallest(
        source: torch.Tensor, target: torch.Tensor,
        vectors: torch.Tensor) -> torch.Tensor:
    axis = torch.linalg.cross(source, target, dim=-1)[:, :, None]
    axis = axis.expand_as(vectors)
    cosine = (source * target).sum(dim=-1)[:, None, None]
    first = torch.linalg.cross(axis, vectors, dim=1)
    return vectors + first + torch.linalg.cross(axis, first, dim=1) / (
        1.0 + cosine)


# Frame [n, 4] that the rasterizer reads; a joined segment rotates x(q) onto V1 - V0.
def _drawn_frame(
        quaternion: torch.Tensor, verts: torch.Tensor,
        joined: torch.Tensor) -> torch.Tensor:
    direction = quaternion_frame_x_axis(quaternion)
    segment_direction = F.normalize(verts[:, 1] - verts[:, 0], dim=-1, eps=1e-12)
    cosine = (direction * segment_direction).sum(dim=-1, keepdim=True)
    rotation = F.normalize(torch.cat(
        (1.0 + cosine, torch.linalg.cross(direction, segment_direction, dim=-1)),
        dim=-1), dim=-1, eps=1e-12)
    follow = joined[:, None] & (1.0 + cosine >= 1e-6)
    return torch.where(
        follow, _quaternion_multiply(rotation, quaternion), quaternion)


# Renumber the vertices to 0..V-1; the ends of a vertex with fewer than two ends become -1.
def compact_joint_vertices(vertex: torch.Tensor) -> torch.Tensor:
    flat = vertex.reshape(-1)
    held = flat >= 0
    ids, inverse, counts = torch.unique(
        flat[held], return_inverse=True, return_counts=True)
    stays = counts >= 2
    new_ids = torch.cumsum(stays.long(), dim=0) - 1
    compact = torch.full_like(flat, -1)
    compact[held] = torch.where(
        stays[inverse], new_ids[inverse], torch.full_like(inverse, -1))
    return compact.reshape(vertex.shape)


# Every end pair (a < b) of each vertex as flat end ids [P, 2], in ascending order.
def joint_vertex_pairs(vertex: torch.Tensor) -> torch.Tensor:
    flat = vertex.reshape(-1)
    ends = torch.nonzero(flat >= 0, as_tuple=True)[0]
    # The ends of one vertex follow each other in ascending order.
    ends = ends[torch.argsort(flat[ends] * flat.numel() + ends)]
    group = flat[ends]
    degree = torch.bincount(group)
    start = torch.cumsum(degree, dim=0) - degree
    place = torch.arange(ends.numel(), device=flat.device)
    later = degree[group] - 1 - (place - start[group])
    first = torch.repeat_interleave(place, later)
    base = torch.cumsum(later, dim=0) - later
    step = (torch.arange(first.numel(), device=flat.device)
            - torch.repeat_interleave(base, later))
    pairs = torch.stack((ends[first], ends[first + 1 + step]), dim=1)
    return pairs[torch.argsort(pairs[:, 0] * flat.numel() + pairs[:, 1])]


# Warp kernel that keeps the K nearest neighbours within r_i of each point.
@functools.lru_cache(maxsize=None)
def _polyline_neighbour_kernels():
    import warp as wp
    wp.init()

    @wp.kernel(enable_backward=False)
    def nearest_neighbours(grid: wp.uint64, points: wp.array(dtype=wp.vec3),
                           radius: wp.array(dtype=wp.float32),
                           capacity: wp.int32,
                           index: wp.array(dtype=wp.int32),
                           distance: wp.array(dtype=wp.float32)):
        end = wp.hash_grid_point_id(grid, wp.tid())
        reach = radius[end]
        first = end * capacity
        last = first + capacity - 1
        for other in wp.hash_grid_query(grid, points[end], reach):
            if other != end:
                gap = wp.length(points[other] - points[end])
                if gap <= reach:
                    if gap < distance[last] or (
                            gap == distance[last] and other < index[last]):
                        slot = last
                        while slot > first:
                            before = distance[slot - 1]
                            if before < gap or (
                                    before == gap and index[slot - 1] < other):
                                break
                            distance[slot] = before
                            index[slot] = index[slot - 1]
                            slot -= 1
                        distance[slot] = gap
                        index[slot] = other

    return nearest_neighbours


# Warp kernel that keeps the K nearest segments within factor min(width) of each segment.
@functools.lru_cache(maxsize=None)
def _polyline_segment_kernels():
    import warp as wp
    wp.init()

    # Largest |coordinate| of the two endpoints of a segment.
    @wp.func
    def coordinate_scale(start_point: wp.vec3, end_point: wp.vec3):
        return wp.max(
            wp.max(wp.max(wp.abs(start_point[0]), wp.abs(start_point[1])),
                   wp.max(wp.abs(start_point[2]), wp.abs(end_point[0]))),
            wp.max(wp.abs(end_point[1]), wp.abs(end_point[2])))

    @wp.kernel(enable_backward=False)
    def nearest_segments(bvh: wp.uint64, lower: wp.array(dtype=wp.vec3),
                         upper: wp.array(dtype=wp.vec3),
                         start: wp.array(dtype=wp.vec3),
                         end: wp.array(dtype=wp.vec3),
                         width: wp.array(dtype=wp.float32),
                         factor: wp.float32, parallel: wp.float32,
                         capacity: wp.int32,
                         index: wp.array(dtype=wp.int32),
                         distance: wp.array(dtype=wp.float32)):
        segment = wp.tid()
        first = segment * capacity
        last = first + capacity - 1
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        start_a = start[segment]
        step_a = end[segment] - start_a
        a = wp.dot(step_a, step_a)
        width_a = width[segment]
        scale_a = coordinate_scale(start_a, end[segment])
        query = wp.bvh_query_aabb(bvh, lower[segment], upper[segment])
        other = int(0)
        while wp.bvh_query_next(query, other):
            if other != segment:
                # Closest points of two segments (Ericson, Real-Time Collision Detection, 5.1.9).
                start_b = start[other]
                step_b = end[other] - start_b
                offset = start_a - start_b
                e = wp.dot(step_b, step_b)
                b = wp.dot(step_a, step_b)
                c = wp.dot(step_a, offset)
                f = wp.dot(step_b, offset)
                denominator = a * e - b * b
                s = zero
                if denominator > parallel * a * e:
                    s = wp.clamp((b * f - c * e) / denominator, zero, one)
                t = (b * s + f) / e
                if t < zero:
                    s = wp.clamp(-c / a, zero, one)
                elif t > one:
                    s = wp.clamp((b - c) / a, zero, one)
                t = wp.clamp(t, zero, one)
                gap = wp.length(
                    (start_a + s * step_a) - (start_b + t * step_b))
                slack = (factor - one) * (
                    scale_a + coordinate_scale(start_b, end[other]))
                if gap <= factor * wp.min(width_a, width[other]) + slack:
                    if gap < distance[last] or (
                            gap == distance[last] and other < index[last]):
                        slot = last
                        while slot > first:
                            before = distance[slot - 1]
                            if before < gap or (
                                    before == gap and index[slot - 1] < other):
                                break
                            distance[slot] = before
                            index[slot] = index[slot - 1]
                            slot -= 1
                        distance[slot] = gap
                        index[slot] = other

    return nearest_segments


# 3D filter scale in pixels; 0 or less turns the 3D filter off.
def _aa3d_px(args) -> float:
    return float(getattr(args, "aa_3d_px", 0.0))


# Sampling rate nu_hat [N] of each segment: max over training cameras of f_max / z_min.
def _aa3d_sampling_rate(vertices: torch.Tensor, cameras) -> torch.Tensor:
    points = vertices.detach()
    count = points.shape[0]
    ones = points.new_ones(count, 1)
    endpoint_a = torch.cat((points[:, 0], ones), dim=1)
    endpoint_b = torch.cat((points[:, 1], ones), dim=1)
    rates = points.new_zeros(count)
    for entry in cameras:
        projection = torch.as_tensor(
            entry["proj_matrix"], device=points.device, dtype=points.dtype)
        clip_a = endpoint_a @ projection
        clip_b = endpoint_b @ projection
        t_enter = points.new_zeros(count)
        t_exit = points.new_ones(count)
        parallel_outside = torch.zeros(
            count, dtype=torch.bool, device=points.device)
        # Plane values w - WMIN, x + w, w - x, y + w, w - y are nonnegative on the kept side.
        planes = (
            (clip_a[:, 3] - AA3D_CLIP_W_MIN, clip_b[:, 3] - AA3D_CLIP_W_MIN),
            (clip_a[:, 0] + clip_a[:, 3], clip_b[:, 0] + clip_b[:, 3]),
            (clip_a[:, 3] - clip_a[:, 0], clip_b[:, 3] - clip_b[:, 0]),
            (clip_a[:, 1] + clip_a[:, 3], clip_b[:, 1] + clip_b[:, 3]),
            (clip_a[:, 3] - clip_a[:, 1], clip_b[:, 3] - clip_b[:, 1]),
        )
        for value_a, value_b in planes:
            denominator = value_b - value_a
            nonparallel = denominator != 0.0
            intersection = -value_a / torch.where(
                nonparallel, denominator, torch.ones_like(denominator))
            t_enter = torch.where(
                denominator > 0.0,
                torch.maximum(t_enter, intersection), t_enter)
            t_exit = torch.where(
                denominator < 0.0,
                torch.minimum(t_exit, intersection), t_exit)
            parallel_outside |= (~nonparallel) & (value_a < 0.0)
        visible = (~parallel_outside) & (t_enter <= t_exit)
        delta_w = clip_b[:, 3] - clip_a[:, 3]
        z_enter = clip_a[:, 3] + t_enter * delta_w
        z_exit = clip_a[:, 3] + t_exit * delta_w
        z_visible_min = torch.minimum(z_enter, z_exit)
        focal_max = max(
            0.5 * entry["img_width"] / math.tan(entry["FoVx"] * 0.5),
            0.5 * entry["img_height"] / math.tan(entry["FoVy"] * 0.5))
        rate = torch.where(
            visible & (z_visible_min > 0.0),
            focal_max / z_visible_min.clamp_min(1e-6),
            torch.zeros_like(z_visible_min))
        rates = torch.maximum(rates, rate)
    return rates


# Fibonacci sphere directions of the released spherical Voronoi implementation.
def _reference_fibonacci_sphere(n_sites, dtype, device):
    index = torch.arange(n_sites, dtype=dtype, device=device) + 0.5
    angle = math.pi * (3.0 - math.sqrt(5.0)) * index
    y = 1.0 - 2.0 * index / n_sites
    radius = (1.0 - y * y).clamp_min(0.0).sqrt()
    return torch.stack(
        [torch.cos(angle) * radius, y, torch.sin(angle) * radius], -1)


# Spherical Voronoi sites, colours and log_tau of each segment from its base colour.
def _init_svoronoi_reference(colors_raw, initial_rgb, n_sites):
    leading = colors_raw.shape[:-1]
    directions = _reference_fibonacci_sphere(
        n_sites, colors_raw.dtype, colors_raw.device)
    sites = nn.Parameter(
        directions.view(*((1,) * len(leading)), n_sites, 3)
        .expand(*leading, n_sites, 3).clone())
    base_color = initial_rgb.to(
        device=colors_raw.device, dtype=colors_raw.dtype)
    segment_colors = base_color.view(
        base_color.shape[0], *((1,) * (len(leading) - 1)), 1, 3)
    colors = nn.Parameter(
        segment_colors.expand(*leading, n_sites, 3).clone() - 0.5)
    log_tau = nn.Parameter(torch.zeros(
        *leading, n_sites, dtype=colors_raw.dtype,
        device=colors_raw.device))
    return sites, colors, log_tau


# Random centers and quantized RGB values of the 3DGS-MCMC random initialization.
def _random_reference_mcmc_inputs(training_data, num_primitives: int):
    num_primitives = int(num_primitives)
    if num_primitives <= 0:
        raise ValueError(
            "random reference MCMC requires a positive num_primitives")
    if not training_data:
        raise ValueError("random reference MCMC requires training views")

    camera_centers = torch.stack([
        item["campos"].detach().cpu() for item in training_data])
    camera_mean = camera_centers.mean(dim=0)
    radius = float((camera_centers - camera_mean).norm(
        dim=1).max().item() * 1.1)
    centers = (
        np.random.random((num_primitives, 3))
        * (6.0 * radius) - 3.0 * radius).astype(np.float32)
    random_sh = np.random.random((num_primitives, 3)) / 255.0
    rgb_u8 = np.asarray(
        (0.5 + 0.28209479177387814 * random_sh) * 255.0,
        dtype=np.uint8)
    rgb = rgb_u8.astype(np.float32) / 255.0
    return centers, rgb


# Initial scale of DBS: the RMS distance to three neighbours.
def _random_reference_mcmc_scale(dist2: torch.Tensor) -> torch.Tensor:
    return dist2.clamp_min(1e-7).sqrt()


# Raise for b = +inf in every entry (the Gaussian kernel) and for a b that is not finite.
def _require_kernel_shape_state(state_dict) -> None:
    shape = state_dict.get("uni_logbeta_nn")
    if shape is None:
        return
    if torch.isposinf(shape).all():
        raise ValueError(GAUSSIAN_KERNEL_ERROR)
    nonfinite_count = int((~torch.isfinite(shape)).sum())
    if nonfinite_count > 0:
        raise ValueError(
            f"the Beta kernel needs a finite b for every segment, but {nonfinite_count} "
            "segments of the checkpoint hold another value")


# A Blender-format scene renders over white; other scenes render over black.
def _white_background(args) -> bool:
    return getattr(args, "scene_type", None) == "blender"


# Segments in segment pose (midpoint, softplus half-length latent, quaternion) and their rendering.
class SpaghettiScene(nn.Module):

    def __init__(
        self,
        args,
        training_data: list,
        vis_data: list,
        opacity_nn: nn.Parameter,
        bg_color: torch.Tensor,
        num_segments: int,
        colors_raw: nn.Parameter,
        svoronoi_reference_sites_nn: nn.Parameter,
        svoronoi_reference_colors_nn: nn.Parameter,
        svoronoi_reference_log_tau_nn: nn.Parameter,
        quat_nn: nn.Parameter,
        uni_logscale_nn: nn.Parameter,
        uni_logbeta_nn: nn.Parameter,
        seg_mid: nn.Parameter,
        seg_half_length: nn.Parameter,
    ):
        super().__init__()
        self.args = args
        self.training_data = training_data
        self.vis_data = vis_data
        self.opacity_nn = opacity_nn
        self.bg_color = bg_color
        self.num_segments = num_segments
        self.colors_raw = colors_raw
        self.svoronoi_reference_sites_nn = svoronoi_reference_sites_nn
        self.svoronoi_reference_colors_nn = svoronoi_reference_colors_nn
        self.svoronoi_reference_log_tau_nn = svoronoi_reference_log_tau_nn
        self.quat_nn = quat_nn
        self.uni_logscale_nn = uni_logscale_nn
        self.uni_logbeta_nn = uni_logbeta_nn
        self.seg_mid = seg_mid
        self.seg_half_length = seg_half_length
        self.register_buffer("active_sh_degree", torch.tensor(0))
        # Active mask: True = in scene, False = invisible to the rasterizer.
        self.register_buffer("active_mask", torch.ones(num_segments, dtype=torch.bool, device="cuda"))
        if _aa3d_px(args) > 0.0:
            # Per-segment nu_hat of the 3D filter; from_args or load_state_dict fills it.
            self.register_buffer(
                "aa3d_nu_hat", torch.zeros(num_segments, device="cuda"))
        # joint_vertex[i, e]: vertex id of endpoint e of segment i, or -1 at an open end.
        self.register_buffer(
            "joint_vertex",
            torch.full((num_segments, 2), -1, dtype=torch.int64,
                       device="cuda"))
        # _joint_count and _vertex_count cache the counts as ints, so _verts needs no GPU sync.
        self._joint_count = 0
        self._vertex_count = 0
        self._prepacked_uni_stage = None
        self._static_uni_stage = None
        self._static_point_stage = None
        self._in_evaluation = False

    def _invalidate_static_inference_cache(self):
        self._prepacked_uni_stage = None
        self._static_uni_stage = None
        self._static_point_stage = None

    # Context in which every render takes the evaluation route with a payload staged once.
    @contextlib.contextmanager
    def evaluation_route(self):
        self._invalidate_static_inference_cache()
        previous = self._in_evaluation
        self._in_evaluation = True
        try:
            yield
        finally:
            self._in_evaluation = previous
            self._invalidate_static_inference_cache()

    def load_state_dict(self, state_dict, strict: bool = True):
        self._invalidate_static_inference_cache()
        _require_kernel_shape_state(state_dict)
        out = super().load_state_dict(state_dict, strict=strict)
        self.register_buffer(
            "joint_vertex", compact_joint_vertices(self.joint_vertex))
        self._refresh_joint_count()
        # The attraction pairs of the last event refer to the old segments.
        self._polyline_attraction_pairs = None
        self._polyline_attraction_width = None
        self._mark_geometry_mutated()
        return out

    # Set _vertex_count and _joint_count (held ends minus vertices); build _joint_vertex_index (GPU syncs).
    def _refresh_joint_count(self):
        vertex = getattr(self, "joint_vertex", None)
        held = 0 if vertex is None else int((vertex >= 0).sum())
        self._vertex_count = int(vertex.max()) + 1 if held else 0
        self._joint_count = held - self._vertex_count
        self._joint_vertex_index = None
        if vertex is not None:
            flat = vertex.reshape(-1)
            positions = torch.nonzero(flat >= 0, as_tuple=True)[0]
            vertices = flat[positions]
            degree = torch.bincount(vertices, minlength=self._vertex_count)
            self._joint_vertex_index = (
                vertex, self._static_inference_tensor_stamp(vertex),
                positions, vertices, degree)

    # Index (positions, vertices, degree) of the vertex mean of _verts, or None when _joint_count is 0.
    def _joint_vertex_mean_index(self):
        table = getattr(self, "joint_vertex", None)
        if table is None:
            return None
        cached = getattr(self, "_joint_vertex_index", None)
        if (cached is None or cached[0] is not table
                or cached[1] != self._static_inference_tensor_stamp(table)):
            self._refresh_joint_count()
            cached = self._joint_vertex_index
        return cached[2:] if self._joint_count > 0 else None

    # Keep the vertex table of the kept segments; renumber the vertices.
    def _keep_joint_vertex_segments(self, keep: torch.Tensor):
        vertex = getattr(self, "joint_vertex", None)
        if vertex is None:
            return
        kept = compact_joint_vertices(vertex[keep])
        self.register_buffer("joint_vertex", kept)
        self._refresh_joint_count()

    # Keep the per-segment tables of the segments where keep is True; this scene has the vertex table only.
    def _keep_segment_labels(self, keep: torch.Tensor) -> None:
        self._keep_joint_vertex_segments(keep)

    # Append two open ends for each of count new segments.
    def _append_open_ends(self, count: int) -> None:
        vertex = getattr(self, "joint_vertex", None)
        if vertex is not None:
            self.joint_vertex = torch.cat(
                (vertex, vertex.new_full((count, 2), -1)))

    # Invalidate derived data after a discrete geometry edit.
    def _mark_geometry_mutated(self):
        self._invalidate_static_inference_cache()

    # Start points of from_args: (centres, colours, scales, frames or None, opacity logit or None).
    @classmethod
    def _start_points(cls, args, training_data: list):
        pcd = None
        pcd_source = "colmap"
        if (args.scene_type == "blender"
                and not bool(getattr(args, "_checkpoint_bootstrap", False))):
            if args.colmap_dir is not None:
                raise ValueError(
                    "a Blender-format scene starts from the 3DGS random start: "
                    "set colmap_dir to None")
            # synthetic_start_box sets the cube of the random start; it has no effect for a COLMAP scene.
            camera_radius = torch.stack([
                item["campos"].detach().cpu() for item in training_data]).norm(dim=1).max().item()
            half_width = SYNTHETIC_START_HALF_WIDTH
            if args.synthetic_start_box == "camera":
                half_width = (SYNTHETIC_START_HALF_WIDTH * camera_radius
                              / NERF_SYNTHETIC_CAMERA_RADIUS)
            print(f"[init] 3DGS random start: half width {half_width:.3f} "
                  f"({args.synthetic_start_box}, camera radius {camera_radius:.3f})")
            pcd = synthetic_random_pcd(int(args.seed), half_width)
            pcd_source = "3DGS random start"
        elif args.colmap_dir is not None:
            pcd = load_colmap_pcd(args.colmap_dir)

        initial_centers = initial_rgb = None
        if pcd is not None:
            initial_centers = torch.as_tensor(
                np.asarray(pcd.points), dtype=torch.float32,
                device="cuda")
            initial_rgb = torch.as_tensor(
                np.asarray(pcd.colors), dtype=torch.float32,
                device="cuda")
            if initial_centers.shape[0] == 0:
                raise ValueError("the start point cloud has no points")
            if int(args.num_primitives) > 0:
                raise ValueError(
                    "a point-cloud start (COLMAP or Blender format) "
                    "uses every point: set num_primitives to 0")

        _pcd_tag    = f"{pcd_source}({pcd.points.shape[0]}pts)" if pcd is not None else "no-colmap"
        print(f"[init] seed: {_pcd_tag}")

        num_segments = (int(initial_centers.shape[0])
                        if initial_centers is not None
                        else int(args.num_primitives))
        if bool(getattr(args, "_checkpoint_bootstrap", False)):
            # The checkpoint resize replaces this one-segment scene, so distCUDA2 does not run here.
            initial_centers = torch.zeros(
                1, 3, dtype=torch.float32, device="cuda")
            initial_rgb = torch.full(
                (1, 3), 0.5, dtype=torch.float32, device="cuda")
            scale = torch.full(
                (1,), max(SIGMA / math.sqrt(2.0), 1e-12),
                dtype=torch.float32, device="cuda")
        else:
            if initial_centers is None:
                centers_cpu, rgb_cpu = _random_reference_mcmc_inputs(
                    training_data, num_segments)
                initial_centers = torch.from_numpy(
                    centers_cpu).to(device="cuda")
                initial_rgb = torch.from_numpy(
                    rgb_cpu).to(device="cuda")
            # distCUDA2 reads three nearest neighbours, so the start needs four points or more.
            if initial_centers.shape[0] < 4:
                raise ValueError(
                    "the unconnected start needs at least 4 points; got "
                    f"{initial_centers.shape[0]}")
            from simple_knn._C import distCUDA2
            scale = _random_reference_mcmc_scale(
                distCUDA2(initial_centers.contiguous().float()))
        return initial_centers, initial_rgb, scale, None, None

    # Load the views and initialise all learnable parameters from args.
    @classmethod
    def from_args(cls, args) -> "SpaghettiScene":
        training_data = load_scene(args.scene_type, "train", args)
        vis_data      = load_scene(args.scene_type, "test", args)

        initial_centers, initial_rgb, scale, start_frames, start_opacity = \
            cls._start_points(args, training_data)
        num_segments = int(initial_centers.shape[0])

        # sqrt(2) maps the DBS scale to the 1/e scale s.
        mcmc_reference_log_scales = (
            scale.mul(math.sqrt(2.0)).log()[:, None].repeat(1, 3))

        # Each point starts as two coincident endpoints.
        control_points = initial_centers[:, None, :].expand(-1, 2, -1).clone()
        opacity_nn = nn.Parameter(torch.zeros(
            num_segments, 1, dtype=torch.float32, device="cuda"))
        if start_opacity is not None:
            opacity_nn.data.fill_(start_opacity)
        # The Voronoi head does not read colors_raw; it keeps its shape for the checkpoint schema.
        colors_per_segment = 2 if args.pervertex_color else 1
        colors_raw = nn.Parameter(torch.zeros(
            num_segments, colors_per_segment, 3,
            dtype=torch.float32, device="cuda"))

        # Per-segment quaternion and three log-scales; the frame does not depend on the endpoints.
        quat_init = torch.zeros(num_segments, 1, 4, device="cuda")
        quat_init[..., 0] = 1.0
        quat_nn = nn.Parameter(quat_init)
        uni_logscale_nn = nn.Parameter(
            mcmc_reference_log_scales[:, None, :].clone())
        # Beta shape b [N, 1]: b = 0 gives gamma = 4.
        uni_logbeta_nn = nn.Parameter(
            torch.zeros((num_segments, 1), device="cuda"))

        # Segment pose: the local X axis of the quaternion frame is the segment direction.
        with torch.no_grad():
            if bool(getattr(args, "_checkpoint_bootstrap", False)):
                canonical_quaternion, canonical_log_scales = \
                    canonicalize_quaternion_scale_tangent_axis(
                        quat_nn[:, 0], uni_logscale_nn[:, 0])
            elif start_frames is not None:
                # The three scales of a start point are equal, so the given frame needs no column order.
                canonical_quaternion = start_frames
                canonical_log_scales = uni_logscale_nn[:, 0].clone()
            else:
                canonical_quaternion, canonical_log_scales = \
                    initialize_shared_rotation_frame(
                        quat_nn[:, 0], uni_logscale_nn[:, 0],
                        int(args.seed))
            quat_nn[:, 0].copy_(canonical_quaternion)
            uni_logscale_nn[:, 0].copy_(canonical_log_scales)
            direction0 = quaternion_frame_x_axis(
                canonical_quaternion)
            midpoint0 = control_points.mean(dim=1)
            # Float32 must resolve the half-length at the midpoint, so the two endpoints differ.
            initial_half_length = torch.full(
                (midpoint0.shape[0], 1),
                SEGMENT_POSE_INIT_HALF_LENGTH,
                dtype=midpoint0.dtype, device=midpoint0.device)
            representable_length = (
                8.0 * torch.finfo(midpoint0.dtype).eps
                * midpoint0.abs().amax(dim=-1, keepdim=True).clamp_min(1.0))
            initial_half_length = torch.maximum(
                initial_half_length, representable_length).clamp_max(
                    SEGMENT_POSE_MAX_HALF_LENGTH)
            midpoint0, direction0, half_length0 = \
                point_limit_to_midpoint_direction_length(
                    control_points, initial_half_length, direction0)
            half_length0 = half_length_to_softplus_latent(half_length0)
        seg_mid = nn.Parameter(midpoint0)
        seg_half_length = nn.Parameter(half_length0)

        (svoronoi_reference_sites_nn,
         svoronoi_reference_colors_nn,
         svoronoi_reference_log_tau_nn) = _init_svoronoi_reference(
             colors_raw, initial_rgb, VISIBLE_SVORONOI_SITE_COUNT)

        # Background colour as a logit; the clip keeps the logit finite.
        _c = np.clip(np.ones(3) if _white_background(args) else np.zeros(3),
                     1e-4, 1.0 - 1e-4)
        _logit = np.log(_c / (1.0 - _c)).astype(np.float32)
        bg_color = torch.tensor(_logit, dtype=torch.float32, device="cuda")

        obj = cls(
            args=args,
            training_data=training_data,
            vis_data=vis_data,
            opacity_nn=opacity_nn,
            bg_color=bg_color,
            num_segments=num_segments,
            colors_raw=colors_raw,
            svoronoi_reference_sites_nn=svoronoi_reference_sites_nn,
            svoronoi_reference_colors_nn=svoronoi_reference_colors_nn,
            svoronoi_reference_log_tau_nn=svoronoi_reference_log_tau_nn,
            quat_nn=quat_nn,
            uni_logscale_nn=uni_logscale_nn,
            uni_logbeta_nn=uni_logbeta_nn,
            seg_mid=seg_mid, seg_half_length=seg_half_length,
        )
        camera_centers = torch.stack([
            item["campos"].detach().cpu() for item in training_data])
        camera_mean = camera_centers.mean(dim=0)
        obj.mcmc_spatial_lr_scale = float(
            (camera_centers - camera_mean).norm(dim=1).max().item()
            * 1.1)
        obj._finish_start(args)
        # A fresh run computes nu_hat from the start geometry; a checkpoint load reads it.
        if not bool(getattr(args, "_checkpoint_bootstrap", False)):
            obj.refresh_aa3d_nu_hat()
        return obj

    # Finish from_args before the 3D filter refresh; this scene has no more work.
    def _finish_start(self, args) -> None:
        pass

    # Rendered endpoints [n, 2, 3]: an endpoint in a vertex of degree k renders the vertex mean.
    def _verts(self, idx=None):
        index = self._joint_vertex_mean_index()
        shared = index is not None
        # The vertex mean reads all segments, so idx applies after the mean.
        segments = None if shared else idx
        midpoint = (self.seg_mid if segments is None
                    else self.seg_mid[segments])
        quaternion = self.quat_nn[:, 0]
        if segments is not None:
            quaternion = quaternion[segments]
        direction = quaternion_frame_x_axis(quaternion)
        half_length = self._segment_pose_physical_half_length(segments)
        extent = half_length * direction
        private = torch.stack(
            (midpoint - extent, midpoint + extent), dim=1)
        private = self._bound_endpoints(private, midpoint, segments)
        if not shared:
            return private
        # Each held endpoint takes its vertex mean; an open end keeps its private endpoint.
        positions, vertices, degree = index
        flat = private.reshape(-1, 3)
        sums = flat.new_zeros(degree.shape[0], 3).index_add(
            0, vertices, flat.index_select(0, positions))
        mean = sums / degree.to(flat.dtype).clamp_min(1.0)[:, None]
        rendered = flat.index_copy(
            0, positions, mean.index_select(0, vertices)).reshape(
                private.shape)
        return rendered if idx is None else rendered[idx]

    # Private endpoints [n, 2, 3] of the segments of _verts; this scene keeps m - h d and m + h d.
    def _bound_endpoints(self, private, midpoint, segments):
        return private

    # Drawn frames [n, 4]: _drawn_frame for segments in a vertex, else quaternion itself.
    def _drawn_quaternion(self, quaternion, verts, segments):
        if getattr(self, "_joint_count", 0) == 0:
            return quaternion
        joined = (self.joint_vertex[segments] >= 0).any(dim=1)
        return _drawn_frame(quaternion, verts, joined)

    # Kernel log-scales [n, 1, 3] that the render reads: uni_logscale_nn[segments].
    def kernel_log_scales(self, segments=None) -> torch.Tensor:
        return self.uni_logscale_nn if segments is None else self.uni_logscale_nn[segments]

    # Kernel shapes b [n] that the render reads: uni_logbeta_nn[segments, 0].
    def kernel_shapes(self, segments=None) -> torch.Tensor:
        return self.uni_logbeta_nn[:, 0] if segments is None else self.uni_logbeta_nn[segments, 0]

    def _segment_pose_physical_half_length(self, idx=None):
        coordinate = (self.seg_half_length if idx is None
                      else self.seg_half_length[idx])
        return softplus_latent_to_half_length(coordinate)

    # Recompute aa3d_nu_hat from the training views when the 3D filter is on.
    @torch.no_grad()
    def refresh_aa3d_nu_hat(self):
        if _aa3d_px(self.args) <= 0.0:
            return
        self.register_buffer(
            "aa3d_nu_hat",
            _aa3d_sampling_rate(self._verts(), self.training_data))

    # Detached 3D filter width aa_3d_px / nu_hat [n]; an unseen segment gets the largest width.
    def _aa3d_filter_width(self, segments=None) -> Optional[torch.Tensor]:
        aa_3d_px = _aa3d_px(self.args)
        if aa_3d_px <= 0.0:
            return None
        _, act = self._active_segment_selection()
        nu_hat = self.aa3d_nu_hat[act]
        seen = nu_hat > 0.0
        # A device minimum needs no host sync; an empty set gives inf and a largest width of 0.
        smallest_rate = torch.where(
            seen, nu_hat, torch.full_like(nu_hat, float("inf"))).min()
        if segments is not None:
            nu_hat = self.aa3d_nu_hat[segments]
            seen = nu_hat > 0.0
        return torch.where(
            seen, aa_3d_px / nu_hat.clamp_min(1e-12),
            aa_3d_px / smallest_rate)

    # Named Adam parameter groups of build_optimizer.
    def _parameter_groups(self) -> list:
        args = self.args
        position_lr = (args.lr_points * float(getattr(
            self, "mcmc_spatial_lr_scale", 1.0)))
        params = [
            {"params": [self.seg_mid],
             "lr": position_lr, "name": "seg_mid"},
            {"params": [self.seg_half_length],
             "lr": args.lr_seg_len, "name": "seg_half_length"},
            {"params": [self.opacity_nn], "lr": args.lr_opacity, "name": "opacity"},
            {"params": [self.quat_nn], "lr": args.lr_quat, "name": "quat"},
            {"params": [self.uni_logscale_nn],
             "lr": args.lr_uni_scale, "name": "uni_scale"},
            # The Voronoi head owns appearance, so colors_raw stays frozen.
            {"params": [self.colors_raw], "lr": 0.0, "name": "colors"},
            {"params": [self.svoronoi_reference_sites_nn],
             "lr": args.lr_svoronoi_sites,
             "name": "svoronoi_reference_sites"},
            {"params": [self.svoronoi_reference_colors_nn],
             "lr": args.lr_svoronoi_colors,
             "name": "svoronoi_reference_colors"},
            {"params": [self.svoronoi_reference_log_tau_nn],
             "lr": args.lr_svoronoi_tau,
             "name": "svoronoi_reference_log_tau"},
            # update_mcmc_learning_rates sets this LR to 0 at the geometry freeze.
            {"params": [self.uni_logbeta_nn],
             "lr": args.lr_uni_beta, "name": "uni_beta"},
        ]
        return params

    def build_optimizer(self) -> torch.optim.Adam:
        params = self._parameter_groups()
        # A COLMAP start makes the colour table non-contiguous; make every parameter contiguous.
        for group in params:
            for p in group["params"]:
                if not p.data.is_contiguous():
                    p.data = p.data.contiguous()
        opt = torch.optim.Adam(params, lr=0.0, eps=1e-15)
        for g in opt.param_groups:
            g["lr_init"] = g["lr"]
        return opt

    # Keep only the active segments, in place; call once after training.
    def prune_to_active(self):
        mask = self.active_mask
        n_active = int(mask.sum())
        # Only the Parameters of _OPTNAME_TO_ATTR are per-segment; each keeps its requires_grad.
        for name in self._OPTNAME_TO_ATTR.values():
            param = getattr(self, name, None)
            if isinstance(param, nn.Parameter):
                setattr(self, name, nn.Parameter(
                    param.data[mask], requires_grad=param.requires_grad))
        nu_hat = getattr(self, "aa3d_nu_hat", None)
        if nu_hat is not None:
            self.register_buffer("aa3d_nu_hat", nu_hat[mask])
        self._keep_segment_labels(mask)
        if n_active < self.num_segments:
            # The attraction pairs of the last event use the old numbering.
            self._polyline_attraction_pairs = None
            self._polyline_attraction_width = None
        self.register_buffer("active_mask", torch.ones(
            n_active, dtype=torch.bool, device=mask.device))
        self.num_segments = n_active
        self._mark_geometry_mutated()

    # Clamp b of the Beta kernel to [BETA_B_MIN, BETA_B_MAX].
    @torch.no_grad()
    def clamp_kernel_shape(self) -> None:
        self.uni_logbeta_nn.data.clamp_(BETA_B_MIN, BETA_B_MAX)

    # Colour image of render_full for a camera entry.
    def render(self, entry, color_only: bool = False) -> torch.Tensor:
        return self.render_full(entry, color_only=color_only)[0]

    # Render a camera entry; returns (colour, aux) with aux [2, H, W] depth and alpha, or None.
    def render_full(self, entry, color_only: bool = False
                    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # The rasterizer rejects an empty primitive array, so stop before the call.
        if self._active_segment_selection()[0] == 0:
            import sys
            sys.exit("[FATAL] The active set of primitives is empty.")

        visibility_entry = None
        if not torch.is_grad_enabled():
            visibility_entry = entry
        segment_points, col_r, col_r_b = self._build_seg_tensors(
            campos=entry["campos"],
            visibility_entry=visibility_entry,
            color_only=color_only)
        segment_points = self._view_points(entry, segment_points)
        render_aux = not color_only
        if not render_aux and torch.is_grad_enabled():
            raise RuntimeError("color_only=True is only supported under torch.no_grad()")
        color, aux = self._rasterize(
            entry, segment_points, col_r, col_r_b,
            color_only=not render_aux)
        return color, (aux if render_aux else None)

    # Staged endpoints, flat [n * 6], that the rasterizer reads in the view of entry; this scene keeps them.
    def _view_points(self, entry, segment_points: torch.Tensor) -> torch.Tensor:
        return segment_points

    # Rotation matrices of normalized (w, x, y, z) quaternions, 3DGS convention.
    @staticmethod
    def _quat_to_rotmat(q):
        q = F.normalize(q, dim=-1)
        w, x, y, z = q.unbind(-1)
        return torch.stack([
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ], -2)

    # Exponential position learning rate of 3DGS-MCMC at iteration.
    def _mcmc_reference_position_lr(self, iteration: int) -> float:
        spatial_scale = float(getattr(self, "mcmc_spatial_lr_scale", 1.0))
        initial = self.args.lr_points * spatial_scale
        final = self.args.mcmc_position_lr_final * spatial_scale
        # As in 3DGS-MCMC, the schedule spans POSITION_LR_MAX_STEPS also when training stops earlier.
        total = POSITION_LR_MAX_STEPS
        progress = min(max(float(iteration) / total, 0.0), 1.0)
        return math.exp(
            (1.0 - progress) * math.log(initial)
            + progress * math.log(final))

    # Learning rate of each scheduled optimizer group at iteration; other groups keep lr_init.
    def _learning_rate_schedule(self, iteration: int) -> dict[str, float]:
        args = self.args
        freeze_step = FREEZE_ITERATION - 1
        position_lr = self._mcmc_reference_position_lr(iteration)
        site_initial = args.lr_svoronoi_sites
        tau_initial = args.lr_svoronoi_tau

        # DBS cosine schedule of the Beta kernel; after freeze_step the rate keeps its last value.
        def _dbs_appearance_lr(initial: float) -> float:
            step = min(iteration, freeze_step)
            return (initial * 0.1
                    + 0.5 * initial * 0.9
                    * (1.0 + math.cos(math.pi * step / DBS_SVORONOI_PERIOD)))

        return {
            "seg_mid": position_lr,
            "seg_half_length": args.lr_seg_len,
            "quat": args.lr_quat,
            "uni_scale": args.lr_uni_scale,
            "svoronoi_reference_colors": args.lr_svoronoi_colors,
            "svoronoi_reference_sites": _dbs_appearance_lr(site_initial),
            "svoronoi_reference_log_tau": _dbs_appearance_lr(tau_initial),
        }

    # Apply the learning rates of _learning_rate_schedule and the freezes.
    def update_mcmc_learning_rates(
            self, optimizer, iteration: int) -> dict[str, float]:
        args = self.args
        schedule = self._learning_rate_schedule(iteration)

        # At its freeze iteration, every group except the SV colours and log_tau gets LR 0.
        appearance_groups = {
            "svoronoi_reference_colors",
            "svoronoi_reference_log_tau",
        }
        geometry_freeze = int(getattr(args, "geo_freeze_start", 0))
        if geometry_freeze <= 0:
            geometry_freeze = FREEZE_ITERATION
        site_freeze = min(geometry_freeze, FREEZE_ITERATION)
        rates = {}
        for group in optimizer.param_groups:
            name = group.get("name")
            if name in schedule:
                group["lr"] = schedule[name]
            else:
                group["lr"] = float(group.get("lr_init", group["lr"]))
            freeze = (site_freeze if name == "svoronoi_reference_sites"
                      else geometry_freeze)
            if iteration >= freeze and name not in appearance_groups:
                group["lr"] = 0.0
            rates[str(name)] = float(group["lr"])
        return rates

    # Yield (group name, attribute, Parameter) of each per-segment Parameter with count entries.
    def _segment_parameters(self, count: int):
        for optimizer_name, attribute in self._OPTNAME_TO_ATTR.items():
            parameter = getattr(self, attribute, None)
            if (isinstance(parameter, nn.Parameter)
                    and parameter.ndim > 0
                    and parameter.shape[0] == count):
                yield optimizer_name, attribute, parameter

    # Set the Adam moments of the given segments to zero in every per-segment group.
    def _reset_segment_moments(
            self, optimizer, segments: torch.Tensor) -> None:
        for group in optimizer.param_groups:
            # A group outside _OPTNAME_TO_ATTR is not per-segment.
            if group.get("name") not in self._OPTNAME_TO_ATTR:
                continue
            parameter = group["params"][0]
            state = optimizer.state.get(parameter, {})
            for value in state.values():
                if (torch.is_tensor(value) and value.ndim > 0
                        and value.shape[0] == parameter.shape[0]):
                    value[segments] = 0.0

    # Replace every per-segment Parameter and keep its optimizer state.
    def _rebind_optimizer_parameters(
            self, optimizer, count: int) -> None:
        segment_parameters = {
            optimizer_name: (attribute, parameter)
            for optimizer_name, attribute, parameter
            in self._segment_parameters(count)
        }
        for group in optimizer.param_groups:
            entry = segment_parameters.get(group.get("name"))
            if entry is None:
                continue
            attribute, old_parameter = entry
            new_parameter = nn.Parameter(
                old_parameter.detach(),
                requires_grad=old_parameter.requires_grad)
            state = optimizer.state.pop(old_parameter, None)
            group["params"][0] = new_parameter
            if state is not None:
                optimizer.state[new_parameter] = state
            setattr(self, attribute, new_parameter)

    # Opacity [N] that the densifiers use: 1 - exp(-rho_theta) = DENSITY_PEAK_ALPHA theta.
    def _lifecycle_alpha(self, theta: torch.Tensor) -> torch.Tensor:
        rho = -torch.log1p(-DENSITY_PEAK_ALPHA * theta)
        return -torch.expm1(-rho)

    # Maps each optimizer group name to the scene attribute it owns.
    _OPTNAME_TO_ATTR = {
        "seg_mid": "seg_mid", "seg_half_length": "seg_half_length",
        "opacity": "opacity_nn",
        "colors": "colors_raw",
        "svoronoi_reference_sites": "svoronoi_reference_sites_nn",
        "svoronoi_reference_colors": "svoronoi_reference_colors_nn",
        "svoronoi_reference_log_tau": "svoronoi_reference_log_tau_nn",
        "quat": "quat_nn", "uni_scale": "uni_logscale_nn",
        "uni_beta": "uni_logbeta_nn",
    }

    # Swap each named group's Parameter for an extended one; pad the Adam moments with zeros.
    def _append_to_optimizer(self, optimizer, name_to_new: dict):
        for group in optimizer.param_groups:
            entry = name_to_new.get(group["name"])
            if entry is None:
                continue
            new_param, n_new = entry
            old = group["params"][0]
            state = optimizer.state.pop(old, None)
            if state is not None:
                for key, value in list(state.items()):
                    if (torch.is_tensor(value) and value.ndim > 0
                            and value.shape[0] == old.shape[0]):
                        pad = list(value.shape)
                        pad[0] = n_new
                        state[key] = torch.cat(
                            [value, value.new_zeros(pad)], dim=0)
                optimizer.state[new_param] = state
            group["params"][0] = new_param

    # Take every end of the segments out of its vertex.
    def _polyline_open_joints_of(self, segments: torch.Tensor) -> None:
        if getattr(self, "_joint_count", 0) == 0:
            return
        flat = self.joint_vertex.view(-1)
        leaving = torch.zeros_like(flat, dtype=torch.bool)
        leaving[2 * segments] = True
        leaving[2 * segments + 1] = True
        leaving &= flat >= 0
        flat[leaving] = -1
        flat.copy_(compact_joint_vertices(flat))
        self._refresh_joint_count()

    # Outward unit tangent [N, 2, 3] of each endpoint; a zero-length segment gets zero tangents.
    @staticmethod
    def _polyline_outward_tangents(verts: torch.Tensor) -> torch.Tensor:
        direction = F.normalize(
            verts[:, 1] - verts[:, 0], dim=-1, eps=1e-12)
        return torch.stack((-direction, direction), dim=1)

    # Factor f [n]: the kernel falls to 1/e at the distance f s along an axis of scale s.
    def _kernel_radius_factor(self, segments=None) -> torch.Tensor:
        b = self.kernel_shapes(segments)
        # The kernel clamps gamma = 4 e^b to [0.2, 12.5]; (1 - 2 q2)^gamma = 1/e at this q2.
        gamma = (4.0 * b.exp()).clamp(0.2, 12.5)
        q2 = -0.5 * torch.expm1(-1.0 / gamma)
        return q2.sqrt()

    # w [N]: the larger 1/e radius of the kernel across each segment, in the along-ordered frame.
    def _polyline_width(self, verts: torch.Tensor) -> torch.Tensor:
        order = _along_axis_order(
            verts[:, 0], verts[:, 1],
            self._quat_to_rotmat(self.quat_nn[:, 0]))
        scales = self.uni_logscale_nn[:, 0].exp().gather(1, order)
        return scales[:, 1:].amax(dim=-1) * self._kernel_radius_factor()

    # Polyline label [N] of each segment on the CPU: the connected components of the vertex graph.
    def _polyline_components(self) -> np.ndarray:
        vertex = self.joint_vertex.reshape(-1).cpu().numpy()
        count = vertex.shape[0] // 2
        ends = np.flatnonzero(vertex >= 0)
        nodes = count + (int(vertex.max()) + 1 if ends.size else 0)
        graph = coo_matrix(
            (np.ones(ends.shape[0], dtype=np.int8),
             (ends // 2, count + vertex[ends])),
            shape=(nodes, nodes))
        return connected_components(graph, directed=False)[1][:count]

    # Transported bases E_a and E_b [P, 3, 2] of each pair, perpendicular to d_a and d_b.
    def _polyline_pair_bases(
            self, pairs: torch.Tensor,
            tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tangent_a = tangent[pairs[:, 0]].detach()
        direction_b = -tangent[pairs[:, 1]].detach()
        # s = -1 only where t_a . (-t_b) < 0; a kernel does not change when its axis reverses.
        reverse = (tangent_a * direction_b).sum(dim=-1, keepdim=True) < 0.0
        direction_b = torch.where(reverse, -direction_b, direction_b)
        chain = F.normalize(tangent_a + direction_b, dim=-1, eps=1e-12)
        basis = _plane_basis(chain)
        return (_rotate_by_smallest(chain, tangent_a, basis),
                _rotate_by_smallest(chain, direction_b, basis))

    # Kernel distance D = D_lat + D_along [P] of the two ends of each pair, in float32.
    def _polyline_kernel_distance(
            self, pairs: torch.Tensor, verts: torch.Tensor,
            basis_a: torch.Tensor, basis_b: torch.Tensor) -> torch.Tensor:
        segments = pairs // 2
        flat_segments = segments.reshape(-1)
        frames = self._drawn_quaternion(
            self.quat_nn[flat_segments, 0], verts[flat_segments],
            flat_segments).reshape(-1, 2, 4)

        # W[:, i, j] = E[:, :, i] . U[:, :, j], with elementwise products only.
        def projection(side, basis):
            lateral = self._quat_to_rotmat(frames[:, side])[:, :, 1:]
            return (basis[:, :, :, None] * lateral[:, :, None, :]).sum(dim=1)

        # 2x2 determinant clamped to |det| >= POLYLINE_DET_FLOOR with its sign; 0 gives +floor.
        def clamped_det(matrix):
            determinant = (matrix[:, 0, 0] * matrix[:, 1, 1]
                           - matrix[:, 0, 1] * matrix[:, 1, 0])
            return torch.where(
                determinant >= 0.0,
                determinant.clamp_min(POLYLINE_DET_FLOOR),
                determinant.clamp_max(-POLYLINE_DET_FLOOR))

        w_a = projection(0, basis_a)
        w_b = projection(1, basis_b)
        det_a = clamped_det(w_a)
        det_b = clamped_det(w_b)
        # M = adj(W_a) W_b.
        adjugate = torch.stack((
            torch.stack((w_a[:, 1, 1], -w_a[:, 0, 1]), dim=-1),
            torch.stack((-w_a[:, 1, 0], w_a[:, 0, 0]), dim=-1)), dim=-2)
        product = (adjugate[:, :, :, None] * w_b[:, None, :, :]).sum(dim=2)
        log_scale_a = self.uni_logscale_nn[segments[:, 0], 0]
        log_scale_b = self.uni_logscale_nn[segments[:, 1], 0]
        log_k = (torch.log(det_b.abs()) - torch.log(det_a.abs())
                 + (log_scale_b[:, 1] + log_scale_b[:, 2])
                 - (log_scale_a[:, 1] + log_scale_a[:, 2]))
        scaled = 0.5 * (product / det_a[:, None, None]) * torch.exp(
            log_scale_b[:, None, 1:] - log_scale_a[:, 1:, None]
            - 0.5 * log_k[:, None, None])
        k00, k01, k10, k11 = scaled.flatten(1).unbind(dim=1)
        # sigma = +1 where det W_a and det W_b have the same sign, else -1.
        same = (det_a > 0.0) == (det_b > 0.0)
        # X is a sum of squares, so D_lat = 1/2 log1p(X) >= 0 and no subtraction cancels.
        squares = (torch.sinh(0.5 * log_k) ** 2
                   + torch.where(same, k00 - k11, k00 + k11) ** 2
                   + torch.where(same, k01 + k10, k01 - k10) ** 2)
        lateral_distance = 0.5 * torch.log1p(squares)
        # E_a = 0 only where both tangents are zero, and then E_b = 0.
        zero_basis = (basis_a == 0.0).flatten(1).all(dim=1)
        lateral_distance = torch.where(
            zero_basis, torch.zeros_like(lateral_distance), lateral_distance)
        # ln cosh(x) = |x| + ln(1 + exp(-2 |x|)) - ln 2 does not overflow.
        difference = (
            self.uni_logscale_nn[segments[:, 0], 0, 0]
            - self.uni_logscale_nn[segments[:, 1], 0, 0]).abs()
        along_distance = 0.5 * (
            difference + torch.log1p(torch.exp(-2.0 * difference))
            - math.log(2.0))
        return lateral_distance + along_distance

    # Kernel distance D [P] of each pair at the current geometry, in float32.
    def _polyline_pair_distance(
            self, pairs: torch.Tensor, verts: torch.Tensor,
            tangent: torch.Tensor) -> torch.Tensor:
        basis_a, basis_b = self._polyline_pair_bases(pairs, tangent)
        return self._polyline_kernel_distance(pairs, verts, basis_a, basis_b)

    # 1/e reach h(u) = f sqrt(u^T Sigma u) [P] of each segment along u, in float32, no gradient.
    def _polyline_kernel_reach(
            self, segments: torch.Tensor, verts: torch.Tensor,
            direction: torch.Tensor) -> torch.Tensor:
        frame = self._drawn_quaternion(
            self.quat_nn[segments, 0].detach(),
            verts[segments].detach(), segments)
        rotation = self._quat_to_rotmat(frame)
        scales = self.uni_logscale_nn[segments, 0].detach().exp()
        # u . e_c for the three columns e_c of the frame, [P, 3].
        projection = (direction[:, :, None] * rotation).sum(dim=1)
        return ((scales * projection).square().sum(dim=-1).sqrt()
                * self._kernel_radius_factor(segments).detach())

    # Unique pairs (first < second) of points among the K nearest neighbours.
    def _polyline_neighbour_pairs(
            self, position: torch.Tensor,
            radius: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import warp as wp

        nearest_kernel = _polyline_neighbour_kernels()
        device = torch.device("cuda", torch.cuda.current_device())
        position = position.to(
            device=device, dtype=torch.float32).contiguous()
        radius = radius.to(device=device, dtype=torch.float32)
        count = int(position.shape[0])
        # torch.quantile takes at most 2^24 values, so a larger set uses a strided subsample.
        stride = -(-count // (1 << 24))
        cap = torch.quantile(radius[::stride], 0.99)
        radius = torch.minimum(radius, cap).contiguous()
        warp_device = f"cuda:{device.index}"
        grid = getattr(self, "_polyline_hash_grid", None)
        if grid is None or str(grid.device) != warp_device:
            grid = wp.HashGrid(256, 256, 256, device=warp_device)
            self._polyline_hash_grid = grid

        # Key min * count + max of each pair, so torch.unique keeps each pair once.
        def pair_key(first, second):
            key = torch.minimum(first, second)
            larger = torch.maximum(first, second)
            key.mul_(count).add_(larger)
            return key

        # torch allocates the kernel outputs, and Warp runs on the current torch stream.
        nearest = POLYLINE_MAX_NEIGHBOURS_PER_POINT
        index = torch.full(
            (count * nearest,), -1, dtype=torch.int32, device=device)
        distance = torch.full(
            (count * nearest,), float("inf"), dtype=torch.float32,
            device=device)
        with wp.ScopedStream(wp.stream_from_torch(device)):
            points = wp.from_torch(position, dtype=wp.vec3)
            grid.build(points, 0.5 * float(cap))
            wp.launch(
                nearest_kernel, dim=count,
                inputs=[grid.id, points, wp.from_torch(radius), nearest],
                outputs=[wp.from_torch(index), wp.from_torch(distance)],
                device=warp_device)
        del distance
        # The kept neighbours of a point fill its first slots.
        kept = index >= 0
        second = index[kept].long()
        first = torch.nonzero(kept, as_tuple=True)[0] // nearest
        del index, kept
        key = pair_key(first, second)
        del first, second
        key = torch.unique(key)
        return key // count, key % count

    # D_min [P], the minimum of D over the roll: 1/2 sum_k ln cosh(g_ka - g_kb), no gradient.
    def _polyline_min_kernel_distance(
            self, segment_a: torch.Tensor,
            segment_b: torch.Tensor) -> torch.Tensor:
        logs = self.uni_logscale_nn[:, 0].detach()
        lateral = logs[:, 1:].sort(dim=-1, descending=True).values
        logs = torch.cat((logs[:, :1], lateral), dim=-1)
        difference = (logs[segment_a] - logs[segment_b]).abs()
        # ln cosh(x) = |x| + ln(1 + exp(-2 |x|)) - ln 2 does not overflow.
        return 0.5 * (
            difference + torch.log1p(torch.exp(-2.0 * difference))
            - math.log(2.0)).sum(dim=-1)

    # Closest distance [P] of the segments [A0, A1] and [B0, B1] (Ericson, section 5.1.9).
    @staticmethod
    def _polyline_segment_distance(
            start_a: torch.Tensor, end_a: torch.Tensor,
            start_b: torch.Tensor, end_b: torch.Tensor) -> torch.Tensor:
        direction_a, direction_b = end_a - start_a, end_b - start_b
        offset = start_a - start_b
        a = (direction_a * direction_a).sum(dim=-1)
        e = (direction_b * direction_b).sum(dim=-1)
        b = (direction_a * direction_b).sum(dim=-1)
        c = (direction_a * offset).sum(dim=-1)
        f = (direction_b * offset).sum(dim=-1)
        denominator = a * e - b * b
        crossing = denominator > 1e-12 * a * e
        s = torch.where(
            crossing,
            ((b * f - c * e) / torch.where(
                crossing, denominator, torch.ones_like(denominator))).clamp(
                    0.0, 1.0),
            torch.zeros_like(denominator))
        t = (b * s + f) / e
        s = torch.where(
            t < 0.0, (-c / a).clamp(0.0, 1.0),
            torch.where(t > 1.0, ((b - c) / a).clamp(0.0, 1.0), s))
        t = t.clamp(0.0, 1.0)
        closest = ((start_a + s[:, None] * direction_a)
                   - (start_b + t[:, None] * direction_b))
        return closest.norm(dim=-1)

    # Projections of each pair on its mean axis u, the overlap of the two spans, and nested.
    @staticmethod
    def _polyline_pair_spans(
            verts: torch.Tensor, segment_i: torch.Tensor,
            segment_j: torch.Tensor):
        points_i, points_j = verts[segment_i], verts[segment_j]
        direction_i = F.normalize(points_i[:, 1] - points_i[:, 0], dim=-1)
        direction_j = F.normalize(points_j[:, 1] - points_j[:, 0], dim=-1)
        sign = torch.where(
            (direction_i * direction_j).sum(dim=-1) >= 0.0,
            torch.ones_like(direction_i[:, 0]),
            -torch.ones_like(direction_i[:, 0]))
        axis = F.normalize(direction_i + sign[:, None] * direction_j, dim=-1)
        project_i = (points_i * axis[:, None]).sum(dim=-1)
        project_j = (points_j * axis[:, None]).sum(dim=-1)
        low_i, high_i = project_i.amin(dim=-1), project_i.amax(dim=-1)
        low_j, high_j = project_j.amin(dim=-1), project_j.amax(dim=-1)
        overlap = (torch.minimum(high_i, high_j)
                   - torch.maximum(low_i, low_j)).clamp_min(0.0)
        nested = (((low_j <= low_i) & (high_i <= high_j))
                  | ((low_i <= low_j) & (high_j <= high_i)))
        return project_i, project_j, overlap, nested

    # Turn cosine [P] at the new vertex (n_a V_a + n_b V_b) / (n_a + n_b) after a join.
    @staticmethod
    def _polyline_join_turn_cosine(
            point_a: torch.Tensor, point_b: torch.Tensor,
            far_a: torch.Tensor, far_b: torch.Tensor,
            weight_a: Optional[torch.Tensor] = None,
            weight_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        if weight_a is None:
            weight_a = torch.ones_like(point_a[:, 0])
        if weight_b is None:
            weight_b = torch.ones_like(point_b[:, 0])
        vertex = ((weight_a[:, None] * point_a + weight_b[:, None] * point_b)
                  / (weight_a + weight_b)[:, None])
        before, after = vertex - far_a, far_b - vertex
        norm = before.norm(dim=-1) * after.norm(dim=-1)
        return torch.where(
            norm > 0.0,
            (before * after).sum(dim=-1)
            / norm.clamp_min(torch.finfo(norm.dtype).tiny),
            -torch.ones_like(norm))

    # True for each end pair [P] that passes the continuation tests in float32.
    def _polyline_continuation_mask(
            self, end_a: torch.Tensor, end_b: torch.Tensor,
            verts: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        flat = verts.reshape(-1, 3)
        segment_a, segment_b = end_a // 2, end_b // 2
        point_a, point_b = flat[end_a], flat[end_b]
        far_a, far_b = flat[end_a ^ 1], flat[end_b ^ 1]
        length_a = (point_a - far_a).norm(dim=-1)
        length_b = (point_b - far_b).norm(dim=-1)
        short = torch.minimum(length_a, length_b)
        gap = (point_a - point_b).norm(dim=-1)
        accept = ((segment_a != segment_b)
                  & (gap <= POLYLINE_CONTINUATION_GAP * short))
        # The outward tangent of an end points from the other end to it.
        tiny = torch.finfo(length_a.dtype).tiny
        tangent_a = (point_a - far_a) / length_a.clamp_min(tiny)[:, None]
        tangent_b = (point_b - far_b) / length_b.clamp_min(tiny)[:, None]
        accept &= ((tangent_a * -tangent_b).sum(dim=-1)
                   >= math.cos(math.radians(POLYLINE_ALIGNED_ANGLE)))
        _, _, overlap, nested = self._polyline_pair_spans(
            verts, torch.minimum(segment_a, segment_b),
            torch.maximum(segment_a, segment_b))
        accept &= (overlap <= POLYLINE_ALIGNED_OVERLAP * short) & ~nested
        # |(p - F) x t| is the distance of p from the line through F along t.
        side = torch.maximum(
            torch.linalg.cross(point_a - far_b, tangent_b, dim=-1).norm(
                dim=-1),
            torch.linalg.cross(point_b - far_a, tangent_a, dim=-1).norm(
                dim=-1))
        small = torch.minimum(width[segment_a], width[segment_b])
        accept &= side <= small + POLYLINE_SIDE_OFFSET_FRACTION * short
        weight = self._polyline_end_weight()
        accept &= (self._polyline_join_turn_cosine(
            point_a, point_b, far_a, far_b, weight[end_a], weight[end_b])
            >= math.cos(math.radians(POLYLINE_ALIGNED_TURN)))
        if getattr(self.args, "polyline_kernel_test", "on") == "on":
            accept &= (self._polyline_min_kernel_distance(
                segment_a, segment_b) <= POLYLINE_ALIGNED_KERNEL)
        return accept

    # Join weight n [2N] of each end: 1 for an open end, k for an end in a vertex of degree k.
    def _polyline_end_weight(self) -> torch.Tensor:
        flat = self.joint_vertex.reshape(-1)
        held = flat >= 0
        weight = torch.ones_like(flat, dtype=torch.float32)
        if self._vertex_count > 0:
            degree = torch.bincount(
                flat[held], minlength=self._vertex_count).float()
            weight[held] = degree[flat[held]]
        return weight

    # True [P] where two ends can join: one or both open, no vertex with two ends of one segment.
    def _polyline_join_allowed(
            self, end_a: torch.Tensor, end_b: torch.Tensor) -> torch.Tensor:
        flat = self.joint_vertex.reshape(-1)
        vertex_a, vertex_b = flat[end_a], flat[end_b]
        free_a, free_b = vertex_a < 0, vertex_b < 0
        return ((free_a | free_b) & (end_a // 2 != end_b // 2)
                & ~(free_a & ~free_b & (flat[end_a ^ 1] == vertex_b))
                & ~(free_b & ~free_a & (flat[end_b ^ 1] == vertex_a)))

    # Places (first < second) in ends of the continuations that can join, from a ball search.
    def _polyline_continuation_pairs(
            self, ends: torch.Tensor, verts: torch.Tensor,
            length: torch.Tensor,
            width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        radius = (POLYLINE_CONTINUATION_GAP * (1.0 + POLYLINE_SEARCH_MARGIN)
                  * length[ends // 2])
        first, second = self._polyline_neighbour_pairs(
            verts.reshape(-1, 3)[ends], radius)
        first, second = first.to(ends.device), second.to(ends.device)
        allowed = self._polyline_join_allowed(ends[first], ends[second])
        first, second = first[allowed], second[allowed]
        accept = self._polyline_continuation_mask(
            ends[first], ends[second], verts, width)
        return first[accept], second[accept]

    # Ends to join of each staggered pair among the segment pairs, as flat ids (end_a, end_b).
    def _polyline_staggered_ends(
            self, segment_i: torch.Tensor, segment_j: torch.Tensor,
            verts: torch.Tensor,
            width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        points_i, points_j = verts[segment_i], verts[segment_j]
        direction_i = points_i[:, 1] - points_i[:, 0]
        direction_j = points_j[:, 1] - points_j[:, 0]
        length_i, length_j = direction_i.norm(dim=-1), direction_j.norm(dim=-1)
        aligned = ((direction_i * direction_j).sum(dim=-1).abs()
                   >= math.cos(math.radians(POLYLINE_ALIGNED_ANGLE))
                   * length_i * length_j)
        small = torch.minimum(width[segment_i], width[segment_j])
        close = self._polyline_segment_distance(
            points_i[:, 0], points_i[:, 1], points_j[:, 0], points_j[:, 1]
        ) <= POLYLINE_STAGGERED_DISTANCE * small
        keep = aligned & close
        segment_i, segment_j = segment_i[keep], segment_j[keep]
        short = torch.minimum(length_i[keep], length_j[keep])
        project_i, project_j, overlap, nested = self._polyline_pair_spans(
            verts, segment_i, segment_j)
        keep = ~nested & (overlap > POLYLINE_ALIGNED_OVERLAP * short)
        segment_i, segment_j = segment_i[keep], segment_j[keep]
        project_i, project_j = project_i[keep], project_j[keep]
        # The sum of the two projections is twice the projection of the midpoint.
        i_first = project_i.sum(dim=-1) <= project_j.sum(dim=-1)
        first = torch.where(i_first, segment_i, segment_j)
        second = torch.where(i_first, segment_j, segment_i)
        project_first = torch.where(i_first[:, None], project_i, project_j)
        project_second = torch.where(i_first[:, None], project_j, project_i)
        end_a = 2 * first + (
            project_first[:, 1] > project_first[:, 0]).long()
        end_b = 2 * second + (
            project_second[:, 1] < project_second[:, 0]).long()
        flat = verts.reshape(-1, 3)
        weight = self._polyline_end_weight()
        keep = (self._polyline_join_turn_cosine(
            flat[end_a], flat[end_b], flat[end_a ^ 1], flat[end_b ^ 1],
            weight[end_a], weight[end_b])
            >= math.cos(math.radians(POLYLINE_ALIGNED_TURN)))
        if getattr(self.args, "polyline_kernel_test", "on") == "on":
            keep &= (self._polyline_min_kernel_distance(first, second)
                     <= POLYLINE_ALIGNED_KERNEL)
        return end_a[keep], end_b[keep]

    # Places (first < second) in ends of the staggered pairs whose two ends can join.
    def _polyline_staggered_pairs(
            self, ends: torch.Tensor, true_segment: torch.Tensor,
            verts: torch.Tensor,
            width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        segment_i, segment_j = self._polyline_segment_pairs(
            true_segment, verts, width)
        end_a, end_b = self._polyline_staggered_ends(
            segment_i.to(ends.device), segment_j.to(ends.device),
            verts, width)
        # The place of each end of ends, and -1 for any other end.
        place = torch.full(
            (2 * verts.shape[0],), -1, dtype=torch.int64, device=ends.device)
        place[ends] = torch.arange(ends.numel(), device=ends.device)
        place_a, place_b = place[end_a], place[end_b]
        free = ((place_a >= 0) & (place_b >= 0)
                & self._polyline_join_allowed(end_a, end_b))
        place_a, place_b = place_a[free], place_b[free]
        return (torch.minimum(place_a, place_b),
                torch.maximum(place_a, place_b))

    # Pairs (segment_i < segment_j) with a closest distance within min(w_i, w_j), from a Warp BVH.
    def _polyline_segment_pairs(
            self, segments: torch.Tensor, verts: torch.Tensor,
            width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sampled = torch.nonzero(segments, as_tuple=True)[0]
        if sampled.numel() < 2:
            empty = sampled.new_empty(0)
            return empty, empty
        import warp as wp

        nearest_kernel = _polyline_segment_kernels()
        device = torch.device("cuda", torch.cuda.current_device())

        # One float32 step down: not above the exact value of the rounded float32 operation.
        def round_down(value):
            return torch.nextafter(
                value, torch.full_like(value, -math.inf)).contiguous()

        # One float32 step up: not below the exact value of the rounded float32 operation.
        def round_up(value):
            return torch.nextafter(
                value, torch.full_like(value, math.inf)).contiguous()

        place = sampled.to(device)
        points = verts.detach().to(device=device, dtype=torch.float32)[place]
        start = points[:, 0].contiguous()
        end = points[:, 1].contiguous()
        segment_width = width.detach().to(
            device=device, dtype=torch.float32)[place].contiguous()
        del points
        low, high = torch.minimum(start, end), torch.maximum(start, end)
        # The pad covers the float32 rounding of the closest points of a float32 test.
        pad = POLYLINE_SEARCH_MARGIN * torch.maximum(low.abs(), high.abs())
        reach = (segment_width * (1.0 + POLYLINE_SEARCH_MARGIN))[:, None] + pad
        # One float32 step outward, so each float32 box holds its exact box.
        query_lower, query_upper = round_down(low - pad), round_up(high + pad)
        box_lower, box_upper = round_down(low - reach), round_up(high + reach)
        del low, high, pad, reach

        # torch allocates the kernel outputs, and Warp runs on the current torch stream.
        count = int(place.numel())
        nearest = POLYLINE_MAX_NEIGHBOURS_PER_POINT
        index = torch.full(
            (count * nearest,), -1, dtype=torch.int32, device=device)
        distance = torch.full(
            (count * nearest,), math.inf, dtype=torch.float32, device=device)
        warp_device = f"cuda:{device.index}"
        with wp.ScopedStream(wp.stream_from_torch(device)):
            tree = wp.Bvh(wp.from_torch(box_lower, dtype=wp.vec3),
                          wp.from_torch(box_upper, dtype=wp.vec3))
            wp.launch(
                nearest_kernel, dim=count,
                inputs=[tree.id, wp.from_torch(query_lower, dtype=wp.vec3),
                        wp.from_torch(query_upper, dtype=wp.vec3),
                        wp.from_torch(start, dtype=wp.vec3),
                        wp.from_torch(end, dtype=wp.vec3),
                        wp.from_torch(segment_width),
                        1.0 + POLYLINE_SEARCH_MARGIN, 1e-12, nearest],
                outputs=[wp.from_torch(index), wp.from_torch(distance)],
                device=warp_device)
        del distance
        kept = index >= 0
        # The sync waits for the stream, so the kernel ends before the BVH is released.
        torch.cuda.current_stream(device).synchronize()
        del tree
        second = place[index[kept].long()]
        first = place[torch.nonzero(kept, as_tuple=True)[0] // nearest]
        del index, kept
        # Key min * N + max of each pair, so torch.unique keeps each pair once.
        size = int(segments.shape[0])
        key = torch.minimum(first, second)
        larger = torch.maximum(first, second)
        key.mul_(size).add_(larger)
        del first, second, larger
        key = torch.unique(key)
        return ((key // size).to(segments.device),
                (key % size).to(segments.device))

    # Parallel greedy pass in rank order: accept an item if no earlier accepted item marks a key it reads.
    @staticmethod
    def _greedy_rounds(
            items: int, read_item: torch.Tensor, read_key: torch.Tensor,
            mark_item: torch.Tensor, mark_key: torch.Tensor, key_count: int
    ) -> tuple[torch.Tensor, int]:
        device = read_item.device
        rank = torch.arange(items, device=device)
        # A round rejects an item at an earlier accepted mark, and accepts it at no earlier undecided mark.
        accepted_min = torch.full(
            (key_count,), items, dtype=torch.int64, device=device)
        accepted = torch.zeros(items, dtype=torch.bool, device=device)
        undecided = torch.ones_like(accepted)
        rounds = 0
        while read_item.numel() > 0:
            rounds += 1
            undecided_min = torch.full_like(accepted_min, items)
            undecided_min.scatter_reduce_(0, mark_key, mark_item, "amin")
            rejected = torch.full_like(rank, items).scatter_reduce_(
                0, read_item, accepted_min[read_key], "amin") < rank
            waits = torch.full_like(rank, items).scatter_reduce_(
                0, read_item, undecided_min[read_key], "amin") < rank
            accept = undecided & ~rejected & ~waits
            accepted |= accept
            undecided &= ~rejected & waits
            accept_mark = accept[mark_item]
            accepted_min.scatter_reduce_(
                0, mark_key[accept_mark], mark_item[accept_mark], "amin")
            keep = undecided[mark_item]
            mark_item, mark_key = mark_item[keep], mark_key[keep]
            keep = undecided[read_item]
            read_item, read_key = read_item[keep], read_key[keep]
        return accepted, rounds

    # Member segments of the target vertices: owner indexes target; segment has an end at target[owner].
    @staticmethod
    def _vertex_member_segments(
            vertex: torch.Tensor, vertex_count: int, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The held ends sorted by vertex keep the ends of each vertex in one block.
        end_vertex = vertex.reshape(-1)
        held_ends = torch.nonzero(end_vertex >= 0, as_tuple=True)[0]
        held_ends = held_ends[
            torch.argsort(end_vertex[held_ends], stable=True)]
        degree = torch.bincount(end_vertex[held_ends], minlength=vertex_count)
        repeats = degree[target]
        owner = torch.repeat_interleave(repeats)
        # Entry j of target k uses held_ends[j - shift[k]], an end in the block of vertex target[k].
        shift = (torch.cumsum(repeats, dim=0)
                 - torch.cumsum(degree, dim=0)[target])
        place = (torch.arange(owner.numel(), device=target.device)
                 - shift[owner])
        return owner, held_ends[place] // 2

    # Exact greedy matching of the pairs in order, in parallel rounds: merges, attractions, widths, rounds.
    @staticmethod
    def _polyline_greedy_match(
            order: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
            code: torch.Tensor, small: torch.Tensor, segments: torch.Tensor,
            free: torch.Tensor, ends: torch.Tensor, vertex: torch.Tensor,
            vertex_count: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        device = order.device
        items, count = int(order.numel()), int(ends.numel())
        first, second, small = first[order], second[order], small[order]
        merge = code[order] != 3
        rank = torch.arange(items, device=device)
        # Each pair is (new end, held end); the new end is the first end when it is open.
        new_end = torch.where(free[first], first, second)
        held_end = torch.where(free[first], second, first)
        into_vertex = merge & ~free[held_end]
        # The vertex of each join into a vertex, and its member segments.
        target = vertex.reshape(-1)[ends[held_end[into_vertex]]]
        owner, member = SpaghettiScene._vertex_member_segments(
            vertex, vertex_count, target)
        # Keys in one space: end e as e, vertex v as count + v, segment s as count + vertex_count + s.
        segment_key = count + vertex_count
        merge_rank = rank[merge]
        # A pair reads its two ends; a join into a vertex also reads the vertex.
        end_item, end_key = torch.cat((rank, rank)), torch.cat((first, second))
        vertex_read = (rank[into_vertex], count + target)
        # A merge reads the segments of its ends; a join into a vertex also reads each member segment.
        segment_reads = [
            (merge_rank, segment_key + segments[new_end[merge]]),
            (merge_rank, segment_key + segments[held_end[merge]]),
            (rank[into_vertex][owner], segment_key + member)]
        reads = [(end_item, end_key), vertex_read] + segment_reads
        # An accepted pair marks its open ends, the new end of a merge, each vertex and segment it reads.
        open_end = free[end_key]
        marks = [(end_item[open_end], end_key[open_end]),
                 (merge_rank, new_end[merge]), vertex_read] + segment_reads
        read_item, read_key = map(torch.cat, zip(*reads))
        mark_item, mark_key = map(torch.cat, zip(*marks))
        accepted, rounds = SpaghettiScene._greedy_rounds(
            items, read_item, read_key, mark_item, mark_key,
            segment_key + int(vertex.shape[0]))
        pairs = ends[torch.stack((new_end, held_end), dim=1)]
        attracted = accepted & ~merge
        return (pairs[accepted & merge], pairs[attracted], small[attracted],
                rounds)

    # Merges, attraction pairs and attraction widths of one merge event, by greedy matching.
    @torch.no_grad()
    def _polyline_match_pairs(
            self, excluded: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vertex = self.joint_vertex
        no_pairs = (vertex.new_empty(0, 2), vertex.new_empty(0, 2),
                    self.seg_mid.new_empty(0))
        verts = self._verts()
        length = (verts[:, 1] - verts[:, 0]).norm(dim=-1)
        width = self._polyline_width(verts)
        alpha = self._lifecycle_alpha(
            torch.sigmoid(self.opacity_nn[:, 0]))
        true_segment = (
            (length >= self.args.polyline_merge_min_length_ratio * width)
            & (alpha > POLYLINE_MIN_ALPHA))
        held = vertex >= 0
        open_end = ~held
        if self._vertex_count > 0:
            open_vertex = torch.ones(
                self._vertex_count, dtype=torch.bool, device=vertex.device)
            if excluded is not None:
                closed = vertex[excluded].reshape(-1)
                open_vertex[closed[closed >= 0]] = False
            open_end = open_end | (held & open_vertex[vertex.clamp_min(0)])
        if excluded is not None:
            true_segment = true_segment & ~excluded
        candidate = open_end & true_segment[:, None]
        ends = torch.nonzero(candidate.reshape(-1), as_tuple=True)[0]
        count = int(ends.numel())
        if count < 2:
            return no_pairs
        tangent = self._polyline_outward_tangents(verts).reshape(-1, 3)
        segments = ends // 2
        position = verts.reshape(-1, 3)[ends]
        free = vertex.reshape(-1)[ends] < 0
        end_weight = self._polyline_end_weight()[ends]

        # A pair within POLYLINE_MATCH_GAP min(w) lies in the search ball of its narrower end.
        first, second = self._polyline_neighbour_pairs(
            position, POLYLINE_MATCH_GAP * width[segments])
        first, second = first.to(ends.device), second.to(ends.device)
        end_width = width[segments]
        end_length = length[segments]

        # The gap test runs first, because it rejects most entries.
        gap = (position[first] - position[second]).norm(dim=1)
        small = torch.minimum(end_width[first], end_width[second])
        close = gap <= POLYLINE_MATCH_GAP * small
        first, second = first[close], second[close]
        gap, small = gap[close], small[close]
        valid = self._polyline_join_allowed(ends[first], ends[second])
        if getattr(self.args, "polyline_facing_test", "on") == "on":
            # Each end faces its partner within 60 degrees, except at a gap where d is noise.
            outward = tangent[ends]
            offset = position[second] - position[first]
            valid &= (
                (gap <= POLYLINE_FACING_MIN_GAP * small)
                | (((outward[first] * offset).sum(dim=1)
                    >= POLYLINE_FACING_COS * gap)
                   & ((-outward[second] * offset).sum(dim=1)
                      >= POLYLINE_FACING_COS * gap)))
        first, second = first[valid], second[valid]
        gap, small = gap[valid], small[valid]
        merge = torch.zeros_like(first, dtype=torch.bool)
        if first.shape[0] > 0:
            merge = gap <= self.args.polyline_merge_gap * small
            if getattr(self.args, "polyline_kernel_test", "on") == "on":
                pair_ids = ends[torch.stack((first, second), dim=1)]
                distance = self._polyline_pair_distance(
                    pair_ids, verts, tangent)
                near = distance <= POLYLINE_KERNEL_AGREE
                first, second = first[near], second[near]
                gap, small = gap[near], small[near]
                merge = merge[near] & (
                    distance[near] <= POLYLINE_KERNEL_MERGE)
            # A pair that does not merge must pass the attraction limit, or it leaves the matching.
            attract_length = getattr(
                self.args, "polyline_attract_length", "min")
            if attract_length in ("max", "max_kernel"):
                limit_length = torch.maximum(
                    end_length[first], end_length[second])
            else:
                limit_length = torch.minimum(
                    end_length[first], end_length[second])
            eligible = free[first] & free[second]
            attract = (
                (gap <= POLYLINE_ATTRACT_LENGTH_FRACTION * limit_length)
                & eligible)
            if attract_length in ("max_kernel", "min_kernel"):
                # Only the rejected eligible pairs need h; the clamp gives u = 0 at gap 0.
                need = ~merge & ~attract & eligible
                offset = position[second[need]] - position[first[need]]
                direction = offset / gap[need].clamp_min(
                    torch.finfo(gap.dtype).tiny)[:, None]
                reach = (
                    self._polyline_kernel_reach(
                        segments[first[need]], verts, direction)
                    + self._polyline_kernel_reach(
                        segments[second[need]], verts, direction))
                attract[need] = gap[need] <= reach
            keep = merge | attract
            first, second, merge = first[keep], second[keep], merge[keep]

        continuation = self._polyline_continuation_pairs(
            ends, verts, length, width)
        staggered = self._polyline_staggered_pairs(
            ends, true_segment, verts, width)
        # Code: 0 end to end, 1 continuation, 2 staggered, 3 attraction; the smallest code wins.
        first = torch.cat((first, continuation[0], staggered[0]))
        second = torch.cat((second, continuation[1], staggered[1]))
        code = torch.cat((
            torch.where(merge, 0, 3), torch.ones_like(continuation[0]),
            torch.full_like(staggered[0], 2)))
        if first.shape[0] == 0:
            return no_pairs
        # The packed key sorts the pairs by (first, second) and then by the code.
        packed = torch.unique((first * count + second) * 4 + code)
        key, code = packed // 4, packed % 4
        once = torch.ones_like(key, dtype=torch.bool)
        once[1:] = key[1:] != key[:-1]
        key, code = key[once], code[once]
        first, second = key // count, key % count
        gap = (position[first] - position[second]).norm(dim=1)
        small = torch.minimum(end_width[first], end_width[second])
        # Score: largest end move in min(w); gap / 2 for two open ends, k/(k+1) gap into degree k.
        both_free = free[first] & free[second]
        degree = torch.where(
            free[first], end_weight[second], end_weight[first])
        factor = torch.where(both_free, 0.5, degree / (degree + 1.0))
        order = torch.argsort(factor * gap / small, stable=True)
        merges, attractions, attraction_width, _ = (
            self._polyline_greedy_match(
                order, first, second, code, small, segments, free, ends,
                vertex, self._vertex_count))
        # min(w_a, w_b) of the event. It takes no gradient.
        return merges, attractions, attraction_width

    # joint_vertex_pairs of the vertex table, cached with the table and its stamp.
    def _polyline_joint_pairs(self) -> torch.Tensor:
        table = self.joint_vertex
        stamp = self._static_inference_tensor_stamp(table)
        stored = getattr(self, "_polyline_joint_pair_store", None)
        if stored is None or stored[0] is not table or stored[1] != stamp:
            stored = (table, stamp, joint_vertex_pairs(table))
            self._polyline_joint_pair_store = stored
        return stored[2]

    # Attraction pairs [P, 2] of the last event, then vertex pairs if polyline_attraction_joints.
    def _polyline_attraction_loss_pairs(self) -> Optional[torch.Tensor]:
        pairs = getattr(self, "_polyline_attraction_pairs", None)
        if pairs is not None:
            # Each event relocates before it makes pairs, so every pair index is in range.
            assert self._polyline_attraction_segments <= self.num_segments, (
                "the attraction pairs refer to a segment that does not exist")
        if getattr(self.args, "polyline_attraction_joints", "off") == "on":
            joints = self._polyline_joint_pairs()
            pairs = joints if pairs is None else torch.cat((pairs, joints))
        return pairs

    # Endpoint attraction loss: L_end of polyline_attraction_form plus L_kern; None without pairs.
    def _polyline_attraction_loss(self) -> Optional[torch.Tensor]:
        pairs = self._polyline_attraction_loss_pairs()
        if pairs is None or pairs.shape[0] == 0:
            return None
        form = self.args.polyline_attraction_form
        if form not in ("width", "quadratic"):
            raise ValueError(
                f'polyline_attraction_form must be "width" or "quadratic"; '
                f'got {form!r}')
        if (form == "width" and getattr(
                self.args, "polyline_attraction_joints", "off") == "on"):
            raise ValueError(
                'polyline_attraction_joints "on" needs '
                'polyline_attraction_form "quadratic": the form "width" '
                'divides by w_ab of the last merge event, and a joint pair '
                'has no w_ab')
        verts = self._verts()
        flat = verts.reshape(-1, 3)
        gap = flat[pairs[:, 0]] - flat[pairs[:, 1]]
        if form == "quadratic":
            loss = (self.args.polyline_attraction_weight
                    * gap.square().sum(dim=-1).sum() / pairs.shape[0])
        else:
            ratio = gap.square().sum(dim=-1) / (
                self._polyline_attraction_width.square())
            loss = POLYLINE_END_WEIGHT * ratio.sum() / self.num_segments
        if self.args.polyline_kernel_attraction_weight > 0.0:
            loss = loss + self._polyline_kernel_attraction_loss(pairs, verts)
        return loss

    # Kernel term L_kern: weighted mean over pairs of |X_a - X_b|_F^2 + (g_0i - g_0j)^2.
    def _polyline_kernel_attraction_loss(
            self, pairs: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
        verts = verts.detach()
        tangent = self._polyline_outward_tangents(verts).reshape(-1, 3)
        basis_a, basis_b = self._polyline_pair_bases(pairs, tangent)
        segments = pairs // 2
        flat_segments = segments.reshape(-1)
        quaternion = self.quat_nn[flat_segments, 0]
        drawn = self._drawn_quaternion(
            quaternion.detach(), verts[flat_segments], flat_segments)
        # _drawn_frame gives q_r = r (x) q, so r = q_r (x) conj(q) / |q|^2.
        fixed = quaternion.detach()
        conjugate = fixed * fixed.new_tensor((1.0, -1.0, -1.0, -1.0))
        rotation = _quaternion_multiply(drawn, conjugate) / (
            fixed.square().sum(dim=-1, keepdim=True))
        frame = _quaternion_multiply(rotation, quaternion)
        lateral = self._quat_to_rotmat(frame)[:, :, 1:].reshape(-1, 2, 3, 2)
        logs = self.uni_logscale_nn[flat_segments, 0].reshape(-1, 2, 3)

        # Entries (1, 1), (1, 2), (2, 2) of X = W diag(g_1, g_2) W^T, from elementwise products.
        def log_cross_section(side, basis):
            columns = lateral[:, side]
            first = (basis[:, :, 0, None] * columns).sum(dim=1)
            second = (basis[:, :, 1, None] * columns).sum(dim=1)
            log_scales = logs[:, side, 1:]
            return ((first.square() * log_scales).sum(dim=-1),
                    (first * second * log_scales).sum(dim=-1),
                    (second.square() * log_scales).sum(dim=-1))

        log_cross_a = log_cross_section(0, basis_a)
        log_cross_b = log_cross_section(1, basis_b)
        along_difference = logs[:, 0, 0] - logs[:, 1, 0]
        # X is symmetric, so |X_a - X_b|_F^2 counts the entry (1, 2) twice.
        term = ((log_cross_a[0] - log_cross_b[0]).square()
                + 2.0 * (log_cross_a[1] - log_cross_b[1]).square()
                + (log_cross_a[2] - log_cross_b[2]).square()
                + along_difference.square())
        return (self.args.polyline_kernel_attraction_weight
                * term.sum() / pairs.shape[0]).to(verts.dtype)

    # List with the endpoint attraction loss, or empty without pairs or with attraction "off".
    def polyline_losses(self) -> list[torch.Tensor]:
        losses = []
        if getattr(self.args, "polyline_attraction", "on") == "off":
            return losses
        attraction = self._polyline_attraction_loss()
        if attraction is not None:
            losses.append(attraction)
        return losses

    # Set m, h and q of the segments to the endpoints targets [n, 2, 3]; q' = r (x) q keeps |q|.
    @torch.no_grad()
    def _polyline_repose(
            self, segments: torch.Tensor, targets: torch.Tensor) -> None:
        point_a, point_b = targets[:, 0], targets[:, 1]
        segment_direction = point_b - point_a
        length = segment_direction.norm(dim=-1, keepdim=True)
        quaternion = self.quat_nn.data[segments, 0]
        direction = quaternion_frame_x_axis(quaternion)
        target_direction = segment_direction / length.clamp_min(1e-12)
        cosine = (direction * target_direction).sum(dim=-1, keepdim=True)
        rotation = F.normalize(torch.cat(
            (1.0 + cosine,
             torch.linalg.cross(direction, target_direction, dim=-1)),
            dim=-1), dim=-1, eps=1e-12)
        # A half-turn about d x e, with e the world axis of the smallest |d_k|, handles d' = -d.
        basis = F.one_hot(
            direction.abs().argmin(dim=-1), 3).to(direction.dtype)
        axis = F.normalize(
            torch.linalg.cross(direction, basis, dim=-1), dim=-1)
        half_turn = torch.cat((torch.zeros_like(cosine), axis), dim=-1)
        finish = F.normalize(torch.cat(
            (1.0 - cosine,
             torch.linalg.cross(-direction, target_direction, dim=-1)),
            dim=-1), dim=-1, eps=1e-12)
        rotation = torch.where(
            1.0 + cosine < 1e-6,
            _quaternion_multiply(finish, half_turn), rotation)
        turned = _quaternion_multiply(rotation, quaternion)
        self.seg_mid.data[segments] = 0.5 * (point_a + point_b)
        self.seg_half_length.data[segments] = half_length_to_softplus_latent(
            0.5 * length)
        self.quat_nn.data[segments, 0] = torch.where(
            length < 1e-9, quaternion, turned)

    # Join matched ends into vertices if polyline_merge, re-pose the joined segments and keep the attraction pairs.
    @torch.no_grad()
    def polyline_merge_event(
            self, excluded: Optional[torch.Tensor] = None) -> None:
        self._refresh_joint_count()
        merges, attractions, attraction_width = self._polyline_match_pairs(
            excluded)
        if not getattr(self.args, "polyline_merge", True):
            # Each matched pair becomes an attraction pair with the width min(w_a, w_b) of the matching.
            width = self._polyline_width(self._verts())
            attractions = torch.cat((attractions, merges))
            attraction_width = torch.cat((attraction_width, torch.minimum(
                width[merges[:, 0] // 2], width[merges[:, 1] // 2])))
            merges = merges[:0]
        # An open end takes the vertex of the other end; two open ends get a new vertex.
        flat = self.joint_vertex.view(-1)
        into = flat[merges[:, 1]] >= 0
        new_vertex = self._vertex_count + torch.arange(
            int((~into).sum()), device=flat.device)
        flat[merges[into, 0]] = flat[merges[into, 1]]
        flat[merges[~into, 0]] = new_vertex
        flat[merges[~into, 1]] = new_vertex
        flat.copy_(compact_joint_vertices(flat))
        self._refresh_joint_count()

        joined = torch.nonzero(
            (self.joint_vertex >= 0).any(dim=1), as_tuple=True)[0]
        if joined.numel() > 0:
            self._polyline_repose(joined, self._verts()[joined])
        self._mark_geometry_mutated()

        # Keep the attraction pairs and the bound of their segment ids.
        self._polyline_attraction_pairs = attractions
        self._polyline_attraction_width = attraction_width
        self._polyline_attraction_segments = (
            int(attractions.max()) // 2 + 1 if attractions.shape[0] > 0
            else 0)

    # Polyline statistics of the scene as Python values; a median is None for an empty set.
    @torch.no_grad()
    def polyline_stats(self) -> dict:
        labels = self._polyline_components()
        count = int(labels.shape[0])
        sizes = np.bincount(labels)
        sizes = sizes[sizes >= 2]
        verts = self._verts()
        length = (verts[:, 1] - verts[:, 0]).norm(dim=-1)
        width = self._polyline_width(verts)
        point_like = int((length < POLYLINE_MIN_LENGTH_RATIO * width).sum())
        tangent = self._polyline_outward_tangents(verts).reshape(-1, 3)
        flat = self.joint_vertex.reshape(-1)
        joints = joint_vertex_pairs(flat)
        degree = np.bincount(
            flat[flat >= 0].cpu().numpy(), minlength=self._vertex_count)

        def median_distance(pairs):
            if pairs is None or pairs.shape[0] == 0:
                return None
            return float(self._polyline_pair_distance(
                pairs, verts, tangent).median())

        return {
            "joints": int(degree.sum()) - int(degree.shape[0]),
            "vertices_degree_2": int((degree == 2).sum()),
            "vertices_degree_3": int((degree == 3).sum()),
            "vertices_degree_4": int((degree == 4).sum()),
            "vertices_degree_5_plus": int((degree >= 5).sum()),
            "in_polylines": float(sizes.sum()) / max(count, 1),
            "polylines": int(sizes.shape[0]),
            # Mean size of the connected components; an unconnected segment is a component of size 1.
            "mean_component_size": count / max(
                int(sizes.shape[0]) + count - int(sizes.sum()), 1),
            "mean_segments": float(sizes.mean()) if sizes.size else 0.0,
            "max_segments": int(sizes.max()) if sizes.size else 0,
            "hist_2": int((sizes == 2).sum()),
            "hist_3_4": int(((sizes >= 3) & (sizes <= 4)).sum()),
            "hist_5_9": int(((sizes >= 5) & (sizes <= 9)).sum()),
            "hist_10_plus": int((sizes >= 10).sum()),
            "point_like": point_like / max(count, 1),
            "joint_kernel_distance_median": median_distance(joints),
        }

    # Cached active count and selector; the cache follows the mask object and its _version.
    def _active_segment_selection(self):
        mask = self.active_mask
        stamp = self._static_inference_tensor_stamp(mask)
        cached = getattr(self, "_active_segment_selection_cache", None)
        if cached is None or cached[0] is not mask or cached[1] != stamp:
            active_count = int(mask.count_nonzero())
            selector = (slice(None) if active_count == mask.numel()
                        else mask.nonzero(as_tuple=False).flatten())
            cached = (mask, stamp, active_count, selector)
            self._active_segment_selection_cache = cached
        return cached[2], cached[3]

    # Cache stamp that detects tensor edits and replacement.
    @staticmethod
    def _static_inference_tensor_stamp(tensor):
        if tensor is None:
            return None
        return (
            id(tensor), int(tensor._version), tensor.data_ptr(),
            tensor.storage_offset(), tuple(tensor.shape),
            tuple(tensor.stride()), tensor.device, tensor.dtype,
        )

    # True when one staging serves every view: evaluation without grad and without autocast.
    def _static_uni_stage_supported(self) -> bool:
        # getattr: a scene that __new__ builds has no _in_evaluation.
        return bool(
            getattr(self, "_in_evaluation", False)
            and not torch.is_grad_enabled()
            and not self._static_inference_autocast_enabled())

    # Staged payload of unchanged sources, or None; slot names the cache attribute.
    def _reuse_static_uni_stage(self, sources, slot="_static_uni_stage"):
        if not self._static_uni_stage_supported():
            return None
        cache = getattr(self, slot, None)
        if cache is None:
            return None
        stamps = tuple(
            self._static_inference_tensor_stamp(tensor)
            for tensor in sources)
        if cache["stamps"] != stamps:
            return None
        return cache["staged"]

    # Keep one staged payload until a stamped source changes.
    def _store_static_uni_stage(
            self, sources, staged, slot="_static_uni_stage"):
        if not self._static_uni_stage_supported():
            return
        setattr(self, slot, {
            "sources": tuple(sources),
            "stamps": tuple(
                self._static_inference_tensor_stamp(tensor)
                for tensor in sources),
            "staged": staged,
        })

    @staticmethod
    def _static_inference_autocast_enabled() -> bool:
        return bool(
            torch.is_autocast_enabled("cuda")
            or torch.is_autocast_enabled("cpu"))

    # Index of the conservatively image-visible segments, the source index of each primitive.
    def _prefilter_visible_segments(self, verts, log_scales_raw, entry):
        # The CUDA mask bounds both endpoints, so it covers a point and a segment alike.
        keep = fused_point_reference_visibility(
            verts.contiguous(), log_scales_raw.contiguous(),
            entry["proj_matrix"].contiguous(), VISIBILITY_PREFILTER_SCALE,
            int(entry["img_width"]), int(entry["img_height"]),
            VISIBILITY_PREFILTER_PIXEL_PAD)
        keep_idx = keep.nonzero(as_tuple=False).flatten()
        if keep_idx.numel() == 0:
            # The rasterizer cannot scan an empty primitive array.
            keep_idx = torch.zeros(1, device=verts.device, dtype=torch.long)
        return keep_idx

    # Parameters and buffers that the staged evaluation set reads; a stamp change invalidates it.
    _STATIC_POINT_STAGE_SOURCES = (
        "seg_mid", "seg_half_length", "quat_nn", "uni_logscale_nn",
        "uni_logbeta_nn",
        "opacity_nn", "svoronoi_reference_sites_nn",
        "svoronoi_reference_colors_nn", "svoronoi_reference_log_tau_nn",
        "active_mask", "aa3d_nu_hat", "joint_vertex")

    # Segment set of one evaluation, staged once; each view culls it on CUDA by index.
    def _stage_evaluation_segments(self, act, entry, pervertex: bool):
        sources = tuple(
            getattr(self, name, None)
            for name in self._STATIC_POINT_STAGE_SOURCES)
        staged = self._reuse_static_uni_stage(
            sources, slot="_static_point_stage")
        if staged is None:
            verts = self._verts(act)
            segment_count = verts.shape[0]
            device = verts.device
            seg_pts = torch.zeros(
                segment_count, NUM_POINTS_PER_PRIMITIVE, 3, device=device)
            seg_pts[:, 0, :] = verts[:, 0, :]
            seg_pts[:, 1, :] = verts[:, 1, :]
            log_scales = self.kernel_log_scales(act)
            s3d = self._aa3d_filter_width()
            # The payload holds the kernel scales and the 3D filter variance s3d^2 separately.
            filter_variance = (
                s3d.square() if s3d is not None
                else torch.zeros(segment_count, device=device))
            # A joined segment draws the frame that follows its drawn segment.
            quaternion = self._drawn_quaternion(
                self.quat_nn[act].reshape(-1, 4), verts, act)
            payload = fused_point_reference_payload(
                verts.contiguous(),
                quaternion.contiguous(),
                log_scales.reshape(-1, 3).contiguous(),
                filter_variance.contiguous(),
                self.opacity_nn[act].reshape(-1).contiguous(),
                peak_alpha=DENSITY_PEAK_ALPHA)
            # The prefilter reads the filtered scales sqrt(s^2 + s3d^2), so it stays conservative.
            if s3d is not None:
                log_scales = torch.log(torch.sqrt(
                    torch.exp(log_scales).square()
                    + s3d.square()[:, None, None]))
            # One table entry per endpoint or per segment; the kernel reads the index alone.
            tables = tuple(
                table[act].detach().reshape(-1, *shape)
                for table, shape in (
                    (self.svoronoi_reference_sites_nn,
                     (VISIBLE_SVORONOI_SITE_COUNT, 3)),
                    (self.svoronoi_reference_colors_nn,
                     (VISIBLE_SVORONOI_SITE_COUNT, 3)),
                    (self.svoronoi_reference_log_tau_nn,
                     (VISIBLE_SVORONOI_SITE_COUNT,))))
            # The Beta kernel reads b of each staged segment; the evaluation route takes no grad.
            kernel_shape = self.kernel_shapes(act).detach().contiguous()
            staged = (verts, log_scales, seg_pts, payload, tables,
                      kernel_shape, s3d)
            self._store_static_uni_stage(
                sources, staged, slot="_static_point_stage")
        (verts, log_scales, seg_pts, payload, tables,
         kernel_shape, s3d) = staged
        keep_idx = self._prefilter_visible_segments(verts, log_scales, entry)
        uni, amplitude = payload
        # The amplitude factor of this view acts on a copy; the cache keeps rho_theta.
        factor = self._amplitude_factor(entry, s3d)
        if factor is not None:
            amplitude = amplitude * factor
        self._prepacked_uni_stage = (uni, amplitude)
        self._kernel_shape_stage = kernel_shape
        sites, site_colors, log_tau = tables
        self._visible_svoronoi_stage = (
            keep_idx, sites, site_colors, log_tau, not pervertex)
        return (seg_pts.flatten(), None, None)

    # Stage the active segments; returns the points and the colours of A and B.
    def _build_seg_tensors(
            self, campos=None, visibility_entry=None,
            color_only: bool = False):
        self._uni_stage = None   # set by the staging below
        self._kernel_shape_stage = None   # b of the staged segments, or None
        self._prepacked_uni_stage = None
        self._visible_svoronoi_stage = None
        act = self._staging_segments()
        if color_only and visibility_entry is not None:
            # Evaluation route: the payload reads no camera, so all segments stage once.
            return self._stage_evaluation_segments(
                act, visibility_entry, bool(self.args.pervertex_color))
        verts = self._verts(act)                                          # [n_active, 2, 3]
        pA    = verts[:, :-1, :].reshape(-1, 3)
        pB    = verts[:, 1:,  :].reshape(-1, 3)
        n_segs = pA.shape[0]
        seg_pts = torch.zeros(n_segs, NUM_POINTS_PER_PRIMITIVE, 3, device=verts.device)
        seg_pts[:, 0, :] = pA
        seg_pts[:, 1, :] = pB
        # One opacity logit for each segment.
        ev_opa = self.opacity_nn[act]                        # [n_active, 1]
        col_pA, col_pB = self._segment_colors(verts, act, campos)
        # Camera-independent staging; a joined segment draws the frame of its drawn segment.
        quaternion_stage = self._drawn_quaternion(
            self.quat_nn[act].reshape(-1, 4), verts, act)
        log_scale_stage = self.kernel_log_scales(act).reshape(-1, 3)
        self._uni_stage = (
            quaternion_stage,
            log_scale_stage,
            ev_opa.reshape(-1))
        # The Beta kernel reads b with its gradient.
        self._kernel_shape_stage = self.kernel_shapes(act)
        # A per-vertex colour interpolates from A to B.
        colors_precomp = col_pA.reshape(-1, 3)
        colors_precomp_b = (None if col_pB is None
                            else col_pB.reshape(-1, 3))
        return seg_pts.flatten(), colors_precomp, colors_precomp_b

    # Segment selection of _build_seg_tensors: the active segments.
    def _staging_segments(self):
        return self._active_segment_selection()[1]

    # Colours (A, B or None) of the staged segments: one per segment, or per endpoint if pervertex.
    def _segment_colors(self, verts: torch.Tensor, segments, campos):
        if campos is None:
            raise ValueError(
                "svoronoi_reference requires a camera position")
        sites = self.svoronoi_reference_sites_nn[segments]
        site_colors = \
            self.svoronoi_reference_colors_nn[segments]
        log_tau = \
            self.svoronoi_reference_log_tau_nn[segments]
        # The Beta kernel detaches the view-direction point, as DBS + SV does.
        color_verts = verts.detach()
        if self.args.pervertex_color:
            vert_rgb = eval_svoronoi_reference_color(
                sites, site_colors, log_tau, color_verts, campos)
            col_pA = vert_rgb[:, :-1, :]
            col_pB = vert_rgb[:, 1:, :]
        else:
            mids = 0.5 * (
                color_verts[:, :-1, :] + color_verts[:, 1:, :])
            seg_rgb = eval_svoronoi_reference_color(
                sites, site_colors, log_tau, mids, campos)
            # One colour for each segment: the render reads it alone.
            col_pA = seg_rgb
            col_pB = None
        return col_pA, col_pB

    # Rasterize one view; returns (colour, aux). background [3] replaces the background of the scene.
    def _rasterize(self, entry, segment_points,
                   colors_precomp, colors_precomp_b,
                   color_only: bool = False, background=None):
        render_aux = not color_only
        prepacked_uni = getattr(self, "_prepacked_uni_stage", None)
        kernel_shape = getattr(self, "_kernel_shape_stage", None)
        rs = SpaghettiRasterizationSettings(
            image_height=int(entry["img_height"]),
            image_width=int(entry["img_width"]),
            tanfovx=math.tan(entry["FoVx"] * 0.5),
            tanfovy=math.tan(entry["FoVy"] * 0.5),
            viewmatrix=entry["view_matrix"],
            projmatrix=entry["proj_matrix"],
            campos=entry["campos"],
            kernel=Kernel.BETA,
            w_aa_px=AA_2D_PX_BETA,
            render_aux=render_aux,
            beta_extent=BetaExtent[self.args.beta_extent.upper()],
        )
        if prepacked_uni is not None:
            uni_rast, amplitude_rast = prepacked_uni
        else:
            quat_s, logs_s, rho_l = self._uni_stage
            # The preprocess adds s3d^2 J J^T to the projected kernel; s3d takes no gradient.
            s3d = self._aa3d_filter_width()
            # The payload depends on the endpoints and b too, so they are cache sources.
            stage_sources = (quat_s, logs_s, rho_l, s3d, segment_points,
                             kernel_shape)
            staged = self._reuse_static_uni_stage(stage_sources)
            if staged is None:
                pts_u = segment_points.view(-1, NUM_POINTS_PER_PRIMITIVE, 3)
                A3, B3 = pts_u[:, 0, :], pts_u[:, 1, :]
                # Column 0 is the along axis; columns 1 and 2 hold the transverse scales.
                order = _along_axis_order(A3, B3, self._quat_to_rotmat(quat_s))
                quaternion, scales = _along_frame(
                    quat_s, torch.exp(logs_s), order)
                filter_variance = (
                    s3d.square() if s3d is not None
                    else torch.zeros_like(scales[:, 0]))
                uni_rast = torch.cat(
                    (quaternion, scales, filter_variance[:, None]), dim=1)
                # Peak density rho_theta = -log1p(-DENSITY_PEAK_ALPHA theta) of the opacity theta.
                amplitude = -torch.log1p(
                    -DENSITY_PEAK_ALPHA * torch.sigmoid(rho_l))
                staged = (uni_rast, amplitude.reshape(-1, 1))
                self._store_static_uni_stage(stage_sources, staged)
            uni_rast, amplitude_rast = staged
            # The amplitude factor of this view acts after the staging cache, at each call.
            factor = self._amplitude_factor(entry, s3d)
            if factor is not None:
                amplitude_rast = amplitude_rast * factor
        rasterizer = SpaghettiRasterizer(rs)
        bg = (segment_points.new_ones(3) if _white_background(self.args)
              else segment_points.new_zeros(3))
        if background is not None:
            bg = background
        visible_svoronoi_stage = getattr(
            self, "_visible_svoronoi_stage", None)
        if visible_svoronoi_stage is None:
            color, aux, radii = rasterizer(
                points=segment_points, uni=uni_rast, amplitudes=amplitude_rast,
                colors=colors_precomp, colors_b=colors_precomp_b, bg=bg,
                kernel_shape=kernel_shape)
            # A positive radius marks a staged segment that reached a tile.
            self._last_radii = radii
        else:
            (source_segments, sites, colors, log_tau,
             midpoint) = visible_svoronoi_stage
            color, aux, _ = rasterizer.forward_visible_svoronoi(
                segment_points, uni_rast, amplitude_rast, bg,
                source_segments=source_segments,
                sites=sites,
                site_colors=colors,
                log_tau=log_tau,
                midpoint=midpoint,
                kernel_shape=kernel_shape,
            )
        return color, aux

    # Factor [n, 1] of the staged amplitudes in the view of entry, or None; this scene returns None.
    def _amplitude_factor(self, entry, s3d) -> Optional[torch.Tensor]:
        return None
