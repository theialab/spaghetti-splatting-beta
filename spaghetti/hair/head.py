import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from spaghetti.args import (
    AA_2D_PX_BETA, AA3D_CLIP_W_MIN, DENSITY_PEAK_ALPHA, NUM_POINTS_PER_PRIMITIVE)
from spaghetti.hair.strands import STRAND_LENGTH_SCALE, UNITS_PER_MM

# Head primitives: one zero-length segment per triangle of the head mesh at the start, bound to that triangle.
HEAD_START_OPACITY = 0.1             # theta of a head primitive at the start
HEAD_START_RGB = 0.5                 # base colour of a head primitive at the start
HEAD_PEAK_K_MIN = 1e-12              # the amplitude divides by max(K, this value)
# Position and scale regularizers of GaussianAvatars in the frame of the triangle.
HEAD_XYZ_REG = 0.01                  # weight of the position regularizer
HEAD_XYZ_THRESHOLD = 1.0             # free distance, in units of the triangle scale k
HEAD_SCALE_REG = 1.0                 # weight of the scale regularizer
HEAD_SCALE_THRESHOLD = 0.6           # free standard deviation, in units of k
# Adaptive density control of the head primitives (3DGS values), with no opacity reset.
HEAD_DENSIFY_GRAD = 0.0002           # densification threshold of the mean NDC gradient norm
HEAD_PERCENT_DENSE = 0.01            # clone below, split above this fraction of the scene extent
HEAD_SPLIT_COUNT = 2                 # children of one split
HEAD_SPLIT_SCALE_DIVISOR = 0.8 * HEAD_SPLIT_COUNT  # a child takes sigma / (0.8 N)
HEAD_PRUNE_THETA = 0.005 / DENSITY_PEAK_ALPHA      # prune below this theta
HEAD_WORLD_LIMIT = 0.1               # prune above this fraction of the scene extent
HEAD_CAP = 100_000                   # the active head primitives stop growing here
# Projection of the strand vertices out of the head, on the signed distance grid of the head.
HEAD_GRID_NAME = "head_guard_grid_v1.pt"          # file of the grid in mask_dir
HEAD_PROJECTION_MARGIN = STRAND_LENGTH_SCALE      # a projected vertex keeps d >= margin - epsilon
HEAD_PROJECTION_EPS = 1e-6                        # epsilon, in scene units
HEAD_PROJECTION_STEPS = 10                        # largest number of steps of one projection
HEAD_PROJECTION_STEP_LENGTH = 0.5 * UNITS_PER_MM  # largest length of one step
HEAD_PROJECTION_GRAD_FLOOR = 0.01                 # a step divides by max(|grad d|^2, this value)
HEAD_PROJECTION_GRAD_MIN = 0.1                    # the projection fails at a step with |grad d| below this value
HEAD_PROJECTION_PATH_LIMIT = 3.0 * UNITS_PER_MM   # the projection fails above this path length
HEAD_PROJECTION_PIN_BAND = 0.05 * UNITS_PER_MM    # a vertex with d < margin + this value is pinned


# Vertices [V, 3] (dtype, float32 by default) and triangles [F, 3] int64 of an OBJ file.
def load_obj(path, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    vertices, triangles = [], []
    with open(path) as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                triangles.append([int(token.split("/")[0]) - 1 for token in line.split()[1:]])
    return (torch.tensor(vertices, dtype=dtype),
            torch.tensor(triangles, dtype=torch.int64))


# Frame of each triangle as in GaussianAvatars: centre T [F, 3], rotation R [F, 3, 3] and scale k [F].
def triangle_frames(vertices: torch.Tensor, triangles: torch.Tensor):
    points = vertices.float()
    v0, v1, v2 = (points[triangles[:, i]] for i in range(3))
    edge1, edge2 = v1 - v0, v2 - v0
    a0 = F.normalize(edge1, dim=-1)
    a1 = F.normalize(torch.linalg.cross(edge1, edge2, dim=-1), dim=-1)
    a2 = -F.normalize(torch.linalg.cross(a1, a0, dim=-1), dim=-1)
    rotation = torch.stack((a0, a1, a2), dim=-1)
    k = 0.5 * (edge1.norm(dim=-1) + (a2 * edge2).sum(dim=-1).abs())
    return (v0 + v1 + v2) / 3.0, rotation, k


# Unit quaternions (w, x, y, z) [N, 4] with w >= 0 of rotation matrices [N, 3, 3] (Shepperd).
def rotation_matrix_to_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    m = rotation
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    candidates = torch.stack((1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                              1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), dim=-1)
    largest = candidates.argmax(dim=-1)
    start_point = candidates.gather(1, largest[:, None])[:, 0].clamp_min(0.0).sqrt()
    quarter = 0.25 / (0.5 * start_point)
    wx = (m[:, 2, 1] - m[:, 1, 2]) * quarter
    wy = (m[:, 0, 2] - m[:, 2, 0]) * quarter
    wz = (m[:, 1, 0] - m[:, 0, 1]) * quarter
    xy = (m[:, 0, 1] + m[:, 1, 0]) * quarter
    xz = (m[:, 0, 2] + m[:, 2, 0]) * quarter
    yz = (m[:, 1, 2] + m[:, 2, 1]) * quarter
    half = 0.5 * start_point
    quaternion = torch.stack((
        torch.stack((half, wx, wy, wz), dim=-1),
        torch.stack((wx, half, xy, xz), dim=-1),
        torch.stack((wy, xy, half, yz), dim=-1),
        torch.stack((wz, xz, yz, half), dim=-1)), dim=1)
    quaternion = quaternion[torch.arange(m.shape[0]), largest]
    quaternion = F.normalize(quaternion, dim=-1)
    return torch.where(quaternion[:, :1] < 0.0, -quaternion, quaternion)


# Signed distance grid d [Z, Y, X] of the head and its box, in scene units.
def load_head_grid(path, device) -> dict:
    grid = torch.load(path, map_location="cpu", weights_only=True)
    return {"d": grid["d"].to(device=device, dtype=torch.float32),
            "bbox_min": grid["bbox_min"].to(device=device, dtype=torch.float32),
            "bbox_max": grid["bbox_max"].to(device=device, dtype=torch.float32)}


# Trilinear d [N] at the points [N, 3], with autograd, and with gradient true its analytic gradient [N, 3].
def head_grid_lookup(head_grid: dict, points: torch.Tensor, gradient: bool = False):
    lower, upper = head_grid["bbox_min"], head_grid["bbox_max"]
    coordinates = (2.0 * (points - lower) / (upper - lower) - 1.0)[None, None, None]
    d = F.grid_sample(head_grid["d"][None, None], coordinates, mode="bilinear",
                      padding_mode="border", align_corners=True).reshape(-1)
    with torch.no_grad():
        slope = None
        if gradient:
            slope = _trilinear_gradient(head_grid, coordinates.detach().reshape(-1, 3))
    return d, slope


# Gradient [N, 3] of the trilinear d at normalized coordinates [N, 3], with the border rule of grid_sample.
def _trilinear_gradient(head_grid: dict, coordinates: torch.Tensor) -> torch.Tensor:
    grid = head_grid["d"]
    sizes = torch.tensor(grid.shape[::-1], dtype=coordinates.dtype,
                         device=coordinates.device)          # (X, Y, Z)
    index = ((coordinates + 1) / 2) * (sizes - 1)
    inside = (index > 0) & (index < sizes - 1)
    index = torch.minimum(index.clamp_min(0.0), sizes - 1)
    base = torch.minimum(index.floor(), sizes - 2)
    upper_weight = index - base
    lower_weight = (base + 1) - index
    x, y, z = base.long().unbind(dim=-1)
    lx, ly, lz = lower_weight.unbind(dim=-1)
    ux, uy, uz = upper_weight.unbind(dim=-1)
    v000, v001 = grid[z, y, x], grid[z, y, x + 1]
    v010, v011 = grid[z, y + 1, x], grid[z, y + 1, x + 1]
    v100, v101 = grid[z + 1, y, x], grid[z + 1, y, x + 1]
    v110, v111 = grid[z + 1, y + 1, x], grid[z + 1, y + 1, x + 1]
    along_x = (ly * lz * (v001 - v000) + uy * lz * (v011 - v010)
               + ly * uz * (v101 - v100) + uy * uz * (v111 - v110))
    along_y = (lx * lz * (v010 - v000) + ux * lz * (v011 - v001)
               + lx * uz * (v110 - v100) + ux * uz * (v111 - v101))
    along_z = (lx * ly * (v100 - v000) + ux * ly * (v101 - v001)
               + lx * uy * (v110 - v010) + ux * uy * (v111 - v011))
    scale = (sizes - 1) / (head_grid["bbox_max"] - head_grid["bbox_min"])
    return torch.stack((along_x, along_y, along_z), dim=-1) * scale * inside


# Project the points [N, 3] with d < margin out of the head; returns (positions, converged, failed).
@torch.no_grad()
def project_out_of_head(head_grid: dict, points: torch.Tensor):
    margin = HEAD_PROJECTION_MARGIN
    target = margin - HEAD_PROJECTION_EPS
    count = points.shape[0]
    d, _ = head_grid_lookup(head_grid, points)
    triggered = d < target
    current = points.clone()
    path = points.new_zeros(count)
    reached = torch.zeros(count, dtype=torch.bool, device=points.device)
    flat = torch.zeros_like(reached)
    active = triggered.clone()
    for _ in range(HEAD_PROJECTION_STEPS):
        ids = torch.nonzero(active, as_tuple=True)[0]
        if ids.numel() == 0:
            break
        d, slope = head_grid_lookup(head_grid, current[ids], gradient=True)
        norm = slope.norm(dim=-1)
        small = norm < HEAD_PROJECTION_GRAD_MIN
        step = ((margin - d) / (norm * norm).clamp_min(HEAD_PROJECTION_GRAD_FLOOR))[:, None] * slope
        length = step.norm(dim=-1, keepdim=True)
        step = step * torch.clamp(HEAD_PROJECTION_STEP_LENGTH / length.clamp_min(1e-30), max=1.0)
        step = torch.where(small[:, None], torch.zeros_like(step), step)
        current[ids] = current[ids] + step
        path[ids] = path[ids] + step.norm(dim=-1)
        d, _ = head_grid_lookup(head_grid, current[ids])
        done = (d >= target) & ~small
        flat[ids[small]] = True
        reached[ids[done]] = True
        active[ids[done | small]] = False
    failed = flat | (triggered & ~reached) | (reached & (path > HEAD_PROJECTION_PATH_LIMIT))
    converged = triggered & ~failed
    positions = torch.where(converged[:, None], current, points)
    return positions, converged, failed


# Head primitives of the hair scene: zero-length segments bound to the triangles of the head mesh.
class HeadPrimitives:

    # Amplitude factor [n, 1] of the staged segments: 1 / K at a head primitive, the peak factor of a point.
    def _head_peak_factor(self, entry, segments, s3d=None) -> Optional[torch.Tensor]:
        if self._head_count == 0:
            return None
        if segments is None:
            segments = self._active_segment_selection()[1]
        binding = self.face_binding[segments]
        head = torch.nonzero(binding >= 0, as_tuple=True)[0]
        if head.numel() == 0:
            return None
        segment_ids = head if isinstance(segments, slice) else segments[head]
        centre = self.seg_mid[segment_ids]
        offset = self._head_ndc_offset(entry, segment_ids)
        if offset is not None:
            # K reads the centre with the zero view-space offset, as the kernel does.
            centre = centre + offset
        projection = entry["proj_matrix"].to(device=centre.device, dtype=centre.dtype)
        hom = F.pad(centre, (0, 1), value=1.0) @ projection
        x, y, w = hom[:, 0].detach(), hom[:, 1].detach(), hom[:, 3].detach()
        # Only the primitives that the kernel keeps in this view form K, so a culled one adds no inf.
        kept = torch.nonzero(
            (w > AA3D_CLIP_W_MIN) & torch.isfinite(w) & (x + w >= 0) & (w - x >= 0)
            & (y + w >= 0) & (w - y >= 0), as_tuple=True)[0]
        if kept.numel() == 0:
            return None
        head, segment_ids, hom = head[kept], segment_ids[kept], hom[kept]
        scales = torch.exp(self.uni_logscale_nn[segment_ids, 0])
        rotation = self._quat_to_rotmat(self.quat_nn[segment_ids, 0])
        width, height = float(entry["img_width"]), float(entry["img_height"])
        w = hom[:, 3:4]
        inverse_w2 = 1.0 / (w * w)
        jx = 0.5 * width * (w * projection[:3, 0] - hom[:, 0:1] * projection[:3, 3]) * inverse_w2
        jy = 0.5 * height * (w * projection[:3, 1] - hom[:, 1:2] * projection[:3, 3]) * inverse_w2
        m = (torch.stack((jx, jy), dim=1) @ rotation) * scales[:, None, :]
        c = m @ m.transpose(1, 2)
        pixel_variance = AA_2D_PX_BETA * AA_2D_PX_BETA
        c00 = c[:, 0, 0] + pixel_variance
        c01 = c[:, 0, 1]
        c11 = c[:, 1, 1] + pixel_variance
        if s3d is not None:
            world_variance = s3d[head].detach().square()
            c00 = c00 + world_variance * (jx * jx).sum(dim=-1)
            c01 = c01 + world_variance * (jx * jy).sum(dim=-1)
            c11 = c11 + world_variance * (jy * jy).sum(dim=-1)
        area = 0.5 * scales[:, 0] * (scales[:, 1] + scales[:, 2])
        normal = torch.linalg.cross(jx, jy, dim=-1).norm(dim=-1)
        k = area * normal / (c00 * c11 - c01 * c01).sqrt()
        factor = centre.new_ones(int(binding.shape[0]), 1)
        return factor.index_put(
            (head,), (1.0 / k.clamp_min(HEAD_PEAK_K_MIN))[:, None])

    # Segment indices that reached a tile in the last training-route render.
    def last_render_visible_segments(self) -> torch.Tensor:
        segments = self._stage_segments
        visible = torch.nonzero(self._last_radii > 0, as_tuple=True)[0]
        if segments is None or isinstance(segments, slice):
            return visible
        return segments[visible]

    # Position and scale regularizers (L_xyz, L_scale) of GaussianAvatars over the head primitives in segments.
    def head_regularization(self, segments: torch.Tensor):
        zero = self.seg_mid.new_zeros(())
        segments = segments[self.face_binding[segments] >= 0]
        if segments.numel() == 0:
            return zero, zero
        centres, _rotations, k = self._triangle_frames
        triangle = self.face_binding[segments]
        offset = (self.seg_mid[segments] - centres[triangle]).norm(dim=-1) / k[triangle]
        l_xyz = HEAD_XYZ_REG * F.relu(offset - HEAD_XYZ_THRESHOLD).mean()
        local_scale = torch.exp(self.uni_logscale_nn[segments, 0]) / (
            math.sqrt(2.0) * k[triangle][:, None])
        l_scale = HEAD_SCALE_REG * F.relu(
            local_scale - HEAD_SCALE_THRESHOLD).norm(dim=-1).mean()
        return l_xyz, l_scale

    # Densification state of every segment: the sum of the NDC gradient norms and the view count.
    def _head_density_state(self) -> dict:
        count = self.num_segments
        state = self._head_density
        if state is None:
            device = self.seg_mid.device
            state = {"grad_sum": torch.zeros(count, device=device),
                     "count": torch.zeros(count, device=device)}
        for name, value in state.items():
            if value.shape[0] < count:
                state[name] = torch.cat(
                    [value, value.new_zeros(count - value.shape[0])])
        self._head_density = state
        return state

    # World offset [n, 3] of the zero view-space offset _head_ndc_delta at segments; None outside the colour pass.
    def _head_ndc_offset(self, entry, segments: torch.Tensor) -> Optional[torch.Tensor]:
        delta = self._head_ndc_delta
        if delta is None:
            return None
        view = entry["view_matrix"].to(device=delta.device, dtype=delta.dtype)
        centre = self.seg_mid.detach()[segments]
        depth = centre @ view[:3, 2] + view[3, 2]
        step = delta[segments]
        return (step[:, 0:1] * (depth * math.tan(entry["FoVx"] * 0.5))[:, None] * view[:3, 0]
                + step[:, 1:2] * (depth * math.tan(entry["FoVy"] * 0.5))[:, None] * view[:3, 1])

    # Add the zero view-space offset to both endpoints of each staged head primitive.
    def _head_ndc_shift(self, entry, segment_points: torch.Tensor) -> torch.Tensor:
        segments = self._stage_segments
        if self._head_ndc_delta is None or segments is None:
            return segment_points
        head = torch.nonzero(self.face_binding[segments] >= 0, as_tuple=True)[0]
        if head.numel() == 0:
            return segment_points
        segment_ids = head if isinstance(segments, slice) else segments[head]
        offset = self._head_ndc_offset(entry, segment_ids)
        points = segment_points.view(-1, NUM_POINTS_PER_PRIMITIVE, 3)
        moved = points[head] + offset[:, None, :]
        return points.index_put((head,), moved).reshape(-1)

    # Add one view to the densification state: delta.grad holds the NDC gradient of the non-hair image loss.
    @torch.no_grad()
    def accumulate_head_statistics(self, delta: torch.Tensor, visible: torch.Tensor) -> None:
        state = self._head_density_state()
        segments = visible[self.face_binding[visible] >= 0]
        if segments.numel() == 0:
            return
        if delta.grad is None:
            norm = state["grad_sum"].new_zeros(segments.numel())
        else:
            norm = delta.grad[segments].norm(dim=-1)
        state["grad_sum"][segments] += norm
        state["count"][segments] += 1.0

    # Clone, split and prune the head primitives once, as the 3DGS densification does.
    @torch.no_grad()
    def head_densification_step(self, optimizer, iteration: int, size_limits: bool) -> None:
        state = self._head_density_state()
        extent = float(self.mcmc_spatial_lr_scale)
        old_count = self.num_segments
        head = (self.face_binding >= 0) & self.active_mask
        count = state["count"]
        statistic = torch.where(
            count > 0, state["grad_sum"] / count.clamp_min(1.0), torch.zeros_like(count))
        sigma = self.uni_logscale_nn.data[:, 0].exp() / math.sqrt(2.0)
        large = sigma.max(dim=-1).values > HEAD_PERCENT_DENSE * extent
        candidates = torch.nonzero(head & (statistic >= HEAD_DENSIFY_GRAD), as_tuple=True)[0]
        room = max(HEAD_CAP - int(head.sum()), 0)
        if candidates.numel() > room:
            order = torch.argsort(statistic[candidates], descending=True, stable=True)
            candidates = candidates[order[:room]].sort().values
        clone_segments = candidates[~large[candidates]]
        split_segments = candidates[large[candidates]]
        parents = torch.cat([clone_segments] + [split_segments] * HEAD_SPLIT_COUNT)
        added = int(parents.numel())
        if added > 0:
            first_child = int(clone_segments.numel())
            children = int(split_segments.numel()) * HEAD_SPLIT_COUNT
            moves = None
            if children > 0:
                # A child centre is mu + k R (sigma * eps), eps ~ N(0, I), in the frame of the triangle.
                split_parents = parents[first_child:]
                k = self._triangle_frames[2][self.face_binding[split_parents]]
                rotation = self._quat_to_rotmat(self.quat_nn.data[split_parents, 0])
                sample = sigma[split_parents] * torch.randn(
                    children, 3, device=sigma.device, dtype=sigma.dtype)
                moves = k[:, None] * (rotation @ sample[..., None]).squeeze(-1)
            updates = {}
            for optimizer_name, attribute, parameter in list(
                    self._segment_parameters(old_count)):
                values = parameter.data[parents].clone()
                if moves is not None and attribute == "seg_mid":
                    values[first_child:] += moves
                elif moves is not None and attribute == "uni_logscale_nn":
                    values[first_child:] -= math.log(HEAD_SPLIT_SCALE_DIVISOR)
                new_parameter = nn.Parameter(
                    torch.cat([parameter.data, values], dim=0),
                    requires_grad=parameter.requires_grad)
                if parameter.grad is not None:
                    new_parameter.grad = torch.cat(
                        [parameter.grad, parameter.grad.new_zeros(values.shape)], dim=0)
                setattr(self, attribute, new_parameter)
                updates[optimizer_name] = (new_parameter, added)
            self._append_to_optimizer(optimizer, updates)
            self.active_mask = torch.cat([
                self.active_mask,
                torch.ones(added, dtype=torch.bool, device=self.active_mask.device)])
            self._append_open_ends(added)
            no_link = torch.full((added,), -1, dtype=torch.long)
            self._append_segment_strand_entries(
                no_link[:, None].expand(-1, 2), no_link, no_link, no_link,
                binding=self.face_binding[parents])
            self.num_segments = old_count + added
            state = self._head_density_state()
            self.active_mask[split_segments] = False

        # Prune faint and, with size_limits, large primitives; the last active primitive of a triangle stays.
        head = (self.face_binding >= 0) & self.active_mask
        marked = head & (torch.sigmoid(self.opacity_nn.data[:, 0]) < HEAD_PRUNE_THETA)
        if size_limits:
            sigma = self.uni_logscale_nn.data[:, 0].exp() / math.sqrt(2.0)
            marked |= head & (sigma.max(dim=-1).values > HEAD_WORLD_LIMIT * extent)
        triangles = int(self._triangle_frames[0].shape[0])
        active_per_triangle = torch.bincount(self.face_binding[head], minlength=triangles)
        marked_per_triangle = torch.bincount(self.face_binding[marked], minlength=triangles)
        keeps_one = (active_per_triangle - marked_per_triangle) > 0
        pruned = marked & keeps_one[self.face_binding.clamp_min(0)]
        self.active_mask[pruned] = False

        for value in state.values():
            value.zero_()
        self._head_count = int((self.face_binding >= 0).sum())
        self._mark_geometry_mutated()
        self.refresh_aa3d_nu_hat()
        clones, splits = int(clone_segments.numel()), int(split_segments.numel())
        active = int(((self.face_binding >= 0) & self.active_mask).sum())
        tqdm.write(f"  [head @ {iteration}] clone {clones} split {splits} prune {int(pruned.sum())} "
                   f"| active head primitives {active}")

    # Indices of the head primitives and copies of their gradients.
    def head_primitive_gradients(self) -> tuple[torch.Tensor, dict]:
        segments = torch.nonzero(self.segment_strand < 0, as_tuple=True)[0]
        saved = {}
        for attribute in self._OPTNAME_TO_ATTR.values():
            parameter = getattr(self, attribute, None)
            if isinstance(parameter, nn.Parameter) and parameter.grad is not None:
                saved[attribute] = parameter.grad[segments].clone()
        return segments, saved

    # Put back the gradients of head_primitive_gradients; a gradient with no copy becomes zero.
    def restore_head_primitive_gradients(self, segments: torch.Tensor, saved: dict) -> None:
        for attribute in self._OPTNAME_TO_ATTR.values():
            parameter = getattr(self, attribute, None)
            if not isinstance(parameter, nn.Parameter) or parameter.grad is None:
                continue
            if attribute in saved:
                parameter.grad[segments] = saved[attribute]
            else:
                parameter.grad[segments] = 0.0


# Projection of the strand vertices out of the head in the hair scene.
class HeadProjection:

    # Tip-side vertices [n] of the active strand segments: the vertices of the projection.
    def projected_vertex_ids(self) -> torch.Tensor:
        segments = torch.nonzero(
            (self.segment_strand >= 0) & self.active_mask, as_tuple=True)[0]
        return self.segment_vertex_ids[segments, 1]

    # Remove the inward part of the gradient at the vertices that touch the head.
    @torch.no_grad()
    def remove_inward_strand_gradients(self) -> None:
        gradient = self.strand_vertices.grad
        if gradient is None:
            return
        ids = self.projected_vertex_ids()
        d, slope = head_grid_lookup(
            self._head_grid, self.strand_vertices.data[ids], gradient=True)
        pinned = d < HEAD_PROJECTION_MARGIN + HEAD_PROJECTION_PIN_BAND
        unit = slope / slope.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        values = gradient[ids]
        inward = (values * unit).sum(dim=-1)
        removed = pinned & (inward > 0.0)
        gradient[ids[removed]] = (values - inward[:, None] * unit)[removed]

    # Project the vertices after an Adam step; a vertex that the projection cannot place goes back to before.
    @torch.no_grad()
    def head_projection_after_step(self, before: torch.Tensor) -> None:
        ids = self.projected_vertex_ids()
        vertices = self.strand_vertices.data
        positions, converged, failed = project_out_of_head(self._head_grid, vertices[ids])
        vertices[ids[converged]] = positions[converged]
        vertices[ids[failed]] = before[ids[failed]]

    # Project the new vertices [n, 3] of a growth event; returns (positions, failed).
    def _head_projection_new_vertices(self, points: torch.Tensor):
        positions, _converged, failed = project_out_of_head(self._head_grid, points)
        return positions, failed
