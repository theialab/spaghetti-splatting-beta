import math

import torch
import torch.nn as nn
from tqdm import tqdm

from spaghetti.args import BETA_B_MAX, BETA_B_MIN, VISIBLE_SVORONOI_SITE_COUNT
from spaghetti.checkpoint import half_length_to_softplus_latent
from spaghetti.scene import _init_svoronoi_reference

# Frame of the hair data: one millimetre in scene units (8.969 units per metre, from hairstyle 380).
UNITS_PER_MM = 0.008969097229361594
# Strand segments: shared vertices, a frozen opacity, one learned round kernel width and one learned Beta shape b.
STRAND_KERNEL_WIDTH = 0.0024         # largest kernel scale W_MAX of a strand segment
STRAND_LENGTH_SCALE = 0.0024         # length scale of the split, joint and head distance thresholds
STRAND_OPACITY = 0.99                # frozen opacity theta of a strand segment
STRAND_EXTEND_STEP = 0.1             # length of one tip extension
STRAND_EXTEND_MAXLEN = 5.0           # a strand with this active arclength does not extend
STRAND_HULL_CARVE_VIEWS = 3          # a new tip on background in this many views is not added
STRAND_HULL_RETRACT_VIEWS = 4        # a tip on background in this many views retracts
STRAND_HULL_BG_THRESH = 0.05         # a pixel with mean |GT - background| below this value is background
STRAND_SPLIT_GRAD_THRESH = 1e-4      # lower bound of the two lateral EMA gradients of a split
STRAND_SPLIT_COS = -0.5              # a split needs a lateral EMA cosine below this value
STRAND_EMA_DECAY = 0.95              # decay of the EMA of the strand vertex gradient
STRAND_LOG_SCALE = math.log(STRAND_KERNEL_WIDTH)
STRAND_OPACITY_LOGIT = math.log(STRAND_OPACITY / (1.0 - STRAND_OPACITY))
# Learned strand width w = W_MIN + (W_MAX - W_MIN) sigmoid(theta), one theta for all strands.
W_MIN = 0.0001                       # smallest strand width
W_MAX = STRAND_KERNEL_WIDTH          # largest strand width
THETA_START = 4.0                    # start logit
THETA_CLAMP = 7.0                    # theta stays in [-THETA_CLAMP, THETA_CLAMP] after each Adam step
# Learned strand Beta shape b = BETA_B_MIN + (BETA_B_MAX - BETA_B_MIN) sigmoid(phi), one phi for all strands.
SHAPE_LOGIT_START = math.log(-BETA_B_MIN / BETA_B_MAX)  # start logit: b = 0 (gamma = 4)
# Children of the guide strands (the initialization of Dr.Hair).
GUIDE_COUNT = 4                      # guides of one child: the four with the nearest start points
GUIDE_WEIGHT_FLOOR = 1.0 * UNITS_PER_MM      # the weight of a guide is proportional to 1 / max(d, 1 mm)
GUIDE_SAMPLE_STEP = 1.0 * UNITS_PER_MM       # arclength step of the child samples on the longest guide
GUIDE_SEGMENT_LENGTH = 11.0 * UNITS_PER_MM   # a child of length L takes max(1, round(L / 11 mm)) segments
GUIDE_CHUNK = 1024                           # children of one chunk of the hierarchy build


# Strand tensors of a scene with segment_count unconnected segments and no strand.
def _empty_strand_state(segment_count: int, device) -> dict:
    def links():
        return torch.full((segment_count,), -1, dtype=torch.long, device=device)

    return {
        "strand_vertices": torch.zeros(0, 3, device=device),
        "segment_vertex_ids": torch.full(
            (segment_count, 2), -1, dtype=torch.long, device=device),
        "segment_strand": links(),
        "segment_prev": links(),
        "segment_next": links(),
        "strand_start_point_vertex": torch.zeros(0, dtype=torch.long, device=device),
        "strand_tip_segment": torch.zeros(0, dtype=torch.long, device=device),
        "vertex_frozen": torch.zeros(0, dtype=torch.bool, device=device),
        "strand_vertex_ema": torch.zeros(0, 4, device=device),
    }


# Start points [Ns, 3] float32: the barycentric points ("tri", "bary") on the triangles of head_mesh, summed in dtype.
def start_point_positions(start_points: dict, head_mesh, dtype=torch.float32) -> torch.Tensor:
    vertices, triangles = head_mesh
    corners = vertices.to(dtype)[triangles[torch.as_tensor(start_points["tri"]).long()]]
    weights = torch.as_tensor(start_points["bary"]).to(dtype)
    return (weights[:, :, None] * corners).sum(dim=1).float()


# Cumulative arclength [n, V] of padded polylines [n, V, 3]; the padding repeats the last vertex.
@torch.no_grad()
def polyline_arclengths(points: torch.Tensor) -> torch.Tensor:
    lengths = (points[:, 1:] - points[:, :-1]).norm(dim=-1)
    return torch.cat((lengths.new_zeros(points.shape[0], 1), lengths.cumsum(dim=1)), dim=1)


# Segment a [n, F] and fraction t [n, F] of the points at the arclengths [n, F] of padded polylines.
@torch.no_grad()
def polyline_segment_fractions(cumulative: torch.Tensor, counts: torch.Tensor,
                               arclengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    last = (counts - 2).clamp_min(0)[:, None]
    segment = torch.searchsorted(cumulative.contiguous(), arclengths.contiguous(), right=True) - 1
    segment = torch.minimum(segment.clamp_min(0), last)
    start = cumulative.gather(1, segment)
    width = cumulative.gather(1, segment + 1) - start
    fraction = ((arclengths - start) / width.clamp_min(torch.finfo(width.dtype).tiny)).clamp(0.0, 1.0)
    return segment, fraction


# Guide strands of a torch file: vertices [V, 3] float32 and offsets [G + 1], start point first.
def load_guide_strands(path) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    return torch.as_tensor(data["vertices"]).float(), torch.as_tensor(data["offsets"]).long()


# Children of the guides at the start points [C, 3] and the linear map M from the guide vertices to them.
@torch.no_grad()
def guide_child_hierarchy(guides: torch.Tensor, offsets: torch.Tensor, start_points: torch.Tensor) -> dict:
    guides = guides.float().cpu()
    offsets = offsets.long().cpu()
    start_points = start_points.float().cpu()
    counts = offsets[1:] - offsets[:-1]
    steps = torch.arange(int(counts.max()))
    padded = offsets[:-1, None] + torch.minimum(steps[None], counts[:, None] - 1)
    points = guides[padded]                                  # [G, V, 3], the tip repeated
    cumulative = polyline_arclengths(points)
    lengths = cumulative[:, -1]
    guide_starts = guides[offsets[:-1]]
    parts = {name: [] for name in ("constant", "segments", "fractions", "vertex weights",
                                   "vertex starts")}
    child_counts = []
    for start in range(0, int(start_points.shape[0]), GUIDE_CHUNK):
        start_point = start_points[start:start + GUIDE_CHUNK]               # [B, 3]
        distance = torch.cdist(start_point, guide_starts, compute_mode="donot_use_mm_for_euclid_dist")
        # A stable sort keeps the lower guide index first at equal distances.
        order = distance.argsort(dim=1, stable=True)[:, :GUIDE_COUNT]
        weight = 1.0 / distance.gather(1, order).clamp_min(GUIDE_WEIGHT_FLOOR)
        weight = weight / weight.sum(dim=1, keepdim=True)
        guide_lengths = lengths[order]                                     # [B, 4]
        longest = guide_lengths.max(dim=1).values
        last = torch.floor(longest / GUIDE_SAMPLE_STEP).long()
        sample_counts = last + 1 + (last.float() * GUIDE_SAMPLE_STEP < longest).long()
        # s = min(k GUIDE_SAMPLE_STEP / L_max, 1): the samples, then s = 1 again (zero-length padding).
        samples = (torch.arange(int(sample_counts.max()), dtype=torch.float32)[None]
                   * GUIDE_SAMPLE_STEP / longest[:, None]).clamp(max=1.0)

        # Child points at the parameters [B, F], and the segment and fraction on each guide.
        def child_points(parameters: torch.Tensor):
            result = start_point[:, None, :].expand(-1, parameters.shape[1], -1).clone()
            segments, fractions = [], []
            for slot in range(GUIDE_COUNT):
                guide = order[:, slot]
                segment, fraction = polyline_segment_fractions(
                    cumulative[guide], counts[guide], parameters * guide_lengths[:, slot:slot + 1])
                first = points[guide].gather(1, segment[..., None].expand(-1, -1, 3))
                second = points[guide].gather(1, (segment + 1)[..., None].expand(-1, -1, 3))
                point = (1.0 - fraction)[..., None] * first + fraction[..., None] * second
                result += weight[:, slot, None, None] * (point - guide_starts[guide][:, None, :])
                segments.append(offsets[guide][:, None] + segment)
                fractions.append(fraction)
            return result, torch.stack(segments, dim=-1), torch.stack(fractions, dim=-1)

        dense = child_points(samples)[0]
        arclength = polyline_arclengths(dense)
        total = arclength[:, -1]
        segment_counts = torch.round(total / GUIDE_SEGMENT_LENGTH).long().clamp_min(1)
        index = torch.arange(int(segment_counts.max()) + 1, dtype=torch.float32)[None]
        target = torch.where(index < segment_counts[:, None],
                             index * total[:, None] / segment_counts[:, None].float(), total[:, None])
        sample, fraction = polyline_segment_fractions(arclength, sample_counts, target)
        parameters = ((1.0 - fraction) * samples.gather(1, sample)
                      + fraction * samples.gather(1, sample + 1))
        _, segments, fractions = child_points(parameters)
        valid = index <= segment_counts[:, None].float()                    # [B, N]
        width = int(valid.shape[1])
        parts["constant"].append(start_point[:, None, :].expand(-1, width, -1)[valid])
        parts["segments"].append(segments[valid])
        parts["fractions"].append(fractions[valid])
        parts["vertex weights"].append(weight[:, None, :].expand(-1, width, -1)[valid])
        parts["vertex starts"].append(offsets[order][:, None, :].expand(-1, width, -1)[valid])
        child_counts.append(segment_counts + 1)
    joined = {name: torch.cat(values) for name, values in parts.items()}
    vertex_counts = torch.cat(child_counts)
    child_offsets = torch.cat((vertex_counts.new_zeros(1), vertex_counts.cumsum(dim=0)))
    segments = torch.arange(int(child_offsets[-1]))[:, None].expand(-1, GUIDE_COUNT)
    segment, fraction = joined["segments"], joined["fractions"]
    weight = joined["vertex weights"]
    indices = torch.cat([torch.stack((segments.reshape(-1), columns.reshape(-1)))
                         for columns in (segment, segment + 1, joined["vertex starts"])], dim=1)
    values = torch.cat(((weight * (1.0 - fraction)).reshape(-1), (weight * fraction).reshape(-1),
                        (-weight).reshape(-1)))
    matrix = torch.sparse_coo_tensor(indices, values, (int(child_offsets[-1]), int(guides.shape[0]))).coalesce()
    return {"offsets": child_offsets, "map": matrix, "constant": joined["constant"]}


# Strand width w = W_MIN + (W_MAX - W_MIN) sigmoid(theta); it keeps the graph of theta.
def strand_kernel_width(theta: torch.Tensor) -> torch.Tensor:
    return W_MIN + (W_MAX - W_MIN) * torch.sigmoid(theta)


# Strand Beta shape b = BETA_B_MIN + (BETA_B_MAX - BETA_B_MIN) sigmoid(phi); it keeps the graph of phi.
def strand_kernel_shape(phi: torch.Tensor) -> torch.Tensor:
    return BETA_B_MIN + (BETA_B_MAX - BETA_B_MIN) * torch.sigmoid(phi)


# Active segments [Ns, L] of each strand from the start point to the tip, then -1.
@torch.no_grad()
def strand_chains(segment_strand, segment_prev, segment_next, active_mask,
                  strand_count: int) -> torch.Tensor:
    active = (segment_strand >= 0) & active_mask
    first = torch.nonzero(active & (segment_prev < 0), as_tuple=True)[0]
    start = torch.full((strand_count,), -1, dtype=torch.long, device=first.device)
    start[segment_strand[first]] = first
    counts = torch.bincount(segment_strand[active], minlength=strand_count)
    length = int(counts.max()) if strand_count > 0 else 0
    chains = torch.full((strand_count, length), -1, dtype=torch.long, device=first.device)
    current = start
    for step in range(length):
        chains[:, step] = current
        current = torch.where(current >= 0, segment_next[current.clamp_min(0)], current)
    return chains


# Strand polylines of a strand state: vertices [V, 3] and offsets [Ns + 1] on the CPU, start point first.
@torch.no_grad()
def strand_polylines(state: dict) -> tuple[torch.Tensor, torch.Tensor]:
    start_points = state["strand_start_point_vertex"][:, None]
    chains = strand_chains(state["segment_strand"], state["segment_prev"], state["segment_next"],
                           state["active_mask"], int(start_points.shape[0]))
    tip_side = state["segment_vertex_ids"][chains.clamp_min(0), 1]
    vertex_ids = torch.cat([start_points, tip_side], dim=1)
    valid = torch.cat([torch.ones_like(start_points, dtype=torch.bool), chains >= 0], dim=1)
    counts = valid.sum(dim=1)
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(dim=0)])
    return state["strand_vertices"].detach()[vertex_ids[valid]].cpu(), offsets.cpu()


# Strand segments of the hair scene: their two endpoints are shared strand vertices.
class StrandSegments:

    # The per-segment strand buffers; each one holds one entry per segment.
    _SEGMENT_STRAND_BUFFERS = (
        "segment_vertex_ids", "segment_strand", "segment_prev", "segment_next")
    # The shared logits of all strand segments: the width logit theta and the Beta shape logit phi.
    _STRAND_LOGITS = ("strand_width_theta", "strand_shape_phi")

    # Append entries to each per-segment strand buffer and to face_binding (-1 when binding is None).
    def _append_segment_strand_entries(self, vertex_ids, strand, prev, next_, binding=None):
        for name, values in zip(self._SEGMENT_STRAND_BUFFERS, (vertex_ids, strand, prev, next_)):
            buffer = getattr(self, name)
            setattr(self, name, torch.cat(
                [buffer, values.to(device=buffer.device, dtype=buffer.dtype)]))
        if binding is None:
            binding = torch.full((int(strand.shape[0]),), -1, dtype=torch.long)
        self.face_binding = torch.cat([self.face_binding, binding.to(
            device=self.face_binding.device, dtype=self.face_binding.dtype)])

    # Append one strand at full length for each polyline of positions [V, 3] and offsets [Ns + 1]; freeze the start points.
    @torch.no_grad()
    def _append_polyline_strands(self, positions: torch.Tensor, offsets: torch.Tensor) -> None:
        device = self.active_mask.device
        positions = positions.to(device=device, dtype=torch.float32)
        offsets = offsets.to(device=device, dtype=torch.long)
        segment_counts = offsets[1:] - offsets[:-1] - 1
        count = int(segment_counts.numel())
        added = int(segment_counts.sum())
        first_segment = self.num_segments
        first_vertex = int(self.strand_vertices.shape[0])
        first_strand = int(self.strand_start_point_vertex.shape[0])
        strand = torch.repeat_interleave(torch.arange(count, device=device), segment_counts)
        segment_start = torch.cumsum(segment_counts, dim=0) - segment_counts
        local = torch.arange(added, device=device) - segment_start[strand]
        vertex_a = offsets[:-1][strand] + local
        ends_a, ends_b = positions[vertex_a], positions[vertex_a + 1]
        self._append_strand_segment_values(
            0.5 * (ends_a + ends_b), 0.5 * (ends_b - ends_a).norm(dim=-1, keepdim=True))
        segment_ids = first_segment + torch.arange(added, device=device)
        prev = torch.where(local == 0, -1, segment_ids - 1)
        next_ = torch.where(local == segment_counts[strand] - 1, -1, segment_ids + 1)
        self.strand_vertices = nn.Parameter(
            torch.cat([self.strand_vertices.data, positions]),
            requires_grad=self.strand_vertices.requires_grad)
        vertex_count = int(positions.shape[0])
        frozen = torch.zeros(vertex_count, dtype=torch.bool, device=device)
        frozen[offsets[:-1]] = True
        self.vertex_frozen = torch.cat([self.vertex_frozen, frozen])
        self.strand_vertex_ema = torch.cat([
            self.strand_vertex_ema, torch.zeros(vertex_count, 4, device=device)])
        self.strand_start_point_vertex = torch.cat([self.strand_start_point_vertex, first_vertex + offsets[:-1]])
        self.strand_tip_segment = torch.cat([
            self.strand_tip_segment, first_segment + segment_start + segment_counts - 1])
        self._append_segment_strand_entries(
            torch.stack((first_vertex + vertex_a, first_vertex + vertex_a + 1), dim=1),
            first_strand + strand, prev, next_)
        self.active_mask = torch.cat([
            self.active_mask, torch.ones(added, dtype=torch.bool, device=device)])
        self._append_open_ends(added)
        nu_hat = getattr(self, "aa3d_nu_hat", None)
        if nu_hat is not None:
            self.register_buffer(
                "aa3d_nu_hat", torch.cat([nu_hat, nu_hat.new_zeros(added)]))
        self.num_segments += added
        self._strand_count = int((self.segment_strand >= 0).sum())
        self._mark_geometry_mutated()

    # Append the per-segment Parameters of new strand segments: frozen kernel and opacity, grey start colour.
    def _append_strand_segment_values(
            self, midpoints: torch.Tensor, half_lengths: torch.Tensor) -> None:
        device = self.active_mask.device
        count = int(midpoints.shape[0])
        colors_raw = torch.zeros(
            count, self.colors_raw.shape[1], 3, device=device)
        sites, site_colors, log_tau = _init_svoronoi_reference(
            colors_raw, torch.full((count, 3), 0.5, device=device),
            VISIBLE_SVORONOI_SITE_COUNT)
        quaternion = torch.zeros(count, 1, 4, device=device)
        quaternion[..., 0] = 1.0
        start_values = {
            "seg_mid": midpoints,
            "seg_half_length": half_length_to_softplus_latent(half_lengths),
            "opacity_nn": torch.full(
                (count, 1), STRAND_OPACITY_LOGIT, device=device),
            "colors_raw": colors_raw,
            "svoronoi_reference_sites_nn": sites.data,
            "svoronoi_reference_colors_nn": site_colors.data,
            "svoronoi_reference_log_tau_nn": log_tau.data,
            "quat_nn": quaternion,
            "uni_logscale_nn": torch.full(
                (count, 1, 3), STRAND_LOG_SCALE, device=device),
            # The render reads the shared b of kernel_shapes; this per-segment b stays 0.
            "uni_logbeta_nn": torch.zeros(count, 1, device=device),
        }
        for attribute, value in start_values.items():
            parameter = getattr(self, attribute)
            setattr(self, attribute, nn.Parameter(
                torch.cat([parameter.data, value]),
                requires_grad=parameter.requires_grad))

    # Append the children of the guides at the start points [C, 3] as the start strands.
    @torch.no_grad()
    def _append_guide_children_start(self, guides_path, start_points: torch.Tensor) -> None:
        device = self.active_mask.device
        guides, offsets = load_guide_strands(guides_path)
        hierarchy = guide_child_hierarchy(guides, offsets, start_points)
        constant = hierarchy["constant"].to(device=device, dtype=torch.float32)
        matrix = hierarchy["map"].to(dtype=torch.float32).to(device).to_sparse_csr()
        children = constant + matrix @ guides.to(device=device, dtype=torch.float32)
        self._append_polyline_strands(children, hierarchy["offsets"])

    # Indices of the strand segments and copies of their gradients and of the strand vertex gradient.
    def strand_gradients(self):
        segments = torch.nonzero(self.segment_strand >= 0, as_tuple=True)[0]
        saved = {}
        for attribute in self._OPTNAME_TO_ATTR.values():
            parameter = getattr(self, attribute, None)
            if isinstance(parameter, nn.Parameter) and parameter.grad is not None:
                saved[attribute] = parameter.grad[segments].clone()
        for attribute in self._STRAND_LOGITS:
            logit = getattr(self, attribute)
            if logit.grad is not None:
                saved[attribute] = logit.grad.clone()
        vertex = None
        if self.strand_vertices.grad is not None:
            vertex = self.strand_vertices.grad.clone()
        return segments, saved, vertex

    # Put back the gradients of strand_gradients; a gradient with no copy becomes zero.
    def restore_strand_gradients(self, segments: torch.Tensor, saved: dict, vertex) -> None:
        for attribute in self._OPTNAME_TO_ATTR.values():
            parameter = getattr(self, attribute, None)
            if not isinstance(parameter, nn.Parameter) or parameter.grad is None:
                continue
            if attribute in saved:
                parameter.grad[segments] = saved[attribute]
            else:
                parameter.grad[segments] = 0.0
        for attribute in self._STRAND_LOGITS:
            logit = getattr(self, attribute)
            if logit.grad is not None:
                if attribute in saved:
                    logit.grad = saved[attribute]
                else:
                    logit.grad.zero_()
        self.strand_vertices.grad = vertex

    # Update the EMA of the strand vertex gradient: columns 0-2 the signed gradient, column 3 its norm.
    @torch.no_grad()
    def update_strand_vertex_ema(self) -> None:
        gradient = self.strand_vertices.grad
        if gradient is None:
            return
        ema = self.strand_vertex_ema
        ema[:, 0:3].mul_(STRAND_EMA_DECAY).add_(
            gradient, alpha=1.0 - STRAND_EMA_DECAY)
        ema[:, 3].mul_(STRAND_EMA_DECAY).add_(
            gradient.norm(dim=-1), alpha=1.0 - STRAND_EMA_DECAY)

    # Zero the gradients of the per-segment opacity, scales and Beta shape b of the strand segments and of the start points.
    @torch.no_grad()
    def zero_frozen_strand_gradients(self) -> None:
        strand_segments = torch.nonzero(
            self.segment_strand >= 0, as_tuple=True)[0]
        for parameter in (self.opacity_nn, self.uni_logscale_nn, self.uni_logbeta_nn):
            if parameter.grad is not None:
                parameter.grad[strand_segments] = 0.0
        gradient = self.strand_vertices.grad
        if gradient is not None:
            gradient[self.vertex_frozen] = 0.0

    # Background masks of the training images (mean |GT - background| below the threshold), with their projections.
    def _hull_background_masks(self):
        cached = getattr(self, "_hull_masks", None)
        if cached is not None:
            return cached
        with torch.no_grad():
            background = torch.sigmoid(self.bg_color).detach().view(3, 1, 1)
            masks, projections, sizes = [], [], []
            for entry in self.training_data:
                image = entry["image"].to(background.device)
                masks.append((image - background).abs().mean(dim=0) < STRAND_HULL_BG_THRESH)
                projections.append(entry["proj_matrix"].to(background.device))
                sizes.append((int(entry["img_height"]), int(entry["img_width"])))
        self._hull_masks = (masks, projections, sizes)
        return self._hull_masks

    # Number of training views that see each point [T, 3] on background; a point outside the image counts.
    @torch.no_grad()
    def _hull_background_view_counts(self, points: torch.Tensor) -> torch.Tensor:
        masks, projections, sizes = self._hull_background_masks()
        count = points.shape[0]
        homogeneous = torch.cat([points, points.new_ones(count, 1)], dim=1)
        counts = torch.zeros(count, dtype=torch.int32, device=points.device)
        for mask, projection, (height, width) in zip(masks, projections, sizes):
            clip = homogeneous @ projection
            w = clip[:, 3].clamp_min(1e-8)
            pixel_x = (((clip[:, 0] / w + 1.0) * width - 1.0) * 0.5).round().long()
            pixel_y = (((clip[:, 1] / w + 1.0) * height - 1.0) * 0.5).round().long()
            front = clip[:, 3] > 1e-6
            inside = (front & (pixel_x >= 0) & (pixel_x < width)
                      & (pixel_y >= 0) & (pixel_y < height))
            hit = torch.zeros(count, dtype=torch.bool, device=points.device)
            hit[inside] = mask[pixel_y[inside], pixel_x[inside]]
            hit |= front & ~inside
            counts += hit.int()
        return counts

    # Append strand vertices with zero Adam moments and zero EMA; a new vertex is not frozen.
    def _append_strand_vertices(self, optimizer, points: torch.Tensor) -> None:
        count = int(points.shape[0])
        if count == 0:
            return
        old = self.strand_vertices
        new_parameter = nn.Parameter(
            torch.cat([old.data, points]), requires_grad=old.requires_grad)
        self._append_to_optimizer(
            optimizer, {"strand_vertices": (new_parameter, count)})
        self.strand_vertices = new_parameter
        self.vertex_frozen = torch.cat(
            [self.vertex_frozen, self.vertex_frozen.new_zeros(count)])
        self.strand_vertex_ema = torch.cat(
            [self.strand_vertex_ema, self.strand_vertex_ema.new_zeros(count, 4)])

    # Append one strand segment per parent: it copies the Parameters and Adam moments of its parent.
    def _append_strand_segments(
            self, optimizer, parents: torch.Tensor, vertex_ids: torch.Tensor,
            strand: torch.Tensor, prev: torch.Tensor, next_: torch.Tensor) -> None:
        count = int(parents.numel())
        if count == 0:
            return
        old_count = self.num_segments
        updates = {}
        for optimizer_name, attribute, parameter in \
                self._segment_parameters(old_count):
            new_parameter = nn.Parameter(
                torch.cat([parameter.data, parameter.data[parents]], dim=0),
                requires_grad=parameter.requires_grad)
            setattr(self, attribute, new_parameter)
            updates[optimizer_name] = new_parameter
        new_segments = torch.arange(
            old_count, old_count + count, device=parents.device)
        self.opacity_nn.data[new_segments] = STRAND_OPACITY_LOGIT
        self.uni_logscale_nn.data[new_segments] = STRAND_LOG_SCALE
        for group in optimizer.param_groups:
            new_parameter = updates.get(group["name"])
            if new_parameter is None:
                continue
            old = group["params"][0]
            state = optimizer.state.pop(old, None)
            if state is not None:
                for key, value in list(state.items()):
                    if (torch.is_tensor(value) and value.ndim > 0
                            and value.shape[0] == old.shape[0]):
                        state[key] = torch.cat([value, value[parents]], dim=0)
                optimizer.state[new_parameter] = state
            group["params"][0] = new_parameter
        self._append_segment_strand_entries(vertex_ids, strand, prev, next_)
        self.active_mask = torch.cat([
            self.active_mask,
            torch.ones(count, dtype=torch.bool, device=self.active_mask.device)])
        self._append_open_ends(count)
        nu_hat = getattr(self, "aa3d_nu_hat", None)
        if nu_hat is not None:
            self.register_buffer(
                "aa3d_nu_hat", torch.cat([nu_hat, nu_hat.new_zeros(count)]))
        self.num_segments = old_count + count

    # Growth event of the strands: midpoint splits, tip retraction and tip extension.
    @torch.no_grad()
    def strand_topology_event(self, optimizer, iteration: int, head_projection: bool,
                              distance_counts, distance_views: int) -> None:
        device = self.active_mask.device
        positions = self.strand_vertices.detach()
        vertex_ids = self.segment_vertex_ids
        strand_of = self.segment_strand
        strand_count = int(self.strand_start_point_vertex.shape[0])
        active_segments = torch.nonzero(
            (strand_of >= 0) & self.active_mask, as_tuple=True)[0]
        tangent = (positions[vertex_ids[active_segments, 1]]
                   - positions[vertex_ids[active_segments, 0]])
        length = tangent.norm(dim=-1)

        # 1. Splits: a long segment whose two lateral EMA gradients are large and opposite.
        direction = tangent / length.clamp_min(1e-8).unsqueeze(-1)
        ema_a = self.strand_vertex_ema[vertex_ids[active_segments, 0], 0:3]
        ema_b = self.strand_vertex_ema[vertex_ids[active_segments, 1], 0:3]
        lateral_a = ema_a - (ema_a * direction).sum(-1, keepdim=True) * direction
        lateral_b = ema_b - (ema_b * direction).sum(-1, keepdim=True) * direction
        norm_a = lateral_a.norm(dim=-1)
        norm_b = lateral_b.norm(dim=-1)
        cosine = ((lateral_a * lateral_b).sum(-1)
                  / (norm_a * norm_b).clamp_min(1e-12))
        splits = torch.zeros(self.num_segments, dtype=torch.bool, device=device)
        splits[active_segments] = (
            (cosine < STRAND_SPLIT_COS)
            & (norm_a > STRAND_SPLIT_GRAD_THRESH)
            & (norm_b > STRAND_SPLIT_GRAD_THRESH)
            & (length > 2.0 * STRAND_LENGTH_SCALE))

        # 2. Retraction: a tip on background in STRAND_HULL_RETRACT_VIEWS views; a tip segment that also splits halves.
        tips = self.strand_tip_segment.clone()
        active_count = torch.bincount(
            strand_of[active_segments], minlength=strand_count)
        arclength = torch.zeros(strand_count, device=device).index_add_(
            0, strand_of[active_segments], length)
        retract = (
            (active_count >= 2)
            & (self._hull_background_view_counts(positions[vertex_ids[tips, 1]])
               >= STRAND_HULL_RETRACT_VIEWS))
        halve = retract & splits[tips]
        bank = retract & ~halve
        splits[tips[halve]] = False
        if head_projection:
            # A halved tip segment whose midpoint the projection cannot place is banked whole.
            halving = torch.nonzero(halve, as_tuple=True)[0]
            halved_points, failed = self._head_projection_new_vertices(
                0.5 * (positions[vertex_ids[tips[halving], 0]]
                       + positions[vertex_ids[tips[halving], 1]]))
            halve[halving[failed]] = False
            bank = retract & ~halve
            halved_points = halved_points[~failed]

        # 3. Extension: a strand below STRAND_EXTEND_MAXLEN extends its tip segment unless the new tip is on background.
        extension_tips = torch.where(bank, self.segment_prev[tips], tips)
        tip_vertex = vertex_ids[extension_tips, 1]
        tip_direction = positions[tip_vertex] - positions[
            vertex_ids[extension_tips, 0]]
        tip_direction = tip_direction / tip_direction.norm(
            dim=-1, keepdim=True).clamp_min(1e-8)
        proposed = positions[tip_vertex] + STRAND_EXTEND_STEP * tip_direction
        extend = ((arclength < STRAND_EXTEND_MAXLEN) & ~halve
                  & (self._hull_background_view_counts(proposed)
                     < STRAND_HULL_CARVE_VIEWS))

        # New vertices: the midpoints of the halved tip segments, the split midpoints, then the new tips.
        halved = tips[halve]
        split_segments = torch.nonzero(splits, as_tuple=True)[0]
        split_points = 0.5 * (positions[vertex_ids[split_segments, 0]]
                              + positions[vertex_ids[split_segments, 1]])
        if head_projection:
            # A split or an extension whose new vertex the projection cannot place does not happen.
            split_points, failed = self._head_projection_new_vertices(split_points)
            split_segments = split_segments[~failed]
            split_points = split_points[~failed]
            proposing = torch.nonzero(extend, as_tuple=True)[0]
            tip_points, failed = self._head_projection_new_vertices(proposed[proposing])
            extend[proposing[failed]] = False
            proposed[proposing[~failed]] = tip_points[~failed]
        else:
            halved_points = 0.5 * (positions[vertex_ids[halved, 0]]
                                   + positions[vertex_ids[halved, 1]])
        # A new tip over non-hair pixels in front of the head in distance_views views does not extend.
        tested = torch.nonzero(extend, as_tuple=True)[0]
        extend[tested[distance_counts(proposed[tested]) >= distance_views]] = False
        extended = torch.nonzero(extend, as_tuple=True)[0]
        new_points = torch.cat([halved_points, split_points, proposed[extended]])
        new_vertex = int(positions.shape[0]) + torch.arange(
            new_points.shape[0], device=device)
        halved_vertex, split_vertex, extension_vertex = torch.split(
            new_vertex,
            [halved.numel(), split_segments.numel(), extended.numel()])
        self._append_strand_vertices(optimizer, new_points)

        # A retracted tip segment leaves the active set and the links; it keeps its strand and vertex ids.
        banked = tips[bank]
        previous = self.segment_prev[banked]
        self.active_mask[banked] = False
        self.segment_next[previous] = -1
        self.segment_prev[banked] = -1
        self.strand_tip_segment[bank] = previous
        self.segment_vertex_ids[halved, 1] = halved_vertex

        # A split segment (a, b) becomes (a, m), and the new segment (m, b) follows it.
        split_new = self.num_segments + torch.arange(
            split_segments.numel(), device=device)
        old_next = self.segment_next[split_segments].clone()
        far_vertex = self.segment_vertex_ids[split_segments, 1].clone()
        split_strand = self.segment_strand[split_segments].clone()
        self.segment_vertex_ids[split_segments, 1] = split_vertex
        self.segment_next[split_segments] = split_new
        has_next = old_next >= 0
        self.segment_prev[old_next[has_next]] = split_new[has_next]
        self.strand_tip_segment[split_strand[~has_next]] = split_new[~has_next]
        self._append_strand_segments(
            optimizer, split_segments,
            torch.stack((split_vertex, far_vertex), dim=1),
            split_strand, split_segments, old_next)

        # The extensions follow the tip segment of each strand.
        parents = self.strand_tip_segment[extended]
        extension_new = self.num_segments + torch.arange(
            extended.numel(), device=device)
        self.segment_next[parents] = extension_new
        self.strand_tip_segment[extended] = extension_new
        self._append_strand_segments(
            optimizer, parents,
            torch.stack((tip_vertex[extended], extension_vertex), dim=1),
            extended, parents, torch.full_like(parents, -1))

        self._strand_count = int((self.segment_strand >= 0).sum())
        self._mark_geometry_mutated()
        self.refresh_aa3d_nu_hat()
        banked_total = int(((self.segment_strand >= 0) & ~self.active_mask).sum())
        tqdm.write(
            f"  [strands @ {iteration}] retract {int(bank.sum())} halve {halved.numel()} "
            f"extend {extended.numel()} split {split_segments.numel()} | active strand segments "
            f"{self._strand_count - banked_total}")


# The learned width of all strand segments: one logit theta, a round kernel.
class StrandWidth:

    # Register the Parameter strand_width_theta [1] at THETA_START.
    def _start_strand_width_theta(self) -> None:
        self.strand_width_theta = nn.Parameter(torch.full(
            (1,), THETA_START, device=self.active_mask.device))

    # Kernel log-scales [n, 1, 3] of the render: log w on the three axes of a strand segment.
    def kernel_log_scales(self, segments=None) -> torch.Tensor:
        log_scales = super().kernel_log_scales(segments)
        if self._strand_count == 0:
            return log_scales
        strand = self.segment_strand if segments is None else self.segment_strand[segments]
        strand_segments = torch.nonzero(strand >= 0, as_tuple=True)[0]
        if strand_segments.numel() == 0:
            return log_scales
        log_width = torch.log(strand_kernel_width(self.strand_width_theta))
        values = log_width.expand(strand_segments.numel())
        return log_scales.index_put(
            (strand_segments,), values[:, None, None].expand(-1, *log_scales.shape[1:]))

    # Clamp strand_width_theta in place to [-THETA_CLAMP, THETA_CLAMP].
    @torch.no_grad()
    def clamp_strand_width_theta(self) -> None:
        self.strand_width_theta.clamp_(-THETA_CLAMP, THETA_CLAMP)


# The learned Beta shape b of all strand segments: one logit phi.
class StrandShape:

    # Register the Parameter strand_shape_phi [1] at SHAPE_LOGIT_START.
    def _start_strand_shape_phi(self) -> None:
        self.strand_shape_phi = nn.Parameter(torch.full(
            (1,), SHAPE_LOGIT_START, device=self.active_mask.device))

    # Kernel shapes b [n] of the render: the shared b at a strand segment.
    def kernel_shapes(self, segments=None) -> torch.Tensor:
        shapes = super().kernel_shapes(segments)
        if self._strand_count == 0:
            return shapes
        strand = self.segment_strand if segments is None else self.segment_strand[segments]
        strand_segments = torch.nonzero(strand >= 0, as_tuple=True)[0]
        if strand_segments.numel() == 0:
            return shapes
        shape = strand_kernel_shape(self.strand_shape_phi)
        return shapes.index_put((strand_segments,), shape.expand(strand_segments.numel()))

    # Clamp strand_shape_phi in place to [-THETA_CLAMP, THETA_CLAMP].
    @torch.no_grad()
    def clamp_strand_shape_phi(self) -> None:
        self.strand_shape_phi.clamp_(-THETA_CLAMP, THETA_CLAMP)
