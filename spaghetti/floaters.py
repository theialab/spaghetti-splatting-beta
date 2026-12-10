import torch

from spaghetti.args import (
    FLOATER_ALPHA_MAX, FLOATER_CHUNK, FLOATER_FRONT_SHARE, FLOATER_MAX_SAMPLES,
    FLOATER_MIN_SAMPLES, FLOATER_NEAR_CAMERA_BAND, FLOATER_NEAR_DEPTH,
    FLOATER_OPAQUE, FLOATER_PASS_OFFSETS, FLOATER_PRUNE_ALPHA_MAX,
    FLOATER_PRUNE_FRONT_SHARE, FLOATER_VIEWS, FREEZE_ITERATION, SpaghettiArgs,
)


# Peak alpha [num_segments] of each segment: 1 - exp(-rho_theta) of the opacity theta.
def peak_alpha(scene) -> torch.Tensor:
    return scene._lifecycle_alpha(torch.sigmoid(scene.opacity_nn.detach()[:, 0]))


# One sample per pixel along each projected segment: pixel [s, 2], depth [s], segment index [s].
def _line_samples(xy: torch.Tensor, depth: torch.Tensor):
    delta = xy[:, 1] - xy[:, 0]
    count = (delta.abs().amax(dim=-1).ceil().long() + 1).clamp(
        1, FLOATER_MAX_SAMPLES)
    segment = torch.repeat_interleave(
        torch.arange(count.numel(), device=xy.device), count)
    offset = torch.cumsum(count, dim=0) - count
    step = torch.arange(segment.numel(), device=xy.device) - offset[segment]
    t = step.float() / (count[segment] - 1).clamp_min(1).float()
    pixel = xy[segment, 0] + t[:, None] * delta[segment]
    sample_depth = depth[segment, 0] + t * (
        depth[segment, 1] - depth[segment, 0])
    return pixel.round().long(), sample_depth, segment


# Counts [num_segments] of opaque samples and of in-front samples (depth < (1 - band) x surface).
@torch.no_grad()
def free_space_counts(scene, band: float) -> tuple[torch.Tensor, torch.Tensor]:
    # Restore the loader order by name, so the views are evenly spaced over the capture.
    views = sorted(scene.training_data, key=lambda entry: str(entry["frame_id"]))
    views = views[::max(1, len(views) // FLOATER_VIEWS)][:FLOATER_VIEWS]

    active_segments = scene.active_mask.nonzero(as_tuple=True)[0]
    device = scene.opacity_nn.device
    opaque_count = torch.zeros(scene.active_mask.numel(), device=device)
    front_count = torch.zeros_like(opaque_count)
    endpoints = scene._verts(active_segments).float().reshape(-1, 3)
    points = torch.cat(
        (endpoints, endpoints.new_ones(endpoints.shape[0], 1)), dim=1)
    for entry in views:
        _color, aux = scene.render_full(entry)
        alpha = aux[1].float()
        surface_depth = aux[0].float() / alpha.clamp_min(1e-6)
        opaque = alpha > FLOATER_OPAQUE
        height, width = alpha.shape

        # The renderer multiplies [p, 1] from the left: clip = [p, 1] @ proj_matrix.
        depth = (points @ entry["view_matrix"])[:, 2].reshape(-1, 2)
        clip = points @ entry["proj_matrix"]
        ndc = clip[:, :2] / clip[:, 3:4].clamp_min(1e-9)
        px = (((ndc[:, 0] + 1.0) * width - 1.0) * 0.5).reshape(-1, 2)
        py = (((ndc[:, 1] + 1.0) * height - 1.0) * 0.5).reshape(-1, 2)
        # Keep segments in front of the camera with both endpoints within one image size.
        keep = ((depth > FLOATER_NEAR_DEPTH).all(dim=1)
                & ((px > -width) & (px < 2 * width)
                   & (py > -height) & (py < 2 * height)).all(dim=1))
        xy = torch.stack((px[keep], py[keep]), dim=-1)
        depth = depth[keep]
        kept_segments = active_segments[keep]

        for start in range(0, xy.shape[0], FLOATER_CHUNK):
            stop = start + FLOATER_CHUNK
            pixel, sample_depth, segment = _line_samples(
                xy[start:stop], depth[start:stop])
            inside = ((pixel[:, 0] >= 0) & (pixel[:, 0] < width)
                      & (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
            x, y = pixel[inside, 0], pixel[inside, 1]
            sample_depth = sample_depth[inside]
            segment = segment[inside] + start
            on_opaque = opaque[y, x]
            x, y = x[on_opaque], y[on_opaque]
            sample_depth = sample_depth[on_opaque]
            sample_segments = kept_segments[segment[on_opaque]]
            opaque_count.index_add_(0, sample_segments, torch.ones_like(sample_depth))
            in_front = sample_depth < (1.0 - band) * surface_depth[y, x]
            front_count.index_add_(0, sample_segments, in_front.float())
    return opaque_count, front_count


# Free-space test: >= FLOATER_MIN_SAMPLES opaque samples, and more than front_share in front.
def free_space_test(opaque_count: torch.Tensor, front_count: torch.Tensor,
                    front_share: float = FLOATER_FRONT_SHARE) -> torch.Tensor:
    share = front_count / opaque_count.clamp_min(1)
    return (opaque_count >= FLOATER_MIN_SAMPLES) & (share > front_share)


# Floater mask [num_segments]: the free-space test and a peak alpha below alpha_max.
@torch.no_grad()
def select_floaters(scene, band: float,
                    front_share: float = FLOATER_FRONT_SHARE,
                    alpha_max: float = FLOATER_ALPHA_MAX) -> torch.Tensor:
    opaque_count, front_count = free_space_counts(scene, band)
    return ((peak_alpha(scene) < alpha_max)
            & free_space_test(opaque_count, front_count, front_share))


# Largest distance of a camera centre [v, 3] from their mean.
def camera_extent(centres: torch.Tensor) -> float:
    return float((centres - centres.mean(dim=0)).norm(dim=1).max())


# Mask [n] of the midpoints [n, 3] within fraction x camera_extent of a camera centre.
def near_camera(midpoints: torch.Tensor, centres: torch.Tensor,
                fraction: float) -> torch.Tensor:
    radius = fraction * camera_extent(centres)
    near = torch.zeros(midpoints.shape[0], dtype=torch.bool,
                       device=midpoints.device)
    for centre in centres:
        near |= (midpoints - centre).norm(dim=1) < radius
    return near


def training_camera_centres(scene) -> torch.Tensor:
    device = scene.opacity_nn.device
    return torch.stack([
        torch.as_tensor(entry["campos"], dtype=torch.float32,
                        device=device).reshape(3)
        for entry in scene.training_data])


# Near-camera prune mask: active, free-space test at FLOATER_NEAR_CAMERA_BAND, near a camera.
@torch.no_grad()
def select_near_camera_floaters(scene, fraction: float) -> torch.Tensor:
    opaque_count, front_count = free_space_counts(
        scene, FLOATER_NEAR_CAMERA_BAND)
    midpoints = scene._verts().float().mean(dim=1)
    return (scene.active_mask
            & free_space_test(opaque_count, front_count)
            & near_camera(midpoints, training_camera_centres(scene),
                          fraction))


# Geometry freeze iteration: geo_freeze_start if above 0, else FREEZE_ITERATION.
def freeze_iteration(args: SpaghettiArgs) -> int:
    start = int(args.geo_freeze_start)
    return start if start > 0 else FREEZE_ITERATION


# Open every end of the selected segments [num_segments], then remove them from the active set.
def remove_from_active_set(scene, selected: torch.Tensor) -> None:
    scene._polyline_open_joints_of(torch.nonzero(selected, as_tuple=True)[0])
    scene.active_mask = scene.active_mask & ~selected
    scene._mark_geometry_mutated()


# Schedule and actions of the floater pass, the faint prune and the near-camera prune.
class FloaterRemoval:

    def __init__(self, args: SpaghettiArgs):
        self.band = float(args.floater_band)
        self.alpha_limit = float(args.freeze_prune_peak_alpha)
        self.camera_fraction = float(args.freeze_prune_near_camera)
        self.iterations = int(args.iterations)
        self.freeze_iteration = freeze_iteration(args)
        prune_iteration = int(args.prune_iteration)
        self.prune_iteration = (prune_iteration if prune_iteration > 0
                                else self.freeze_iteration)

        self.relocation_iterations = []
        if self.band > 0.0:
            mcmc_end = int(args.mcmc_end)
            self.relocation_iterations = [
                mcmc_end - offset for offset in FLOATER_PASS_OFFSETS
                if mcmc_end - offset > 0]

        prune_occurs = self.prune_iteration < self.iterations
        self.floater_prune_due = self.band > 0.0 and prune_occurs
        self.faint_prune_due = self.alpha_limit > 0.0 and prune_occurs
        self.near_camera_prune_due = (
            self.camera_fraction > 0.0 and prune_occurs)

    # Start-of-run log lines that give the iterations of the actions that are on.
    def schedule_lines(self) -> list[str]:
        lines = []
        late = (f"the geometry freeze iteration {self.freeze_iteration} "
                f"is not below iterations {self.iterations}")
        if self.band > 0.0:
            prune_text = (f"prune at {self.prune_iteration} (share > "
                          f"{FLOATER_PRUNE_FRONT_SHARE}, alpha < "
                          f"{FLOATER_PRUNE_ALPHA_MAX})"
                          if self.floater_prune_due
                          else f"no prune pass: {late}")
            lines.append(f"[floater] band {self.band}: relocate at "
                         f"{self.relocation_iterations} (share > "
                         f"{FLOATER_FRONT_SHARE}, alpha < "
                         f"{FLOATER_ALPHA_MAX}); {prune_text}")
        for value, label, due in (
                (self.alpha_limit, f"peak alpha < {self.alpha_limit}",
                 self.faint_prune_due),
                (self.camera_fraction,
                 f"near camera < {self.camera_fraction} x extent",
                 self.near_camera_prune_due)):
            if value <= 0.0:
                continue
            lines.append(f"[prune] {label} at {self.prune_iteration}"
                         if due else f"[prune] {label}: no prune: {late}")
        return lines

    # Run the actions of this iteration in order: faint prune, floater pass, near-camera prune.
    def apply(self, scene, densifier, iteration: int) -> list[str]:
        lines = []
        prune = iteration == self.prune_iteration
        if prune and self.faint_prune_due:
            lines.append(self._faint_prune(scene, iteration))
        if (iteration in self.relocation_iterations
                or (prune and self.floater_prune_due)):
            lines.append(self._floater_pass(scene, densifier, iteration))
        if prune and self.near_camera_prune_due:
            lines.append(self._near_camera_prune(scene, iteration))
        return lines

    # Relocate the floaters at an MCMC event, or prune them at the prune iteration.
    def _floater_pass(self, scene, densifier, iteration: int) -> str:
        if iteration != self.prune_iteration:
            selected = select_floaters(scene, self.band)
            action, limits = "relocate", ""
            densifier.mark_dead(selected)
        else:
            selected = select_floaters(
                scene, self.band, front_share=FLOATER_PRUNE_FRONT_SHARE,
                alpha_max=FLOATER_PRUNE_ALPHA_MAX)
            action = "prune"
            limits = (f"share > {FLOATER_PRUNE_FRONT_SHARE}  "
                      f"alpha < {FLOATER_PRUNE_ALPHA_MAX}  ")
            remove_from_active_set(scene, selected)
        return (f"[floater] iteration {iteration}  band {self.band}  "
                f"{limits}selected {int(selected.sum())}  action {action}  "
                f"active {int(scene.active_mask.sum())}")

    # Prune each active segment with a peak alpha below alpha_limit.
    def _faint_prune(self, scene, iteration: int) -> str:
        selected = scene.active_mask & (
            peak_alpha(scene) < self.alpha_limit)
        remove_from_active_set(scene, selected)
        return (f"[prune] iteration {iteration}  peak alpha < "
                f"{self.alpha_limit}  selected {int(selected.sum())}  "
                f"active {int(scene.active_mask.sum())}")

    # Prune the segments of select_near_camera_floaters at any peak alpha.
    def _near_camera_prune(self, scene, iteration: int) -> str:
        selected = select_near_camera_floaters(scene, self.camera_fraction)
        extent = camera_extent(training_camera_centres(scene))
        remove_from_active_set(scene, selected)
        return (f"[prune] iteration {iteration}  near camera < "
                f"{self.camera_fraction} x extent {extent:.3f}  "
                f"selected {int(selected.sum())}  "
                f"active {int(scene.active_mask.sum())}")
