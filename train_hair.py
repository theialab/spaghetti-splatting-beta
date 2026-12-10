import math

import numpy as np
import torch
import torch.nn.functional as F

from utils.loss_utils import ssim_map
from spaghetti.args import AA_3D_INTERVAL, FREEZE_ITERATION, LAMBDA_DSSIM, MCMC_START
from spaghetti.hair.args import HairArgs
from spaghetti.hair.head import load_obj
from spaghetti.hair.inputs import prepare_inputs
from spaghetti.hair.regularizers import direction_misalignment, squared_turning_angles, orientation_factor
from spaghetti.hair.scene import HairScene
from train import Trainer, parse_arguments, setup_paths

STRAND_TOPOLOGY_EVERY = 200          # iterations between two growth events of the strands
STRAND_TOPOLOGY_END_FRACTION = 0.8   # the growth events stop at this fraction of the iterations
LAMBDA_HEAD_COVERAGE = 0.1           # weight of the head-mask coverage loss of the head primitives
COVERAGE_EXCESS_WEIGHT = 0.5         # weight of the strand coverage outside the hair mask
HEAD_WARMUP = 1000                   # the head primitives train alone before this iteration
LAMBDA_ORIENTATION = 0.1             # weight of the orientation loss
ORIENTATION_COVERAGE_MIN = 1.0 / 255.0  # a pixel of the orientation loss needs at least this strand coverage
ORIENTATION_COHERENCE_MIN = 0.1      # a pixel of the orientation loss needs at least this coherence
HEAD_DENSIFY_FROM = 500              # the densification of the head primitives starts after this iteration
HEAD_DENSIFY_UNTIL = 15_000          # the densification of the head primitives stops before this iteration
HEAD_DENSIFY_EVERY = 100             # iterations between two densification steps
HEAD_SIZE_LIMIT_FROM = 3_000         # the world-size prune acts after this iteration
HAIR_MASK_THRESHOLD = 0.05           # a pixel is hair when the 3 x 3 maximum of the hair mask is at least this value
GROWTH_DISTANCE_VIEWS = 3            # a new tip over non-hair pixels in front of the head in this many views does not extend


# Return true at a growth event of the strands.
def strand_topology_due(args: HairArgs, iteration: int) -> bool:
    return (0 < iteration < int(STRAND_TOPOLOGY_END_FRACTION * args.iterations)
            and iteration % STRAND_TOPOLOGY_EVERY == 0)


# Return true at a densification step of the head primitives (the rule of 3DGS).
def head_densification_due(iteration: int) -> bool:
    return (HEAD_DENSIFY_FROM < iteration < HEAD_DENSIFY_UNTIL
            and iteration % HEAD_DENSIFY_EVERY == 0)


# Return true at a 3D filter refresh: every AA_3D_INTERVAL iterations after MCMC_START, except at mcmc_end and at the end.
def filter_refresh_due(args: HairArgs, iteration: int) -> bool:
    mcmc_end = int(args.mcmc_end)
    return (float(args.aa_3d_px) > 0.0 and iteration % AA_3D_INTERVAL == 0
            and (MCMC_START < iteration < mcmc_end
                 or mcmc_end < iteration < int(args.iterations) - AA_3D_INTERVAL))


# Hair-mask coverage loss of the strand coverage C: weight mean(relu(M - C) + 0.5 relu(C - M)).
def coverage_loss(coverage: torch.Tensor, hair: torch.Tensor, weight: float) -> torch.Tensor:
    return weight * (
        F.relu(hair - coverage) + COVERAGE_EXCESS_WEIGHT * F.relu(coverage - hair)).mean()


# Return true at an update of the direction field: each growth event from HEAD_WARMUP + 200 to the freeze.
def direction_field_due(iteration: int) -> bool:
    return (HEAD_WARMUP + STRAND_TOPOLOGY_EVERY <= iteration < FREEZE_ITERATION - 1
            and iteration % STRAND_TOPOLOGY_EVERY == 0)


# Learning rate of a strand logit: rate from HEAD_WARMUP to the geometry freeze, else 0.
def strand_logit_learning_rate(rate: float, args: HairArgs, iteration: int) -> float:
    freeze = int(args.geo_freeze_start)
    if freeze > 0 and iteration >= freeze:
        return 0.0
    return rate if HEAD_WARMUP <= iteration < FREEZE_ITERATION else 0.0


# Set the learning rates of the Adam groups of the strand width logit (lr_strand_width) and shape logit (lr_strand_shape).
def update_strand_logit_learning_rates(optimizer, args: HairArgs, iteration: int) -> None:
    rates = {"strand_width": args.lr_strand_width, "strand_shape": args.lr_strand_shape}
    for group in optimizer.param_groups:
        rate = rates.get(group.get("name"))
        if rate is not None:
            group["lr"] = strand_logit_learning_rate(rate, args, iteration)


# Predicted Gabor angle (units of pi) and valid pixels of a direction image C [3, H, W], at the size of the maps.
def direction_angles(direction: torch.Tensor, size) -> tuple[torch.Tensor, torch.Tensor]:
    factor = orientation_factor(direction.shape[-2:], size)
    moments = F.avg_pool2d(direction[None], factor)[0]
    c0, c1, c2 = moments[0], moments[1], moments[2]
    with torch.no_grad():
        coherence = torch.sqrt(c0 * c0 + c1 * c1) / c2.clamp_min(ORIENTATION_COVERAGE_MIN)
        valid = (c2 >= ORIENTATION_COVERAGE_MIN) & (coherence >= ORIENTATION_COHERENCE_MIN)
    # At an invalid pixel atan2 reads (1, 0), so its gradient stays finite.
    theta_r = 0.5 * torch.atan2(torch.where(valid, c1, torch.zeros_like(c1)),
                                torch.where(valid, c0, torch.ones_like(c0)))
    return torch.remainder(0.5 - theta_r / math.pi, 1.0), valid


# Distance of two orientations modulo pi, in units of pi.
def angle_distance(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    difference = predicted - target
    return torch.minimum(difference.abs(), torch.minimum(
        (difference - 1.0).abs(), (difference + 1.0).abs()))


# Orientation loss of one view: LAMBDA_ORIENTATION pi sum(w M v delta) / sum(w M).
def orientation_loss(direction: torch.Tensor, angle: torch.Tensor,
                     weight: torch.Tensor, norm: float) -> torch.Tensor:
    predicted, valid = direction_angles(direction, angle.shape)
    delta = angle_distance(predicted, angle)
    return LAMBDA_ORIENTATION * math.pi * (weight * valid * delta).sum() / (
        norm if norm > 0.0 else 1.0)


# Turning angle loss: lambda_turning_angle / N_s times the sum of the squared turning angles.
def turning_angle_loss(scene) -> torch.Tensor:
    weight = scene.args.lambda_turning_angle / int(scene.strand_start_point_vertex.shape[0])
    return weight * squared_turning_angles(scene.strand_vertices, scene.strand_joints())


# Direction loss of nearby strands: lambda_direction / N_s times the misalignment with the field.
def direction_loss(scene) -> torch.Tensor:
    field = scene._direction_field
    weight = scene.args.lambda_direction / int(scene.strand_start_point_vertex.shape[0])
    return weight * direction_misalignment(
        scene.strand_vertices, scene.segment_vertex_ids[field["segments"]], field["e1"])


# Distance D [H, W] in pixels to the nearest hair pixel; a pixel is hair when the 3 x 3 maximum of the mask >= threshold.
def hair_distance_map(hair: torch.Tensor, threshold: float) -> torch.Tensor:
    from scipy.ndimage import distance_transform_edt
    coverage = hair.detach().float().cpu()
    nearby = F.max_pool2d(coverage[None, None], 3, stride=1, padding=1)[0, 0]
    outside = (nearby < threshold).numpy()
    return torch.from_numpy(distance_transform_edt(outside).astype(np.float32))


# Distance [H, W] from the camera centre to the first hit of the head mesh through each pixel centre; +inf at a miss.
def head_distance_map(rays, entry) -> torch.Tensor:
    import open3d as o3d
    height, width = int(entry["img_height"]), int(entry["img_width"])
    matrix = entry["proj_matrix"].detach().float().cpu()
    centre = entry["campos"].detach().float().cpu()
    ndc_y, ndc_x = torch.meshgrid(
        (2.0 * torch.arange(height, dtype=torch.float32) + 1.0) / height - 1.0,
        (2.0 * torch.arange(width, dtype=torch.float32) + 1.0) / width - 1.0, indexing="ij")
    # The ray direction is (a - n_x c) x (b - n_y c) of the columns a, b, c of the projection, with clip w > 0.
    first = matrix[:3, 0] - ndc_x.reshape(-1, 1) * matrix[:3, 3]
    second = matrix[:3, 1] - ndc_y.reshape(-1, 1) * matrix[:3, 3]
    direction = torch.linalg.cross(first, second, dim=-1)
    direction = direction * torch.sign(direction @ matrix[:3, 3])[:, None]
    direction = direction / direction.norm(dim=-1, keepdim=True)
    query = torch.cat((centre.expand_as(direction), direction), dim=1).numpy()
    hits = rays.cast_rays(o3d.core.Tensor(query))["t_hit"].numpy()
    return torch.from_numpy(hits.reshape(height, width).astype(np.float32))


# Maps (D, head distance) [H, W] of the training views on the CPU, by frame id.
def distance_maps(scene, args: HairArgs) -> dict:
    import open3d as o3d
    vertices, triangles = load_obj(args.head_mesh_file)
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(vertices.float().numpy()),
                       o3d.core.Tensor(triangles.numpy().astype(np.uint32)))
    return {entry["frame_id"]: (hair_distance_map(entry["mask_hair"], HAIR_MASK_THRESHOLD),
                                head_distance_map(rays, entry))
            for entry in scene.training_data}


# Vertices of the active strand segments without the start points.
def distance_vertex_ids(scene) -> torch.Tensor:
    segments = (scene.segment_strand >= 0) & scene.active_mask
    drawn = torch.zeros_like(scene.vertex_frozen)
    drawn[scene.segment_vertex_ids[segments].reshape(-1)] = True
    return torch.nonzero(drawn & ~scene.vertex_frozen, as_tuple=True)[0]


# front(x) D(pi(x)) [n] of the points: D read bilinearly at the projection; front is 1 in front of the head.
def hair_mask_distance(points: torch.Tensor, distance: torch.Tensor, head: torch.Tensor,
                       projection: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    height, width = distance.shape
    clip = torch.cat((points, points.new_ones(points.shape[0], 1)), dim=1) @ projection
    ahead = clip[:, 3] > 1e-6
    w = torch.where(ahead, clip[:, 3], torch.ones_like(clip[:, 3]))
    pixel_x = ((clip[:, 0] / w + 1.0) * width - 1.0) * 0.5
    pixel_y = ((clip[:, 1] / w + 1.0) * height - 1.0) * 0.5
    with torch.no_grad():
        nearest_x, nearest_y = pixel_x.round().long(), pixel_y.round().long()
        inside = (ahead & (nearest_x >= 0) & (nearest_x < width)
                  & (nearest_y >= 0) & (nearest_y < height))
        surface = head[nearest_y.clamp(0, height - 1), nearest_x.clamp(0, width - 1)]
        front = inside & ((points - centre).norm(dim=-1) <= surface)
    grid = torch.stack((2.0 * pixel_x / (width - 1) - 1.0,
                        2.0 * pixel_y / (height - 1) - 1.0), dim=-1)
    sampled = F.grid_sample(distance[None, None], grid[None, None], mode="bilinear",
                            padding_mode="border", align_corners=True)[0, 0, 0]
    return torch.where(front, sampled, torch.zeros_like(sampled))


# Number of training views [n] in which each point is in front of the head over a pixel with D > 0.
@torch.no_grad()
def distance_view_counts(points: torch.Tensor, maps: dict, entries) -> torch.Tensor:
    device = points.device
    values = points.to(torch.float32)
    homogeneous = torch.cat((values, values.new_ones(values.shape[0], 1)), dim=1)
    counts = torch.zeros(values.shape[0], dtype=torch.int32, device=device)
    for entry in entries:
        distance, head = (value.to(device) for value in maps[entry["frame_id"]])
        height, width = distance.shape
        clip = homogeneous @ entry["proj_matrix"].to(device=device, dtype=torch.float32)
        ahead = clip[:, 3] > 1e-6
        w = torch.where(ahead, clip[:, 3], torch.ones_like(clip[:, 3]))
        nearest_x = (((clip[:, 0] / w + 1.0) * width - 1.0) * 0.5).round().long()
        nearest_y = (((clip[:, 1] / w + 1.0) * height - 1.0) * 0.5).round().long()
        inside = (ahead & (nearest_x >= 0) & (nearest_x < width)
                  & (nearest_y >= 0) & (nearest_y < height))
        pixel_y, pixel_x = nearest_y.clamp(0, height - 1), nearest_x.clamp(0, width - 1)
        surface = head[pixel_y, pixel_x].to(torch.float32)
        centre = entry["campos"].to(device=device, dtype=torch.float32)
        front = inside & ((values - centre).norm(dim=-1) <= surface)
        counts += (front & (distance[pixel_y, pixel_x] > 0.0)).int()
    return counts


# Backward of one step: the head primitives keep the gradient of the non-hair image loss, the strands that of the hair image loss.
def routed_backward(shared, loss_nonhair, loss_hair, head_gradients, strand_gradients) -> None:
    shared.backward()
    if loss_hair is None:
        loss_nonhair.backward()
        return
    copy_strands, restore_strands = strand_gradients
    saved = copy_strands()
    loss_nonhair.backward(retain_graph=True)
    restore_strands(saved)
    copy_head, restore_head = head_gradients
    saved = copy_head()
    loss_hair.backward()
    restore_head(saved)


# One training step of the joint training of the head primitives and the strands.
class JointTraining:

    def __init__(self, scene, args: HairArgs):
        self.scene = scene
        self.orientation = bool(args.orientation_maps)
        self.turning_angle = args.turning_angle_loss == "on"
        self.direction = args.direction_loss == "on"
        self.lambda_distance = float(args.lambda_distance)
        self.lambda_coverage = float(args.lambda_coverage)
        self._distance_maps = distance_maps(scene, args)

    # Return true before HEAD_WARMUP, where the head primitives train alone.
    def warmup(self, iteration: int) -> bool:
        return iteration < HEAD_WARMUP

    # Render the colour and coverage passes, form the losses and run the routed backward; return the loss value.
    def step(self, entry, iteration: int) -> float:
        scene = self.scene
        warm = self.warmup(iteration)
        # The zero view-space offset of the head primitives records the NDC gradient of the densification.
        delta = None
        if iteration < HEAD_DENSIFY_UNTIL:
            delta = torch.zeros(scene.num_segments, 2, device=scene.seg_mid.device,
                                requires_grad=True)
        try:
            gt = entry["image"]
            scene._head_ndc_delta = delta
            image = scene.render(entry, head_only=warm)
            scene._head_ndc_delta = None
            visible = scene.last_render_visible_segments()
            coverage_image = scene.render_coverage(entry, head_only=warm)
            hair, head = entry["mask_hair"], entry["mask_head"]
            pixel = ((1.0 - LAMBDA_DSSIM) * (image - gt).abs()
                     + LAMBDA_DSSIM * (1.0 - ssim_map(
                         image.unsqueeze(0), gt.unsqueeze(0))[0]))
            loss_nonhair = ((1.0 - hair) * pixel).mean()
            loss_hair = (hair * pixel).mean()
            # Channel 0 of the coverage image (head primitives) against the head mask, outside the hair.
            shared = LAMBDA_HEAD_COVERAGE * ((1.0 - hair) * (coverage_image[0] - head).abs()).mean()
            if self.lambda_coverage > 0.0:
                shared = shared + coverage_loss(coverage_image[1], hair, self.lambda_coverage)
            loss_xyz, loss_scale = scene.head_regularization(visible)
            shared = shared + loss_xyz + loss_scale
            total = shared + loss_nonhair + (0.0 if warm else loss_hair)
            value = total.item()
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"joint loss became non-finite at iteration {iteration}: {value}")

            # The copy of the head primitives also holds the gradient of the zero offset, so it records the non-hair loss alone.
            def copy_head():
                saved_delta = None
                if delta is not None and delta.grad is not None:
                    saved_delta = delta.grad.clone()
                return scene.head_primitive_gradients(), saved_delta

            def restore_head(saved):
                scene.restore_head_primitive_gradients(*saved[0])
                if delta is not None:
                    delta.grad = saved[1]

            routed_backward(
                shared, loss_nonhair, None if warm else loss_hair,
                (copy_head, restore_head),
                (scene.strand_gradients, lambda saved: scene.restore_strand_gradients(*saved)))
        finally:
            scene._head_ndc_delta = None
        # The vertex EMA reads the gradient of the image losses before the regularizers.
        scene.update_strand_vertex_ema()
        value += self._regularizer_step(entry, iteration, warm, (copy_head, restore_head))
        if delta is not None:
            scene.accumulate_head_statistics(delta, visible)
        return value

    # Form the strand regularizers that are on and run their backward on the strands alone; return their value.
    def _regularizer_step(self, entry, iteration: int, warm: bool, head_gradients) -> float:
        if warm:
            return 0.0
        scene = self.scene
        loss = None
        if self.orientation:
            loss = orientation_loss(
                scene.render_direction(entry), entry["orient_angle"],
                entry["orient_weight"], entry["orient_norm"])
        if self.turning_angle:
            term = turning_angle_loss(scene)
            loss = term if loss is None else loss + term
        if (self.direction and scene._direction_field is not None
                and iteration < FREEZE_ITERATION):
            term = direction_loss(scene)
            loss = term if loss is None else loss + term
        if self.lambda_distance > 0.0:
            term = self._distance_loss(entry)
            loss = term if loss is None else loss + term
        if loss is None:
            return 0.0
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(
                f"strand regularizer loss became non-finite at iteration {iteration}: {value}")
        copy_head, restore_head = head_gradients
        saved = copy_head()
        loss.backward()
        restore_head(saved)
        return value

    # Distance loss of the strand vertices to the hair mask in the view of entry.
    def _distance_loss(self, entry) -> torch.Tensor:
        scene = self.scene
        positions = scene.strand_vertices
        device, dtype = positions.device, positions.dtype
        distance, head = (value.to(device=device, dtype=dtype)
                          for value in self._distance_maps[entry["frame_id"]])
        ids = distance_vertex_ids(scene)
        vertex_distance = hair_mask_distance(
            positions[ids], distance, head, entry["proj_matrix"].to(device=device, dtype=dtype),
            entry["campos"].to(device=device, dtype=dtype))
        return self.lambda_distance * vertex_distance.mean()

    # View count [n] of distance_view_counts for the new tips of a growth event.
    def distance_growth_counts(self, points: torch.Tensor) -> torch.Tensor:
        return distance_view_counts(points.detach().cpu(), self._distance_maps,
                                    self.scene.training_data).to(points.device)

    # Densify the head primitives at their schedule, after the backward and before the Adam step.
    def densify(self, optimizer, iteration: int) -> None:
        if head_densification_due(iteration):
            self.scene.head_densification_step(
                optimizer, iteration, size_limits=iteration > HEAD_SIZE_LIMIT_FROM)


# Trainer of a hair run: the head primitives and the strands in one joint training.
class JointTrainer(Trainer):

    scene_class = HairScene

    # Build the joint training; the hair loop has no MCMC densifier.
    def prepare(self) -> None:
        self.joint = JointTraining(self.scene, self.args)
        self.head_projection = self.args.head_projection == "on"

    # Run the joint step of one training view and the densification of the head primitives.
    def training_step(self, entry, iteration: int) -> float:
        update_strand_logit_learning_rates(self.optimizer, self.args, iteration)
        value = self.joint.step(entry, iteration)
        self.joint.densify(self.optimizer, iteration)
        return value

    # Refresh the 3D filter, take the Adam step with the strand rules and the clamp of b, then the growth event and the direction field.
    def optimizer_step(self, iteration: int) -> None:
        scene, args, optimizer = self.scene, self.args, self.optimizer
        if filter_refresh_due(args, iteration):
            scene.refresh_aa3d_nu_hat()
        # The projection out of the head acts from the first strand iteration to the freeze.
        projection = self.head_projection and HEAD_WARMUP <= iteration < FREEZE_ITERATION
        # As in 3DGS-MCMC, the last iteration takes no Adam step.
        if iteration < args.iterations:
            scene.zero_frozen_strand_gradients()
            before = None
            if projection:
                scene.remove_inward_strand_gradients()
                before = scene.strand_vertices.data.clone()
            optimizer.step()
            if projection:
                scene.head_projection_after_step(before)
            scene.clamp_strand_width_theta()
            scene.clamp_strand_shape_phi()
            scene.clamp_kernel_shape()
            optimizer.zero_grad(set_to_none=True)
        if strand_topology_due(args, iteration) and not self.joint.warmup(iteration):
            scene.strand_topology_event(
                optimizer, iteration, projection, self.joint.distance_growth_counts,
                GROWTH_DISTANCE_VIEWS)
        if self.joint.direction and direction_field_due(iteration):
            scene.update_direction_field()


if __name__ == "__main__":
    args = parse_arguments(HairArgs)
    prepare_inputs(args)
    JointTrainer(args, setup_paths(args)).run()
