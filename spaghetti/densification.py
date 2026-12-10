from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from spaghetti.args import (
    ADC_AXIAL_SPLIT_LAMBDA, DBS_REGULARIZATION_START, DENSITY_PEAK_ALPHA,
    MCMC_DEAD_ALPHA, MCMC_EVERY, MCMC_GROWTH_RATE, MCMC_SCALE_REG, MCMC_START,
    SpaghettiArgs,
)
from spaghetti.checkpoint import (
    half_length_to_softplus_latent,
    quaternion_frame_x_axis,
    softplus_latent_to_half_length,
)


# Return the 3DGS scales sigma [N, 3], the half-length, the axial scale sigma_axial and the largest scale.
def segment_scales(scene):
    sigma = (scene.uni_logscale_nn.data.reshape(-1, 3).exp()
             / math.sqrt(2.0))
    half_length = softplus_latent_to_half_length(
        scene.seg_half_length.data).reshape(-1)
    sigma_axial = torch.sqrt(
        half_length.square() / 3.0 + sigma[:, 0].square())
    size = torch.maximum(sigma_axial, sigma[:, 1:].amax(dim=1))
    return sigma, half_length, sigma_axial, size


# True where sigma_axial is the largest scale and lambda_3D >= ADC_AXIAL_SPLIT_LAMBDA.
def split_eligible(scene, segments: torch.Tensor) -> torch.Tensor:
    mode = getattr(getattr(scene, "args", None), "mcmc_midpoint_split", "on")
    if mode == "off":
        return torch.zeros(len(segments), dtype=torch.bool, device=segments.device)
    sigma, half_length, sigma_axial, _ = segment_scales(scene)
    sigma = sigma[segments]
    lambda_3d = math.sqrt(2.0) * half_length[segments] / sigma[:, 0]
    return ((sigma_axial[segments] >= sigma[:, 1:].amax(dim=1))
            & (lambda_3d >= ADC_AXIAL_SPLIT_LAMBDA))


# Values [2 n, ...] of the two halves of each segment: all first halves, then all second halves.
def midpoint_split(scene, segments: torch.Tensor) -> dict:
    halves = {
        name: parameter.data[segments].repeat(
            2, *([1] * (parameter.ndim - 1)))
        for name, _attribute, parameter
        in scene._segment_parameters(scene.num_segments)
    }
    _, half_length, _, _ = segment_scales(scene)
    half_length = half_length[segments]
    offset = ((0.5 * half_length)[:, None]
              * quaternion_frame_x_axis(scene.quat_nn.data[segments, 0]))
    halves["seg_mid"] = (
        scene.seg_mid.data[segments][None]
        + torch.stack((-offset, offset))).reshape(-1, 3)
    halves["seg_half_length"] = half_length_to_softplus_latent(
        (0.5 * half_length)[:, None]).repeat(2, 1)
    return halves


# MCMC events with the copy rule, noise and penalty window of Deformable Beta Splatting (DBS).
class MCMCDensifier:

    def __init__(self, scene, args: SpaghettiArgs):
        self.scene = scene
        self.args = args

    def due(self, iteration: int) -> bool:
        return (MCMC_START < iteration < int(self.args.mcmc_end)
                and iteration % MCMC_EVERY == 0)

    def end_iteration(self) -> int:
        return int(self.args.mcmc_end)

    # Mean 3DGS-MCMC opacity and scale penalties for DBS_REGULARIZATION_START < iteration < mcmc_end.
    def regularization(self, iteration: int) -> torch.Tensor:
        scene = self.scene
        if not (DBS_REGULARIZATION_START < iteration
                < int(self.args.mcmc_end)):
            return scene.opacity_nn.new_zeros(())
        theta = torch.sigmoid(scene.opacity_nn[:, 0])
        alpha = scene._lifecycle_alpha(theta)
        official_scale = scene.uni_logscale_nn.exp() / math.sqrt(2.0)
        return (
            float(self.args.mcmc_opacity_reg) * torch.abs(alpha).mean()
            + MCMC_SCALE_REG * torch.abs(official_scale).mean())

    # Clamp the Beta shape b after each Adam step.
    def after_optimizer_step(self) -> None:
        self.scene.clamp_kernel_shape()

    # Give the segments the lifecycle alpha MCMC_DEAD_ALPHA / 2; the next event relocates them.
    @torch.no_grad()
    def mark_dead(self, segments: torch.Tensor) -> None:
        theta = 0.5 * MCMC_DEAD_ALPHA / DENSITY_PEAK_ALPHA
        self.scene.opacity_nn.data[segments] = math.log(theta / (1.0 - theta))

    # DBS copy rule alpha' = 1 - (1 - alpha)^(1/N): the copies keep the optical depth; scales stay.
    def _relocated_opacity_and_scale(
            self, source: torch.Tensor,
            multiplicity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scene = self.scene
        theta = torch.sigmoid(scene.opacity_nn.data[source, 0])
        alpha = scene._lifecycle_alpha(theta)
        copies = (multiplicity[source] + 1).to(dtype=alpha.dtype)
        alpha_new = 1.0 - torch.pow(1.0 - alpha, 1.0 / copies)
        alpha_new = alpha_new.clamp(
            min=MCMC_DEAD_ALPHA,
            max=1.0 - torch.finfo(torch.float32).eps)
        theta_new = alpha_new / DENSITY_PEAK_ALPHA
        return (torch.logit(theta_new).unsqueeze(-1),
                scene.uni_logscale_nn.data[source].clone())

    # Sample count sources with replacement, in proportion to probabilities.
    @staticmethod
    def _sample_sources(
            probabilities: torch.Tensor, count: int,
            segments: Optional[torch.Tensor] = None) -> torch.Tensor:
        normalized = probabilities / (
            probabilities.sum() + torch.finfo(torch.float32).eps)
        sampled = torch.multinomial(
            normalized, count, replacement=True)
        return segments[sampled] if segments is not None else sampled

    # Mask [n] of the samples that split: the first sample of an eligible source not yet split.
    def _split_samples(
            self, source: torch.Tensor, split: torch.Tensor) -> torch.Tensor:
        order = torch.arange(source.numel(), device=source.device)
        # first [N] holds the first sample of each segment, n for no sample.
        first = torch.full(
            (self.scene.num_segments,), source.numel(), dtype=order.dtype,
            device=order.device
        ).scatter_reduce(0, source, order, reduce="amin")
        return ((first[source] == order)
                & split_eligible(self.scene, source) & ~split[source])

    # Split or copy the source of each sample; return the values of the target segments.
    def _apply_samples(
            self, source: torch.Tensor, split: torch.Tensor) -> dict:
        scene = self.scene
        count = scene.num_segments
        splitting = self._split_samples(source, split)
        split_segments = source[splitting]
        halves = midpoint_split(scene, split_segments)
        splits = int(split_segments.numel())
        for name, _attribute, parameter in scene._segment_parameters(count):
            parameter.data[split_segments] = halves[name][:splits]
        split[split_segments] = True

        copy_source = source[~splitting]
        multiplicity = torch.bincount(copy_source, minlength=count)
        opacity_new, logscale_new = self._relocated_opacity_and_scale(
            copy_source, multiplicity)
        targets = {}
        for name, _attribute, parameter in scene._segment_parameters(count):
            values = parameter.data[source].clone()
            values[splitting] = halves[name][splits:]
            if name == "opacity":
                values[~splitting] = opacity_new
            elif name == "uni_scale":
                values[~splitting] = logscale_new
            targets[name] = values
        scene.opacity_nn.data[copy_source] = opacity_new
        scene.uni_logscale_nn.data[copy_source] = logscale_new
        return targets

    # One MCMC event: relocate the dead segments, grow the population, then add the position noise.
    @torch.no_grad()
    def step(self, optimizer, iteration: int) -> None:
        scene = self.scene
        old_count = scene.num_segments
        alpha_floor = MCMC_DEAD_ALPHA
        reset_parts = []
        relocated = False
        # The segments that split in this event.
        split = torch.zeros(
            old_count, dtype=torch.bool, device=scene.opacity_nn.device)
        growth_copy = getattr(self.args, "mcmc_growth_copy", "on")

        alpha = scene._lifecycle_alpha(
            torch.sigmoid(scene.opacity_nn.data[:, 0]))
        dead = alpha <= alpha_floor
        alive = alpha > alpha_floor
        dead_segments = torch.nonzero(dead, as_tuple=True)[0]
        alive_segments = torch.nonzero(alive, as_tuple=True)[0]
        if dead_segments.numel() > 0 and alive_segments.numel() > 0:
            source = self._sample_sources(
                alpha[alive_segments], int(dead_segments.numel()), alive_segments)

            # A relocated segment starts with two open ends.
            scene._polyline_open_joints_of(dead_segments)
            targets = self._apply_samples(source, split)
            for optimizer_name, _attribute, parameter in \
                    scene._segment_parameters(old_count):
                parameter.data[dead_segments] = targets[optimizer_name]
            # An indexed in-place write, so the selection cache sees it.
            scene.active_mask[dead_segments] = True
            reset_parts.append(torch.unique(source))
            relocated = True

        cap = int(getattr(self.args, "mcmc_cap_max", 1_500_000))
        target_count = min(cap, int(MCMC_GROWTH_RATE * old_count))
        add_count = max(0, target_count - old_count)
        if add_count > 0:
            alpha = scene._lifecycle_alpha(
                torch.sigmoid(scene.opacity_nn.data[:, 0]))
            source = self._sample_sources(alpha, add_count)
            if growth_copy == "off":
                # Only the splitting samples fill a growth target; the other samples add no segment.
                source = source[self._split_samples(source, split)]
                add_count = int(source.numel())
        if add_count > 0:
            targets = self._apply_samples(source, split)

            optimizer_updates = {}
            for optimizer_name, attribute, parameter in list(
                    scene._segment_parameters(old_count)):
                new_parameter = nn.Parameter(
                    torch.cat([parameter.data, targets[optimizer_name]],
                              dim=0),
                    requires_grad=parameter.requires_grad)
                setattr(scene, attribute, new_parameter)
                optimizer_updates[optimizer_name] = (
                    new_parameter, add_count)
            scene._append_to_optimizer(optimizer, optimizer_updates)

            scene.active_mask = torch.cat([
                scene.active_mask,
                torch.ones(add_count, dtype=torch.bool,
                           device=scene.active_mask.device),
            ])
            # An appended segment starts with two open ends.
            scene._append_open_ends(add_count)
            scene.num_segments = old_count + add_count
            reset_parts.append(torch.unique(source))

        if relocated and add_count == 0:
            # As in 3DGS-MCMC, rebind every Parameter after a relocation; this drops the gradients.
            scene._rebind_optimizer_parameters(optimizer, old_count)

        if reset_parts:
            reset_segments = torch.unique(torch.cat(reset_parts))
            scene._reset_segment_moments(optimizer, reset_segments)
        self.position_noise(iteration)

    # DBS noise weight (1 - alpha)^100, [N, 1].
    @staticmethod
    def _noise_weight(opacity_complement: torch.Tensor) -> torch.Tensor:
        return torch.pow(opacity_complement, 100)

    # Add the DBS position noise Sigma eps to the midpoints; return True when it adds noise.
    @torch.no_grad()
    def position_noise(self, iteration: int) -> bool:
        # No position noise from mcmc_end on.
        if iteration >= int(self.args.mcmc_end):
            return False
        scene = self.scene
        position_lr = scene._mcmc_reference_position_lr(iteration)

        theta = torch.sigmoid(scene.opacity_nn.data[:, 0])
        # The noise weight reads the lifecycle alpha, not theta.
        alpha = scene._lifecycle_alpha(theta).reshape(-1, 1)  # [N, 1]
        opacity_complement = 1 - alpha
        noise_weight = self._noise_weight(opacity_complement)

        count = scene.num_segments
        position = scene.seg_mid.data
        # As in 3DGS-MCMC, normalize the quaternion twice (get_rotation, then build_rotation).
        rotation_input = torch.nn.functional.normalize(
            scene.quat_nn.data.reshape(count, 4), dim=-1)
        rotation_norm = torch.sqrt(
            rotation_input[:, 0] * rotation_input[:, 0]
            + rotation_input[:, 1] * rotation_input[:, 1]
            + rotation_input[:, 2] * rotation_input[:, 2]
            + rotation_input[:, 3] * rotation_input[:, 3])
        quaternion = rotation_input / rotation_norm[:, None]
        qw = quaternion[:, 0]
        qx = quaternion[:, 1]
        qy = quaternion[:, 2]
        qz = quaternion[:, 3]
        rotation = torch.zeros(
            (count, 3, 3), dtype=torch.float,
            device=position.device)
        rotation[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz)
        rotation[:, 0, 1] = 2 * (qx * qy - qw * qz)
        rotation[:, 0, 2] = 2 * (qx * qz + qw * qy)
        rotation[:, 1, 0] = 2 * (qx * qy + qw * qz)
        rotation[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz)
        rotation[:, 1, 2] = 2 * (qy * qz - qw * qx)
        rotation[:, 2, 0] = 2 * (qx * qz - qw * qy)
        rotation[:, 2, 1] = 2 * (qy * qz + qw * qx)
        rotation[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)

        official_scale = (
            scene.uni_logscale_nn.data.reshape(count, 3).exp()
            / math.sqrt(2.0))
        scaling_rotation = torch.zeros(
            (count, 3, 3), dtype=torch.float,
            device=position.device)
        scaling_rotation[:, 0, 0] = official_scale[:, 0]
        scaling_rotation[:, 1, 1] = official_scale[:, 1]
        scaling_rotation[:, 2, 2] = official_scale[:, 2]
        scaling_rotation = rotation @ scaling_rotation
        covariance = scaling_rotation @ scaling_rotation.transpose(1, 2)

        noise = (
            torch.randn_like(position)
            * noise_weight
            * float(self.args.dbs_noise_scale)
            * position_lr)
        noise = torch.bmm(
            covariance, noise.unsqueeze(-1)).squeeze(-1)
        scene.seg_mid.data.add_(noise)
        return True
