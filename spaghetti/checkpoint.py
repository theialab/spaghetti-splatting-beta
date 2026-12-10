from __future__ import annotations

import torch
import torch.nn.functional as F


# Return the midpoints, unit directions and half-lengths of the [N, 2, 3] endpoint pairs.
def point_limit_to_midpoint_direction_length(
        control_points: torch.Tensor,
        initial_half_length: torch.Tensor,
        direction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    midpoint = control_points.mean(dim=1)
    direction = F.normalize(direction.to(
        device=midpoint.device, dtype=midpoint.dtype), dim=-1)
    half_length = torch.as_tensor(
        initial_half_length, device=midpoint.device, dtype=midpoint.dtype)
    half_length = half_length.clone()
    return midpoint.contiguous(), direction.contiguous(), half_length.contiguous()


def softplus_latent_to_half_length(latent: torch.Tensor) -> torch.Tensor:
    return F.softplus(latent)


def half_length_to_softplus_latent(
        half_length: torch.Tensor) -> torch.Tensor:
    positive = half_length.clamp_min(1e-12)
    return positive + torch.log(-torch.expm1(-positive))


def quaternion_frame_x_axis(quaternion: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quaternion, dim=-1, eps=1e-12)
    qw, qx, qy, qz = q.unbind(dim=-1)
    return torch.stack((
        1 - 2 * (qy * qy + qz * qz),
        2 * (qx * qy + qw * qz),
        2 * (qx * qz - qw * qy),
    ), dim=-1).contiguous()


# Return the Hamilton product of (w, x, y, z) quaternions.
def _quaternion_multiply(
        left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack((
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ), dim=-1)


# Move the largest scale to local X without a change of the covariance.
def canonicalize_quaternion_scale_tangent_axis(
        quaternion: torch.Tensor,
        log_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    quaternion_norm = quaternion.norm(dim=-1, keepdim=True)
    normalized = quaternion / quaternion_norm

    # Entry k is the quaternion of a proper cyclic rotation with first column e_k; it moves local axis k to local X.
    frame_permutations = normalized.new_tensor((
        (1.0, 0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5, 0.5),
        (0.5, -0.5, -0.5, -0.5),
    ))
    scale_permutations = torch.tensor(
        ((0, 1, 2), (1, 2, 0), (2, 0, 1)),
        device=log_scales.device,
    )
    principal_axis = log_scales.argmax(dim=-1)
    right = frame_permutations[principal_axis]
    canonical_quaternion = _quaternion_multiply(normalized, right)
    gather_index = scale_permutations[principal_axis]
    canonical_log_scales = log_scales.gather(-1, gather_index)
    return (canonical_quaternion.contiguous(),
            canonical_log_scales.contiguous())


# Return Haar-uniform unit quaternions from a local CPU generator with seed, not the global RNG.
def seeded_haar_quaternions_like(
        reference: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    sample = torch.randn(
        reference.shape,
        dtype=reference.dtype,
        device="cpu",
        generator=generator,
    ).to(device=reference.device)
    norm = sample.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(sample)
    fallback[..., 0] = 1.0
    sample = torch.where(norm > 0.0, sample, fallback)
    return F.normalize(sample, dim=-1, eps=1e-12).contiguous()


# Give each segment with three equal scales a seeded random frame, then canonicalize all segments.
def initialize_shared_rotation_frame(
        quaternion: torch.Tensor,
        log_scales: torch.Tensor,
        seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    spherical = (log_scales == log_scales[..., :1]).all(
        dim=-1, keepdim=True)
    haar = seeded_haar_quaternions_like(quaternion, seed)
    initialized = torch.where(spherical, haar, quaternion)
    return canonicalize_quaternion_scale_tangent_axis(
        initialized, log_scales)


# Set args for a blank scene that the checkpoint load resizes: one point and no COLMAP data.
def configure_checkpoint_bootstrap(args):
    args._checkpoint_bootstrap = True
    args.colmap_dir = None
    # One point avoids a random or KNN start with up to two million points.
    args.num_primitives = 1


# Resize the parameters and buffers of a blank scene to model_state, before the optimizer build.
def resize_scene_for_checkpoint(scene, model_state):
    own_params = dict(scene.named_parameters())
    own_buffers = dict(scene.named_buffers())
    for name, value in model_state.items():
        if name in own_params and own_params[name].shape != value.shape:
            old = own_params[name]
            setattr(scene, name, torch.nn.Parameter(
                torch.empty_like(value, device=old.device),
                requires_grad=old.requires_grad,
            ))
        elif name in own_buffers and own_buffers[name].shape != value.shape:
            old = own_buffers[name]
            scene.register_buffer(
                name, torch.empty_like(value, device=old.device))

    scene.num_segments = int(model_state["active_mask"].shape[0])
    if model_state.get("seg_mid") is None:
        raise ValueError("segment_pose checkpoint is missing seg_mid")
