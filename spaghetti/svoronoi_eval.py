from __future__ import annotations

import torch

from spaghetti_rasterizer import _C


# The exact spherical Voronoi colour, with a CUDA forward and backward.
class _FusedSVoronoiReferenceColor(torch.autograd.Function):

    @staticmethod
    def forward(ctx, sites, colors, log_tau, points, campos):
        sites_c = sites.contiguous()
        colors_c = colors.contiguous()
        log_tau_c = log_tau.contiguous()
        points_c = points.contiguous()
        campos_c = campos.contiguous()
        color = _C.svoronoi_reference_eval_forward(
            sites_c, colors_c, log_tau_c, points_c, campos_c)
        ctx.save_for_backward(
            sites_c, colors_c, log_tau_c, points_c, campos_c)
        return color

    @staticmethod
    def backward(ctx, grad_color):
        sites, colors, log_tau, points, campos = ctx.saved_tensors
        need_sites, need_colors, need_log_tau, need_points = \
            ctx.needs_input_grad[:4]
        grad_sites, grad_colors, grad_log_tau, grad_points = (
            _C.svoronoi_reference_eval_backward(
                grad_color.contiguous(), sites, colors, log_tau,
                points, campos, need_sites, need_colors, need_log_tau,
                need_points))
        if not need_sites:
            grad_sites = None
        if not need_colors:
            grad_colors = None
        if not need_log_tau:
            grad_log_tau = None
        if not need_points:
            grad_points = None
        return grad_sites, grad_colors, grad_log_tau, grad_points, None


# Return relu(softmax-weighted colors + 0.5), with the logits -exp(log_tau) ||site - view||.
def eval_svoronoi_reference_color(
    sites: torch.Tensor,
    colors: torch.Tensor,
    log_tau: torch.Tensor,
    pts: torch.Tensor,
    campos: torch.Tensor,
) -> torch.Tensor:
    # As in the released spherical Voronoi implementation, the view-direction gradient reaches pts but not campos.
    return _FusedSVoronoiReferenceColor.apply(
        sites, colors, log_tau, pts, campos.detach())
