import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from spaghetti.hair.head import (
    HEAD_START_OPACITY, HEAD_START_RGB, HeadPrimitives, HeadProjection,
    triangle_frames, load_head_grid, load_obj, rotation_matrix_to_quaternion)
from spaghetti.hair.inputs import head_grid_file
from spaghetti.hair.regularizers import StrandRegularizers, attach_orientation_maps
from spaghetti.hair.strands import (
    SHAPE_LOGIT_START, StrandShape, StrandWidth, StrandSegments, _empty_strand_state,
    start_point_positions)
from spaghetti.scene import SpaghettiScene


# Add the hair mask "mask_hair" and the head mask "mask_head" [H, W] (16-bit PNG / 65535) to each view.
def attach_masks(entries: list, mask_dir, split: str) -> None:
    from PIL import Image
    for entry in entries:
        for key, folder in (("mask_hair", "hair"), ("mask_head", "head")):
            path = Path(mask_dir) / folder / split / f"{entry['frame_id']}.png"
            pixels = np.array(Image.open(path))
            mask = torch.from_numpy(pixels.astype(np.float32) / 65535.0)
            entry[key] = mask.to(entry["image"].device)


# Scene of a hair run: head primitives bound to the head mesh, and strands of segments with shared vertices.
class HairScene(StrandSegments, StrandWidth, StrandShape, HeadPrimitives, HeadProjection,
                StrandRegularizers, SpaghettiScene):

    _strand_count = 0                # host count of the strand segments, active and inactive
    _head_count = 0                  # host count of the head primitives (face_binding >= 0)
    _triangle_frames = None          # frames (T, R, k) of the triangles of head_mesh_file
    _head_grid = None                # signed distance grid of the head
    _direction_field = None          # target segments and their directions e1 of the direction loss
    _head_ndc_delta = None           # zero view-space offset [N, 2] of the colour pass of a training step
    _head_density = None             # densification state of the head primitives
    _stage_segments = None           # segment selection of the last staging
    _stage_subset = None             # index of the staged population, or None for all active segments

    # The staged evaluation set also reads the strand tables, the bindings, the strand width and the strand shape.
    _STATIC_POINT_STAGE_SOURCES = SpaghettiScene._STATIC_POINT_STAGE_SOURCES + (
        "segment_vertex_ids", "segment_strand", "strand_vertices", "face_binding",
        "strand_width_theta", "strand_shape_phi")

    def __init__(self, *arguments, **keywords):
        super().__init__(*arguments, **keywords)
        strand_state = _empty_strand_state(self.num_segments, "cuda")
        self.strand_vertices = nn.Parameter(strand_state.pop("strand_vertices"))
        for name, value in strand_state.items():
            self.register_buffer(name, value)
        self.register_buffer("face_binding", torch.full(
            (self.num_segments,), -1, dtype=torch.long, device="cuda"))

    # Load a state dict and set the host counts of the strand segments and the head primitives.
    def load_state_dict(self, state_dict, strict: bool = True):
        # A state dict without strand_shape_phi takes phi = SHAPE_LOGIT_START, that is b = 0 at the strand segments.
        if "strand_shape_phi" not in state_dict:
            state_dict = {**state_dict, "strand_shape_phi": torch.full((1,), SHAPE_LOGIT_START)}
        self._strand_count = int((state_dict["segment_strand"] >= 0).sum())
        self._head_count = int((state_dict["face_binding"] >= 0).sum())
        out = super().load_state_dict(state_dict, strict=strict)
        self._head_density = None
        return out

    # Keep the strand tables and face_binding of the kept segments; renumber the strand links.
    def _keep_segment_labels(self, keep: torch.Tensor) -> None:
        super()._keep_segment_labels(keep)
        self.register_buffer("face_binding", self.face_binding[keep])
        self._head_count = int((self.face_binding >= 0).sum())
        new_index = torch.cumsum(keep.long(), dim=0) - 1

        def renumber(links):
            return torch.where(links >= 0, new_index[links.clamp_min(0)], links)

        self.register_buffer("segment_vertex_ids", self.segment_vertex_ids[keep])
        self.register_buffer("segment_strand", self.segment_strand[keep])
        self.register_buffer("segment_prev", renumber(self.segment_prev)[keep])
        self.register_buffer("segment_next", renumber(self.segment_next)[keep])
        self.register_buffer("strand_tip_segment", renumber(self.strand_tip_segment))
        self._strand_count = int((self.segment_strand >= 0).sum())
        self._head_density = None

    # Start points of from_args: one head primitive per triangle of head_mesh_file, in the frame of the triangle.
    @classmethod
    def _start_points(cls, args, training_data: list):
        if bool(getattr(args, "_checkpoint_bootstrap", False)):
            return super()._start_points(args, training_data)
        centres, rotations, k = triangle_frames(*load_obj(args.head_mesh_file))
        initial_centers = centres.to(device="cuda", dtype=torch.float32)
        initial_rgb = torch.full(
            (initial_centers.shape[0], 3), HEAD_START_RGB,
            dtype=torch.float32, device="cuda")
        print(f"[init] seed: head mesh ({initial_centers.shape[0]} triangles)")
        # A head primitive starts at the standard deviation k of its triangle, as in GaussianAvatars.
        scale = k.to(device="cuda", dtype=torch.float32)
        frames = rotation_matrix_to_quaternion(rotations).to(device="cuda", dtype=torch.float32)
        opacity = math.log(HEAD_START_OPACITY / (1.0 - HEAD_START_OPACITY))
        return initial_centers, initial_rgb, scale, frames, opacity

    # Bind the head primitives, attach the masks, the head grid and the orientation maps, and append the strands.
    def _finish_start(self, args) -> None:
        head_mesh = load_obj(args.head_mesh_file)
        self._triangle_frames = tuple(
            value.to(device="cuda", dtype=torch.float32) for value in triangle_frames(*head_mesh))
        bootstrap = bool(getattr(args, "_checkpoint_bootstrap", False))
        if not bootstrap:
            self.face_binding = torch.arange(self.num_segments, device="cuda")
            self._head_count = self.num_segments
        attach_masks(self.training_data, args.mask_dir, "train")
        if args.head_projection == "on":
            self._head_grid = load_head_grid(head_grid_file(args), "cuda")
        if args.orientation_maps:
            attach_orientation_maps(self.training_data, args.orientation_maps)
        if not bootstrap:
            start_points = torch.load(args.start_points_file, map_location="cpu", weights_only=True)
            self._append_guide_children_start(
                args.guide_strands_file, start_point_positions(start_points, head_mesh))
            print(f"[init] strands: {self.strand_start_point_vertex.shape[0]} start points, "
                  f"{self.strand_vertices.shape[0]} vertices")
        self._start_strand_width_theta()
        self._start_strand_shape_phi()

    # Private endpoints of _verts: zero length at a head primitive, the strand vertices at a strand segment.
    def _bound_endpoints(self, private, midpoint, segments):
        if self._head_count > 0:
            binding = (self.face_binding if segments is None
                       else self.face_binding[segments])
            head_segments = torch.nonzero(binding >= 0, as_tuple=True)[0]
            centre = midpoint[head_segments]
            private = private.index_put(
                (head_segments,), torch.stack((centre, centre), dim=1))
        if self._strand_count > 0:
            vertex_ids = (self.segment_vertex_ids if segments is None
                          else self.segment_vertex_ids[segments])
            strand_segments = torch.nonzero(
                vertex_ids[:, 0] >= 0, as_tuple=True)[0]
            if strand_segments.numel() > 0:
                endpoints = self.strand_vertices[vertex_ids[strand_segments]]
                private = private.index_put((strand_segments,), endpoints)
        return private

    # Adam groups of the scene, then the strand vertices and the logits of the strand width and the strand shape.
    def _parameter_groups(self) -> list:
        params = super()._parameter_groups()
        position = next(group for group in params if group["name"] == "seg_mid")
        params.append({"params": [self.strand_vertices],
                       "lr": position["lr"], "name": "strand_vertices"})
        # The trainer sets the learning rates of the width logit and the shape logit at each iteration.
        params.append({"params": [self.strand_width_theta], "lr": 0.0,
                       "name": "strand_width"})
        params.append({"params": [self.strand_shape_phi], "lr": 0.0,
                       "name": "strand_shape"})
        return params

    # Learning rates of the scene; the strand vertices take the position schedule.
    def _learning_rate_schedule(self, iteration: int) -> dict[str, float]:
        schedule = super()._learning_rate_schedule(iteration)
        schedule["strand_vertices"] = schedule["seg_mid"]
        return schedule

    # 3D filter width; during the staging of one population it selects that population.
    def _aa3d_filter_width(self, segments=None) -> Optional[torch.Tensor]:
        return super()._aa3d_filter_width(
            self._stage_subset if segments is None else segments)

    # Colour image of render_full.
    def render(self, entry, color_only: bool = False,
               head_only: bool = False) -> torch.Tensor:
        return self.render_full(entry, color_only=color_only, head_only=head_only)[0]

    # Render a camera entry; head_only renders the head primitives alone, on the training route.
    def render_full(self, entry, color_only: bool = False, head_only: bool = False
                    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not head_only:
            return super().render_full(entry, color_only=color_only)
        segment_points, col_r, col_r_b = self._build_seg_tensors(
            campos=entry["campos"], head_only=True)
        segment_points = self._view_points(entry, segment_points)
        return self._rasterize(entry, segment_points, col_r, col_r_b)

    # Staged endpoints of the view; the colour pass of a training step adds the zero view-space offset.
    def _view_points(self, entry, segment_points: torch.Tensor) -> torch.Tensor:
        if self._head_ndc_delta is not None:
            segment_points = self._head_ndc_shift(entry, segment_points)
        return segment_points

    # Coverage image C [3, H, W] over black: channel 0 the head primitives, channel 1 the strands.
    def render_coverage(self, entry, head_only: bool = False) -> torch.Tensor:
        segment_points, col_r, col_r_b = self._build_seg_tensors(
            campos=entry["campos"], head_only=head_only, colors="coverage")
        color, _aux = self._rasterize(
            entry, segment_points, col_r, col_r_b,
            background=segment_points.new_zeros(3))
        return color

    # Staged tensors of all segments or of the head primitives, with colours "svoronoi", "class" or "direction".
    def _build_seg_tensors(
            self, campos=None, visibility_entry=None,
            color_only: bool = False, head_only: bool = False,
            colors: str = "svoronoi", view=None):
        self._stage_request = (head_only, colors, view)
        if head_only:
            visibility_entry = None
        return super()._build_seg_tensors(
            campos=campos, visibility_entry=visibility_entry,
            color_only=color_only)

    # Segment selection of the staging: the active segments, or the active head primitives.
    def _staging_segments(self):
        head_only = self._stage_request[0]
        _, act = self._active_segment_selection()
        self._stage_subset = None
        if head_only:
            act = torch.nonzero((self.segment_strand < 0) & self.active_mask, as_tuple=True)[0]
            self._stage_subset = act
        self._stage_segments = act
        return act

    # Colours of the staged segments: coverage colours, direction colours or the spherical Voronoi colour.
    def _segment_colors(self, verts: torch.Tensor, segments, campos):
        _, colors, view = self._stage_request
        if colors == "coverage":
            is_strand = (self.segment_strand[segments] >= 0).to(verts.dtype)
            col_pA = torch.stack((1.0 - is_strand, is_strand,
                                  torch.zeros_like(is_strand)), dim=-1)
            return col_pA, None
        if colors == "direction":
            return self._direction_colors(verts, segments, view), None
        return super()._segment_colors(verts, segments, campos)

    # Amplitude factor of the staged segments in the view of entry: 1 / K at a head primitive.
    def _amplitude_factor(self, entry, s3d) -> Optional[torch.Tensor]:
        return self._head_peak_factor(entry, self._stage_segments, s3d)
