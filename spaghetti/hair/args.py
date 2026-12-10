from __future__ import annotations
from dataclasses import dataclass
from simple_parsing import field

from spaghetti.args import SpaghettiArgs


@dataclass(kw_only=True)
class HairArgs(SpaghettiArgs):
    """Arguments of train_hair.py."""

    head_mesh_file: str = ""               # head mesh (OBJ) in the scene frame: one head primitive per triangle at the start; "" = <src>/head_normalized.obj
    mask_dir: str = ""                     # hair/ and head/ masks (16-bit PNG); a head_guard_grid_v1.pt here replaces the computed head grid; "" = <src>/masks
    start_points_file: str = ""            # torch file of the strand start points: "tri" and "bary" on head_mesh_file; "" = computed into cache_dir
    guide_strands_file: str = ""           # torch file of the guide strands ("vertices", "offsets"); the strands start as their children; "" = computed into cache_dir
    orientation: str = field(default="on", choices=["on", "off"])  # orientation loss on the Gabor orientation maps
    orientation_maps: str = ""             # folder of the Gabor orientation maps (angles/, vars/) of the training views; "" = computed into cache_dir
    cache_dir: str = ""                    # folder of the derived files; "" = cache/<dataset>/<scene name> under the repository root
    start_point_count: int = 30000         # number of strand start points that the scalp cut samples
    guide_start: str = field(default="segment_field", choices=["segment_field", "mvs"])  # computed guides: from a general reconstruction, or from a raw mesh of COLMAP (Dr.Hair)
    colmap: str = "colmap"                 # COLMAP executable of guide_start mvs (COLMAP 3.12.3 with CUDA)
    turning_angle_loss: str = field(default="on", choices=["on", "off"])  # turning angle loss of the strands
    direction_loss: str = field(default="on", choices=["on", "off"])  # direction loss of nearby strands
    head_projection: str = field(default="on", choices=["on", "off"])  # projection of the strand vertices out of the head
    lambda_turning_angle: float = 0.00195  # weight of the turning angle loss, over the strand count
    lambda_direction: float = 0.0047       # weight of the direction loss, over the strand count
    lambda_distance: float = 10.0          # weight of the distance of the strand vertices to the hair mask; 0 = off
    lambda_coverage: float = 10.0          # weight of the hair-mask coverage loss of the strands; 0 = off
    lr_strand_width: float = 0.01          # Adam LR of the logit of the strand width
    lr_strand_shape: float = 0.01          # Adam LR of the logit of the strand Beta shape b
    polyline_merge: bool = False           # off: the strands are polylines from the start, and the hair loop has no merge events
