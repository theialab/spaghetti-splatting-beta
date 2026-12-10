from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from simple_parsing import field


@dataclass
class SpaghettiArgs:
    """Arguments of train.py."""

    dst: str                                # destination directory for results

    src: str                               # input scene folder (as --source_path in 3DGS)
    scene_type: str                        # dataset format: indoors, outdoors, blender or fuzzy
    images: Optional[str] = None           # images subfolder; None = the default of scene_type
    llffhold: int = 8                      # Mip-NeRF 360: test on every llffhold-th view; 0 = no hold-out
    noloss_masks: Optional[str] = None     # fuzzy mask folder; 255 = no loss or metric; None = off
    colmap_dir: Optional[str] = None       # COLMAP start directory (sparse/0/points3D); None = off

    num_primitives: int = 0                # number of primitives of a random start; else 0
    # random start of a Blender-layout scene: "3dgs" = the cube [-1.3, 1.3]^3 of 3DGS; "camera" = that cube scaled by R / 4.031128874, R = largest distance of a training camera from the origin
    synthetic_start_box: str = field(default="3dgs", choices=["3dgs", "camera"])
    pervertex_color: bool = False          # color per endpoint [N, 2]; False = per segment [N, 1]
    iterations: int = 30000                # number of training iterations
    mcmc_end: int = 25000                  # MCMC population events stop before this iteration
    geo_freeze_start: int = 0              # geometry freeze iteration; 0 = FREEZE_ITERATION (27001)
    mcmc_cap_max: int = 1500000            # population cap of the MCMC events
    mcmc_opacity_reg: float = 0.01         # weight of the 3DGS-MCMC L1 opacity penalty; 0 = off
    dbs_noise_scale: float = 5e4           # Beta kernel: DBS position noise multiplier; 0 = off
    mcmc_midpoint_split: str = field(default="on", choices=["on", "off"])  # "off": no segment takes the midpoint split
    mcmc_growth_copy: str = field(default="on", choices=["on", "off"])  # "off": the growth adds only second halves of midpoint splits
    polyline_merge: bool = True            # join matched segment ends into polylines; False: each matched pair becomes an attraction pair
    polyline_merge_start: int = 25000      # the polyline topology events start at this iteration
    polyline_merge_end: int = 0            # topology event end iteration; 0 = the geometry freeze
    # minimum L / w to merge or to form an attraction pair, w the larger 1/e radius of the kernel across the segment; 0 = off
    polyline_merge_min_length_ratio: float = 1.0
    polyline_merge_gap: float = 0.25       # largest merge gap / min(w_i, w_j); 0 < value <= 4
    # attraction loss: "width" = |V_a - V_b|^2 / min(w_a, w_b)^2, "quadratic" = |V_a - V_b|^2
    polyline_attraction_form: str = field(default="quadratic", choices=["width", "quadratic"])
    polyline_attraction_weight: float = 10.0  # weight of the "quadratic" form only
    # weight lambda_kern of the kernel term of the endpoint attraction loss; 0 = off
    polyline_kernel_attraction_weight: float = 1e-4
    polyline_facing_test: str = field(default="off", choices=["on", "off"])  # "off": no facing test in the end-to-end merge class
    polyline_kernel_test: str = field(default="off", choices=["on", "off"])  # "off": no merge class tests the kernel distance D
    polyline_attraction: str = field(default="on", choices=["on", "off"])  # "off": no endpoint attraction loss; independent of polyline_merge
    polyline_attraction_joints: str = field(default="on", choices=["on", "off"])  # "on": the quadratic attraction loss also sums the end pairs of each vertex
    polyline_attract_length: str = field(default="max_kernel", choices=["min", "max", "max_kernel", "min_kernel"])  # attraction limit: a fraction of min or max L; "*_kernel" also allows the kernel reach
    floater_band: float = 0.0              # floater pass band (fraction of surface depth); 0 = off
    freeze_prune_peak_alpha: float = 0.0   # peak alpha limit of the faint prune; 0 = off
    freeze_prune_near_camera: float = 0.0  # near-camera prune distance, in camera extents; 0 = off
    prune_iteration: int = 0               # iteration of the three prunes; 0 = the geometry freeze
    seed: int = 1                          # Python, NumPy, and PyTorch CPU/CUDA RNG seed.

    lr_points: float = 0.00016             # initial midpoint LR, before mcmc_spatial_lr_scale
    lr_seg_len: float = 0.005              # LR of the softplus half-length latent
    lr_opacity: float = 0.05               # LR of the opacity logit
    lr_quat: float = 0.001                 # LR of the quaternion
    lr_uni_scale: float = 0.005            # LR of the three log-scales
    lr_uni_beta: float = 0.001             # Beta kernel: shape b LR, constant up to the freeze
    lr_svoronoi_sites: float = 0.002       # initial LR of the spherical Voronoi site directions
    lr_svoronoi_colors: float = 0.0008     # LR of the spherical Voronoi site colors
    lr_svoronoi_tau: float = 0.006         # initial LR of the spherical Voronoi log-temperatures
    mcmc_position_lr_final: float = 1.6e-6  # final midpoint LR, before mcmc_spatial_lr_scale

    aa_3d_px: float = 0.6324555320336759   # Mip-Splatting 3D smoothing filter, in pixels; 0 = off.
    beta_extent: str = field(default="support", choices=["support", "alpha_cut"])  # "alpha_cut": a segment ends where its alpha falls below 1/255

    print_every: int = 100                 # iterations between two loss updates of the progress bar
    ckpt_every: int = 5000                 # >0: overwrite checkpoints/latest.pt every N iterations
    resume: bool = False                   # resume training from checkpoints/latest.pt in --dst


# Training schedule.
AA_3D_INTERVAL = 100                 # 3D filter refresh interval after the last densifier step
POLYLINE_TOPOLOGY_START = 500        # polyline topology events start after this iteration
POLYLINE_TOPOLOGY_EVERY = 100        # iterations between two polyline topology events
# Strategy of Deformable Beta Splatting (DBS) for the Beta kernel.
DBS_REGULARIZATION_START = 500       # the penalties act for this < iteration < mcmc_end
DBS_SVORONOI_PERIOD = 30_000         # period of the DBS cosine of the SV sites and log_tau
# 3DGS-MCMC uses this value for the indoor and outdoor Mip-NeRF 360 scenes.
POSITION_LR_MAX_STEPS = 30_000       # length of the exponential position LR schedule
# Geometry freeze iteration for geo_freeze_start 0, and the latest SV site freeze iteration.
FREEZE_ITERATION = 27_001

# Image loss.
LAMBDA_DSSIM = 0.2                   # weight of the DSSIM term in the image loss

# Density and kernel.
# Density law: peak alpha = DENSITY_PEAK_ALPHA * sigmoid(opacity_nn).
DENSITY_PEAK_ALPHA = 0.99
# The Beta support matrix is c / 2, so the pixel filter B = 0.6 px^2 adds 0.3 px^2 to it, as in DBS.
AA_2D_PX_BETA = 0.7745966692414834   # pixel filter 1/e width in pixels, sqrt(0.6)
# This b range keeps the float32 gamma = 4 exp(b) more than 2 ulp inside [0.2, 12.5], where b has a gradient.
BETA_B_MIN = -2.995732069015503      # float32 0xc03fba13
BETA_B_MAX = 1.1394340991973877      # float32 0x3f91d8fa
# The 3D filter clips each centerline at the view depth w = AA3D_CLIP_W_MIN, as ClipCenterline does.
AA3D_CLIP_W_MIN = 1e-3
# Each segment holds two 3D points: the endpoints A and B.
NUM_POINTS_PER_PRIMITIVE = 2
# A loose multiple of the largest scale keeps the visibility prefilter conservative.
VISIBILITY_PREFILTER_SCALE = 2.0
VISIBILITY_PREFILTER_PIXEL_PAD = 2.0
# forward_visible_svoronoi supports eight spherical Voronoi sites per segment only.
VISIBLE_SVORONOI_SITE_COUNT = 8
SIGMA = 0.1                          # 1/e width of the one-segment checkpoint bootstrap scene
SEGMENT_POSE_INIT_HALF_LENGTH = 0.02  # initial half-length of each segment
SEGMENT_POSE_MAX_HALF_LENGTH = 0.1   # upper bound of the initial half-length

# MCMC and densification.
# Schedule and lifecycle of the 3DGS-MCMC recipe.
MCMC_START = 500                     # MCMC population events start after this iteration
MCMC_EVERY = 100                     # iterations between two MCMC population events
MCMC_SCALE_REG = 0.01                # weight of the scale penalty
MCMC_DEAD_ALPHA = 0.005              # a segment at or below this lifecycle alpha is dead
MCMC_GROWTH_RATE = 1.05              # population factor of each MCMC event
ADC_AXIAL_SPLIT_LAMBDA = 9.2         # the axial split needs lambda_3D at or above this value

# Polyline merging.
# Polyline merge: w is the larger 1/e radius of the kernel across a segment and L is its length.
# D is the Bhattacharyya distance of the lateral cross-sections at two endpoints.
POLYLINE_MATCH_GAP = 4.0             # match gap limit in units of the smaller width
POLYLINE_MAX_NEIGHBOURS_PER_POINT = 16   # nearest neighbours kept per point, to bound GPU memory
POLYLINE_FACING_COS = 0.5            # each end sees its partner within 60 degrees ahead
POLYLINE_FACING_MIN_GAP = 0.25       # the facing test applies above this gap, in widths
POLYLINE_ATTRACT_LENGTH_FRACTION = 0.25  # largest attraction gap, in units of min(L) or max(L)
POLYLINE_MIN_ALPHA = 0.05            # smallest alpha of a joined segment
POLYLINE_MIN_LENGTH_RATIO = 2.0      # L < 2 w: point-like in the polyline statistics
POLYLINE_KERNEL_MERGE = 0.10         # largest kernel distance D of a merge
POLYLINE_KERNEL_AGREE = 0.50         # largest kernel distance D of a matched pair
POLYLINE_DET_FLOOR = 1e-6            # smallest |det W| in the kernel distance D
# 1e-6 is the float32 resolution of det W.
POLYLINE_END_WEIGHT = 0.0031         # weight of the endpoint attraction loss
# Aligned merge: the shorter L is min(L_i, L_j); D_min is the kernel distance D at the best roll.
POLYLINE_ALIGNED_ANGLE = 20.0        # largest axis or tangent angle of an aligned pair, in degrees
POLYLINE_ALIGNED_TURN = 20.0         # largest turn at the vertex after an aligned join, in degrees
POLYLINE_ALIGNED_KERNEL = 0.50       # largest D_min of an aligned merge
POLYLINE_ALIGNED_OVERLAP = 0.25      # largest axis overlap of a continuation, in shorter L
POLYLINE_CONTINUATION_GAP = 0.25     # continuation end gap limit and end search radius, in L
POLYLINE_SIDE_OFFSET_FRACTION = 0.05  # continuation side-offset limit: min(w) + this * shorter L
POLYLINE_STAGGERED_DISTANCE = 1.0    # staggered pair distance limit, in units of the smaller width
POLYLINE_SEARCH_MARGIN = 1e-6        # relative margin of each float32 search over its float32 test

# Floater removal.
FLOATER_VIEWS = 24           # evenly spaced training views of each pass
FLOATER_OPAQUE = 0.9         # a pixel above this accumulated alpha is opaque
FLOATER_ALPHA_MAX = 0.05     # a relocated floater has a peak alpha below this value
FLOATER_MIN_SAMPLES = 3      # a selected segment has this many samples or more at opaque pixels
FLOATER_FRONT_SHARE = 0.5    # front share limit of the relocation passes and the near-camera prune
FLOATER_NEAR_DEPTH = 0.01    # a segment with an endpoint at or below this view depth is skipped
FLOATER_MAX_SAMPLES = 8192   # largest number of samples along one projected segment
FLOATER_CHUNK = 250_000      # segments in one sampling chunk; this limits the memory only
FLOATER_NEAR_CAMERA_BAND = 0.02  # free-space band of the near-camera prune
FLOATER_PASS_OFFSETS = (10_000, 5_000)  # floater relocation passes at mcmc_end minus each offset
# Limits of the prune pass of the floater pass at the prune iteration.
FLOATER_PRUNE_FRONT_SHARE = 0.9  # a pruned floater has over this share of opaque samples in front
FLOATER_PRUNE_ALPHA_MAX = 0.3    # a pruned floater has a peak alpha below this value

# Data.
SYNTHETIC_START_POINTS = 100_000     # points of the 3DGS random start of a synthetic scene
SYNTHETIC_START_HALF_WIDTH = 1.3     # half width of the cube of the 3DGS random start
NERF_SYNTHETIC_CAMERA_RADIUS = 4.031128874  # camera distance of the NeRF-synthetic scenes, for which 3DGS chose the cube [-1.3, 1.3]^3
POSE_TOLERANCE = 1e-3   # a train view this close to a test pose (max abs difference of the 4x4 poses) is dropped

# Evaluation.
# Render cycles of the FPS measurement.
EVAL_FPS_WARMUP_CYCLES = 2           # untimed render cycles over all views
EVAL_FPS_MEASURED_CYCLES = 10        # timed render cycles over all views
