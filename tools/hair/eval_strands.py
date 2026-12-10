import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spaghetti.hair.strands import strand_polylines  # noqa: E402

# Match rule of Dr.Hair: a sample matches when a sample of the other set lies within the distance and the angle.
THRESHOLDS = ((2.0, 20.0), (3.0, 30.0), (4.0, 40.0))  # (millimetres, degrees); the angle is undirected
RESAMPLE_MM = 0.5                    # both strand sets take one sample per 0.5 mm of arclength
NEIGHBOURS = 32                      # nearest samples of the first query
NEIGHBOUR_BUDGET = 16_000_000        # neighbour entries of one query block
STRAND_CHUNK = 4096                  # strands of one resampling block
STRAND_STATE = ("strand_vertices", "segment_vertex_ids", "segment_strand", "segment_prev",
                "segment_next", "active_mask", "strand_start_point_vertex")
# Strays: a vertex in front of the head over a pixel outside the hair mask in STRAY_VIEWS training views or more.
STRAY_HAIR = 0.05                    # a pixel is outside the hair when the 3 x 3 maximum of the hair mask is below this value
STRAY_FACE = 0.5                     # a stray pixel is on the face when the head mask is at least this value
STRAY_DEPTH_MM = 1.0                 # a vertex counts when it lies at least this distance in front of the head mesh
STRAY_VIEWS = 3                      # a vertex is a stray in this many training views or more


# Padded polylines [N, L, 3] (the last vertex repeated) and vertex counts [N] of vertices [V, 3] and offsets [N + 1].
def padded_polylines(vertices: torch.Tensor, offsets: torch.Tensor):
    counts = offsets[1:] - offsets[:-1]
    steps = torch.arange(int(counts.max()))
    index = offsets[:-1, None] + torch.minimum(steps[None], counts[:, None] - 1)
    return vertices[index], counts


# Samples and unit tangents [S, 3], float32: each strand takes ceil(L / step) pieces of equal arclength, one sample at the start of each.
def resampled_samples(points: torch.Tensor, counts: torch.Tensor, step: float):
    samples, tangents = [], []
    step = torch.tensor(step, dtype=torch.float32)
    for begin in range(0, int(points.shape[0]), STRAND_CHUNK):
        block = points[begin:begin + STRAND_CHUNK].float()
        block_counts = counts[begin:begin + STRAND_CHUNK]
        segment = (block[:, 1:] - block[:, :-1]).norm(dim=-1)
        cumulative = torch.cat((segment.new_zeros(block.shape[0], 1), segment.cumsum(dim=1)), dim=1)
        length = cumulative[:, -1]
        pieces = torch.clamp(torch.ceil(length / step), min=1.0).long()
        index = torch.arange(int(pieces.max()) + 1)[None]
        valid = index <= pieces[:, None]
        target = index.float() * (length / pieces.float())[:, None]
        interval = torch.searchsorted(cumulative, target.contiguous(), right=True) - 1
        interval = torch.minimum(interval.clamp_min(0), (block_counts - 2)[:, None])
        width = segment.gather(1, interval).clamp_min(1e-15)
        t = ((target - cumulative.gather(1, interval)) / width).clamp(0.0, 1.0)
        first = block.gather(1, interval[..., None].expand(-1, -1, 3))
        second = block.gather(1, (interval + 1)[..., None].expand(-1, -1, 3))
        resampled = first + t[..., None] * (second - first)
        start = valid[:, 1:]
        samples.append(resampled[:, :-1][start])
        tangents.append(F.normalize(resampled[:, 1:] - resampled[:, :-1], dim=-1)[start])
    return torch.cat(samples).numpy(), torch.cat(tangents).numpy()


# Matched flags [n] for each threshold among the k nearest destination samples, and the open flags of a larger k.
def _neighbour_matches(tree, points, tangents, dst_t, radii, cosines, k, largest):
    distance, index = tree.query(points, k=k, distance_upper_bound=largest, workers=-1)
    distance = distance.reshape(points.shape[0], -1).astype(np.float32)
    index = index.reshape(points.shape[0], -1)
    found = index < dst_t.shape[0]
    cosine = np.abs(np.einsum("nd,nkd->nk", tangents, dst_t[np.where(found, index, 0)]))
    last = distance[:, -1]
    matched, open_ = [], []
    for radius, cos_min in zip(radii, cosines):
        hit = (found & (distance < radius) & (cosine >= cos_min)).any(axis=1)
        matched.append(hit)
        open_.append(~hit & (last < radius))
    return matched, open_


# Number of source samples that a destination sample matches, for each threshold; k widens until the result is exact.
def matched_counts(src_p, src_t, dst_p, dst_t, radii, cosines) -> list:
    tree = cKDTree(dst_p)
    count, total = src_p.shape[0], dst_t.shape[0]
    largest = float(max(radii))
    matched = [np.zeros(count, dtype=bool) for _ in radii]
    pending, k = np.arange(count), min(NEIGHBOURS, total)
    while pending.size:
        block = max(1, NEIGHBOUR_BUDGET // k)
        still_open = []
        for begin in range(0, pending.size, block):
            selected = pending[begin:begin + block]
            part, open_ = _neighbour_matches(tree, src_p[selected], src_t[selected], dst_t,
                                             radii, cosines, k, largest)
            for number, value in enumerate(part):
                matched[number][selected] |= value
            still_open.append(selected[np.logical_or.reduce(open_)])
        pending = np.concatenate(still_open)
        if pending.size == 0 or k >= total:
            break
        k = min(16 * k, total)
    return [int(value.sum()) for value in matched]


# Precision, recall and F1 of the strands (vertices, offsets) against the GT strands [N, L, 3] at THRESHOLDS.
def strand_f1(vertices: torch.Tensor, offsets: torch.Tensor, gt: dict) -> dict:
    scale = float(gt["scale"])
    step = RESAMPLE_MM * scale / 1000.0
    rec_p, rec_t = resampled_samples(*padded_polylines(vertices.float(), offsets.long()), step)
    gt_points = gt["points"].float()
    gt_counts = torch.full((gt_points.shape[0],), gt_points.shape[1], dtype=torch.long)
    gt_p, gt_t = resampled_samples(gt_points, gt_counts, step)
    radii = [np.float32(millimetres * scale / 1000.0) for millimetres, _ in THRESHOLDS]
    cosines = [np.float32(math.cos(math.radians(degrees))) for _, degrees in THRESHOLDS]
    precision = matched_counts(rec_p, rec_t, gt_p, gt_t, radii, cosines)
    recall = matched_counts(gt_p, gt_t, rec_p, rec_t, radii, cosines)
    result = {"samples": {"reconstruction": int(rec_p.shape[0]), "gt": int(gt_p.shape[0])}}
    for number, (millimetres, degrees) in enumerate(THRESHOLDS):
        p = precision[number] / rec_p.shape[0]
        r = recall[number] / gt_p.shape[0]
        result[f"{millimetres:g}mm_{degrees:g}deg"] = {
            "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12)}
    return result


# Face and background view counts [V] of each vertex but the start points: over a non-hair pixel, in front of the head.
def stray_view_counts(vertices: np.ndarray, offsets: np.ndarray, scene: Path, mask_dir: Path):
    import open3d as o3d
    from PIL import Image
    from scipy.ndimage import maximum_filter
    meta = json.loads((scene / "transforms_train.json").read_text())
    scale = float(json.loads((mask_dir / "masks.json").read_text())["scale"])
    margin = np.float32(STRAY_DEPTH_MM * scale / 1000.0)
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.t.io.read_triangle_mesh(str(scene / "head_normalized.obj")))
    start = np.zeros(len(vertices), dtype=bool)
    start[offsets[:-1]] = True
    face = np.zeros(len(vertices), dtype=np.int32)
    background = np.zeros(len(vertices), dtype=np.int32)
    # The camera of a frame looks along -z with y up; the flip gives a camera frame with z forward and y down.
    flip = np.diag(np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32))
    for frame in meta["frames"]:
        name = frame["file_path"].split("/")[-1]
        hair = np.asarray(Image.open(mask_dir / "hair" / "train" / f"{name}.png"), np.float32) / 65535.0
        hair = maximum_filter(hair, size=3)
        head = np.asarray(Image.open(mask_dir / "head" / "train" / f"{name}.png"), np.float32) / 65535.0
        height, width = hair.shape
        focal = np.float32(0.5 * width / math.tan(0.5 * meta["camera_angle_x"]))
        camera_to_world = np.asarray(frame["transform_matrix"], dtype=np.float32) @ flip
        rotation, centre = camera_to_world[:3, :3], camera_to_world[:3, 3]
        local = (vertices - centre) @ rotation
        depth = local[:, 2]
        seen = (depth > 1e-6) & ~start
        column = np.full(len(vertices), -1, dtype=np.int64)
        line = np.full(len(vertices), -1, dtype=np.int64)
        column[seen] = np.floor(focal * local[seen, 0] / depth[seen] + width / 2).astype(np.int64)
        line[seen] = np.floor(focal * local[seen, 1] / depth[seen] + height / 2).astype(np.int64)
        seen &= (column >= 0) & (column < width) & (line >= 0) & (line < height)
        ids = np.nonzero(seen)[0]
        ids = ids[hair[line[ids], column[ids]] < STRAY_HAIR]
        if ids.size == 0:
            continue
        offset = vertices[ids] - centre
        distance = np.linalg.norm(offset, axis=1)
        query = np.concatenate([np.repeat(centre[None], len(ids), 0), offset / distance[:, None]], 1)
        hit = rays.cast_rays(o3d.core.Tensor(query.astype(np.float32)))["t_hit"].numpy()
        ids = ids[distance < hit - margin]
        on_face = head[line[ids], column[ids]] >= STRAY_FACE
        np.add.at(face, ids[on_face], 1)
        np.add.at(background, ids[~on_face], 1)
    return face, background


# Stray vertices and strands with a stray vertex, on the face and on the background, of the strands (vertices, offsets).
def strand_strays(vertices: torch.Tensor, offsets: torch.Tensor, scene: Path, mask_dir: Path) -> dict:
    points, ends = vertices.float().numpy(), offsets.long().numpy()
    face, background = stray_view_counts(points, ends, scene, mask_dir)
    strand = np.repeat(np.arange(len(ends) - 1), np.diff(ends))
    result = {}
    for key, counts in (("face", face), ("background", background)):
        stray = counts >= STRAY_VIEWS
        result[key] = {"stray_vertices": int(stray.sum()),
                       "strands_with_a_stray_vertex": int(np.unique(strand[stray]).size)}
    return result


# Export the strands of a run, or read an export, and write their F1 (and with --strays their strays) as JSON.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the strands of a hair run and compute their F1 against the GT strands")
    parser.add_argument("--run", type=Path, default=None,
                        help="output folder of train_hair.py: exports <run>/strands_export.pt")
    parser.add_argument("--strands", type=Path, default=None,
                        help="strand export (.pt with vertices and offsets) in place of --run")
    parser.add_argument("--gt", type=Path, default=None,
                        help="GT strands; default <scene>/strands_gt.pt")
    parser.add_argument("--scene", type=Path, default=None,
                        help="scene folder; default the scene of the run config")
    parser.add_argument("--mask_dir", type=Path, default=None,
                        help="mask folder of --strays; default the mask_dir of the run config")
    parser.add_argument("--strays", action="store_true",
                        help="also count the strands with a vertex in front of the head outside the hair mask")
    parser.add_argument("--out", type=Path, default=None,
                        help="result file; default <run>/strand_f1.json or <strands stem>_f1.json")
    options = parser.parse_args()
    if (options.run is None) == (options.strands is None):
        parser.error("give exactly one of --run and --strands")
    if options.run is not None:
        state = torch.load(options.run / "checkpoints" / "latest.pt", map_location="cpu",
                           weights_only=True)["model"]
        vertices, offsets = strand_polylines({name: state[name] for name in STRAND_STATE})
        torch.save({"vertices": vertices, "offsets": offsets}, options.run / "strands_export.pt")
        print(f"wrote {options.run / 'strands_export.pt'}: {offsets.numel() - 1} strands, "
              f"{vertices.shape[0]} vertices")
        config = yaml.safe_load((options.run / "config.yml").read_text())
        scene = options.scene or Path(config["src"])
        mask_dir = options.mask_dir or Path(config["mask_dir"])
        out = options.out or options.run / "strand_f1.json"
    else:
        exported = torch.load(options.strands, map_location="cpu", weights_only=True)
        vertices, offsets = exported["vertices"], exported["offsets"]
        scene, mask_dir = options.scene, options.mask_dir
        if (options.gt is None and scene is None) or (options.strays and (scene is None or mask_dir is None)):
            parser.error("--strands needs --gt or --scene, and --strays needs --scene and --mask_dir")
        out = options.out or options.strands.with_name(options.strands.stem + "_f1.json")
    gt_path = options.gt or scene / "strands_gt.pt"
    gt = torch.load(gt_path, map_location="cpu", weights_only=True)
    result = {"strands": str(options.run or options.strands), "gt_strands": str(gt_path),
              "strand_count": int(offsets.numel() - 1), "gt_strand_count": int(gt["points"].shape[0]),
              **strand_f1(vertices, offsets, gt)}
    if options.strays:
        result["strays"] = strand_strays(vertices, offsets, scene, mask_dir)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
