import os
# Let the PyTorch allocator grow its blocks, so that its reserved memory stays near the memory in use; the rasterizer buffers change size with every view.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import dataclasses
import json
import math
import random
import sys
import time
import lpips
import numpy as np
import torch
import yaml
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from simple_parsing import ArgumentParser

from utils.loss_utils import l1_loss, ssim, ssim_map
from spaghetti.args import (
    AA_3D_INTERVAL, EVAL_FPS_MEASURED_CYCLES, EVAL_FPS_WARMUP_CYCLES,
    LAMBDA_DSSIM, POLYLINE_TOPOLOGY_EVERY, POLYLINE_TOPOLOGY_START,
    SpaghettiArgs,
)
from spaghetti.scene import GAUSSIAN_KERNEL_ERROR, SpaghettiScene
from spaghetti.checkpoint import (
    configure_checkpoint_bootstrap as _configure_resume_bootstrap,
    resize_scene_for_checkpoint as _resize_scene_for_checkpoint,
)
from spaghetti import densification
from spaghetti import floaters
from spaghetti_rasterizer import spaghetti_eta


def seed_random_generators(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Return true at a scheduled 3D filter refresh after the last densifier step.
def aa3d_refresh_due(
        args: SpaghettiArgs, densifier: densification.MCMCDensifier,
        iteration: int) -> bool:
    return (
        float(args.aa_3d_px) > 0.0
        and iteration > densifier.end_iteration()
        and iteration < int(args.iterations) - AA_3D_INTERVAL
        and iteration % AA_3D_INTERVAL == 0
    )


# Return the iteration where the polyline topology events stop.
def topology_end(args: SpaghettiArgs) -> int:
    end = min(floaters.freeze_iteration(args), int(args.iterations))
    merge_end = int(args.polyline_merge_end)
    return min(end, merge_end) if merge_end > 0 else end


# Return true at a polyline topology event (polyline_merge or polyline_attraction "on"); the schedule does not read the densifier.
def topology_due(args: SpaghettiArgs, iteration: int) -> bool:
    return (
        (bool(args.polyline_merge) or args.polyline_attraction == "on")
        and POLYLINE_TOPOLOGY_START < iteration < topology_end(args)
        and iteration >= int(args.polyline_merge_start)
        and iteration % POLYLINE_TOPOLOGY_EVERY == 0
    )


# Raise ValueError when the polyline topology events (polyline_merge or polyline_attraction "on") start before mcmc_end.
def check_polyline_merge_start(args: SpaghettiArgs) -> None:
    if ((args.polyline_merge or args.polyline_attraction == "on")
            and int(args.polyline_merge_start) < int(args.mcmc_end)):
        raise ValueError(
            f"polyline_merge_start {args.polyline_merge_start} is below "
            f"mcmc_end {args.mcmc_end}: the polyline merge must start after "
            f"the last MCMC event")


# Start a fresh run at iteration 1; load_checkpoint() returns the first unsaved iteration.
def reference_mcmc_start_iteration(start_iteration: int) -> int:
    return 1 if int(start_iteration) == 0 else int(start_iteration)


def shuffle_reference_mcmc_views(scene) -> None:
    random.shuffle(scene.training_data)
    random.shuffle(scene.vis_data)


# Draw a view without replacement; refill the stack after each epoch.
def draw_reference_mcmc_view(camera_stack: list, training_data: list):
    if not camera_stack:
        camera_stack.extend(training_data)
    return camera_stack.pop(random.randint(0, len(camera_stack) - 1))


# Return the densifier penalty plus the polyline losses.
def regularization_loss(
        scene, densifier: densification.MCMCDensifier, iteration: int,
        args: SpaghettiArgs) -> torch.Tensor:
    regularization = densifier.regularization(iteration)
    for loss in scene.polyline_losses():
        regularization = regularization + loss
    return regularization


# Run the due topology event, the geometry flag and the 3D filter refresh.
def _finish_population_work(
        scene, iteration: int, args: SpaghettiArgs) -> None:
    if topology_due(args, iteration):
        # The inactive segments do not join.
        scene.polyline_merge_event(excluded=~scene.active_mask)
    scene._mark_geometry_mutated()
    scene.refresh_aa3d_nu_hat()


# After the backward, run the population work of one iteration, then the Adam step.
def step_after_backward(
        scene, densifier: densification.MCMCDensifier, optimizer,
        iteration: int, args: SpaghettiArgs,
        removal: floaters.FloaterRemoval | None = None) -> None:
    # The floater prunes come before the topology event, so the event excludes the pruned segments.
    if removal is not None:
        for line in removal.apply(scene, densifier, iteration):
            tqdm.write(line)
    if densifier.due(iteration):
        densifier.step(optimizer, iteration)
        _finish_population_work(scene, iteration, args)
    elif topology_due(args, iteration):
        _finish_population_work(scene, iteration, args)
    if aa3d_refresh_due(args, densifier, iteration):
        scene.refresh_aa3d_nu_hat()

    # As in 3DGS-MCMC, the last iteration takes no Adam step.
    if iteration >= args.iterations:
        return

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    densifier.after_optimizer_step()


# Make the output folder and write config.yml with the fields of args.
def setup_paths(args: SpaghettiArgs) -> Path:
    output_path = Path(args.dst)
    output_path.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        with open(output_path / "config.yml", "w") as f:
            yaml.dump(dataclasses.asdict(args), f, default_flow_style=False, sort_keys=True)
    return output_path


# Copy the scene to the CPU on this thread; executor writes it without optimizer state.
def save_checkpoint(scene, iteration, ckpt_dir: Path, executor,
                    name: str = "latest.pt"):
    def _cpu(o):
        if isinstance(o, torch.Tensor):
            # cpu() aliases a CPU tensor, so clone() keeps the snapshot free of later updates.
            return o.detach().cpu().clone()
        if isinstance(o, dict):
            return {k: _cpu(v) for k, v in o.items()}
        return o
    total_params = sum(p.numel() for p in scene.parameters())
    model_kb = total_params * 4 / 1024
    payload = {
        "iteration":  iteration,
        "model":      _cpu(scene.state_dict()),
    }
    def _write():
        tmp = ckpt_dir / f"{name}.tmp"
        torch.save(payload, tmp)
        tmp.replace(ckpt_dir / name)
        tqdm.write(f"  [ckpt @ {iteration}] saved  ({total_params:,} params | model {model_kb:.0f} KB)")
    executor.submit(_write)


# Load checkpoint or latest.pt into the scene.
def load_checkpoint(scene, ckpt_dir: Path, checkpoint=None):
    latest = ckpt_dir / "latest.pt"
    ckpt = checkpoint
    if ckpt is None:
        if not latest.exists():
            print(f"Warning: --resume set but no checkpoint found at {latest}, starting fresh")
            return 0
        ckpt = torch.load(latest, map_location="cpu", weights_only=True)
    scene.load_state_dict(ckpt["model"])
    start = ckpt["iteration"] + 1
    print(f"Resumed from iteration {ckpt['iteration']}")
    return start


# Return the wall-clock FPS of the colour renders of all vis_data views after a warm-up.
def _eval_wall_fps(scene: SpaghettiScene) -> float:
    view_indices = list(range(len(scene.vis_data)))
    with torch.no_grad():
        for _ in range(EVAL_FPS_WARMUP_CYCLES):
            for index in view_indices:
                scene.render(scene.vis_data[index], color_only=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    with torch.no_grad():
        for _ in range(EVAL_FPS_MEASURED_CYCLES):
            for index in view_indices:
                scene.render(scene.vis_data[index], color_only=True)
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - wall_start
    frame_count = EVAL_FPS_MEASURED_CYCLES * len(view_indices)
    return frame_count / wall_seconds


# Return the PSNR and the SSIM of one [3, H, W] view, without no-loss pixels.
def view_metrics(img: torch.Tensor, gt: torch.Tensor,
                 entry: dict) -> tuple[float, float]:
    weight = entry.get("loss_weight")
    if weight is None:
        channel_mse = ((img - gt) ** 2).reshape(img.shape[0], -1).mean(1)
        psnr_val = (20.0 * torch.log10(1.0 / torch.sqrt(channel_mse))).mean().item()
        img4 = img.unsqueeze(0)   # [1, 3, H, W]
        gt4  = gt.unsqueeze(0)
        ssim_val = ssim(img4, gt4).item()
        return psnr_val, ssim_val
    valid = weight.sum()
    channel_mse = ((img - gt) ** 2 * weight).reshape(img.shape[0], -1).sum(1) / valid
    psnr_val = (20.0 * torch.log10(1.0 / torch.sqrt(channel_mse))).mean().item()
    img_used = weight * img + (1.0 - weight) * gt
    # The mean over the channels of the SSIM map, [H, W].
    ssim_pixels = ssim_map(img_used.unsqueeze(0), gt.unsqueeze(0))[0].mean(0)
    ssim_val = ((ssim_pixels * weight).sum() / valid).item()
    return psnr_val, ssim_val


_LPIPS_NET = None                    # the network of lpips_net(), built at the first call


# Return the cached LPIPS network with the VGG trunk, in eval mode and without gradients.
def lpips_net() -> lpips.LPIPS:
    global _LPIPS_NET
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net="vgg", verbose=False).eval().requires_grad_(False)
    return _LPIPS_NET


# Return the LPIPS of one view without no-loss pixels; inputs stay in [0, 1], as in 3DGS metrics.py.
def view_lpips(net: lpips.LPIPS, img: torch.Tensor, gt: torch.Tensor,
               entry: dict) -> float:
    weight = entry.get("loss_weight")
    with torch.no_grad():
        img_used = img if weight is None else weight * img + (1.0 - weight) * gt
        img4 = img_used.unsqueeze(0)   # [1, 3, H, W], in [0, 1]
        gt4  = gt.unsqueeze(0)
        if weight is None:
            return net(img4, gt4).item()
        # lpips 0.1.4 reads the spatial mode from net.spatial, not from an argument.
        spatial = net.spatial
        net.spatial = True
        try:
            lpips_map = net(img4, gt4)   # [1, 1, H, W]
        finally:
            net.spatial = spatial
        return ((lpips_map * weight).sum() / weight.sum()).item()


# Return the 8-bit RGB target (an RGBA file composited over black), the valid-pixel weight and the render of one view, [H, W, C] float32.
def fuzzy_view_arrays(src: Path, images: str, noloss: str, renders: Path, name: str):
    rgba = np.asarray(Image.open(src / images / f"{name}.png").convert("RGBA")).astype(np.float32) / 255.0
    target = np.round(rgba[..., :3] * rgba[..., 3:4] * 255.0) / 255.0
    weight = (np.asarray(Image.open(src / noloss / f"{name}.png")) < 128).astype(np.float32)
    pred = np.asarray(Image.open(renders / f"{name}.png").convert("RGB")).astype(np.float32) / 255.0
    if pred.shape != target.shape:
        raise ValueError(f"{name}: render {pred.shape}, target {target.shape}")
    return target, weight, pred


# Score the 8-bit renders <view>.png of a Fuzzy scene: PSNR, SSIM and LPIPS on the pixels outside the no-loss mask.
def fuzzy_eval(src: Path, renders: Path, out: Path, images: str, noloss_masks: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="vgg", verbose=False).eval().requires_grad_(False).to(device)
    net.spatial = True
    names = sorted(p.stem for p in (src / images).glob("*.png"))
    views = {}
    with torch.no_grad():
        # The test views are every 8th view of the sorted names, as in the loader.
        for name in [n for i, n in enumerate(names) if i % 8 == 0]:
            target, weight, pred = fuzzy_view_arrays(src, images, noloss_masks, renders, name)
            w = weight[..., None]
            # One MSE over the valid pixels and the three channels.
            mse = float(((pred - target) ** 2 * w).sum() / (3.0 * w.sum()))
            psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))
            used = w * pred + (1.0 - w) * target
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
            smap = ssim_map(t(used), t(target))[0].mean(0).numpy()
            ssim_val = float((smap * weight).sum() / weight.sum())
            valid = torch.from_numpy(weight)[None, None].to(device)
            lpips_map = net(valid * t(pred).to(device) + (1.0 - valid) * t(target).to(device), t(target).to(device))
            views[name] = {"psnr": round(psnr, 4), "ssim": round(ssim_val, 6),
                          "lpips": round(float((lpips_map * valid).sum() / valid.sum()), 6)}
            print(name, views[name], flush=True)
    summary = {
        "scene": src.name, "images": images, "noloss_masks": noloss_masks,
        "views": len(views),
        "mean_psnr": round(float(np.mean([r["psnr"] for r in views.values()])), 4),
        "mean_ssim": round(float(np.mean([r["ssim"] for r in views.values()])), 6),
        "mean_lpips": round(float(np.mean([r["lpips"] for r in views.values()])), 6),
        "per_view": views,
    }
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(summary["scene"], summary["views"], "views", summary["mean_psnr"], summary["mean_ssim"], summary["mean_lpips"])


# Render the vis_data views; write test_renders/<view>.png, eval.json and, for a Fuzzy scene, fuzzy_eval.json.
def evaluate(scene: SpaghettiScene, output_path: Path):
    per_view_psnr  = {}
    per_view_ssim  = {}
    per_view_lpips = {}
    psnr_values    = []
    ssim_values    = []
    lpips_values   = []
    net = lpips_net().to(scene.vis_data[0]["image"].device)
    render_dir = output_path / "test_renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    with scene.evaluation_route():
        with torch.no_grad():
            for i, entry in enumerate(tqdm(scene.vis_data, desc="Evaluating test views", dynamic_ncols=True)):
                img = scene.render(entry, color_only=True)[0:3]
                gt  = entry["image"]
                # Clamp both images, as the 3DGS-MCMC evaluator does.
                img, gt = img.clamp(0.0, 1.0), gt.clamp(0.0, 1.0)
                key = str(entry.get("frame_id", f"{i:04d}"))
                # Each channel value of the clamped render rounds to the nearest of the 256 levels.
                pixels = (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(pixels).save(render_dir / f"{key}.png")

                psnr_val, ssim_val = view_metrics(img, gt, entry)
                psnr_values.append(psnr_val)
                per_view_psnr[key] = round(psnr_val, 4)
                ssim_values.append(ssim_val)
                per_view_ssim[key] = round(ssim_val, 6)
                lpips_val = view_lpips(net, img, gt, entry)
                lpips_values.append(lpips_val)
                per_view_lpips[key] = round(lpips_val, 6)

        wall_fps = _eval_wall_fps(scene)
    gpu_name = torch.cuda.get_device_name()

    mean_psnr = sum(psnr_values) / len(psnr_values)
    mean_ssim = sum(ssim_values) / len(ssim_values)
    mean_lpips = sum(lpips_values) / len(lpips_values)

    # A failure of the polyline statistics must not stop the evaluation.
    polyline_block = None
    if getattr(scene.args, "polyline_merge", False):
        try:
            polyline_block = scene.polyline_stats()
        except Exception as exc:
            polyline_block = {"error": f"{type(exc).__name__}: {exc}"}

    results = {
        "mean_psnr":    round(mean_psnr,  4),
        "mean_ssim":    round(mean_ssim,  6),
        "mean_lpips":   round(mean_lpips, 6),
        "fps":          round(wall_fps, 2),
        "fps_gpu":      gpu_name,
        "spaghetti_eta": spaghetti_eta(),
        "per_view": {
            "psnr":  per_view_psnr,
            "ssim":  per_view_ssim,
            "lpips": per_view_lpips,
        },
    }
    if polyline_block is not None:
        results["polylines"] = polyline_block
    with open(output_path / "eval.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Mean PSNR: {mean_psnr:.2f} dB  SSIM: {mean_ssim:.4f}  "
          f"LPIPS: {mean_lpips:.4f}  "
          f"FPS: {wall_fps:.2f} ({gpu_name})  →  {output_path / 'eval.json'}")
    args = scene.args
    if args.scene_type == "fuzzy":
        # The paper scores the 8-bit renders; a folder that args does not give is the folder of the paper.
        fuzzy_eval(Path(args.src), render_dir, output_path / "fuzzy_eval.json",
                   args.images or "images_4_masked",
                   args.noloss_masks or "calibration_exclude_masks")


# Return the L1-DSSIM loss of one view; no-loss pixels give no error or gradient.
def view_photo_loss(img: torch.Tensor, gt: torch.Tensor,
                    entry: dict) -> torch.Tensor:
    weight = entry.get("loss_weight")
    img_used = img if weight is None else weight * img + (1.0 - weight) * gt
    l1 = l1_loss(img_used, gt)
    ssim_value = ssim(img_used.unsqueeze(0), gt.unsqueeze(0))
    loss = (1.0 - LAMBDA_DSSIM) * l1 + \
        LAMBDA_DSSIM * (1.0 - ssim_value)
    if weight is not None:
        # Divide by the valid fraction, so the ratio to the regularizers does not change.
        loss = loss / weight.mean().clamp_min(1e-6)
    return loss


# Build, train and evaluate a scene.
class Trainer:

    scene_class = SpaghettiScene

    def __init__(self, args: SpaghettiArgs, output_path: Path):
        # Build LPIPS before the seed: it draws random numbers, and missing weights fail early.
        lpips_net()
        self.args = args
        self.output_path = output_path
        check_polyline_merge_start(args)

    # Render one training view, compute its loss and run the backward; return the loss value.
    def training_step(self, entry, iteration: int) -> float:
        args, scene, densifier = self.args, self.scene, self.densifier
        gt = entry["image"]
        img = scene.render(entry)
        pixel_loss = view_photo_loss(img, gt, entry)
        loss_reg = regularization_loss(scene, densifier, iteration, args)
        # As in 3DGS-MCMC, the image loss and the MCMC regularization share one backward pass.
        pixel_loss = pixel_loss + loss_reg
        pixel_loss_value = pixel_loss.item()
        if not math.isfinite(pixel_loss_value):
            raise FloatingPointError(
                "reference MCMC loss became non-finite at iteration "
                f"{iteration}: {pixel_loss_value}")

        pixel_loss.backward()
        return pixel_loss_value

    def evaluate(self) -> None:
        evaluate(self.scene, self.output_path)

    # Build the MCMC densifier and the floater removal of the training loop.
    def prepare(self) -> None:
        self.densifier = densification.MCMCDensifier(self.scene, self.args)
        self.removal = floaters.FloaterRemoval(self.args)
        for line in self.removal.schedule_lines():
            tqdm.write(line)

    # Run the population work and the Adam step of one iteration.
    def optimizer_step(self, iteration: int) -> None:
        step_after_backward(
            self.scene, self.densifier, self.optimizer, iteration, self.args,
            removal=self.removal)

    # Seed the generators and build the scene and the optimizer; with resume, load checkpoints/latest.pt. Return the first iteration.
    def build(self) -> int:
        args, output_path = self.args, self.output_path
        seed_random_generators(args.seed)
        print(f"[seed] Python/NumPy/PyTorch CPU+CUDA RNG seed: {args.seed}")

        resume_checkpoint = None
        if args.resume:
            latest = output_path / "checkpoints" / "latest.pt"
            if latest.exists():
                resume_checkpoint = torch.load(
                    latest, map_location="cpu", weights_only=True)
                _configure_resume_bootstrap(args)

        scene = self.scene = self.scene_class.from_args(args)
        shuffle_reference_mcmc_views(scene)
        if resume_checkpoint is not None:
            _resize_scene_for_checkpoint(scene, resume_checkpoint["model"])
        # Build the optimizer after the resize, so Adam owns the resized parameters.
        self.optimizer = scene.build_optimizer()

        start_iteration = 0
        if args.resume:
            start_iteration = load_checkpoint(
                scene, output_path / "checkpoints", resume_checkpoint)
        return reference_mcmc_start_iteration(start_iteration)

    # Build the scene, train it and evaluate it.
    def run(self) -> None:
        args, output_path = self.args, self.output_path
        start_iteration = self.build()
        scene, optimizer = self.scene, self.optimizer

        print("Saving to:", output_path)
        ckpt_dir = output_path / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        # One worker keeps the checkpoint writes in order.
        ckpt_executor = ThreadPoolExecutor(max_workers=1)

        reference_view_stack = []
        self.prepare()

        progress = tqdm(range(start_iteration, args.iterations + 1), desc="Training", dynamic_ncols=True)
        for iteration in progress:
            scene.update_mcmc_learning_rates(optimizer, iteration)
            entry = draw_reference_mcmc_view(
                reference_view_stack, scene.training_data)
            loss_value = self.training_step(entry, iteration)
            if iteration % args.print_every == 0:
                progress.set_postfix(loss=f"{loss_value:.7f}")

            self.optimizer_step(iteration)
            if (args.ckpt_every > 0 and iteration > 0
                    and iteration % args.ckpt_every == 0):
                save_checkpoint(scene, iteration, ckpt_dir, ckpt_executor)

        scene.prune_to_active()
        save_checkpoint(scene, args.iterations, ckpt_dir, ckpt_executor)
        ckpt_executor.shutdown(wait=True)
        print(f"Done. Results in {output_path}")

        self.evaluate()


# Make the output folder and run the Trainer.
def train(args: SpaghettiArgs):
    output_path = setup_paths(args)
    Trainer(args, output_path).run()


# Convert a flat YAML config to command-line arguments; a None value keeps the default.
def _yaml_to_argv(cfg: dict) -> list:
    argv = []
    for k, v in cfg.items():
        if v is None:
            continue
        key = f"--{k}"
        if isinstance(v, bool):
            argv += [key, str(v).lower()]
        elif isinstance(v, list):
            argv += [key] + [str(x) for x in v]
        else:
            argv += [key, str(v)]
    return argv


# Parse the command line into args_class; the command line overrides the --config YAML values.
def parse_arguments(args_class=SpaghettiArgs):
    # Read --config before simple_parsing reads the full argv.
    import argparse as _ap
    _pre = _ap.ArgumentParser(add_help=False, allow_abbrev=False)
    _pre.add_argument("--config", default=None,
                      help="Path to a YAML config file. CLI args override config values.")
    _pre_args, _remaining = _pre.parse_known_args()

    if _pre_args.config is not None:
        with open(_pre_args.config) as _f:
            _cfg = yaml.safe_load(_f) or {}
        if _cfg.get("kernel", "beta") != "beta":
            raise ValueError(GAUSSIAN_KERNEL_ERROR)
        # A config key that is not a field of args_class stops the run; kernel "beta" is the only other key.
        names = {item.name for item in dataclasses.fields(args_class)}
        unknown = sorted(
            key for key in _cfg if key not in names and key != "kernel")
        if unknown:
            raise ValueError(
                f"{_pre_args.config}: these config keys are not arguments "
                f"of {args_class.__name__}: {', '.join(unknown)}")
        _cfg = {key: value for key, value in _cfg.items() if key in names}
        sys.argv = [sys.argv[0]] + _yaml_to_argv(_cfg) + _remaining

    parser = ArgumentParser(description="Spaghetti Splatting training", allow_abbrev=False)
    parser.add_arguments(args_class, dest="args")
    return parser.parse_args().args


if __name__ == "__main__":
    train(parse_arguments())
