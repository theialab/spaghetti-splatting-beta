import argparse
from pathlib import Path

import torch

from train import Trainer, _eval_wall_fps, parse_arguments


# Print the wall-clock FPS of the colour renders of the test views of a trained run.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spaghetti Splatting FPS benchmark of a trained run",
        epilog="Each other argument of train.py overrides its value in config.yml.")
    parser.add_argument("--config", required=True,
                        help="config.yml of the run; the run folder is the folder of this file")
    run_path = Path(parser.parse_known_args()[0].config).parent
    latest = run_path / "checkpoints" / "latest.pt"
    if not latest.is_file():
        raise FileNotFoundError(f"No checkpoint at {latest}")
    args = parse_arguments()
    # Trainer.build loads checkpoints/latest.pt only with resume.
    args.resume = True
    trainer = Trainer(args, run_path)
    trainer.build()
    with trainer.scene.evaluation_route():
        fps = _eval_wall_fps(trainer.scene)
    print(f"FPS: {fps:.2f} ({torch.cuda.get_device_name()})")


if __name__ == "__main__":
    main()
