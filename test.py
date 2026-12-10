import argparse
from pathlib import Path

from train import Trainer, parse_arguments


# Evaluate checkpoints/latest.pt of a trained run; the run folder is the folder of its config.yml.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spaghetti Splatting evaluation of a trained run",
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
    trainer.evaluate()


if __name__ == "__main__":
    main()
