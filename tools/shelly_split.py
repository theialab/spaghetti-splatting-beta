# Make the test-excluded split of a Shelly scene: drop each train view whose pose is within 1e-3 of a test pose.
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spaghetti.args import POSE_TOLERANCE  # noqa: E402


# The frame with the extension ".png" removed from its file path; both loaders add ".png".
def strip_extension(frame):
    frame = dict(frame)
    path = frame["file_path"]
    frame["file_path"] = path[:-4] if path.endswith(".png") else path
    return frame


# Largest absolute difference of the entries of the 4x4 poses of two frames.
def pose_distance(a, b):
    return max(abs(x - y) for entries_a, entries_b in zip(a["transform_matrix"], b["transform_matrix"])
               for x, y in zip(entries_a, entries_b))


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Test-excluded split of a Shelly scene")
    parser.add_argument("source", type=Path, help="the scene folder with transforms_train.json and transforms_test.json")
    parser.add_argument("target", type=Path, help="the new scene folder; it must not exist")
    options = parser.parse_args()
    source, target = options.source.resolve(), options.target
    target.mkdir(parents=True, exist_ok=False)
    train = json.load(open(source / "transforms_train.json"))
    test = json.load(open(source / "transforms_test.json"))
    test_frames = [strip_extension(frame) for frame in test["frames"]]
    keep, drop = [], []
    for frame in train["frames"]:
        near = min(pose_distance(frame, other) for other in test["frames"]) < POSE_TOLERANCE
        (drop if near else keep).append(strip_extension(frame))
    distance = min(min(pose_distance(frame, other) for other in keep) for frame in test_frames)
    for name, meta, frames in (("transforms_train.json", train, keep), ("transforms_test.json", test, test_frames)):
        content = {key: value for key, value in meta.items() if key != "frames"}
        content["frames"] = frames
        (target / name).write_text(json.dumps(content, indent=1))
    os.symlink(source / "train", target / "train")
    os.symlink(source / "test", target / "test")
    files = ["transforms_train.json", "transforms_test.json"]
    manifest = {
        "source": str(source),
        "rule": "test = the test frames; train = the train frames farther than 1e-3 from every test pose",
        "train_views": len(keep), "test_views": len(test_frames),
        "dropped_train_views": [frame["file_path"] for frame in drop],
        "min_test_to_train_pose_distance": distance,
        "sha256": {name: sha256(target / name) for name in files},
        "source_sha256": {name: sha256(source / name) for name in ("transforms_train.json", "transforms_test.json")},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(target.name, "train", len(keep), "dropped", len(drop), "test", len(test_frames),
          "min pose distance", round(distance, 4))


if __name__ == "__main__":
    main()
