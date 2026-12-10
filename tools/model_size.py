# Model size of a trained run: the bytes of the model tensors of checkpoints/latest.pt that do not hold one value.
import argparse
import json
from pathlib import Path

import numpy as np
import torch


# Bytes of each model tensor, and whether all its elements hold the same bytes (no test above 16 bytes per segment).
def tensor_sizes(model):
    tensors = {}
    for name, tensor in model.items():
        count, size = tensor.numel(), tensor.element_size()
        segments = tensor.shape[0] if tensor.dim() > 0 else 1
        constant = None
        if count * size <= 16 * max(segments, 1):
            raw = tensor.detach().contiguous().reshape(-1).numpy().view(np.uint8).reshape(count, size)
            constant = count > 0 and bool((raw == raw[0]).all())
        tensors[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "bytes": count * size,
                      "constant": constant}
    return tensors


def main():
    parser = argparse.ArgumentParser(description="Model size of a run folder or a checkpoint file")
    parser.add_argument("path", type=Path, help="a run folder (with checkpoints/latest.pt) or a checkpoint file")
    options = parser.parse_args()
    path = options.path / "checkpoints" / "latest.pt" if options.path.is_dir() else options.path
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tensors = tensor_sizes(checkpoint["model"])
    used = sum(entry["bytes"] for entry in tensors.values() if not entry["constant"])
    segments = int(checkpoint["model"]["active_mask"].shape[0])
    print(json.dumps({"checkpoint": str(path), "segments": segments, "model_bytes": used,
                      "model_mb": round(used / 1e6, 3), "bytes_per_segment": round(used / max(segments, 1), 3),
                      "tensors": tensors}, indent=1))


if __name__ == "__main__":
    main()
