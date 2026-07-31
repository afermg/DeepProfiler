#!/usr/bin/env python3
"""End-to-end pretrained inference against the DeepProfiler OCI container."""

import json
import os

os.environ.setdefault("NAHUAL_IPC_TIMEOUT_MS", "900000")

import numpy as np
from nahual.process import dispatch_setup_process


def main() -> None:
    address = os.environ.get("NAHUAL_ADDRESS", "tcp://127.0.0.1:5555")
    device = os.environ.get("NAHUAL_DEVICE", "cpu")
    setup, process = dispatch_setup_process("deepprofiler")
    info = setup(
        {
            "backbone": "resnet50v2",
            "weights": "imagenet",
            "expected_channels": 3,
            "input_size": 224,
            "device": device,
        },
        address=address,
    )
    pixels = np.random.default_rng(42).random((1, 5, 1, 224, 224), dtype=np.float32)
    result = process(pixels, address=address)
    expected_device = (
        "CPU:0" if device.lower().startswith("cpu") else f"GPU:{device.split(':')[-1]}"
    )
    assert info["device"] == expected_device, info
    assert info["load"]["weights"] == "imagenet", info
    assert result.shape == (1, 4096), result.shape
    assert np.isfinite(result).all()
    print(json.dumps({"setup": info, "shape": list(result.shape)}))


if __name__ == "__main__":
    main()
