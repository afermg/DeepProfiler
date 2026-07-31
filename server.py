"""Nahual server for DeepProfiler (CPCNNv1).

DeepProfiler is a TensorFlow/Keras-based morphological profiler. The "CPCNNv1"
variant is a CNN backbone (ResNet50V2 by default in this scaffold) that
produces a feature embedding per single-cell crop.

This server wraps the model with a setup/process pair compatible with the
Nahual responder. The default model is a Keras ResNet50V2 with
``include_top=False`` and ``pooling='avg'`` — that is structurally the
backbone DeepProfiler uses for ImageNet-pretrained CPCNN feature extraction.

Run with:
    nix run . -- ipc:///tmp/deepprofiler.ipc
or:
    python server.py ipc:///tmp/deepprofiler.ipc
"""

import os
import sys
from functools import partial
from typing import Callable

# Reduce TF log noise before importing tensorflow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# TF 2.13 in nixos-24.11 looks up the standalone `keras` module at runtime;
# nixpkgs ships `tf-keras` (2.17) which matches the API. Set the legacy flag
# before importing tensorflow so `tf.keras` redirects to `tf_keras`.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy
import pynng
import tensorflow as tf
import trio
from nahual.preprocess import channel_chunks_rigid3, validate_input_shape
from nahual.server import responder

# TF 2.13 in nixos-24.11 doesn't ship a top-level `keras` module, but `tf_keras`
# (the legacy 2.x distribution) is available. Import it directly to side-step
# the broken `tf.keras` lazy loader.
try:
    import tf_keras as keras  # type: ignore
except ImportError:  # pragma: no cover
    keras = tf.keras  # type: ignore[assignment]

address = sys.argv[1]


_SUPPORTED_BACKBONES = {
    # CPCNNv1-style: Keras Applications ResNet/EfficientNet backbones.
    "resnet50v2": keras.applications.ResNet50V2,
    "resnet101v2": keras.applications.ResNet101V2,
    "resnet152v2": keras.applications.ResNet152V2,
    "efficientnetb0": keras.applications.EfficientNetB0,
    "efficientnetb3": keras.applications.EfficientNetB3,
}


def setup(
    backbone: str = "resnet50v2",
    weights: str | None = "imagenet",
    expected_tile_size: int = 32,
    expected_channels: int = 3,
    input_size: int = 224,
    device: int | str | None = None,
) -> tuple[Callable, dict]:
    """Build a CPCNNv1-style Keras backbone for feature extraction.

    Parameters
    ----------
    backbone : str
        One of ``resnet50v2``, ``resnet101v2``, ``resnet152v2``,
        ``efficientnetb0``, ``efficientnetb3``. CPCNNv1 maps to ``resnet50v2``.
    weights : str | None
        ``"imagenet"`` to load the standard pretrained weights, ``None`` for a
        randomly-initialized model, or a path to a ``.h5`` checkpoint.
    expected_tile_size : int
        Required divisor for the trailing spatial dims of incoming arrays.
    expected_channels : int
        Number of channels the model expects. ImageNet backbones expect 3.
    input_size : int
        Spatial size used to define the model's input. The model is functional
        and accepts variable HxW at inference, but we declare a default.
    device : int | str | None
        CUDA device index or TensorFlow device string. ``None`` selects GPU:0
        when visible and otherwise CPU.
    """
    key = backbone.lower()
    if key not in _SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unknown backbone {backbone!r}; available: {sorted(_SUPPORTED_BACKBONES)}"
        )

    factory = _SUPPORTED_BACKBONES[key]

    # ImageNet weights require 3 channels.
    if weights == "imagenet" and expected_channels != 3:
        raise ValueError(
            f"ImageNet weights require expected_channels=3; got {expected_channels}."
        )

    if weights is not None and weights != "imagenet" and not os.path.exists(weights):
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")

    gpus = tf.config.list_physical_devices("GPU")
    if device is None:
        device_spec = "/GPU:0" if gpus else "/CPU:0"
    elif isinstance(device, int):
        if not gpus:
            raise RuntimeError(f"GPU:{device} was requested but TensorFlow sees no GPU")
        device_spec = f"/GPU:{device}"
    else:
        normalized = device.lower().replace("/", "")
        if normalized in {"cpu", "cpu:0"}:
            device_spec = "/CPU:0"
        elif normalized.startswith(("cuda:", "gpu:")):
            idx = int(normalized.split(":", maxsplit=1)[1])
            if not gpus:
                raise RuntimeError(
                    f"GPU:{idx} was requested but TensorFlow sees no GPU"
                )
            device_spec = f"/GPU:{idx}"
        else:
            raise ValueError(f"Unsupported device {device!r}")
    if device_spec.startswith("/GPU:"):
        idx = int(device_spec.rsplit(":", maxsplit=1)[1])
        if idx >= len(gpus):
            raise ValueError(
                f"device={idx} out of range; only {len(gpus)} GPU(s) visible to TF"
            )

    with tf.device(device_spec):
        if weights in (None, "imagenet"):
            model = factory(
                include_top=False,
                weights=weights,
                input_shape=(input_size, input_size, expected_channels),
                pooling="avg",
            )
            load_info = {"weights": weights or "random"}
        else:
            # Treat as a path to a Keras .h5 checkpoint.
            model = factory(
                include_top=False,
                weights=None,
                input_shape=(input_size, input_size, expected_channels),
                pooling="avg",
            )
            model.load_weights(weights)
            load_info = {"weights": weights}

    info = {
        "device": device_spec.lstrip("/"),
        "backbone": key,
        "expected_tile_size": expected_tile_size,
        "expected_channels": expected_channels,
        "input_size": input_size,
        "feature_dim": int(model.output_shape[-1]),
        "load": load_info,
    }

    processor = partial(
        process,
        model=model,
        expected_tile_size=expected_tile_size,
        expected_channels=expected_channels,
        device_spec=device_spec,
    )
    return processor, info


def process(
    pixels: numpy.ndarray,
    model,
    expected_tile_size: int,
    expected_channels: int,
    device_spec: str = "/GPU:0",
) -> numpy.ndarray:
    """Run a CPCNNv1-style backbone on an NCZYX numpy array.

    CPCNNv1 is a rigid 3-channel ImageNet ResNet. Inputs with C ≠ 3 are
    split into ``ceil(C/3)`` 3-channel chunks via
    :func:`nahual.preprocess.channel_chunks_rigid3` (recycling leading
    channels for the trailing chunk), the backbone is run on each chunk,
    and per-chunk pooled features are concatenated along the feature axis.
    Final shape is ``(N, feature_dim · ceil(C/3))``.
    """
    if pixels.ndim != 5:
        raise ValueError(f"Expected NCZYX (5D) array, got shape {pixels.shape}")
    _, _, _, *input_yx = pixels.shape
    validate_input_shape(input_yx, expected_tile_size)

    chunks = channel_chunks_rigid3(pixels)
    outs = []
    with tf.device(device_spec):
        for chunk in chunks:
            # Keras backbones expect NHWC, float32.
            chunk = numpy.ascontiguousarray(
                numpy.transpose(chunk, (0, 2, 3, 1)).astype(numpy.float32)
            )
            feats = model(chunk, training=False)
            if hasattr(feats, "numpy"):
                feats = feats.numpy()
            outs.append(feats)
    return numpy.concatenate(outs, axis=1)


async def main():
    with pynng.Rep0(listen=address, recv_timeout=300) as sock:
        print(f"DeepProfiler server listening on {address}", flush=True)
        async with trio.open_nursery() as nursery:
            responder_curried = partial(responder, setup=setup)
            nursery.start_soon(responder_curried, sock)


if __name__ == "__main__":
    try:
        trio.run(main)
    except KeyboardInterrupt:
        pass
