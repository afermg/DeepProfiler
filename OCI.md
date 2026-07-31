# DeepProfiler Nahual OCI image

Build the reproducible archive and load it into Podman or Docker:

```console
nix build .#oci-image
podman load < result                         # or: docker load < result
```

The image is tagged `nahual/deepprofiler:local` and listens on TCP port 5555.
The default ResNet50V2 ImageNet weights are fetched by Keras on first setup, so
persist `/tmp/nahual` as a model cache:

```console
podman run --rm --device nvidia.com/gpu=all -p 5555:5555 \
  -v nahual-deepprofiler-cache:/tmp/nahual nahual/deepprofiler:local
```

For Docker, replace the CDI device option with `--gpus all`. CPU operation is
supported. With Nahual and NumPy installed on the host, run the full inference
check (including the five-channel/multi-pass path):

```console
NAHUAL_DEVICE=cpu python oci/smoke_test.py
```

A custom Keras checkpoint can be mounted read-only and selected with the
`weights` setup parameter. Only load checkpoints from trusted sources.
