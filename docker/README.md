# Serve with vLLM

This image pairs the Linux x86-64 UTQ wheel with stock vLLM 0.15.1. Use a complete checkpoint
whose architecture that version recognizes, such as Qwen3-8B. Qwen4 needs a compatible runtime.
Install the NVIDIA Container Toolkit on the host. From the repository root, run

```bash
docker build -f docker/Dockerfile.vllm -t utq-vllm:0.15.1 docker
docker run --rm --gpus all --shm-size 8g -p 127.0.0.1:8000:8000 \
  -v "$PWD/model-utq:/model:ro" utq-vllm:0.15.1
```

The port publishes on loopback. The container reads the mounted checkpoint without Hub credentials.
Check the [runtime matrix](../docs/runtime-matrix.md) before changing the image or model.
