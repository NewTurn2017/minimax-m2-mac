# MiniMax M2 on Apple Silicon (M5 Pro Max 128GB)

Workspace for researching and optimizing MiniMax-M2 inference on a MacBook Pro
M5 Pro Max with 128 GB unified memory, based on Unsloth's documentation and
quantized model releases.

## Goals

- Deeply analyze Unsloth's MiniMax-M2 docs and recommended quantizations
- Pick the optimal quant (GGUF/MLX) for 128 GB unified memory headroom
- Stand up a reproducible local serving stack (llama.cpp / LM Studio / MLX)
- Tune context length, KV cache, threading, and Metal offload for M5 Pro Max
- Benchmark tokens/sec, TTFT, and memory pressure

Status: planning.
