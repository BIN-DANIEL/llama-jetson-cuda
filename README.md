# llama.cpp on Jetson

I tried two CUDA changes in llama.cpp on a Jetson Orin Nano Super.

- Fused residual addition, RMSNorm, and weight multiplication. About 27% less time for those ops.
- Shared RoPE coefficients across attention heads. Up to 47.9% less time for the RoPE kernel.

With both changes, Qwen3-VL-4B's median time to first token dropped 2.03% on 1,024-token text and 1.14% on a single image.
