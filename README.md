# llama.cpp CUDA on Jetson

Two CUDA prefill optimizations tested on Jetson Orin Nano Super.

- **Residual fusion** computes the residual sum and RMSNorm with weight scaling in one kernel, keeping both outputs available to the graph.
- **RoPE lookup** computes rotation coefficients once per block and shares them across four attention heads in MRoPE/IMRoPE.

| Benchmark | Baseline | Optimized | Latency reduction |
| --- | ---: | ---: | ---: |
| Residual fusion, FP32 512 x 2560 | 467.55 µs | 340.53 µs | 27.17% |
| RoPE, best 512-token FP32 prefill case | 180.27 µs | 93.94 µs | 47.89% |
| Combined TTFT, 1,024-token text | 1,528.04 ms | 1,497.07 ms | 2.03% |
| Combined TTFT, single image | 1,707.34 ms | 1,687.90 ms | 1.14% |

TTFT is the median time to the first streamed token on Qwen3-VL-4B (Q4_K_M), with 16 requests per variant and input type.

[CUDA patches](patches) · [Build and reproduce](benches/jetson-cuda/README.md) · [Results](benches/jetson-cuda/results.json) · [Upstream llama.cpp](https://github.com/ggml-org/llama.cpp/tree/7d7f0287530bc8981690f361d8c1627dbae1c99a)
