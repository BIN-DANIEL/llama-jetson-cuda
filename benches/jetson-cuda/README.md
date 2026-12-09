# Jetson CUDA benchmarks

I ran these on a Jetson Orin Nano Super. The baseline uses llama.cpp's existing RMSNorm + Mul fusion.

## Build

```sh
project="$PWD"
base=7d7f0287530bc8981690f361d8c1627dbae1c99a
git clone https://github.com/ggml-org/llama.cpp.git llama-optimized
git -C llama-optimized checkout --detach "$base"
git -C llama-optimized worktree add --detach "$project/llama-baseline" "$base"
git -C llama-optimized apply "$project"/patches/*.patch
for src in llama-baseline llama-optimized; do
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87
  cmake --build "$src/build" --target llama-server test-backend-ops -j 4
done
```

## Correctness and kernel timing

```sh
./llama-optimized/build/bin/test-backend-ops test -b CUDA0 -o ROPE
```

```sh
repo="$PWD"
cuda=/usr/local/cuda
for variant in baseline optimized; do
  src="$repo/llama-$variant"
  bin="$src/build/bin"
  for target in fusion-test fusion-bench; do
    c++ -O2 -std=c++17 -I"$src/ggml/include" -I"$cuda/include" \
      "$repo/benches/jetson-cuda/$target.cpp" -L"$bin" -Wl,-rpath,"$bin" \
      -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lggml -lggml-cuda -lggml-base -lcudart \
      -o "$bin/$target"
  done
  LD_LIBRARY_PATH="$bin" "$bin/fusion-test"
  LD_LIBRARY_PATH="$bin" nsys profile --trace=cuda --cuda-graph-trace=graph \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "fusion-$variant" "$bin/fusion-bench" 512
  nsys export --type sqlite -o "fusion-$variant.sqlite" "fusion-$variant.nsys-rep"
done
```

Compare median `(end - start) / 1000` from `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` in the two exports. Each case uses 100 warmup iterations and records 1,000 iterations. The original result includes both run orders.

For RoPE, repeat the following command three times per build and compare the medians of the displayed per-case times:

```sh
params='type=f32,ne_a=.(128,12|256,16),512,1.,n_dims=.*mode=(8|40).*ff=0,v=0,inplace=0'
for src in llama-baseline llama-optimized; do
  "$src/build/bin/test-backend-ops" perf -b CUDA0 -o ROPE -p "$params" --output console
done
```

## End-to-end TTFT

Use the same Qwen3-VL-4B-Instruct Q4_K_M model and Q8_0 multimodal projector with both builds.

```sh
python3 benches/jetson-cuda/ttft.py llama-baseline/build/bin llama-optimized/build/bin \
  /path/to/model.gguf /path/to/mmproj.gguf /tmp/jetson-ttft
```

This runs A/B/B/A with a generated 768 x 768 image and prompt caching off. For the saved numbers, I used the same server binary and swapped the CUDA library.
