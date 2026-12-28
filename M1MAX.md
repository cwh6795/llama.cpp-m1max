# llama.cpp for M1 Max: NemoChonk Nano 95B (Mistral 5 Nano)

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at `b13526` with Metal changes that make one model faster on Apple7 GPUs. Not affiliated with the llama.cpp project.

Measured on an M1 Max (32-core GPU, 64 GB) with NemoChonk Nano 95B A7B MXFP4, `-ub 1024`, thinking high, MTP off:

| | b13526 | this branch |
|---|---|---|
| read the first ~272K tokens (1 run) | 1503 s | 568 s |
| read the first 49K tokens | 181 s | 93 s |
| write, short prompt | 33.6 tok/s | 40.9 tok/s |
| write after 2.9K tokens | 32.5 tok/s | 39.4 tok/s |
| read a picture of the largest size (2.2K tokens) | not measured | 10.9 s |

All of `test-backend-ops` passes on this machine for the last source commit (23917/23917). The 272K and writing rows were measured before the picture encoder change, the 272K row also before the bf16 fix in the `mul_mm_id` commit.

## Limits

- Tested with this model and this machine only.
- Some kernels add in a different order, so answers can differ from upstream. Accuracy was checked against double precision.
- mxfp4 expert multiplications use half intermediates before Apple9 (largest value 65504). The largest input seen with this model was 124, in a text of about 5.5K tokens. Check the range before using other mxfp4 models.
- The commits are split by feature. Only the last source commit was built and tested as a whole.

## Build

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build llama-server test-backend-ops
build/bin/test-backend-ops test -b MTL0
```
