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

Writing in a long conversation, before and after the last three source commits (330K context, text continuation without thinking, 300 tokens, 2 runs each; b13526 was not measured at these lengths):

| tokens in the cache | before | after |
|---|---|---|
| 30K | 36.2 / 36.1 tok/s | 38.1 / 38.1 tok/s |
| 100K | 34.2 / 34.1 | 36.6 / 36.6 |
| 200K | 31.1 / 31.5 | 35.3 / 35.3 |
| 300K | 31.0 / 30.5 | 34.1 / 34.1 |

All of `test-backend-ops` passes on this machine for the last Metal commit (23956/23956, 39 of them new). The first table was measured before these commits, its 272K and writing rows also before the picture encoder change, the 272K row also before the bf16 fix in the `mul_mm_id` commit.

Going back in a conversation (350K context, 12 tool calls per user message, 1 run). This model can only resume from a saved checkpoint (54 MiB each, per slot):

| tokens read again | before, `-ctxcp 8` | this branch, `-ctxcp 6` |
|---|---|---|
| continue | 28 | 28 |
| go back to the last user message | 35718 (71 s) | 14 (0.2 s) |

The two runs used conversations of slightly different lengths. With `-ctxcp N` (N >= 4) the newest N-3 user messages can be resumed from. The default of 32 can take 1.7 GiB per slot.

## Limits

- Tested with this model and this machine only.
- Some kernels add in a different order, so answers can differ from upstream. Accuracy was checked against double precision.
- mxfp4 expert multiplications use half intermediates before Apple9 (largest value 65504). The largest input seen with this model was 124, in a text of about 5.5K tokens. Check the range before using other mxfp4 models.
- The q8_0 picture encoder works since the f32 change, but it read very small Korean text slightly worse than bf16.
- The commits are split by feature. Only the last Metal commit and the last source commit were built and tested as a whole.

## Build

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build llama-server test-backend-ops
build/bin/test-backend-ops test -b MTL0
```
