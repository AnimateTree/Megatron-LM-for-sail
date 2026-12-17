# DeepSeek V4.1 Flash on M890P

The recipe launches `pretrain_hybrid.py` using torchrun and the Megatron modules in this checkout.
It uses BF16 random initialization, an indexed GPT dataset, inter-document masking,
Megatron-FSDP v1, DeepEP dispatch, TP1, PP1, and a microbatch size of one.

| MODE | Nodes × devices | Blocks | Experts | Sequence | CP | EP | GBS | Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full | 8 × 8 | 40 | 384 | 32768 | 16 | 64 | 96 | 10 |
| smoke | 1 × 8 | 9 | 16 | 4096 | 2 | 8 | 4 | 3 |

Both use the release hidden size, head dimensions and two Engram lookups.
The smoke configuration reduces table capacity and keeps original blocks
0, 1, 2, 3, 14, 20, 21, 24 and 25. It checks the training path. Use full mode
without profiling for throughput measurements.

## Running the recipe

Use the PPU PyTorch 2.13 runtime with DeepEP 2.2.2, FlashMLA 2.1.0 and
Transformer Engine 2.21.0. Start from the repository root in the container.
Provide the absolute indexed dataset prefix without the file extension and
the token map matching the 99,092-entry compressed vocabulary.

```bash
export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1
export DATA_PATH=/shared/datasets/fixed
export ENGRAM_TOKEN_MAP=/shared/assets/engram-map.pt
export OUT=/shared/runs/dsv41-smoke-01
recipe=examples/moe_recipes/deepseek_v41_flash/m890p/run.sh
MODE=smoke bash "$recipe"
```

For full training, run the following on each of eight available nodes.
Use the same output path and rendezvous address on all nodes. Set
`NODE_RANK` to the node's unique index from 0 to 7. Choose a fresh output
directory for every job. The launcher does not reserve or check devices.

```bash
export MASTER_ADDR=train-node-0 MASTER_PORT=24681
export NODE_RANK=0
export OUT=/shared/runs/dsv41-full-01
MODE=full bash "$recipe" --print-args
MODE=full bash "$recipe"
```

The launcher writes the resolved arguments and log per node to `OUT`.
Use `STEPS` and `GBS` to override the defaults. Set `ASYS=1` to capture
the second update on rank 0 using Megatron's profiler range. The default
affinity assumes 128 physical CPU cores with devices 0–3 on NUMA node 1
and 4–7 on node 0. Set `BIND_CPU=0` for a different topology and adjust
`MCORE_STREAMED_ADAMW_THREADS` as appropriate.

## Implementation

- `MCORE_CSA2_CHUNK_NATIVE_INDEXER=1` with `MCORE_CSA2_FUSED_INDEXER=1`
  selects the tiled FP32 scorer and fused dense KL teacher for the supported
  packed shapes. The teacher uses BF16 inputs and FP32 matrix product outputs.
- `DSV41_NATIVE_ATTENTION_BACKWARD=1`, `MCORE_CSA_FUSED_KV_BACKWARD=1` and
  `MCORE_CSA_BF16_KV_BACKWARD=1` select compact gathers and combined KV gradients.
- `--optimizer-streamed-adamw` enables chunked FP32 master parameters and
  moments with three pinned transfer buffers in each direction. This path
  targets BF16 Megatron-FSDP v1 with precision-aware distributed AdamW and
  CPU offload. Distributed optimizer checkpoint save and restore are unsupported.
- The recipe fixes the TE grouped GEMM tile and uses manual garbage collection
  once per optimizer step. The Megatron defaults for other recipes are unchanged.
