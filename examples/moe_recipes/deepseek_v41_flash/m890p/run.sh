#!/usr/bin/env bash
# Run one node of the full 8x8 M890P benchmark, or an 8-device integration check.
set -euo pipefail
export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
if [[ ${1:-} == --rank ]]; then
    shift
    prefix=()
    # On these dual-socket hosts, devices 0-3 are attached to NUMA 1, 4-7 to NUMA 0.
    if [[ ${BIND_CPU:-1} == 1 ]]; then
        start=$(( (1 - LOCAL_RANK / 4) * 64 + LOCAL_RANK % 4 * 16 ))
        prefix=(taskset -c "$start-$((start+15))")
    fi
    if [[ ${ASYS:-0} == 1 && $RANK == 0 ]]; then
        export PPU_LIB_PERF_INSTRUMENT=1 MCORE_COMPONENT_NVTX=1
        prefix+=(asys profile -t hggc,hgtx -s none --capture-range=hggcProfilerApi
                 --capture-range-end=stop -o "$OUT/rank0")
    fi
    exec "${prefix[@]}" python -u "$repo/pretrain_hybrid.py" "$@"
fi

: "${DATA_PATH:?set DATA_PATH to an indexed GPT dataset prefix}"
: "${ENGRAM_TOKEN_MAP:?set ENGRAM_TOKEN_MAP to the released token map}"
: "${OUT:?set OUT to a new shared output directory}"
[[ -r $DATA_PATH.bin && -r $DATA_PATH.idx && -r $ENGRAM_TOKEN_MAP ]] || {
    echo "Missing indexed dataset or Engram token map" >&2
    exit 2
}
export PYTHONPATH="$repo:$repo/megatron/core/distributed/fsdp/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export DSV41_NATIVE_INDEXER=1 MCORE_CSA2_CHUNK_NATIVE_INDEXER=1 MCORE_CSA2_FUSED_INDEXER=1
export DSV41_NATIVE_ATTENTION_BACKWARD=1 MCORE_CSA_FUSED_KV_BACKWARD=1 MCORE_CSA_BF16_KV_BACKWARD=1
export MCORE_MOE_SWIGLU_PREWARM=1 MCORE_TE_PERMUTE_BLOCK_SIZE=2048 MCORE_ENGRAM_FUSED_GATE=1
export MCORE_STREAMED_ADAMW_THREADS=${MCORE_STREAMED_ADAMW_THREADS:-14}
export NVTE_GG_FORCE_TILE=256,256,64,3
unset CUDA_DEVICE_MAX_CONNECTIONS TORCH_COMPILE_DISABLE

case ${MODE:-full} in
    full)
        : "${NODE_RANK:?set NODE_RANK to 0..7}" "${MASTER_ADDR:?set MASTER_ADDR to node zero}"
        nnodes=8
        steps=${STEPS:-10}
        batch=${GBS:-96}
        shape=(
            --num-layers 80
            --hybrid-layer-pattern VEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVEVE
            --csa-compress-ratios '[0,0,0,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0]'
            --csa2-kv-source-layers 4 16 28 40
            --csa2-index-source-layers 4 16 28 40 48 56 64 72
            --csa2-candidate-source-layer 40
            --num-experts 384
            --seq-length 32768
            --context-parallel-size 16
            --expert-model-parallel-size 64
            --engram-config "$here/engram_config.json"
        )
        ;;
    smoke)
        # Original logical blocks 0,1,2,3,14,20,21,24,25 with reduced expert/table counts.
        nnodes=1
        NODE_RANK=0
        MASTER_ADDR=127.0.0.1
        steps=${STEPS:-3}
        batch=${GBS:-4}
        shape=(
            --num-layers 18
            --hybrid-layer-pattern VEVEVEVEVEVEVEVEVE
            --csa-compress-ratios '[0,0,0,0,2,0,2,0,2,0,1,0,1,0,1,0,1,0]'
            --csa2-kv-source-layers 4 8 10
            --csa2-index-source-layers 4 8 10 14
            --csa2-candidate-source-layer 10
            --num-experts 16
            --seq-length 4096
            --context-parallel-size 2
            --expert-model-parallel-size 8
            --engram-config "$here/engram_smoke.json"
        )
        ;;
    *) echo "MODE must be full or smoke" >&2; exit 2 ;;
esac

args=(
    "${shape[@]}"
    --optimizer-streamed-adamw
    --data-path "$DATA_PATH"
    --data-cache-path "$OUT/cache"
    --engram-token-map "$ENGRAM_TOKEN_MAP"
    --global-batch-size "$batch"
    --train-iters "$steps"
    --multi-latent-attention
    --qk-layernorm
    --no-dsa-indexer-rotate-activation
    --enable-mhc-connections
    --mhc-single-pass
    --bf16
    --swiglu
    --disable-bias-linear
    --no-rope-fusion
    --no-gradient-accumulation-fusion
    --no-masked-softmax-fusion
    --untie-embeddings-and-output-weights
    --no-create-attention-mask-in-dataloader
    --moe-router-enable-expert-bias
    --dataloader-inter-document-masking
    --split 100,0,0
    --dsv4-version v4.1
    --hidden-size 5120
    --num-attention-heads 64
    --q-lora-rank 1280
    --v-head-dim 512
    --qk-pos-emb-head-dim 64
    --output-projection-groups 8
    --output-projection-lora-rank 1024
    --normalization RMSNorm
    --norm-epsilon 1e-20
    --rotary-base 10000
    --csa-compress-rotary-base 160000
    --rotary-scaling-factor 16
    --original-max-position-embeddings 65536
    --mscale 0
    --mscale-all-dim 0
    --csa-window-size 128
    --dsa-indexer-n-heads 32
    --dsa-indexer-head-dim 128
    --dsa-indexer-topk 512
    --dsa-kernel-backend cudnn
    --dsa-indexer-loss-coeff 0.01
    --moe-router-topk 6
    --moe-ffn-hidden-size 2304
    --moe-shared-expert-intermediate-size 2304
    --moe-router-score-function sqrtsoftplus
    --moe-router-topk-scaling-factor 1.5
    --moe-router-dtype fp32
    --moe-router-load-balancing-type none
    --activation-func-clamp-value 10.0
    --moe-token-dispatcher-type flex
    --attention-dropout 0
    --hidden-dropout 0
    --attention-backend auto
    --max-position-embeddings 1048576
    --micro-batch-size 1
    --lr 0.0001
    --lr-decay-style constant
    --tokenizer-type NullTokenizer
    --vocab-size 129280
    --eval-iters 0
    --eval-interval 10000
    --num-workers 0
    --log-interval 1
    --seed 1234
    --distributed-timeout-minutes 7
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --linear-cp-layout contiguous
    --attention-cp-layout contiguous
    --init-method-std 0.02
    --mhc-num-residual-streams 4
    --mhc-sinkhorn-iterations 20
    --mhc-epsilon 1e-06
    --dsa-indexer-precision bf16
    --csa2-candidate-block-size 8
    --csa2-candidate-topk-blocks 2048
    --use-megatron-fsdp
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
    --megatron-fsdp-enable-fine-grained-param-gather
    --megatron-fsdp-version 1
    --data-parallel-sharding-strategy optim_grads_params
    --ckpt-format fsdp_dtensor
    --moe-grouped-gemm
    --moe-router-fusion
    --use-fused-mhc
    --mhc-fused-backend triton
    --use-precision-aware-optimizer
    --megatron-fsdp-main-params-dtype auto
    --megatron-fsdp-main-grads-dtype auto
    --megatron-fsdp-grad-comm-dtype auto
    --moe-permute-fusion
    --expert-tensor-parallel-size 1
    --log-throughput
    --manual-gc
    --manual-gc-interval 1
    --lr-warmup-iters 1000
    --lr-warmup-init 1e-07
    --lr-decay-iters 10000
    --moe-flex-dispatcher-backend deepep
    --optimizer-cpu-offload
    --optimizer-offload-fraction 0.98
)
if [[ ${ASYS:-0} == 1 ]]; then
    args+=(--profile --profile-ranks 0 --profile-step-start 1 --profile-step-end 2)
fi
if [[ ${1:-} == --print-args ]]; then
    printf '%s\n' "${args[@]}"
    exit 0
fi
if (( $# != 0 )); then
    echo "Usage: bash run.sh [--print-args]" >&2
    exit 2
fi
mkdir -p "$OUT"
set -o noclobber
printf '%s\n' "${args[@]}" > "$OUT/args-node$NODE_RANK.txt"
exec torchrun --nnodes="$nnodes" --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" \
    --no-python bash "$here/run.sh" --rank "${args[@]}" > "$OUT/train-node$NODE_RANK.log" 2>&1
