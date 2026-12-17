#!/usr/bin/env bash
# V900 single-device and EP8 smoke tests with synthetic data. Activate the TE environment first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_USE_CUTLASS_GROUPED_GEMM=1
export NVTE_USE_CUTLASS_GROUPED_GEMM_RTC=1
export NVTE_FORCE_RTC_NO_FALLBACK=1

case "${V900_DTYPE:-mxfp8}" in
  mxfp8) precision=(--fp8-format e4m3 --fp8-recipe mxfp8 --dsa-indexer-precision mxfp8
                    --moe-megakernel-backend te_mxfp8) ;;
  bf16) precision=(--dsa-indexer-precision bf16) ;;
  *) echo "V900_DTYPE must be bf16 or mxfp8" >&2; exit 2 ;;
esac

ranks=1
experts=8
batch=(--seq-length 2048 --max-position-embeddings 2048 --micro-batch-size 4 --global-batch-size 4)
case "${1:-chain}" in
  chain|wide|ep8)
    pattern=VEVEVEVEVEVE
    ratios='[0,0,2,0,2,0,1,0,1,0,1,0]'
    kv=(2 6)
    idx=(2 6 8)
    source_id=6
    ;;
  schedule)
    pattern="$(printf 'VE%.0s' {1..40})"
    ratios='([0,0]*2+[2,0]*18+[1,0]*20)'
    kv=(4 16 28 40)
    idx=(4 16 28 40 48 56 64 72)
    source_id=40
    ;;
  *) echo "Usage: bash pretrain_v900.sh [chain|schedule|wide|ep8] [iters]" >&2; exit 2 ;;
esac
if [[ "${1:-chain}" == wide || "${1:-chain}" == ep8 ]]; then
  lr="${LR:-0.00001}"
  dims=(--hidden-size 5120 --num-attention-heads 64 --q-lora-rank 1280 --v-head-dim 512
        --output-projection-groups 8 --output-projection-lora-rank 1024
        --csa2-candidate-topk-blocks 128 --csa2-candidate-block-size 8
        --dsa-indexer-n-heads 32 --dsa-indexer-topk 512 --dsa-indexer-use-sparse-loss
        --moe-router-topk 6 --moe-ffn-hidden-size 2304 --moe-shared-expert-intermediate-size 2304
        --moe-router-topk-scaling-factor 1.5 --activation-func-clamp-value 10.0
        --moe-router-load-balancing-type seq_aux_loss --moe-aux-loss-coeff 0.0001
        --norm-epsilon 0.000001 --csa-compress-rotary-base 160000 --rotary-base 10000
        --mscale 0.0 --mscale-all-dim 0.0 --rotary-scaling-factor 16
        --original-max-position-embeddings 65536)
  if [[ "$1" == ep8 ]]; then
    [[ "${V900_DTYPE:-mxfp8}" == mxfp8 ]] || { echo "ep8 requires V900_DTYPE=mxfp8" >&2; exit 2; }
    ranks=8
    experts=48
    batch=(--seq-length 4096 --max-position-embeddings 65536 --micro-batch-size 1
           --global-batch-size "$((8 * ${GA:-1}))")
    dims+=(--expert-model-parallel-size 8 --expert-tensor-parallel-size 1
           --moe-router-force-load-balancing --mhc-sinkhorn-iterations 20 --mhc-epsilon 1e-6
           --log-throughput --timing-log-level 1)
    export CUDA_DEVICE_MAX_CONNECTIONS=8
    export NVTE_MOE_MX_FUSION="${NVTE_MOE_MX_FUSION:-two}" NVTE_MOE_MX_SOURCE="${NVTE_MOE_MX_SOURCE:-1}"
    export NVTE_V900_MAIN_GRAD="${NVTE_V900_MAIN_GRAD:-1}" NVTE_V900_INDEXER="${NVTE_V900_INDEXER:-1}"
    export V41_P0="${V41_P0:-both}" V41_MHC_TRITON="${V41_MHC_TRITON:-1}"
    export V41_PARTIAL_ROPE="${V41_PARTIAL_ROPE:-1}" V41_QSA_BWD="${V41_QSA_BWD:-1}"
  else
    dims+=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 2)
  fi
else
  lr="${LR:-0.0001}"
  dims=(--hidden-size 256 --num-attention-heads 8 --q-lora-rank 128 --v-head-dim 128
        --output-projection-groups 4 --output-projection-lora-rank 64
        --csa2-candidate-topk-blocks 16 --csa2-candidate-block-size 32
        --dsa-indexer-n-heads 8 --dsa-indexer-topk 128
        --moe-router-topk 2 --moe-ffn-hidden-size 256 --moe-shared-expert-intermediate-size 256
        --moe-router-load-balancing-type none)
fi
python -m torch.distributed.run --standalone --nproc-per-node="$ranks" pretrain_hybrid.py \
  --dsv4-version v4.1 --hybrid-layer-pattern "$pattern" --num-layers "${#pattern}" \
  "${dims[@]}" --multi-latent-attention --qk-pos-emb-head-dim 64 --qk-layernorm \
  --normalization RMSNorm --csa-compress-ratios "$ratios" --csa-window-size 128 \
  --csa2-kv-source-layers "${kv[@]}" --csa2-index-source-layers "${idx[@]}" \
  --csa2-candidate-source-layer "$source_id" --dsa-indexer-head-dim 128 \
  --no-dsa-indexer-rotate-activation --dsa-kernel-backend none \
  --dsa-indexer-loss-coeff 0.01 \
  --enable-mhc-connections --mhc-single-pass --mhc-num-residual-streams 4 \
  --num-experts "$experts" --moe-router-dtype fp32 \
  --moe-router-score-function sqrtsoftplus --moe-router-enable-expert-bias \
  --moe-grouped-gemm "${precision[@]}" \
  --moe-token-dispatcher-type alltoall --swiglu --disable-bias-linear \
  --attention-dropout 0 --hidden-dropout 0 --bf16 \
  --no-rope-fusion --no-gradient-accumulation-fusion --no-bias-swiglu-fusion \
  "${batch[@]}" --train-iters "${2:-3}" --lr "$lr" --log-interval 1 \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 256 --seed 410 \
  --eval-interval 1000 --eval-iters 0 --num-workers 0 \
  --no-create-attention-mask-in-dataloader --untie-embeddings-and-output-weights "${@:3}"
