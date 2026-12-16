#!/usr/bin/env bash
# Fixed training recipe; trailing CLI arguments override these defaults.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

exec "${REPO_ROOT}/scripts/train_model.sh" \
  --model-name flumina \
  --model-variant m \
  --dataset-name AMOS-2022 \
  --data-path "${DATA_PATH:-data}" \
  --run-id "${RUN_ID:-flumina_m_amos2022}" \
  --log-root "${LOG_ROOT:-runs}" \
  --base-lr "${BASE_LR:-3e-4}" \
  --weight-decay "${WEIGHT_DECAY:-5e-2}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --crop-size "${CROP_X:-64}" "${CROP_Y:-160}" "${CROP_Z:-192}" \
  --num-epochs "${NUM_EPOCHS:-1000}" \
  --iter-per-epoch "${ITER_PER_EPOCH:-250}" \
  --validation-start-epoch "${VALIDATION_START_EPOCH:-720}" \
  --validation-interval "${VALIDATION_INTERVAL:-20}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL:-200}" \
  --top-k "${TOP_K:-10}" \
  --evaluation-top-k "${EVALUATION_TOP_K:-10}" \
  --seed "${SEED:-42}" \
  --in-channels 1 \
  --num-classes 16 \
  --num-workers "${NUM_WORKERS:-4}" \
  --prefetch-factor "${PREFETCH_FACTOR:-1}" \
  --device "${DEVICE:-cuda}" \
  --mixed-precision "${MIXED_PRECISION:-bf16}" \
  --compile \
  --adam-beta1 ${ADAM_BETA1:-0.9} \
  --adam-beta2 ${ADAM_BETA2:-0.98} \
  --optimizer-eps ${OPTIMIZER_EPS:-1e-8} \
  --warmup-ratio ${WARMUP_RATIO:-0.05} \
  --warmup-lr ${WARMUP_LR:-1e-5} \
  --min-lr ${MIN_LR:-1e-6} \
  --grad-clip ${GRAD_CLIP:-1} \
  --use-ema \
  --ema-decay "${EMA_DECAY:-0.999}" \
  --inference_augument "${INFERENCE_AUGUMENT:-True}" \
  --progress \
  "$@"
