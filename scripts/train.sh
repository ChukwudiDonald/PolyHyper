#!/bin/bash
set -e
unset $CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0,1,2,3
# trap "echo 'Killing all child processes...'; kill 0" SIGINT SIGTERM EXIT

BASE_DIR="$(cd "$(dirname "$0")"/../ && pwd)"

DEFAULT_DATA="$BASE_DIR/data"
DEFAULT_CONFIG="$BASE_DIR/configs"
DEFAULT_CODE="$BASE_DIR/src"
DEFAULT_LOGS="$BASE_DIR/logs"
DEFAULT_CKPT="$BASE_DIR/checkpoints"

DATA="$DEFAULT_DATA"
CONFIG="$DEFAULT_CONFIG"
CODE="$DEFAULT_CODE"
LOGS="$DEFAULT_LOGS"
CKPT="$DEFAULT_CKPT"


while getopts ":d:c:s:" opt; do
    case $opt in
    d)
    DATA="$OPTARG"
    ;;
    c)
    CONFIG="$OPTARG"
    ;;
    s)
    CODE="$OPTARG"
    ;;
    \?)
      echo "Invalid option: -$OPTARG" >&2
      ;;
    :)
      echo "Option -$OPTARG requires an argument." >&2
      ;;
    esac
done

PROJECT_ROOT_PATH="$(cd "$(dirname "$0")/.." && pwd)"

export BASE_DIR="$BASE_DIR"
export DATA_PATH="$DATA"
export CONFIG_PATH="$CONFIG"
export PYTHONPATH="$PROJECT_ROOT_PATH/src"
export LOGS_PATH="$LOGS"
export CKPT_PATH="$CKPT"

declare -A EXPERIMENTS

# EXPERIMENTS["experiment1"]="dataset.drug.encoding.do_encoding=false \
#   dataset.sides.encoding.do_encoding=false \
#   dataset.drug.retrieve_smiles=false \
#   model.lr=5e-3 \
#   dataset.train_batch_size=16384"

#  EXPERIMENTS["experiment2_neg1_nocross"]="dataset.drug.encoding.do_encoding=false \
#   dataset.sides.encoding.do_encoding=false \
#   dataset.drug.retrieve_smiles=false \
#   model.lr=1e-2 \
#   model.gpu_no=3 \
#   dataset.val_batch_size=256 \
#   dataset.test_batch_size=256 \
#   model.neg_per_pos=1 \
#   dataset.train_batch_size=16384"


  # EXPERIMENTS["experiment3"]="dataset.drug.encoding.do_encoding=false \
  # dataset.sides.encoding.do_encoding=false \
  # dataset.drug.retrieve_smiles=false \
  # model.lr=5e-3 \
  # model.gpu_no=3 \
  # dataset.train_batch_size=2048"

  # EXPERIMENTS["bt8192_bvt256_neg1_lr13_cross"]="dataset.drug.encoding.do_encoding=false \
  # dataset.sides.encoding.do_encoding=false \
  # dataset.drug.retrieve_smiles=false \
  # model.lr=1e-3 \
  # model.gpu_no=3 \
  # dataset.val_batch_size=256 \
  # dataset.test_batch_size=256 \
  # model.do_cross_attention=true \
  # model.neg_per_pos=1 \
  # dataset.train_batch_size=8192"

  # EXPERIMENTS["bt8192_bvt256_neg1_lr13_nocross"]="dataset.drug.encoding.do_encoding=false \
  # dataset.sides.encoding.do_encoding=false \
  # dataset.drug.retrieve_smiles=false \
  # model.lr=1e-3 \
  # model.gpu_no=0 \
  # dataset.val_batch_size=256 \
  # dataset.test_batch_size=256 \
  # model.do_cross_attention=false \
  # model.neg_per_pos=1 \
  # dataset.train_batch_size=8192"

  # EXPERIMENTS["bt8192_bvt256_neg1_lr13_nocross_nohyper"]="dataset.drug.encoding.do_encoding=false \
  # dataset.sides.encoding.do_encoding=false \
  # dataset.drug.retrieve_smiles=false \
  # model.lr=1e-3 \
  # model.gpu_no=2 \
  # model.split_strategy=cold_both \
  # dataset.val_batch_size=256 \
  # dataset.test_batch_size=256 \
  # model.do_cross_attention=false \
  # model.neg_per_pos=1 \
  # dataset.train_batch_size=8192"

  # EXPERIMENTS["bt8192_bvt256_neg1_lr13_nocross_nohyper_model_noopt"]="dataset.drug.encoding.do_encoding=false \
  # dataset.sides.encoding.do_encoding=false \
  # dataset.drug.retrieve_smiles=false \
  # model.lr=1e-3 \
  # model.gpu_no=2 \
  # model.split_strategy=random \
  # dataset.val_batch_size=256 \
  # dataset.test_batch_size=256 \
  # model.do_cross_attention=false \
  # model.neg_per_pos=1 \
  # dataset.train_batch_size=8192"

EXPERIMENTS["bt8192_bvt256_neg1_lr13_nocross_nohyper_50neg_valid_bothfinetuned"]="dataset.drug.encoding.do_encoding=false \
  dataset.sides.encoding.do_encoding=false \
  dataset.drug.retrieve_smiles=false \
  model.lr=1e-3 \
  model.gpu_no=3 \
  model.epochs=100 \
  model.split_strategy=random \
  dataset.val_batch_size=256 \
  dataset.test_batch_size=256 \
  model.do_cross_attention=false \
  model.neg_per_pos=1 \
  dataset.train_batch_size=8192"


for NAME in "${!EXPERIMENTS[@]}"; do
  RUN_ID="$(date +%Y%m%d_%H%M%S)_$RANDOM"
  EXPERIMENT_NAME="${RUN_ID}|${NAME}"
  LOGS_OUTDIR="$LOGS_PATH/$EXPERIMENT_NAME"
  CKPT_OUTDIR="$CKPT_PATH/$EXPERIMENT_NAME"
  mkdir -p "$LOGS_OUTDIR" "$CKPT_OUTDIR"
  
  echo "--------------------- ▶️ Running experiment $EXPERIMENT_NAME --------------------- "

  python3 -m train \
    ${EXPERIMENTS[$NAME]} \
    experiment.id=$EXPERIMENT_NAME \
    paths.last_checkpoint=${LOGS_OUTDIR}/last_ckpt.pt \
    paths.best_checkpoint=${LOGS_OUTDIR}/best_ckpt.pt \
    paths.save_model_end=${LOGS_OUTDIR}/mlp_model.pt \
    paths.metrics=${LOGS_OUTDIR}/metrics.csv \
    > "$LOGS_OUTDIR/train.log" 2>&1 &
done

wait