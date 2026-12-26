#!/bin/sh
# What int8 weights do to the task, on a free Kaggle or Colab GPU machine: train seed 2, score the tuned
# model with the engine's rounding copied onto the GPU (400 breaks), then run the real C++ engine
# with --int8 on as many of the same breaks as fit in the time limit.
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
trap 'status=$?; [ $status -eq 0 ] || tail -n 30 train.log int8.log export.log' EXIT

python -u -c "from breakproof import train_lora; train_lora.main(False, 2)" > train.log 2>&1
grep -E "^SUMMARY" train.log
python -u -c "from breakproof import train_lora; train_lora.main(adapter='dpo_adapter', int8=True)" > int8.log 2>&1
grep "^RESULT" int8.log
python engine/export.py Qwen/Qwen3-1.7B /tmp/model.bin --adapter dpo_adapter --tokens /tmp/tokens.bin > export.log 2>&1
sh engine/build.sh
python -u -m breakproof.score_on_task engine/engine /tmp/model.bin /tmp/tokens.bin traces_dpo.json \
    --probe probe_int8.json --hours "${HOURS:-7}"
