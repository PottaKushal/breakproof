#!/bin/sh
# Trains and scores several seeds on a machine with two GPUs (Kaggle's free T4 x2), two at a time,
# then re-scores the first seed's saved adapter to check that it can be loaded again.
#   sh notebooks/run_seeds.sh 2 3 4 5
# Each seed gets its own folder next to the repository, with its log, adapters and lora_results.json.
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$repo")
first=$1

train() {  # seed, gpu
    rm -rf "$root/seed$1"
    cp -r "$repo" "$root/seed$1"
    (cd "$root/seed$1" && CUDA_VISIBLE_DEVICES=$2 python -u -c \
        "from breakproof import train_lora; train_lora.main(False, $1)" > log.txt 2>&1)
}

while [ $# -gt 0 ]; do
    train "$1" 0 &
    if [ $# -gt 1 ]; then
        train "$2" 1 &
        done_seeds="$1 $2"
        shift 2
    else
        done_seeds="$1"
        shift
    fi
    wait
    for s in $done_seeds; do
        echo "SEED $s"
        grep -E "^(SUMMARY|KINDS|OUTCOMES)" "$root/seed$s/log.txt" || tail -n 20 "$root/seed$s/log.txt"
    done
done

echo "RELOAD seed $first"
cd "$root/seed$first" && CUDA_VISIBLE_DEVICES=0 python -u -c \
    "from breakproof import train_lora; train_lora.main(adapter='dpo_adapter')" | grep "^RESULT"
