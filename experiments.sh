#!/bin/bash
# Every run of the study is one line of the table below; this script submits it as one SLURM job (train.sbatch).
#
#   ./experiments.sh                 list the run IDs and submit nothing
#   ./experiments.sh S0-toy R0-bench submit exactly these runs
#
# Run it on the login node (ssh mn5) from ~/project1, a clean copy of origin/main (README, "Cluster").
# Nothing is submitted unless every check passes, so a refused call costs no GPU time.

# At most this many of our jobs wait or run on acc_training at a time (decided by Lukas and Moritz): the QoS has
# no per-user limit, but all course users share its 16 nodes with 64 GPUs, and 8 is an eighth of that.
# acc_debug needs no check of ours: SLURM allows one job per user there and denies the rest.
MAX_TRAINING_JOBS=8

# One line per run: ID, QoS, time limit (HH:MM:SS or D-HH:MM:SS), then the arguments of train.py.
# The script adds --run-id; the ID names the record directory results/<ID>/ and the job.
RUNS='
S0-toy                   acc_debug     00:10:00  --model standard --width 0.125 --toy --epochs 2 --warmup-epochs 1 --lr 0.05
S0-toy-v2                acc_debug     00:10:00  --model standard --width 0.125 --toy --epochs 2 --warmup-epochs 1 --lr 0.05
S0-bench                 acc_debug     00:30:00  --model standard --width 1 --epochs 3 --warmup-epochs 0 --lr 0.05 --augment
R0-bench                 acc_debug     00:30:00  --model residual --width 2 --epochs 3 --warmup-epochs 0 --lr 0.05 --se --augment
# Working learning rate: one grid for both models, 20 epochs in the overfitting configuration
# (no augmentation, dropout, weight decay or SE, the defaults of train.py); the highest best_val_acc wins.
S0-lr0.003               acc_training  00:40:00  --model standard --width 1 --epochs 20 --lr 0.003
S0-lr0.01                acc_training  00:40:00  --model standard --width 1 --epochs 20 --lr 0.01
S0-lr0.03                acc_training  00:40:00  --model standard --width 1 --epochs 20 --lr 0.03
S0-lr0.1                 acc_training  00:40:00  --model standard --width 1 --epochs 20 --lr 0.1
R0-lr0.003               acc_training  00:40:00  --model residual --width 2 --epochs 20 --lr 0.003
R0-lr0.01                acc_training  00:40:00  --model residual --width 2 --epochs 20 --lr 0.01
R0-lr0.03                acc_training  00:40:00  --model residual --width 2 --epochs 20 --lr 0.03
R0-lr0.1                 acc_training  00:40:00  --model residual --width 2 --epochs 20 --lr 0.1
# Underfitting and overfitting by capacity: S1 and R1 differ from S2 and R2 only in
# the width; 100 epochs, the learning rate chosen from the runs above, no regularization (the defaults).
S1                       acc_training  01:30:00  --model standard --width 0.125 --epochs 100 --lr 0.03
S2                       acc_training  01:30:00  --model standard --width 1 --epochs 100 --lr 0.03
R1                       acc_training  01:30:00  --model residual --width 0.125 --epochs 100 --lr 0.03
R2                       acc_training  01:30:00  --model residual --width 2 --epochs 100 --lr 0.03
# S1 and R1 memorized the training set (99.99% and 97.2% training accuracy), so they do not underfit; instead:
# a narrower network (w or k = 1/32, only the width differs from S2 and R2) and the w or k = 1/8 network with augmentation.
S1-w0.03125              acc_training  01:30:00  --model standard --width 0.03125 --epochs 100 --lr 0.03
R1-k0.03125              acc_training  01:30:00  --model residual --width 0.03125 --epochs 100 --lr 0.03
S1-aug                   acc_training  01:30:00  --model standard --width 0.125 --augment --epochs 100 --lr 0.03
R1-aug                   acc_training  01:30:00  --model residual --width 0.125 --augment --epochs 100 --lr 0.03
# S1-w0.03125 still overfit (79% of its parameters sit in the fully connected head), so three more runs at w = 1/32
# with dropout, augmentation or both: --dropout acts after the two hidden layers of the head (models.py).
S1-w0.03125-drop0.5      acc_training  01:00:00  --model standard --width 0.03125 --dropout 0.5 --epochs 100 --lr 0.03
S1-w0.03125-aug          acc_training  01:00:00  --model standard --width 0.03125 --augment --epochs 100 --lr 0.03
S1-w0.03125-aug-drop0.5  acc_training  01:00:00  --model standard --width 0.03125 --augment --dropout 0.5 --epochs 100 --lr 0.03
# Refinement: the overfitting models S2 and R2 with augmentation and weight decay, plus dropout 0.5 in the head of the
# standard CNN and squeeze-and-excitation in the residual CNN; a random search of 8 trials, where trial N draws the
# learning rate and weight decay log-uniformly from --lr-range and --wd-range, the same for both models (train.py).
S3-t1                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 1 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t2                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 2 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t3                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 3 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t4                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 4 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t5                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 5 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t6                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 6 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t7                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 7 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
S3-t8                    acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --trial 8 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t1                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 1 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t2                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 2 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t3                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 3 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t4                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 4 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t5                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 5 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t6                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 6 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t7                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 7 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
R3-t8                    acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --trial 8 --lr-range 0.01 0.1 --wd-range 5e-5 5e-3
# Capacity checks: the chosen search trial of each model (the highest best_val_acc among the
# trials that trained) at about 2.8 million parameters, a quarter of S3 and R3: w = 0.5 and k = 1.
# --lr and --weight-decay are copied from results/S3-t8/config.json and results/R3-t6/config.json; S4 and R4 are no trials.
S4                       acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817
R4                       acc_training  01:30:00  --model residual --width 1 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889
# Final candidates: the chosen search trial and its capacity check of each model, 3 seeds each;
# the size rule on the 3-seed means of best_val_acc fixes the final configuration: the smaller network, unless its
# mean is more than 1.3 points (the validation noise) below that of the larger one.
# Fresh seeds 1 to 3: seed 0 is in S3-t8, S4, R3-t6 and R4, and S3-t8 and R3-t6 were each chosen as the best of
# 8 trials, so their seed-0 values may be biased upward. --lr and --weight-decay as in S4 and R4.
S5-w1-s1                 acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 1
S5-w1-s2                 acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 2
S5-w1-s3                 acc_training  01:30:00  --model standard --width 1 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 3
S5-w0.5-s1               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 1
S5-w0.5-s2               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 2
S5-w0.5-s3               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 3
# Ablations of the standard CNN: the final configuration S5-w0.5 (the size rule on the 3-seed
# means) with exactly one component switched off per variant, 3 seeds each, the seeds of S5-w0.5.
S6-noaug-s1              acc_training  01:30:00  --model standard --width 0.5 --no-augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 1
S6-noaug-s2              acc_training  01:30:00  --model standard --width 0.5 --no-augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 2
S6-noaug-s3              acc_training  01:30:00  --model standard --width 0.5 --no-augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 3
S6-nodrop-s1             acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 1
S6-nodrop-s2             acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 2
S6-nodrop-s3             acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 3
S6-nowd-s1               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0 --seed 1
S6-nowd-s2               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0 --seed 2
S6-nowd-s3               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0 --seed 3
S6-nobn-s1               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --no-batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 1
S6-nobn-s2               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --no-batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 2
S6-nobn-s3               acc_training  01:30:00  --model standard --width 0.5 --augment --dropout 0.5 --no-batch-norm --epochs 100 --lr 0.016854111370741966 --weight-decay 0.004203006638945817 --seed 3
R5-k2-s1                 acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R5-k2-s2                 acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R5-k2-s3                 acc_training  01:30:00  --model residual --width 2 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
R5-k1-s1                 acc_training  01:30:00  --model residual --width 1 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R5-k1-s2                 acc_training  01:30:00  --model residual --width 1 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R5-k1-s3                 acc_training  01:30:00  --model residual --width 1 --augment --se --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
# Ablations of the residual CNN: the final configuration R5-k2 (the size rule on the 3-seed means) with exactly
# one component switched off per variant, 3 seeds each, the seeds of R5-k2.
R6-noaug-s1              acc_training  01:30:00  --model residual --width 2 --no-augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R6-noaug-s2              acc_training  01:30:00  --model residual --width 2 --no-augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R6-noaug-s3              acc_training  01:30:00  --model residual --width 2 --no-augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
R6-nowd-s1               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0 --seed 1
R6-nowd-s2               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0 --seed 2
R6-nowd-s3               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0 --seed 3
R6-nose-s1               acc_training  01:30:00  --model residual --width 2 --augment --no-se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R6-nose-s2               acc_training  01:30:00  --model residual --width 2 --augment --no-se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R6-nose-s3               acc_training  01:30:00  --model residual --width 2 --augment --no-se --shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
R6-noshort-s1            acc_training  01:30:00  --model residual --width 2 --augment --se --no-shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R6-noshort-s2            acc_training  01:30:00  --model residual --width 2 --augment --se --no-shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R6-noshort-s3            acc_training  01:30:00  --model residual --width 2 --augment --se --no-shortcuts --batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
R6-nobn-s1               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --no-batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 1
R6-nobn-s2               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --no-batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 2
R6-nobn-s3               acc_training  01:30:00  --model residual --width 2 --augment --se --shortcuts --no-batch-norm --epochs 100 --lr 0.06213554096708386 --weight-decay 0.002202308165232889 --seed 3
# Batch-size check after the test evaluation: the two finals S5-w0.5 and R5-k2 at batch size 64 and 256, seeds 1 to 3,
# validation only. It is a robustness check, not a model selection: it never feeds a final, a test number or a decision.
# Only --batch-size, --lr, the seed and the ID differ from the lines of the finals: --lr is the tuned rate of the final
# (config.json of S5-w0.5 and R5-k2) times batch size / 128, the linear scaling rule; the weight decay stays as tuned.
# The 2-hour limit leaves a margin: each run took about as long as its final at batch 128 (R7-b64: 39 minutes like R5-k2;
# median epoch of S7 and R7 at 64 and 256 within 0.3 s of 128, python figures.py timing).
S7-b64-s1                acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 64 --lr 0.008427055685370983 --weight-decay 0.004203006638945817 --seed 1
S7-b64-s2                acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 64 --lr 0.008427055685370983 --weight-decay 0.004203006638945817 --seed 2
S7-b64-s3                acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 64 --lr 0.008427055685370983 --weight-decay 0.004203006638945817 --seed 3
S7-b256-s1               acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 256 --lr 0.03370822274148393 --weight-decay 0.004203006638945817 --seed 1
S7-b256-s2               acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 256 --lr 0.03370822274148393 --weight-decay 0.004203006638945817 --seed 2
S7-b256-s3               acc_training  02:00:00  --model standard --width 0.5 --augment --dropout 0.5 --epochs 100 --batch-size 256 --lr 0.03370822274148393 --weight-decay 0.004203006638945817 --seed 3
R7-b64-s1                acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 64 --lr 0.03106777048354193 --weight-decay 0.002202308165232889 --seed 1
R7-b64-s2                acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 64 --lr 0.03106777048354193 --weight-decay 0.002202308165232889 --seed 2
R7-b64-s3                acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 64 --lr 0.03106777048354193 --weight-decay 0.002202308165232889 --seed 3
R7-b256-s1               acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 256 --lr 0.12427108193416772 --weight-decay 0.002202308165232889 --seed 1
R7-b256-s2               acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 256 --lr 0.12427108193416772 --weight-decay 0.002202308165232889 --seed 2
R7-b256-s3               acc_training  02:00:00  --model residual --width 2 --augment --se --epochs 100 --batch-size 256 --lr 0.12427108193416772 --weight-decay 0.002202308165232889 --seed 3
'

refuse() {
    echo "experiments.sh refused: $*" >&2
    exit 1
}

# The longest time limit of each queue (bsc_queues), in seconds.
max_seconds() {
    case $1 in
        acc_debug) echo 7200 ;;
        acc_training) echo 172800 ;;
        *) return 1 ;;
    esac
}

# Seconds of a time limit written HH:MM:SS or D-HH:MM:SS.
to_seconds() {
    [[ $1 =~ ^(([0-9]+)-)?([0-9]{2}):([0-9]{2}):([0-9]{2})$ ]] || return 1
    echo $((10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60 + 10#${BASH_REMATCH[5]}))
}

cd "$(dirname "$0")"

# Read the table: skip blank lines and comments; the rest of a line is the arguments of train.py.
ids=() qoses=() limits=() train_args=()
while read -r id qos limit rest; do
    case $id in '' | '#'*) continue ;; esac
    case $rest in *'#'*) refuse "$id: a # inside a line would be passed to train.py; comments go on lines of their own" ;; esac
    ids+=("$id") qoses+=("$qos") limits+=("$limit") train_args+=("$rest")
done <<< "$RUNS"

# Check the whole table, not only the requested lines, so that a mistake is found when it is made.
duplicate=$(printf '%s\n' "${ids[@]}" | sort | uniq -d | head -1)
[ -z "$duplicate" ] || refuse "the run ID $duplicate appears twice in the table"
for i in "${!ids[@]}"; do
    [[ ${ids[i]} =~ ^[SRT][0-9](-[a-z0-9.]+)*$ ]] || refuse "${ids[i]} is not a run ID of the README naming scheme"
    longest=$(max_seconds "${qoses[i]}") || refuse "${ids[i]}: unknown QoS ${qoses[i]} (acc_debug or acc_training)"
    seconds=$(to_seconds "${limits[i]}") || refuse "${ids[i]}: time limit ${limits[i]} is not HH:MM:SS or D-HH:MM:SS"
    [ "$seconds" -le "$longest" ] || refuse "${ids[i]}: time limit ${limits[i]} is longer than ${qoses[i]} allows"
done

if [ $# -eq 0 ]; then
    printf '%s\n' "${ids[@]}"
    exit 0
fi

# Find every requested run in the table.
requested=()
for id in "$@"; do
    found=
    for i in "${!ids[@]}"; do
        [ "${ids[i]}" = "$id" ] && found=$i
    done
    [ -n "$found" ] || refuse "$id is not in the table"
    for earlier in "${requested[@]}"; do
        [ "$earlier" = "$found" ] && refuse "$id is requested twice"
    done
    requested+=("$found")
done

command -v sbatch > /dev/null || refuse "sbatch not found; run this on the login node (ssh mn5)"
[ -f train.sbatch ] || refuse "train.sbatch is missing in $PWD"

# Every cluster run starts from a pushed commit without local changes, so its record points to code that exists
# (the run records in results/ do not count as changes, the same rule as in train.py).
changes=$(git status --porcelain -- . ':!results') || refuse "git status failed"
[ -z "$changes" ] || refuse "uncommitted changes"
git merge-base --is-ancestor HEAD origin/main || refuse "HEAD is not on origin/main"

# A directory exists once a run has started or is waiting in the queue; refusing it also stops a second submission.
for i in "${requested[@]}"; do
    id=${ids[i]}
    [ ! -e "results/$id/config.json" ] || refuse "results/$id already holds a run record; give the repeated run a new ID"
    [ ! -e "results/$id" ] || refuse "results/$id exists: the run may be waiting in the queue (squeue); if it died before its record, keep the log and give the repeated run a new ID such as $id-v2"
done

# Count the jobs we already have on acc_training, and refuse the whole call if the new ones would not fit.
# If squeue fails we do not know the number, so the call is refused, like the git check above.
new_training=0
for i in "${requested[@]}"; do
    [ "${qoses[i]}" = acc_training ] && new_training=$((new_training + 1))
done
if [ "$new_training" -gt 0 ]; then
    job_ids=$(squeue -u "$USER" -h -q acc_training -t PENDING,RUNNING -o %i) || refuse "squeue failed, so the number of queued acc_training jobs is unknown"
    queued=$(grep -c . <<< "$job_ids" || true)  # grep -c prints 0 but exits 1 on an empty queue
    [ $((queued + new_training)) -le "$MAX_TRAINING_JOBS" ] ||
        refuse "$queued of our jobs are queued or running on acc_training and $new_training more were requested, but at most $MAX_TRAINING_JOBS are allowed, so $((MAX_TRAINING_JOBS > queued ? MAX_TRAINING_JOBS - queued : 0)) fit"
fi

mkdir -p results
for i in "${requested[@]}"; do
    id=${ids[i]}
    # SLURM does not create the directory of the job log. mkdir without -p claims the ID atomically,
    # so two calls at the same moment cannot submit the same run.
    mkdir "results/$id" 2> /dev/null || refuse "results/$id was created just now by another call"
    read -r -a extra <<< "${train_args[i]}"
    sbatch -q "${qoses[i]}" -t "${limits[i]}" -J "$id" -o "results/$id/slurm-%j.out" \
        train.sbatch --run-id "$id" "${extra[@]}" || { rmdir "results/$id"; refuse "sbatch failed for $id"; }
done
