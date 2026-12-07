#!/bin/bash
set -euo pipefail
umask 077

# Invoke on a compute node with the JSub work directory set to the project root.
# Source and run identifiers are directory names inside that project.
stage=${1:?pilot, fit, fit-segment, or calibrate}
source_id=${2:?versioned source directory}
run_id=${3:?new experiment directory}
rule=${4:?rule profile}
profile=${5:?model profile}
shift 5

case "$(hostname -s)" in lnode*|login*) exit 126;; esac
for name in "$source_id" "$run_id" "$rule" "$profile"; do
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
done

project=$PWD
source_dir="$project/src/$source_id"
# The copied entry point and its model stay with the checkpoint. Optional
# rules and game-review modules are loaded from this job's versioned source.
export PYTHONPATH="$source_dir"
run_dir="$project/runs/$run_id/$rule/$profile"
python="$project/runtime/python/bin/python"
mkdir -p "$run_dir" "$project/tmp"
export TMPDIR="$project/tmp" XDG_CACHE_HOME="$project/runtime/cache" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

checkpoint_progress() {
    "$python" - "$1" "$rule" "$profile" <<'PY'
import sys
import torch

path, rules, profile = sys.argv[1:]
checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
identity = checkpoint['metadata']
assert (identity['rules'], identity['profile']) == (rules, profile), path
epoch, interval = checkpoint['epoch'], checkpoint['fit_interval']
assert type(epoch) is int and type(interval) is int and interval > 0, path
assert epoch == interval // checkpoint['settings']['fit_intervals_per_epoch'], path
print(epoch, interval)
PY
}

case "$stage" in
    pilot|fit)
        mkdir "$run_dir/$stage"
        work="$run_dir/$stage"
        cp "$source_dir/train.py" "$source_dir/model.py" "$work/"
        {
            date -Iseconds
            hostname -s
            printf 'source=%s\nrule=%s\nprofile=%s\ncommand arguments:' "$source_id" "$rule" "$profile"
            printf ' %q' "$@"
            printf '\n'
            sha256sum "$work/train.py" "$work/model.py"
            "$python" -c 'import numpy,torch; p=torch.cuda.get_device_properties(0); print(torch.__version__, torch.version.cuda, numpy.__version__, p.name, p.total_memory, "visible cards:", torch.cuda.device_count())'
        } > "$work/environment.txt"
        "$python" -u "$work/train.py" fit --rules "$rule" --profile "$profile" --device cuda \
            --output "$work/model.pt" "$@" 2> "$work/fit.stderr.log" | tee "$work/epochs.jsonl"
        "$python" -u "$work/train.py" export --checkpoint "$work/model.pt" --output "$work/model.onnx" \
            2>&1 | tee "$work/export.log"
        sha256sum "$work/model.pt" "$work/model.onnx" > "$work/SHA256SUMS.txt"
        date -Iseconds > "$work/done"
        ;;
    fit-segment)
        epochs=${1:?target number of full corpus passes}
        initial=${2:?initial checkpoint path or - for new weights}
        shift 2
        [[ "$epochs" =~ ^[1-9][0-9]*$ ]] || exit 2
        for argument in "$@"; do
            case "$argument" in
                --epochs*|--output*|--resume*|--initialize-from*) exit 2;;
            esac
        done
        work="$run_dir/fit"
        mkdir -p "$work/attempts"
        exec 9>"$work/fit.lock"
        flock -n 9 || { echo "A training attempt still holds $work/fit.lock" >&2; exit 75; }
        if [[ -e "$work/game-reviews/HALT.json" ]]; then
            echo "Training stopped for chess-record review: $work/game-reviews/HALT.json" >&2
            exit 78
        fi
        if [[ -s "$work/done" ]]; then
            exit 0
        fi
        for filename in train.py model.py; do
            if [[ -f "$work/$filename" ]]; then
                cmp -s "$source_dir/$filename" "$work/$filename"
            else
                cp "$source_dir/$filename" "$work/$filename"
            fi
        done
        attempt=$(mktemp -d "$work/attempts/attempt.XXXXXXXX")
        partial="$work/model.partial.pt"
        next="$work/model.next.pt"
        passes=0
        interval=0
        if [[ -s "$partial" ]]; then
            published=$(checkpoint_progress "$partial")
            read -r passes interval <<< "$published"
        fi
        # The trainer publishes each interval atomically. Recover a completed
        # interval even if the job stopped before updating the stable path.
        if [[ -s "$next" ]]; then
            published=$(checkpoint_progress "$next")
            read -r next_pass next_interval <<< "$published"
            test "$next_interval" -gt "$interval"
            mv -T -- "$next" "$partial"
            passes=$next_pass
            interval=$next_interval
        fi
        test "$passes" -le "$epochs"
        {
            date -Iseconds
            hostname -s
            printf 'source=%s\nrule=%s\nprofile=%s\ncompleted_passes=%s\nfit_interval=%s\ntarget_passes=%s\ncommand arguments:' \
                "$source_id" "$rule" "$profile" "$passes" "$interval" "$epochs"
            printf ' %q' "$@"
            printf '\n'
            sha256sum "$work/train.py" "$work/model.py"
        } > "$attempt/environment.txt"
        if (( passes < epochs )); then
            start=()
            if [[ -s "$partial" ]]; then
                start=(--resume "$partial")
            elif [[ "$initial" != '-' ]]; then
                start=(--initialize-from "$initial")
            fi
            "$python" -u "$work/train.py" fit --rules "$rule" --profile "$profile" --device cuda \
                --epochs "$epochs" --output "$next" "${start[@]}" "$@" \
                2> "$attempt/fit.stderr.log" | tee "$attempt/epochs.jsonl"
            published=$(checkpoint_progress "$next")
            read -r passes next_interval <<< "$published"
            test "$next_interval" -gt "$interval"
            mv -T -- "$next" "$partial"
            interval=$next_interval
        fi
        printf '%s %s\n' "$passes" "$interval" > "$attempt/progress.txt"
        printf '%s %s\n' "$passes" "$interval" > "$work/.progress.next"
        mv -T -- "$work/.progress.next" "$work/progress.txt"
        if (( passes == epochs )); then
            if [[ -e "$work/model.pt" ]]; then
                [[ "$partial" -ef "$work/model.pt" ]]
            else
                ln -- "$partial" "$work/model.pt"
            fi
            if [[ ! -s "$work/model.onnx" ]]; then
                "$python" -u "$work/train.py" export --checkpoint "$work/model.pt" \
                    --output "$work/model.onnx" 2>&1 | tee "$attempt/export.log"
            fi
            sha256sum "$work/model.pt" "$work/model.onnx" > "$work/SHA256SUMS.txt"
            date -Iseconds > "$work/.done.next"
            mv -T -- "$work/.done.next" "$work/done"
        fi
        ;;
    calibrate)
        mkdir "$run_dir/calibration"
        work="$run_dir/calibration"
        "$python" -u "$source_dir/train.py" calibrate --checkpoint "$run_dir/fit/model.pt" \
            --output "$work/reliability.json" --calibrated-checkpoint "$work/model.pt" "$@" \
            2>&1 | tee "$work/calibration.log"
        "$python" -u "$source_dir/train.py" export --checkpoint "$work/model.pt" --output "$work/model.onnx" \
            2>&1 | tee "$work/export.log"
        date -Iseconds > "$work/done"
        ;;
    *) exit 2;;
esac
