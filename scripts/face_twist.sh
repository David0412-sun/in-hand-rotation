#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Training:   bash scripts/face_twist.sh train RUN_DIRECTORY SIX_FACE_TEACHER [Hydra overrides...]" >&2
    echo "Collection: bash scripts/face_twist.sh collect RUN_DIRECTORY [Hydra overrides...]" >&2
}

if (( $# < 2 )); then usage; exit 2; fi
mode=$1
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir=$(realpath -m -- "$2")
shift 2
gpu=${GPU_ID:-0}
preset=+object=block_corner_75mm_face_twist
export PYTHONUNBUFFERED=1

case "$mode" in
    train)
        if (( $# < 1 )); then usage; exit 2; fi
        teacher=$1
        shift
        if [[ ! -f "$teacher" ]]; then echo "Teacher checkpoint missing: $teacher" >&2; exit 1; fi
        mkdir -p -- "$(dirname -- "$run_dir")"
        mkdir -- "$run_dir"
        python scripts/migrate_face_twist_teacher.py --source "$teacher" --output "$run_dir/initial.pth"
        bash scripts/teacher_rapidhand.sh "$gpu" "$preset" "warm_start=$run_dir/initial.pth" \
            "train.params.config.train_dir=$run_dir" seed=20261125 headless=True force_render=False \
            "$@" 2>&1 | tee "$run_dir/train.log"
        ;;
    collect)
        checkpoint="$run_dir/set_obj6_block_corner/face-twist/nn/set_obj6_block_corner_face_twist.pth"
        if [[ ! -f "$checkpoint" ]]; then echo "Trained face-twist checkpoint missing: $checkpoint" >&2; exit 1; fi
        bash scripts/collect_rapidhand.sh "$gpu" "$preset" "checkpoint=$checkpoint" \
            seed=20261126 task.env.numEnvs=8 'task.dataset.env_ids=[0,1,2,3,4,5,6,7]' \
            task.dataset.capture_every=3 task.dataset.max_samples=50000 \
            train.params.config.player.deterministic=False "$@"
        ;;
    *)
        usage; exit 2
        ;;
esac
