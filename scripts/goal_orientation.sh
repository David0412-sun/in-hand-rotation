#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Train:  bash scripts/goal_orientation.sh train RUN_DIRECTORY FACE_TWIST_CHECKPOINT [Hydra overrides...]" >&2
    echo "Resume: bash scripts/goal_orientation.sh resume RUN_DIRECTORY GOAL_ORIENTATION_CHECKPOINT [Hydra overrides...]" >&2
    echo "Play:   bash scripts/goal_orientation.sh play RUN_DIRECTORY [Hydra overrides...]" >&2
}

if (( $# < 2 )); then usage; exit 2; fi
mode=$1
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir=$(realpath -m -- "$2")
shift 2
gpu=${GPU_ID:-0}
preset=+object=block_corner_75mm_goal_orientation
export PYTHONUNBUFFERED=1

case "$mode" in
    train)
        if (( $# < 1 )); then usage; exit 2; fi
        teacher=$1
        shift
        if [[ ! -f "$teacher" ]]; then echo "Face-twist checkpoint missing: $teacher" >&2; exit 1; fi
        mkdir -p -- "$(dirname -- "$run_dir")"
        mkdir -- "$run_dir"
        python scripts/migrate_goal_orientation_teacher.py --source "$teacher" --output "$run_dir/initial.pth"
        bash scripts/teacher_rapidhand.sh "$gpu" "$preset" "warm_start=$run_dir/initial.pth" \
            "train.params.config.train_dir=$run_dir" seed=20261127 \
            task.env.numEnvs=8192 max_iterations=6000 \
            headless=True force_render=False task.camera.enabled=False task.dataset.enabled=False \
            "$@" 2>&1 | tee "$run_dir/train.log"
        ;;
    resume)
        if (( $# < 1 )); then usage; exit 2; fi
        checkpoint=$1
        shift
        if [[ ! -d "$run_dir" || ! -f "$checkpoint" ]]; then
            echo "Resume requires an existing run directory and goal-orientation checkpoint." >&2; exit 1
        fi
        bash scripts/teacher_rapidhand.sh "$gpu" "$preset" "checkpoint=$checkpoint" \
            "train.params.config.train_dir=$run_dir" seed=20261127 \
            task.env.numEnvs=8192 max_iterations=6000 \
            headless=True force_render=False task.camera.enabled=False task.dataset.enabled=False \
            "$@" 2>&1 | tee "$run_dir/resume_$(date +%Y%m%d_%H%M%S)_$$.log"
        ;;
    play)
        checkpoint="$run_dir/set_obj6_block_corner/goal-orientation/nn/set_obj6_block_corner_goal_orientation.pth"
        # A periodic checkpoint can be selected explicitly before best-save begins.
        for override in "$@"; do
            case "$override" in checkpoint=*) checkpoint=${override#checkpoint=} ;; esac
        done
        if [[ ! -f "$checkpoint" ]]; then echo "Goal-orientation checkpoint missing: $checkpoint" >&2; exit 1; fi
        bash scripts/teacher_rapidhand.sh "$gpu" "$preset" "checkpoint=$checkpoint" \
            "train.params.config.train_dir=$run_dir" test=True seed=20261128 \
            task.env.numEnvs=1 headless=False force_render=True \
            task.camera.enabled=False task.dataset.enabled=False \
            task.env.goalOrientation.curriculum_enabled=False \
            task.env.goalOrientation.max_angle_deg=180 \
            train.params.config.player.games_num=100 train.params.config.player.deterministic=True \
            "$@"
        ;;
    *) usage; exit 2 ;;
esac
