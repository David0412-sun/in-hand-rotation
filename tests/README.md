# Regression tests

Tests are grouped by feature. Run each script in a separate process from the
repository root using the project's `robosyn` environment:

```bash
conda activate robosyn
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
(
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
  for test_file in tests/test_*.py; do
    python "$test_file" || exit 1
  done
)
```

To run one area, use its filename, for example
`python tests/test_checkpoint_transfer.py`.

| Script | Coverage |
| --- | --- |
| `test_face_tasks.py` | Six-face scheduling and face-twist rewards, with shared camera geometry fixtures |
| `test_face_twist_collection.py` | Face-twist and legacy six-face dataset fields |
| `test_checkpoint_transfer.py` | Policy warm starts, both teacher migrations, and training launcher isolation |
| `test_grasp_state.py` | Grasp-bank validation, resets, and dataset provenance |
| `test_goal_orientation_task.py` | Orientation reward, success/timeout conditions, sampling, and curriculum |
| `test_goal_orientation_integration.py` | Environment steps, resets, observations, output routing, and collection |
| `test_interactive_goals.py` | Interactive retargeting, command queues, and terminal handling |
| `test_goal_pose_viewer.py` | Pose transforms, drawing geometry, and environment/viewer integration |
| `test_goal_pose_controls.py` | UI commands, drag controls, and panel rendering |

`_support.py` contains shared source-module loading and method extraction. It
imports only standard-library modules, so importing it cannot initialize Torch
before Isaac Gym. Feature-specific state fixtures stay with their tests.

These tests use CPU tensors, temporary files, or source inspection; they do not
start training or physics simulation. The launcher test substitutes small stub
commands for training. The optional real-Tk control test is skipped unless
`GOAL_PANEL_TEST_TK=1` is set and a display is available.

`test_face_twist_collection.py` requires the installed Isaac Gym bindings and
imports them before PyTorch. Keep it in its own process so an earlier PyTorch
import cannot break Gym initialization. The other scripts do not import Isaac
Gym. Asset generation, physical validation, dataset tools, and training
entrypoints remain in `scripts/`.
