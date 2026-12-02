"""Prepare a six-face RapidHand teacher for face-and-twist training (+2 inputs).

Use the saved output as ``warm_start=...``. Only model and observation/value
normalizer weights are transferred. Use a checkpoint from the new training run
for subsequent resume, replay and collection.
"""
import argparse
import os
from pathlib import Path
import tempfile

import torch


def append_angle_inputs(state, prefix, old_width):
    """Append sin/cos at the end of the original actor or central critic input."""
    weight_key = prefix + 'a2c_network.actor_mlp.0.weight'
    mean_key = prefix + 'running_mean_std.running_mean'
    var_key = prefix + 'running_mean_std.running_var'
    weight, mean, variance = (state[k] for k in (weight_key, mean_key, var_key))
    if (weight.ndim != 2 or weight.shape[1] != old_width or
            mean.shape != (old_width,) or variance.shape != (old_width,)):
        raise ValueError('Expected original six-face input width {} for {}; got {}, {}, {}'.format(
            old_width, weight_key, tuple(weight.shape), tuple(mean.shape), tuple(variance.shape)))
    widened = state.copy()
    widened[weight_key] = torch.cat((weight, weight.new_zeros(weight.shape[0], 2)), dim=1)
    widened[mean_key] = torch.cat((mean, mean.new_zeros(2)))
    widened[var_key] = torch.cat((variance, variance.new_ones(2)))
    return widened


def migrate(source, output):
    checkpoint = torch.load(str(source), map_location='cpu')
    actor = checkpoint['model']
    if actor['a2c_network.mu.weight'].shape[0] != 20:
        raise ValueError('Expected a 20-action RapidHand teacher')
    weights = {'model': append_angle_inputs(actor, '', 261),
               'assymetric_vf_nets': append_angle_inputs(checkpoint['assymetric_vf_nets'], 'model.', 157)}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete new file. Even concurrent launches cannot overwrite a checkpoint.
    with tempfile.NamedTemporaryFile(dir=str(output.parent), suffix='.pth') as staging:
        torch.save(weights, staging)
        staging.flush()
        os.link(staging.name, str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Existing six-face teacher PPO checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='New output path for face-and-twist initialization')
    args = parser.parse_args()
    try:
        migrate(args.source, args.output)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, 'Migration failed: {}\n'.format(exc))
    print('Saved warm-start weights to {}'.format(args.output))
