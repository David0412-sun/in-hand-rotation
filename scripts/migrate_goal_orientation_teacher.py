"""Initialize a goal-orientation teacher from an existing face-twist policy.

The 18 face/twist inputs are replaced by 14 SO(3)-goal inputs. Common physical
inputs and policy layers transfer; new goal columns start at zero. Value heads,
value statistics and the observation-statistics count restart for the new task.
This file is for warm_start, never a full PPO resume.
"""

import argparse
import hashlib
import io
import os
from pathlib import Path
import tempfile

import torch


GOAL_WIDTH = 14


def replace_goal_inputs(state, prefix, common_width):
    """Return a new state dict without retaining the old goal semantics."""
    weight_key = prefix + 'a2c_network.actor_mlp.0.weight'
    mean_key = prefix + 'running_mean_std.running_mean'
    var_key = prefix + 'running_mean_std.running_var'
    count_key = prefix + 'running_mean_std.count'
    weight, mean, variance = (state[k] for k in (weight_key, mean_key, var_key))
    old_width = common_width + 18
    if (weight.ndim != 2 or weight.shape[1] != old_width
            or mean.shape != (old_width,) or variance.shape != (old_width,)):
        raise ValueError('Expected face-twist input width {} for {}; got {}, {}, {}'.format(
            old_width, weight_key, tuple(weight.shape), tuple(mean.shape), tuple(variance.shape)))
    if any(not torch.isfinite(value).all() for value in (weight, mean, variance)) or (variance < 0).any():
        raise ValueError('Nonfinite input weights/statistics or negative input variance')
    if state[count_key].numel() != 1 or not torch.isfinite(state[count_key]).all():
        raise ValueError('Invalid observation-statistics count')
    result = state.copy()
    result[weight_key] = torch.cat((weight[:, :common_width], weight.new_zeros(weight.shape[0], GOAL_WIDTH)), 1)
    result[mean_key] = torch.cat((mean[:common_width], mean.new_zeros(GOAL_WIDTH)))
    result[var_key] = torch.cat((variance[:common_width], variance.new_ones(GOAL_WIDTH)))
    # A scalar count is shared by all channels. Keeping millions of previous
    # samples would prevent the new goal channels from learning their statistics.
    result[count_key] = torch.ones_like(state[count_key])
    for key in ('a2c_network.value.weight', 'a2c_network.value.bias',
                'value_mean_std.running_mean'):
        result[prefix + key] = torch.zeros_like(state[prefix + key])
    for key in ('value_mean_std.running_var', 'value_mean_std.count'):
        result[prefix + key] = torch.ones_like(state[prefix + key])
    return result


def migrate(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError('Output already exists: {}'.format(output))
    # Read one snapshot so the provenance hash identifies the exact loaded bytes.
    source_bytes = source.read_bytes()
    checkpoint = torch.load(io.BytesIO(source_bytes), map_location='cpu')
    actor = checkpoint['model']
    if actor['a2c_network.mu.weight'].ndim != 2 or actor['a2c_network.mu.weight'].shape[0] != 20:
        raise ValueError('Expected a 20-action RapidHand face-twist teacher')
    weights = {
        'model': replace_goal_inputs(actor, '', 245),
        'assymetric_vf_nets': replace_goal_inputs(checkpoint['assymetric_vf_nets'], 'model.', 141),
        'goal_orientation_transfer': {
            'source': str(source.resolve()),
            'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
            'source_epoch': checkpoint.get('epoch'),
            'actor_inputs': 259,
            'critic_inputs': 155,
            'shared_actor_inputs': 245,
            'shared_critic_inputs': 141,
            'new_goal_inputs': GOAL_WIDTH,
            'value_heads_reset': True,
            'optimizer_transferred': False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file atomically and never replace an existing checkpoint.
    with tempfile.NamedTemporaryFile(dir=str(output.parent), suffix='.pth') as staging:
        torch.save(weights, staging)
        staging.flush()
        os.link(staging.name, str(output))
    return weights['goal_orientation_transfer']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        metadata = migrate(args.source, args.output)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, 'Migration failed: {}\n'.format(exc))
    print('Saved goal-orientation warm-start weights to {}'.format(args.output))
    print('Source epoch {}, SHA256 {}'.format(metadata['source_epoch'], metadata['source_sha256']))
    print('Actor 263 -> 259, critic 159 -> 155; PPO counters and optimizer start fresh.')
