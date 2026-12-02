# train.py
# Script to train policies in Isaac Gym
#
# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import datetime
import isaacgym

import os
import hydra
import yaml
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path
import gym
import sys
import warnings
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.reformat import omegaconf_to_dict, print_dict

from utils.utils import set_np_formatting, set_seed
from isaacgymenvs.utils.object_tasks import configure_output_directory
## OmegaConf & Hydra Config

# Resolvers used in hydra configs (see https://omegaconf.readthedocs.io/en/2.1_branch/usage.html#resolvers)
@hydra.main(config_name="config", config_path="./cfg")
def launch_rlg_hydra(cfg: DictConfig):
    warm_start = cfg.get('warm_start', '')
    if warm_start and cfg.checkpoint:
        raise ValueError('warm_start and checkpoint are mutually exclusive: choose new training or full resume')
    if warm_start and cfg.test:
        raise ValueError('warm_start is training-only; use checkpoint for policy replay')
    if warm_start:
        cfg.warm_start = to_absolute_path(warm_start)
        if not os.path.isfile(cfg.warm_start):
            raise FileNotFoundError('Warm-start checkpoint does not exist: ' + cfg.warm_start)
    from isaacgymenvs.utils.rlgames_utils import RLGPUEnv, RLGPUAlgoObserver, get_rlgames_env_creator
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner
    from rl_games.algos_torch import model_builder
    from isaacgymenvs.learning import amp_continuous
    from isaacgymenvs.learning import amp_players
    from isaacgymenvs.learning import amp_models
    from isaacgymenvs.learning import amp_network_builder
    import isaacgymenvs

    experiment_dir = configure_output_directory(cfg)
    time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{cfg.wandb_name}_{time_str}"

    # ensure checkpoints can be specified as relative paths
    if cfg.checkpoint:
        cfg.checkpoint = to_absolute_path(cfg.checkpoint)

    dataset = cfg.task.get('dataset')
    if dataset is not None and dataset.get('enabled', False):
        dataset.output_dir = to_absolute_path(dataset.output_dir)
        dataset.mode = 'replay' if cfg.test else 'train'
        dataset.checkpoint = cfg.checkpoint or cfg.get('warm_start', '')

    camera = cfg.task.get('camera')
    if camera is not None and camera.get('enabled', False):
        if not camera.output_dir:
            camera.output_dir = to_absolute_path(experiment_dir)
        camera.mode = 'replay' if cfg.test else 'train'
        camera.checkpoint = cfg.checkpoint or cfg.get('warm_start', '')

    cfg_dict = omegaconf_to_dict(cfg)
    print_dict(cfg_dict)

    # set numpy formatting for printing only
    set_np_formatting()

    rank = int(os.getenv("LOCAL_RANK", "0"))
    if cfg.multi_gpu:
        cfg.sim_device = f'cuda:{rank}'
        cfg.rl_device = f'cuda:{rank}'

    # sets seed. if seed is -1 will pick a random one
    cfg.seed += rank
    cfg.seed = set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic, rank=rank)

    if cfg.wandb_activate and rank == 0:
        # Make sure to install WandB if you actually use this.
        import wandb

        run = wandb.init(
            project=cfg.wandb_project,
            config=cfg_dict,
            sync_tensorboard=True,
            name=run_name,
            resume="allow",
            monitor_gym=True,
        )

    created_envs = []

    def create_env_thunk(**kwargs):
        envs = isaacgymenvs.make(
            cfg.seed,
            cfg.task_name,
            cfg.task.env.numEnvs,
            cfg.sim_device,
            cfg.rl_device,
            cfg.graphics_device_id,
            cfg.headless,
            cfg.multi_gpu,
            cfg.capture_video,
            cfg.force_render,
            cfg,
            **kwargs,
        )
        # Keep a reference for flushing optional recordings on normal exit/Ctrl+C.
        created_envs.append(envs)

        if cfg.capture_video:
            envs.is_vector_env = True
            envs = gym.wrappers.RecordVideo(
                envs,
                f"videos/{run_name}",
                step_trigger=lambda step: step % cfg.capture_video_freq == 0,
                video_length=cfg.capture_video_len,
            )
            created_envs[-1] = envs
        return envs

    # register the rl-games adapter to use inside the runner
    vecenv.register('RLGPU',
                    lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))
    env_configurations.register('rlgpu', {
        'vecenv_type': 'RLGPU',
        'env_creator': create_env_thunk,
    })

    # register new AMP network builder and agent
    def build_runner(algo_observer):
        runner = Runner(algo_observer)
        runner.algo_factory.register_builder('amp_continuous', lambda **kwargs : amp_continuous.AMPAgent(**kwargs))
        runner.player_factory.register_builder('amp_continuous', lambda **kwargs : amp_players.AMPPlayerContinuous(**kwargs))
        model_builder.register_model('continuous_amp', lambda network, **kwargs : amp_models.ModelAMPContinuous(network))
        model_builder.register_network('amp', lambda **kwargs : amp_network_builder.AMPBuilder())

        return runner

    rlg_config_dict = omegaconf_to_dict(cfg.train)
    print(rlg_config_dict)
    # convert CLI arguments into dictionory
    # create runner and set the settings
    memory_logger = None
    if not cfg.test and cfg.task.get('gpuMemoryLog', False):
        from isaacgymenvs.utils.gpu_memory import GPUMemoryLogger
        memory_logger = GPUMemoryLogger(experiment_dir, device=cfg.rl_device)
    observer = RLGPUAlgoObserver(memory_logger=memory_logger)
    runner = build_runner(observer)
    runner.load(rlg_config_dict)
    runner.reset()

    # dump config dict

    if not cfg.test:
        os.makedirs(experiment_dir, exist_ok=True)
        with open(os.path.join(experiment_dir, 'config.yaml'), 'w') as f:
            f.write(OmegaConf.to_yaml(cfg))

    try:
        if memory_logger is not None:
            memory_logger.record(0, 'startup')
            print('GPU memory log: {}'.format(memory_logger.path))
        runner.run({
            'train': not cfg.test,
            'play': cfg.test,
            'checkpoint' : cfg.checkpoint,
            'warm_start': cfg.get('warm_start', ''),
            'sigma' : None
        })
        if memory_logger is not None:
            memory_logger.record(observer.algo.epoch_num, 'train_end', observer.algo.frame)
    except BaseException as error:
        if memory_logger is not None:
            algo = getattr(observer, 'algo', None)
            # CUDA may already be unusable; query only the external driver here.
            memory_logger.record(
                getattr(algo, 'epoch_num', 0), 'error', getattr(algo, 'frame', 0),
                error='{}: {}'.format(type(error).__name__, error), include_torch=False,
            )
        raise
    finally:
        if memory_logger is not None:
            memory_logger.close()
        cleanup_errors = []
        for envs in created_envs:
            close = getattr(envs, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as error:
                    cleanup_errors.append(error)
                    warnings.warn('Environment cleanup failed: {}'.format(error))
        if cfg.wandb_activate and rank == 0:
            wandb.finish()
        if cleanup_errors and sys.exc_info()[0] is None:
            raise cleanup_errors[0]

if __name__ == "__main__":
    launch_rlg_hydra()
