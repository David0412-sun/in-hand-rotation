"""CPU-only policy warm-start, teacher migration and launch-isolation tests.

Run with python tests/test_checkpoint_transfer.py. Tests exercise repository
methods with small real Torch models and stub launcher subprocesses, without
importing Isaac Gym or starting an environment/PPO training run.
"""

import ast
import copy
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from hydra.utils import to_absolute_path
import torch
from torch import nn
import yaml

from _support import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def module_from_source(relative):
    path = REPO_ROOT / relative
    return load_file(path.stem + '_under_test', path)


FACE_TWIST_MIGRATION = module_from_source('scripts/migrate_face_twist_teacher.py')
GOAL_ORIENTATION_MIGRATION = module_from_source('scripts/migrate_goal_orientation_teacher.py')
append_angle_inputs = FACE_TWIST_MIGRATION.append_angle_inputs
GOAL_WIDTH = GOAL_ORIENTATION_MIGRATION.GOAL_WIDTH
migrate_goal_orientation = GOAL_ORIENTATION_MIGRATION.migrate
replace_goal_inputs = GOAL_ORIENTATION_MIGRATION.replace_goal_inputs


def function_from_source(relative, name, namespace, owner=None, prefix=False):
    tree=ast.parse((REPO_ROOT/relative).read_text())
    items=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==owner).body if owner else tree.body
    node=copy.deepcopy(next(n for n in items if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name))
    node.decorator_list=[]
    if prefix:
        stop=next(i for i,n in enumerate(node.body) if isinstance(n,(ast.Import,ast.ImportFrom)))
        node.body=node.body[:stop]
    scope=dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(REPO_ROOT/relative),'exec'),scope)
    return scope[name]

warm_start=function_from_source('rl_games/algos_torch/a2c_continuous.py','warm_start',
    {'torch':torch},'A2CAgent')
restore=function_from_source('rl_games/torch_runner.py','_restore',{})
run_play=function_from_source('rl_games/torch_runner.py','run_play',{},'Runner')
validate_launch=function_from_source('isaacgymenvs/train.py','launch_rlg_hydra',
    {'DictConfig':dict,'os':os,'to_absolute_path':to_absolute_path},prefix=True)

class NormalizedPolicy(nn.Module):
    def __init__(self,inputs=4,outputs=2):
        super().__init__();self.network=nn.Linear(inputs,outputs)
        self.running_mean_std=nn.Module()
        self.running_mean_std.register_buffer('running_mean',torch.zeros(inputs))
        self.running_mean_std.register_buffer('running_var',torch.ones(inputs))
        self.value_mean_std=nn.Module();self.value_mean_std.register_buffer('running_mean',torch.zeros(1))

class Critic(nn.Module):
    def __init__(self):
        super().__init__();self.model=NormalizedPolicy(5,1)
        self.optimizer=torch.optim.Adam(self.parameters(),lr=2e-4)
        self.epoch_num=0;self.frame=0

class Config(dict):
    __getattr__=dict.__getitem__
    __setattr__=dict.__setitem__

class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='mct_warmstart_test_');self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'old.pt';self.source=NormalizedPolicy();self.source_critic=Critic()
        with torch.no_grad():
            for value in self.source.state_dict().values():value.fill_(2.5)
            for value in self.source_critic.state_dict().values():value.fill_(3.5)
        opt=torch.optim.Adam(self.source.parameters(),lr=.0015)
        sum(parameter.sum() for parameter in self.source.parameters()).backward();opt.step()
        self.old=dict(model=self.source.state_dict(),assymetric_vf_nets=self.source_critic.state_dict(),
            optimizer=opt.state_dict(),epoch=3982,frame=521928704,last_mean_rewards=123.569336,
            scaler={'scale':1024.},env_state={'must_not_load':True})
        torch.save(self.old,self.path)
    def agent(self,critic=True):
        model=NormalizedPolicy();return SimpleNamespace(model=model,has_central_value=critic,
            central_value_net=Critic() if critic else None,optimizer=torch.optim.Adam(model.parameters(),lr=5e-5),
            epoch_num=0,frame=0,last_mean_rewards=-100500,mean_rewards=-100500,last_lr=5e-5,
            entropy_coef=.001,scaler=object(),scheduler=object(),
            set_full_state_weights=lambda *args: self.fail('full resume called'),
            set_stats_weights=lambda *args:self.fail('stats/scaler restore called'))
    def test_loads_policy_critic_and_normalizers_but_keeps_fresh_training_state(self):
        agent=self.agent();optimizer=agent.optimizer;critic_optimizer=agent.central_value_net.optimizer
        scaler,scheduler=agent.scaler,agent.scheduler
        warm_start(agent,str(self.path))
        for key,value in self.source.state_dict().items():torch.testing.assert_close(agent.model.state_dict()[key],value)
        for key,value in self.source_critic.state_dict().items():torch.testing.assert_close(agent.central_value_net.state_dict()[key],value)
        self.assertIs(agent.optimizer,optimizer);self.assertIs(agent.central_value_net.optimizer,critic_optimizer)
        self.assertEqual(len(optimizer.state),0);self.assertEqual(len(critic_optimizer.state),0)
        self.assertEqual(optimizer.param_groups[0]['lr'],5e-5);self.assertEqual(critic_optimizer.param_groups[0]['lr'],2e-4)
        self.assertEqual((agent.epoch_num,agent.frame,agent.last_mean_rewards,agent.mean_rewards),(0,0,-100500,-100500))
        self.assertEqual((agent.central_value_net.epoch_num,agent.central_value_net.frame),(0,0))
        self.assertEqual((agent.last_lr,agent.entropy_coef),(5e-5,.001))
        self.assertIs(agent.scaler,scaler);self.assertIs(agent.scheduler,scheduler)
    def test_actor_only_configuration_does_not_require_a_central_critic(self):
        agent=self.agent(False);torch.save({'model':self.old['model']},self.path);warm_start(agent,str(self.path))
        torch.testing.assert_close(agent.model.running_mean_std.running_mean,torch.full((4,),2.5))
    def test_rejects_missing_critic_before_mutating_policy(self):
        agent=self.agent();before=copy.deepcopy(agent.model.state_dict());torch.save({'model':self.old['model']},self.path)
        with self.assertRaisesRegex(ValueError,'lacks the central critic'):warm_start(agent,str(self.path))
        for key,value in before.items():torch.testing.assert_close(agent.model.state_dict()[key],value)
    def test_strict_architecture_mismatch_is_readable(self):
        agent=self.agent();self.old['model']=NormalizedPolicy(inputs=3).state_dict();torch.save(self.old,self.path)
        with self.assertRaisesRegex(ValueError,'incompatible.*architecture'):warm_start(agent,str(self.path))
    def test_rejects_nonfresh_counters_and_optimizers(self):
        agent=self.agent();agent.epoch_num=1
        with self.assertRaisesRegex(RuntimeError,'newly initialized'):warm_start(agent,'missing.pt')
        agent=self.agent();sum(p.sum() for p in agent.model.parameters()).backward();agent.optimizer.step()
        with self.assertRaisesRegex(RuntimeError,'fresh counters and optimizer'):warm_start(agent,'missing.pt')
        agent=self.agent();sum(p.sum() for p in agent.central_value_net.parameters()).backward();agent.central_value_net.optimizer.step()
        with self.assertRaisesRegex(RuntimeError,'central critic'):warm_start(agent,'missing.pt')
    def test_runner_routes_warm_start_and_preserves_resume(self):
        calls=[];agent=SimpleNamespace(warm_start=lambda p:calls.append(('warm',p)),restore=lambda p:calls.append(('resume',p)))
        restore(agent,{'warm_start':'new.pt','checkpoint':'','train':True});restore(agent,{'checkpoint':'old.pt'})
        self.assertEqual(calls,[('warm','new.pt'),('resume','old.pt')])
        with self.assertRaisesRegex(ValueError,'mutually exclusive'):restore(agent,{'warm_start':'new.pt','checkpoint':'old.pt'})
        self.assertEqual(len(calls),2)
        with self.assertRaisesRegex(ValueError,'does not support'):restore(SimpleNamespace(),{'warm_start':'new.pt'})
    def test_replay_rejects_warm_start_even_for_existing_player(self):
        with self.assertRaisesRegex(ValueError,'training-only'):restore(SimpleNamespace(),{'warm_start':'new.pt','play':True})
        with self.assertRaisesRegex(ValueError,'training-only'):run_play(SimpleNamespace(player=object()),{'warm_start':'new.pt'})
    def test_launch_validation_and_config_default(self):
        defaults=yaml.safe_load((REPO_ROOT/'isaacgymenvs/cfg/config.yaml').read_text());self.assertEqual(defaults['warm_start'],'')
        with self.assertRaisesRegex(ValueError,'mutually exclusive'):validate_launch(Config(warm_start='new.pt',checkpoint='old.pt',test=False))
        with self.assertRaisesRegex(ValueError,'training-only'):validate_launch(Config(warm_start='new.pt',checkpoint='',test=True))
        with self.assertRaisesRegex(FileNotFoundError,'does not exist'):validate_launch(Config(warm_start=str(Path(self.temp.name)/'missing.pt'),checkpoint='',test=False))
        cfg=Config(warm_start=str(self.path),checkpoint='',test=False);validate_launch(cfg);self.assertTrue(Path(cfg.warm_start).is_absolute())


class FaceTwistMigrationTest(unittest.TestCase):
    def test_new_angle_does_not_change_old_prediction(self):
        for prefix, width in [('', 261), ('model.', 157)]:
            w = prefix + 'a2c_network.actor_mlp.0.weight'
            m = prefix + 'running_mean_std.running_mean'
            v = prefix + 'running_mean_std.running_var'
            count = prefix + 'running_mean_std.count'
            state = {w: torch.randn(8, width), m: torch.randn(width),
                     v: torch.rand(width) + 0.1, count: torch.tensor(99.)}
            new = append_angle_inputs(state, prefix, width)
            x = torch.randn(12, width)
            xx = torch.cat([x, torch.randn(12, 2)], 1)
            def first_layer(s, inputs):
                return ((inputs - s[m]) / s[v].sqrt()) @ s[w].T
            self.assertTrue(torch.allclose(first_layer(state, x), first_layer(new, xx), atol=3e-5))
            self.assertIs(state[count], new[count])
            self.assertEqual(new[m][-2:].tolist(), [0., 0.])
            self.assertEqual(new[v][-2:].tolist(), [1., 1.])
            with self.assertRaises(ValueError):
                append_angle_inputs(new, prefix, width)


def model_state(prefix, width):
    return {
        prefix + 'a2c_network.actor_mlp.0.weight': torch.randn(8, width),
        prefix + 'a2c_network.actor_mlp.0.bias': torch.randn(8),
        prefix + 'running_mean_std.running_mean': torch.randn(width, dtype=torch.float64),
        prefix + 'running_mean_std.running_var': torch.rand(width, dtype=torch.float64) + .1,
        prefix + 'running_mean_std.count': torch.tensor(900000., dtype=torch.float64),
        prefix + 'a2c_network.value.weight': torch.randn(1, 8),
        prefix + 'a2c_network.value.bias': torch.randn(1),
        prefix + 'value_mean_std.running_mean': torch.randn(1),
        prefix + 'value_mean_std.running_var': torch.rand(1) + .1,
        prefix + 'value_mean_std.count': torch.tensor(900000.),
    }


class GoalOrientationMigrationTests(unittest.TestCase):
    def test_shared_physics_preserved_and_old_goal_replaced(self):
        for prefix, common in [('', 245), ('model.', 141)]:
            state = model_state(prefix, common + 18)
            before = {k: v.clone() for k, v in state.items()}
            new = replace_goal_inputs(state, prefix, common)
            w, m, v = [prefix + key for key in (
                'a2c_network.actor_mlp.0.weight', 'running_mean_std.running_mean',
                'running_mean_std.running_var')]
            self.assertEqual(new[w].shape, (8, common + GOAL_WIDTH))
            torch.testing.assert_close(new[w][:, :common], state[w][:, :common])
            torch.testing.assert_close(new[m][:common], state[m][:common])
            torch.testing.assert_close(new[v][:common], state[v][:common])
            self.assertEqual(torch.count_nonzero(new[w][:, common:]), 0)
            self.assertEqual(torch.count_nonzero(new[m][common:]), 0)
            self.assertTrue((new[v][common:] == 1).all())
            self.assertEqual(new[prefix + 'running_mean_std.count'].item(), 1)
            x = torch.randn(4, common, dtype=torch.float64)
            expected = ((x - state[m][:common]) / state[v][:common].sqrt()) @ state[w][:, :common].double().T
            xx = torch.cat((x, torch.randn(4, GOAL_WIDTH, dtype=torch.float64) * 100), 1)
            actual = ((xx - new[m]) / new[v].sqrt()) @ new[w].double().T
            torch.testing.assert_close(actual, expected)
            for k in state:
                torch.testing.assert_close(state[k], before[k])
            self.assertEqual(torch.count_nonzero(new[prefix + 'a2c_network.value.weight']), 0)
            self.assertEqual(torch.count_nonzero(new[prefix + 'a2c_network.value.bias']), 0)
            self.assertEqual(new[prefix + 'value_mean_std.running_mean'].item(), 0)
            self.assertEqual(new[prefix + 'value_mean_std.running_var'].item(), 1)
            self.assertEqual(new[prefix + 'value_mean_std.count'].item(), 1)

    def test_rejects_wrong_layout_and_corrupted_statistics(self):
        with self.assertRaises(ValueError):
            replace_goal_inputs(model_state('', 261), '', 245)
        for bad in ('nan', 'negative_variance'):
            state = model_state('', 263)
            if bad == 'nan':
                state['a2c_network.actor_mlp.0.weight'][0, 0] = float('nan')
            else:
                state['running_mean_std.running_var'][0] = -1
            with self.assertRaises(ValueError):
                replace_goal_inputs(state, '', 245)

    def test_checkpoint_provenance_fresh_state_and_exclusive_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pth'
            output = Path(directory) / 'initial.pth'
            actor = model_state('', 263)
            actor['a2c_network.mu.weight'] = torch.randn(20, 8)
            torch.save({'model': actor, 'assymetric_vf_nets': model_state('model.', 159),
                        'epoch': 5973, 'frame': 782893056, 'optimizer': {'sentinel': 1}}, source)
            source_bytes = source.read_bytes()
            metadata = migrate_goal_orientation(source, output)
            saved = torch.load(str(output), map_location='cpu')
            self.assertEqual(set(saved), {'model', 'assymetric_vf_nets', 'goal_orientation_transfer'})
            self.assertEqual(metadata['source_epoch'], 5973)
            self.assertEqual(metadata['source_sha256'], hashlib.sha256(source_bytes).hexdigest())
            self.assertEqual(source.read_bytes(), source_bytes)
            torch.testing.assert_close(saved['model']['a2c_network.mu.weight'], actor['a2c_network.mu.weight'])
            out_bytes = output.read_bytes()
            with self.assertRaises(FileExistsError):
                migrate_goal_orientation(source, output)
            self.assertEqual(output.read_bytes(), out_bytes)
            with self.assertRaises(FileExistsError):
                migrate_goal_orientation(source, source)

    def test_rejects_wrong_action_count_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / 'bad.pth', Path(directory) / 'initial.pth'
            actor = model_state('', 263)
            actor['a2c_network.mu.weight'] = torch.zeros(16, 8)
            torch.save({'model': actor}, source)
            with self.assertRaises(ValueError):
                migrate_goal_orientation(source, output)
            self.assertFalse(output.exists())


class LauncherTests(unittest.TestCase):
    def test_training_isolated_and_overrides_forwarded_without_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / 'scripts'
            scripts.mkdir()
            shutil.copy2(REPO_ROOT / 'scripts/goal_orientation.sh', scripts / 'goal_orientation.sh')
            (scripts / 'migrate_goal_orientation_teacher.py').write_text(
                "import argparse\nfrom pathlib import Path\np=argparse.ArgumentParser()\n"
                "p.add_argument('--source');p.add_argument('--output');a=p.parse_args()\n"
                "Path(a.output).write_text('test initialization')\n")
            (scripts / 'teacher_rapidhand.sh').write_text(
                '#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
            source = root / 'teacher.pth'
            source.write_text('original')
            run = root / 'runs' / 'goal'
            result = subprocess.run(['bash', str(scripts / 'goal_orientation.sh'), 'train', str(run),
                                     str(source), 'max_iterations=2', 'task.env.numEnvs=8'],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            args = (run / 'train.log').read_text().splitlines()
            self.assertIn('+object=block_corner_75mm_goal_orientation', args)
            self.assertIn('warm_start=' + str(run / 'initial.pth'), args)
            self.assertLess(args.index('max_iterations=6000'), args.index('max_iterations=2'))
            self.assertLess(args.index('task.env.numEnvs=8192'), args.index('task.env.numEnvs=8'))
            original = (run / 'train.log').read_bytes()
            repeat = subprocess.run(['bash', str(scripts / 'goal_orientation.sh'), 'train', str(run), str(source)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertEqual((run / 'train.log').read_bytes(), original)
            self.assertEqual(source.read_text(), 'original')


if __name__ == '__main__':
    unittest.main(verbosity=2)
