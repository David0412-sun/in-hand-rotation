# 同一目标面的定向旋转

在仓库根目录激活 `robosyn` 环境。下面的训练使用 75 mm 彩色方块和经过验证的抓姿库，在 8,192 个仿真环境中训练 6,000 轮 PPO。初始化时复用旧六面 teacher 的手指控制权重，给新增的两个角度输入分配初始权重零。采集使用训练过程中平均回报最高的新策略。

```bash
conda activate robosyn
RUN=runs/rapidhand/face_twist_01
TEACHER=runs/rapidhand/reset_bank_8192_6000_20261113_175642/set_obj6_block_corner/six-faces/nn/last_set_obj6_block_corner_six_faces_ep_6000_rew_245.06703.pth
bash scripts/face_twist.sh train "$RUN" "$TEACHER"
```

训练入口为每个实验新建目录。需要重复实验时给 `RUN` 取新名字。日志在 `$RUN/train.log`，模型在 `$RUN/set_obj6_block_corner/face-twist/nn/`。训练结束后执行以下命令。

```bash
bash scripts/face_twist.sh collect runs/rapidhand/face_twist_01
```

采集使用 8 个环境、不同于训练的随机种子和随机策略动作。每 3 个控制步记录一组同步的五指 RGB、top RGB、相机标定、物体位姿和任务目标，终止帧也会被记录。50,000 组是所有环境合计的行数。数据写入新建的 `datasets/rapidhand/block_corner_75mm_face_twist/` 子目录，采集命令会打印完整路径。

新任务默认相对转角取 −30° 或 +30°，顶相机画面向右为 0°、向上为正方向。法线误差在 15° 内、面内角误差在 10° 内，并满足位置与速度条件持续 0.2 秒后，才切换到另一个面。后续扩大幅度时，可以在训练和采集两条命令末尾同时加上 `'task.env.sixFace.twist_offsets_deg=[-90,-60,-30,30,60,90]'`。

要检查策略是否学会了按指令转动，可在采集命令末尾追加 `task.dataset.capture_every=1 task.dataset.max_samples=1000` 做逐步回放。每 3 步采样会漏掉只持续 1 步的完成事件。对完整记录分别统计正向和反向指令下的完成率、最终面内角误差和掉落率。每帧标签区分产生该步奖励的目标，以及执行动作后策略接下来收到的目标。分析控制目标时应按环境、episode 和目标切换边界分组。
