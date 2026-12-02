# 指定目标朝向的 teacher

`goal_orientation` 在手掌 BASE 坐标系中接收固定的目标旋转。每个 episode 开始时抽取一次目标，随后策略利用物体真实位置、四元数、线速度、角速度，以及手部状态调整动作。训练不需要相机，也不需要 RGB 重建。默认位置目标保持在原有抓持中心，本任务尚未控制任意目标平移。

成功条件同时要求旋转误差小于 10°、位置误差小于 15 mm、线速度小于 0.03 m/s、角速度小于 0.4 rad/s，并连续保持至少 0.5 秒。达标后该 episode 成功终止并重置。目标在 episode 内始终不变。使用 `task.env.goalOrientation.terminal_on_success=False` 可以继续观察达标后的保持行为，成功奖励仍只支付一次。目标超时默认 20 秒。

## 启动 8,192 环境、6,000 轮训练

在 `in-hand-rotation` 根目录执行。

```bash
conda activate robosyn
RUN="runs/rapidhand/goal_orientation_$(date +%Y%m%d_%H%M%S)"
TEACHER=runs/rapidhand/face_twist_01/set_obj6_block_corner/face-twist/nn/set_obj6_block_corner_face_twist.pth
bash scripts/goal_orientation.sh train "$RUN" "$TEACHER" \
  task.env.numEnvs=8192 \
  max_iterations=6000
```

脚本新建独立目录，已存在时拒绝覆盖。`GPU_ID=1 bash scripts/goal_orientation.sh ...` 可选择其他 GPU，默认 GPU 0。`max_iterations` 表示 PPO 累计训练轮数，与离线位姿网络遍历一遍数据的 epoch 含义不同。

旧 `face_twist` checkpoint 只用于初始化共享物理输入和动作网络。旧 18 维换面目标替换成 14 维朝向目标，新增输入权重为零。价值头与价值归一化重新初始化，优化器和轮数从零开始。物理输入的归一化均值与方差保留，统计样本计数重置以适应新目标。原 checkpoint 的路径、SHA256 与来源轮数记录在 `$RUN/initial.pth` 中。

目标难度按 PPO 轮次展开。1–1000 轮最大转角 30°，1001–2000 轮 60°，2001–3000 轮 120°，3001 轮以后 180°。下限为 15°。目标按 SO(3) 旋转空间的 Haar 测度在当前角度范围内采样；课程只影响后续 episode 新目标，已有目标保持不变。这是预设课程，不保证相应阶段已经收敛。

日志在 `$RUN/train.log`，TensorBoard 和模型在 `$RUN/set_obj6_block_corner/goal-orientation/`。关注旋转误差、episode 成功率、掉落率和当前课程最大角度。不同课程阶段目标难度不同，不宜只比较平均回报。常规 checkpoint 每 100 轮保存，最佳回报模型在 3100 轮之后才开始筛选，避免简单目标阶段占据 best 模型。

## 续训

```bash
RUN=runs/rapidhand/你的目标朝向训练目录
CHECKPOINT="$RUN/set_obj6_block_corner/goal-orientation/nn/你的中断checkpoint.pth"
bash scripts/goal_orientation.sh resume "$RUN" "$CHECKPOINT" max_iterations=6000
```

续训必须使用新任务的 checkpoint。它恢复优化器和累计轮次，并据轮次设置课程难度。每次续训保留单独的 `resume_时间_进程号.log`。此命令累计训练到 6000 轮，并非额外增加 6000 轮。

## 回放

```bash
bash scripts/goal_orientation.sh play "$RUN"
```

回放默认使用最佳回报模型、一个环境和完整 180° 目标范围。尚未产生最佳模型时，可以显式选择周期 checkpoint。

```bash
bash scripts/goal_orientation.sh play "$RUN" "checkpoint=$CHECKPOINT"
```

回放默认显示目标和实际真值位姿，不需要开启相机：

- 仿真窗口：青色虚线包围框是目标，黄色实线包围框是物体当前真值；RGB 箭头依次表示 X/Y/Z，目标轴使用虚线。线框表示物体外包围盒，只有显示用途，没有额外物理物体。
- 独立 `Object pose alignment` 窗口：左右并排显示目标与当前位姿，位置以毫米显示，四元数顺序为 XYZW，全部在手掌 BASE 坐标系中。两幅示意图使用相同视角、比例和目标位置参考点。
- 下方实时显示旋转误差、位置误差、线/角速度、当前连续保持时间以及 episode 耗时。`SUCCESS RECORDED` 表示本 episode 曾经成功，当前是否仍稳定由 `Currently stable` 单独表示。
- 自动重置后，目标与真值立即切换到新 episode；底部 `Last episode` 单独保留上一轮结果。

可显式控制显示：

```bash
bash scripts/goal_orientation.sh play "$RUN" "checkpoint=$CHECKPOINT" \
  task.viewer_goal_pose.enabled=True \
  task.viewer_goal_pose.panel=True \
  task.env.goalOrientation.terminal_on_success=False
```

`terminal_on_success=False` 用于观察成功后的持续保持，直到该 episode 的其他终止条件触发。`task.viewer_goal_pose.panel=False` 仅关闭数值窗口；`task.viewer_goal_pose.enabled=False` 关闭这套显示并恢复原坐标轴。`task.viewer_goal_pose.env_id=0` 指定环境，默认 `-1` 跟随相机选择（未开相机时为 0）。关闭数值窗口不会停止仿真。headless 训练不创建或更新这套显示，也不改变 checkpoint、策略输入、奖励或物理参数。

也可以指定一个目标四元数。顺序为 `[x,y,z,w]`，表示物体坐标系到手掌 BASE 坐标系的旋转，与相机坐标系和仿真 world 坐标系不同。目标必须与当前物体、抓持状态的可达范围匹配。

```bash
bash scripts/goal_orientation.sh play "$RUN" \
  task.env.goalOrientation.target_mode=fixed \
  'task.env.goalOrientation.target_quaternion_xyzw=[0,0,0,1]'
```

第一阶段尚未读取目标图像。后续可以为这些数值目标保存 top view 图像，再训练五指视觉 student。视觉 student 的输入必须去掉当前 teacher 使用的真值物体状态和真值目标误差。

## 连续目标交互回放

无需重新训练。使用已有 goal_orientation checkpoint 启动：

```bash
bash scripts/goal_orientation.sh play "$RUN" "checkpoint=$CHECKPOINT" \
  task.viewer_goal_pose.enabled=True \
  task.viewer_goal_pose.panel=True \
  task.viewer_goal_pose.interactive=True \
  task.env.goalOrientation.terminal_on_success=False
```

在 `Object pose alignment` 窗口中：

- 鼠标拖动左侧 `TARGET` 方块可自由旋转目标，松开鼠标提交；右键拖动或 Shift+拖动可滚转。拖动期间是明确标记的预览，右侧实际真值和误差仍来自当前已生效目标。
- `Random goal` 以物体当前真实朝向为起点随机生成下一个目标，使用当前配置的角度范围（回放默认15°–180°）。在仿真窗口按 **N** 也可随机换目标。
- `Step (deg)` 和 `BASE X/Y/Z +/-` 按指定角度绕手掌 BASE 轴增量旋转已有目标。
- `Euler XYZ (deg)` 输入绝对目标角度后点 `Apply Euler`（或回车）；约定为 `Rz(z) Ry(y) Rx(x)`，与显示的 XYZW 四元数等价。

切换目标不调用物理 reset，不改物体、关节、速度、动作目标、接触或历史观察。新目标在当前控制步结束后生效，下一次策略动作读取更新后的目标。重新开始该目标的计时、连续保持和成功判断。窗口显示 `Goal #` 与 `Last goal`；成功目标记录实际首次达标时的误差和耗时，不计用户达标后等待再点击的时间。

交互模式中，成功、目标20秒超时和原250控制步上限都不会重置物体，便于连续测试 A→B→C。超时会保留失败标记，用户换目标后重新计时；掉落或非有限状态仍会触发物理重置，并标注 `PHYSICAL RESET`。旧场景里尚未提交的操作会丢弃。关闭仿真窗口或按 Esc 退出；`games_num` 此时统计的是物理终止次数，不是切换目标次数。默认训练与未开启交互的普通回放保持原有终止规则。

这些操作修改的是目标物体的朝向；手里真实物体仍由策略控制。目标位置仍为原抓持中心。当前 teacher 使用仿真真值反馈。
