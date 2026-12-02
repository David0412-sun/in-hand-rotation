# Vision Hand 资产

本目录来自相邻项目 `rapidhand_isaacgym/assets`，包含默认的 `vision_hand` 及其可选碰撞简化版。原始 `urdf/vision_hand.urdf` 和 41 个 STL 网格按字节复制，没有修改关节、几何、惯量或限位。资产采用相对路径，运行时不需要相邻项目或原 Isaac Lab 项目。

`manifest.json` 保留原始来源、配置与依赖哈希，以及 `hands.vision_hand` 元数据。`integration.copied_files_sha256` 记录本目录实际复制的 42 个文件的 SHA-256；`hands.vision_hand.source_sha256` 则是导出前原始 URDF 的来源哈希，两者含义不同。

手部根节点及掌部节点均为 `BASE`，共有 20 个可动关节、20 个固定关节和 41 个 link。加载时须设置 `collapse_fixed_joints=False`，并按实际导入后的关节名称映射控制索引，不要假设 manifest 中的顺序就是 Isaac Gym 的 DOF 顺序。

以下 15 个 link 的名称包含 `TACTILE`，均保留碰撞几何，应通过实际刚体名称建立触觉索引：

- 拇指：`TDIP_TACTILE_DOWN`、`TDIP_TACTILE_UP`、`TPIP_TACTILE`
- 食指：`IDIP_TACTILE`、`IPIP_TACTILE`、`IMCPS_TACTILE`
- 中指：`MDIP_TACTILE`、`MPIP_TACTILE`、`MMCPS_TACTILE`
- 无名指：`RDIP_TACTILE`、`RPIP_TACTILE`、`RMCPS_TACTILE`
- 小指：`LDIP_TACTILE`、`LPIP_TACTILE`、`LMCPS_TACTILE`

`*_CAMERA` link 是保留的外壳几何；复制资产不会创建 Isaac Gym 相机传感器，也不会自动产生触觉读数。触觉读取由训练任务从接触力张量中提取上述刚体的接触信息。

源演示采用固定基座、位置驱动，默认刚度 3.0、阻尼 0.5、关节摩擦 0.01。Vision Hand 的 URDF 为所有 20 个可动关节设置了 1 Nm 力矩限位和 1 rad/s 速度限位，各关节角度范围以 URDF 为准。源演示初始目标为经过关节限位裁剪的零位；这些演示设置不代表已经完成旋转任务或硬件动力学标定。

## 可选的简化碰撞 URDF

`urdf/vision_hand_simple_collision.urdf` 复用原始 STL 作为外观，将 11 个结构件的 `<collision>` 替换为盒体：拇指的 `TMCPF`、`TMCPS`、`TDIP`，以及其余四指的 `MCPF` 和 `MCPS`。共保留 30 个碰撞网格，包括掌部、其余指节、全部 5 个 camera 外壳和 15 个 tactile 碰撞面。

这些盒体覆盖原始网格，但会填充圆角周围的空间，碰撞响应并不完全等价。没有强行替换全部 link：掌部和部分指节的包围盒会引入额外自碰撞，camera 的盒体也会侵犯邻指间隙，因此这些部件保留原始碰撞网格。

几何筛查中，默认姿态及 200 个带复位噪声的姿态没有新增自碰撞对，55 mm 双球均无初始穿透，最小几何间隙约 1.81 mm。该检查基于原始 STL 的数学凸包，不能覆盖完整关节活动范围。盒体角部相对原凸包的最大外扩约 13.6 mm，发生在四指 MCPS，因此应把该资产视为可选近似版本。

两个版本的 41 个 link、20 个可动关节、20 个固定关节、惯量、限位和外观完全一致。默认仍加载原始 URDF；在现有训练或回放命令中加入以下参数即可选择简化版，不需要新建任务或改变网络：

```bash
task.env.handAssetFile=urdf/vision_hand_simple_collision.urdf
```

训练与回放应使用相同的 URDF。旧权重的输入输出维度仍兼容，但碰撞形状变化可能改变动作效果。输出目录仍按物体和旋转轴组织，切换资产不会自动创建新的模型目录。

可用现有接触检测脚本逐个检查触觉的触发、释放与不同环境之间的隔离：

```bash
python scripts/check_rapidhand_tactile.py \
  --asset-file urdf/vision_hand_simple_collision.urdf --headless \
  --output /tmp/rapidhand_simple_collision_tactile.json
```

此方案简化的是碰撞形状，刚体、关节和形状数量没有减少；不能据此保证 4096 个环境的长期训练不再发生显存或 PhysX 错误。原始导入文件的哈希仍由 `manifest.json` 记录，简化版是独立的派生资产。

2026-10-23 在 RTX 4080 / Isaac Gym Preview 4 上验证通过：15 个触觉的接触、释放和环境隔离检查；55 mm 双球的 256 环境、10 轮可视化训练；保存模型后 16 环境、128 个控制步的可视化回放；4096 环境、2 轮短训。验证使用原有自碰撞设置，训练、回放数据及模型参数均为有限数值。4096 环境对照中，新旧版显存采样处于相近水平，尚无明显节省证据；短训也不代表 4000 轮稳定性已经验证。测试产物保存在 `/tmp/rapidhand_simple_collision_validation/`，没有覆盖 `runs` 下的模型。

## 可选的低顶点凸包碰撞 URDF

`urdf/vision_hand_lowpoly_collision.urdf` 基于上述简化版，进一步替换掌部
`BASE`、拇指 `TPIP` 及其余四指的 `PIP/DIP`，共 10 个碰撞网格。
专用 STL 位于 `meshes/collision_lowpoly/`。原始视觉网格、惯量、关节、
41 个 link、15 个 tactile 碰撞面、5 个 camera 外壳及挂载坐标均保留；
其余 11 个盒体仍沿用简化版。该版本仍是 41 个碰撞几何，不减少刚体数量。

新凸包由原始凸包顶点的子集构成，控制在每个凸包最多 64 个顶点，
并检查共面多边形不超过 32 个顶点。形状向内近似，避免在原凸包外新增
碰撞凸起。离线几何最大内缩量控制在 1 mm 内，优先达到 0.5 mm。
这些是导入前的几何约束，PhysX 导入时仍会进行 cooking，不能替代实际
GPU 接触验证，也不代表显存会按网格顶点减少比例下降。

| 替换部件 | 新凸包顶点数 | 最大向内误差 |
| --- | ---: | ---: |
| BASE | 64 | 0.866 mm |
| TPIP | 60 | 0.499 mm |
| 其余四指 PIP | 每个 64 | 0.538 mm |
| 其余四指 DIP | 每个 59 | 0.495 mm |

在已有训练或回放命令中增加：

```bash
task.env.handAssetFile=urdf/vision_hand_lowpoly_collision.urdf
```

新资产共用现有任务、网络和物体输出目录，无须新增任务脚本；训练和回放
应选择同一份 URDF。可用下面的独立临时目录做 60 mm 截角方块短训：

```bash
bash scripts/teacher_rapidhand.sh 0 +object=block_corner_60mm \
  task.env.handAssetFile=urdf/vision_hand_lowpoly_collision.urdf \
  task.env.numEnvs=64 max_iterations=10 headless=False force_render=True \
  train.params.config.minibatch_size=1024 \
  train.params.config.central_value_config.minibatch_size=1024 \
  train.params.config.train_dir=/tmp/rapidhand_lowpoly_smoke
```

使用 `python scripts/build_rapidhand_lowpoly_collision.py` 可重建候选资产；
加 `--check` 只验证当前生成结果。构建需要项目环境中的 NumPy 和 SciPy，
训练直接读取生成的 STL。详细几何测量见 `collision_lowpoly_report.json`。

2026-10-27 验证：生成器 `--check` 重建一致；原资产和任务配置哈希保持
不变，新网格封闭、朝外、凸形且位于原凸包内部。CPU PhysX 下，15 个触觉
全部通过按压、释放及跨环境隔离检查；55 mm 双球和 65 mm 截角方块均完成
8 环境、2 轮 PPO 训练，并恢复各自保存的模型回放 64 个控制步。
两任务均保留自碰撞，动作、观测、奖励、状态、网络参数及 loss 均为有限值。
方块短训结束前尚无完整 episode，文件名中的 `rew-inf` 是原训练框架的
空统计标记；随后回放已覆盖 reset。测试产物位于
`/tmp/rapidhand_lowpoly_validation/`，正式模型未覆盖。
当前验证环境没有可访问的 GPU，因此尚未验证 GPU 长训显存变化、GUI 或
相机画面。新增资产需通过对应 GPU 对照后才能判断是否缓解显存上涨。

## 附件合并与全部碰撞网格简化

`urdf/vision_hand_merged_collision.urdf` 是独立的新变体，直接从原始
`vision_hand.urdf` 生成，不继承前一版的盒体近似。15 个 tactile 和 5 个
camera 固定叶节点合入各自父 link，最终为 **21 个 link、20 个可动关节、
21 个碰撞几何**。新碰撞文件全部位于 `meshes/collision_merged/`，每个
保留 link 对应一个低顶点凸包；原始 41 个碰撞网格均参与了生成。

20 个可动关节的原始 XML 块逐字保留，包括名称、顺序、parent/child、
origin、axis、limit。20 个附件固定关节被移除，其固定变换应用到父 link
内的几何和惯量，并保存在 `collision_merged_report.json` 的 `merged_frames`
中供后续消费者使用。父 link 坐标系没有重定义。全部 41 份 visual 继续
使用原 STL；附件 visual 移入父 link，直接保留原 fixed joint 的 XYZ/RPY
字符串，不把原始近似角度改写成精确的 pi 或 pi/2。

每个组合 link 的质量、质心和惯量由原始 URDF 通过刚体坐标变换及平行轴
定理合并，不按简化网格重新估算。总质量仍为约 4.76259066756637 kg，
也保留了原文件中较大的 MCPF 质量值。

全部碰撞合计从 **212,085 个三角面降为 2,276 个**。每个新凸包最多 64 个
顶点，共面多边形最多 32 个顶点。相对于父 link 内各原始部件的组合凸包，
测得最大向内近似误差为 0.866 mm。不过，一个凸包会填充部件间的凹槽：
新表面到原部件凸包并集的采样最大距离约 1.548 mm，该采样值不是全局误差
上界。因此关节/运动学保持一致，不代表碰撞响应与原始资产完全相同，也
不能从 STL 面数直接推算长期训练的显存节省。

重建及独立离线验证：

```bash
python scripts/build_rapidhand_merged_collision.py
python scripts/build_rapidhand_merged_collision.py --check
python scripts/check_rapidhand_merged_collision.py \
  --output assets/rapidhand/collision_merged_validation.json
```

生成器仅写独立的新变体；`--check` 在内存中重建并核对字节，不修改资产。
独立验证器不读取生成报告，而是直接比较原始与新 URDF。2026-11-10 的
检查通过：20 个可动 joint XML 一致；零姿态和 200 个随机姿态中，4,221 次
保留 link 位姿与 8,241 次 visual 世界位姿比较误差均为 0；整手质量、COM
和惯量误差均在双精度舍入范围内。结果保存在
`collision_merged_validation.json`。

同日 RTX 4080 的 GPU PhysX/离屏渲染导入检查也通过：原始/新资产的
20 个导入 DOF 顺序、限位、速度和力矩限制一致，保留 link 的最大位置差
约 2.17e-7 m、旋转差约 3.75e-7 rad。7 个姿态、2 个视角的外观轮廓 IoU
最低为 0.999974，所有合入父 link 的 visual 均显示完整。该检查使用 CPU
state API pipeline，未验证训练的 GPU tensor pipeline。对比图为
`collision_merged_preview.png`（左原始外观、中合并外观、右新碰撞体）。

开启同样自碰撞过滤和 PD 参数的 120 步对照全部保持有限值，但并非
稳定性验收：clipped 零姿态中，原始/合并资产最大关节目标偏差分别约
0.363/1.502 rad；YAML 默认预弯曲姿态中分别约 1.193/1.200 rad。
因此不能宣称合并几何没有新增接触影响，也没有验证训练稳定性或显存
收益。完整导入与短时自碰撞结果保存在 `collision_merged_gym_validation.json`。

本次仅生成并验证资产，**没有适配现有训练、回放或采集入口**。这些入口
仍要求 15 个独立 tactile body，并以独立 camera body 定义指尖参考点和
相机挂载。新 URDF 不再提供这些 body，因此不能只替换 `handAssetFile`
就直接运行。后续适配需要显式处理触觉缺失，并通过报告中的固定变换恢复
相机及指尖参考坐标；不能把父 link 的总接触力冒充独立触觉读数。

在图形桌面的项目目录中，可独立预览合并版 URDF：

```bash
conda activate robosyn
python scripts/preview_rapidhand_urdf.py
```

按 `R` 恢复初始视角，`Q` 或 `Esc` 退出。
这是静态资产预览，不执行物理步进或训练。默认加载合并版，也可通过
`--asset-file urdf/vision_hand.urdf` 对比原始资产。
