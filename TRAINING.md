# Zero-HLM 的 DAgger 混合微调

我们从每个任务的[官方 GR00T N1.7 权重](https://huggingface.co/YDY0427/Zero-HLM-Bench-GR00T)独立起训，把已采集的纠错轨迹（recovery）与同任务的 [800 条仿真示范（SFT）](README.md#training-data)混合，离线做监督微调。保留初始权重的归一化统计，冻结视觉和语言主干，训练动作头的投影、扩散模型和视觉语言特征处理层（`tune_vlln`）。

## 怎么混合，怎么计算步数

两路数据均采用 50 Hz 的 LeRobot v2.1 格式。输入包含第一视角 RGB、34 维状态和任务指令。每个样本预测连续 40 步动作，每步包含 64 维 SONIC 潜变量和两个手部控制量。窗口在单条轨迹内逐帧滑动，长度为 `L` 的轨迹贡献 `max(0, L - 39)` 个样本。

[采样器](src/zerohlm_bench/dagger_mixture.py)对每个窗口独立选择数据源。`--mix a:b` 表示 recovery 与 SFT 的相对权重。设 recovery 共有 `N` 个有效窗口，目标为 `E` 个 recovery epoch，全局 batch 为 `B`。

```text
p = a / (a + b)
max_steps ≈ E × N / (B × p)
```

一个 recovery epoch 表示期望抽到 `N` 个 recovery 窗口。以 `1:2` 为例，每步 256 个样本中平均约 85 个来自 recovery，实际数量会波动。改成 `1:5` 后，保持相同的 recovery 训练量需要约两倍步数。纯 SFT（`0:1`）直接指定步数。

| 实验 | Recovery 轨迹 | 有效窗口 N | 混合比例 | 目标 epoch | 总步数 | 保存间隔 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 1 · curated_score_ge4 | 75 | 47,988 | 1:2 | 10 | 5,624 | 1,125 |
| Task 1 · curated_score_ge4 | 75 | 47,988 | 1:10 | 10 | 20,620 | 4,124 |
| Task 2 · 评分 ≥ 4 | 84 | 64,323 | 1:2 | 10 | 7,538 | 1,508 |

## 八卡训练示例

使用 8 张 L40S，单机 DDP、BF16、每卡 32 个样本、无梯度累积。优化器为 AdamW，权重衰减 `1e-5`。学习率在前 5% 的步数内预热到 `1e-5`，随后余弦衰减。

**环境**　[启动脚本](scripts/train_dagger.sh)使用仓库根目录的 `.venv`。实测 Python 3.10、PyTorch 2.7.1+cu118、Transformers 4.57.3、Accelerate 1.13.0 和 Decord 0.6.0。训练器来自 [NVIDIA Isaac-GR00T 固定版本](https://github.com/NVIDIA/Isaac-GR00T/tree/23ace64f17aa5015259b8609d371eb61a357c776)。我们把上游的 `gr00t/` 复制到独立目录，再用本仓库的 [SONIC 适配代码](integrations/groot/gr00t/)覆盖同名文件，将包含合并后 `gr00t/` 的父目录加入虚拟环境的 Python 搜索路径。

**数据**　以下命令从仓库根目录运行。将两处数据路径替换为已准备好的 LeRobot 目录，各自包含 `meta/`、`data/` 和 `videos/`。Task 2 实验使用了修复 `episode_000104.parquet` 时间戳后的 SFT 副本。切换到 Task 1 时，同步更换权重、两路数据、步数和输出目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train_dagger.sh \
  --checkpoint checkpoints/task2 \
  --recovery-data data/task2-recovery-ge4-84 \
  --pretrain-data data/task2-sft-verified \
  --mix 1:2 --batch-per-gpu 32 --accumulate 1 --workers 2 \
  --learning-rate 1e-5 --warmup-ratio 0.05 --seed 42 \
  --max-steps 7538 --save-steps 1508 \
  --output-dir "outputs/task2-1to2-$(date +%Y%m%d-%H%M%S)"
```

Task 2 每约 2 个 recovery epoch 保存一次，最后一步也保存。实际目录为 `checkpoint-1508`、`checkpoint-3016`、`checkpoint-4524`、`checkpoint-6032` 和 `checkpoint-7538`。可在输出目录的 `experiment_cfg/config.yaml` 核对混合权重与训练参数。发布推理模型时保留两个权重分片、索引、模型配置、处理器配置、embodiment ID 和归一化统计，优化器留在训练机。
