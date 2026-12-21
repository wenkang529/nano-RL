# 从零训练 Agentic RL：不依赖任何框架，手搓RL训练自己的Agent

面对动辄上万行的大模型推理与训练代码，你是否一头雾水？模型到底怎么推理出来，只懂个大概；想系统学习，又不知从哪入手？这个从零手写、能跑通的极简 RL 训练框架，就是为你准备的最佳入口。

> **项目地址**：https://github.com/wenkang529/nano-RL

## 适合谁

- 想搞清楚 **RL infra 到底在做什么** 的算法 / 工程同学：从「会调库」变成「能改、能调、能排障」。
- 准备做 **Agent RL**，但被 verl / LoongSage / Ray 的工程复杂度劝退，想先在一个干净的小框架里建立直觉的人。
- 需要 **教学或内部分享**：代码短、依赖少、一条命令能演示完整链路。
- 想在 **单卡** 上复现小模型 RL 实验，验证自己的想法的人。

## 学完你能得到什么

- **一个能跑的仓库**：一条命令看到端到端的 part 1 输出，而不是一堆看不懂的训练日志。
- **亲手写出完整链路**：配置系统 → chat template 编码 → 带 KV Cache 的批量生成 → token 级 logprob → loss mask → `Trajectory` 数据结构。
- **能自己解释并修复常见坑**：left padding、logprob 与 token 的对齐、EOS 是否计入 loss、本地权重路径、选错显卡导致 OOM。
- **为后续训练打地基**：reward、优势估计、GRPO、权重同步、多轮工具，都会建立在这套 `Trajectory` 和采样逻辑之上。
- **一套可复现的单卡实验流程**：每个数字（tok/s、显存、logprob）你都能在自己的机器上复现。

## 系列定位

| 维度 | 说明 |
| --- | --- |
| **硬件** | 一张显卡即可，可以是 RTX 4090，也可以是笔记本显卡 |
| **模型** | Qwen3-0.6B（可无感更换为其他常见 1B、2B 等模型） |
| **任务** | 训练一个能玩 countDown 小游戏的 Agent |
| **定位** | 一个 **极简** 的 RL 系列；不依赖任何框架，**从零写一个能跑的训练框架** |

## 系列共四章

1. **推理采样**：手写一个能跑的推理循环
2. **优势和 Loss 计算**：从头写一个损失函数
3. **梯度更新和权重同步**：用梯度下降更新模型权重
4. **多轮训练**：把自己的 Agent 训练出来

## 快速开始

```bash
# 1) 安装依赖
pip install -r requirements.txt

# 2) 准备模型：放在仓库外层的共享目录 ../../models/Qwen3-0.6B（本地目录或软链接均可）
#    大陆网络可用镜像下载：
HF_ENDPOINT=https://hf-mirror.com \
  huggingface-cli download Qwen/Qwen3-0.6B --local-dir ../../models/Qwen3-0.6B
#    或软链接已有权重：mkdir -p ../../models && ln -s /path/to/Qwen3-0.6B ../../models/Qwen3-0.6B

# 3) 采样并打印（默认多轮工具 Agent：可看 turns / tool_calls 与 <calc> 调用）
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --rollout

# 4) 训练（默认：多轮工具 Agent；trainer + rollout 两进程、共享内存同步权重、跑完存档）
#    --steps 覆盖步数，跑完存 outputs/checkpoints/model.pt
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --steps 3
```

> **第三章起，训练是「两个进程」**：trainer 持 fp32 主权重与优化器，spawn 一个独立的 rollout（推理）进程（精度取 `model.dtype`，通常 bf16）；每步把新权重经一块共享内存的扁平 buffer 同步过去，worker 应用后回 ack，trainer 收到 ack 才进入下一步（日志里看到 `[worker] applied vN`）。`--rollout` 仍是单进程采样；把 `train.load_path` 指向存档目录 `outputs/checkpoints`（内含 `model.pt`），就能加载训练后的权重来采样。想两卡分工：`CUDA_VISIBLE_DEVICES=0,1` + `weight_sync.rollout_device: cuda:1`。
>
> **第四章起，默认是多轮工具 Agent**：rollout 先让模型写 `<calc>EXPRESSION</calc>`，把 `Calculator result: ...` 回灌，再继续（最多 `agent.max_turns` 轮）；只有模型自己生成的 token 进 loss，工具观察 mask=0。想回到前三章的单轮行为，把 `agent.enabled: false`。

## 指标与绘图

训练每步把指标追加到 `train.metrics_path`（**目录**，默认 `outputs/metrics`，其中写入 `metrics.jsonl`；JSONL，每行一个 step），字段含 `reward_mean / adv_absmean / loss / tool_rate / mean_turns / num_tokens / elapsed_sec / weight_version`。画曲线：

```bash
pip install matplotlib          # 仅绘图需要（核心训练不依赖）
python scripts/plot_metrics.py outputs/metrics/metrics.jsonl outputs/metrics.png
```

想关闭写盘，把 `train.metrics_path` 留空即可。JSONL 也能直接 `pandas.read_json(path, lines=True)` 读来自己分析。
