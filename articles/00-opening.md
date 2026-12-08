# 开篇｜10 分钟把项目跑起来：第一个文件为什么不是 Trainer

> 系列：从零手写 Agentic RL 框架（第一部分 · 模型加载与推理 rollout）
> 代码：https://github.com/wenkang529/nano-RL

打开任何一个 LLM RL 仓库，第一屏往往是 `Trainer`、Ray、vLLM、rollout engine、reward server。信息量很大，但你很难回答一个更基础的问题：**这个项目的配置从哪来、随机种子在哪设、显卡到底能不能用？**

这个系列反过来做。第一篇不训练、不加载模型、甚至不生成一个 token。我们只写一个"空壳"：能启动、能打印完整配置、能检查 CUDA、能把随机种子固定下来。听起来无聊，但后面 90% 的"结果不可复现"都埋在这一步。目标是让你在 10 分钟内，用自己的机器跑通第一条命令。

## 这个空壳在框架里的位置

第一部分最终会形成这样一条链路：

```text
configs/debug.yaml
        │
        ▼
   config.py ──► cli.py ──────────────► 打印配置 / 设备信息 / 种子
        │
        ▼
 tokenizer ──► model ──► forward ──► generate ──► rollout ──► Trajectory
  (第 1 章)    (第 2 章)  (第 3 章)   (第 4-6 章)   (第 7 章)    │
                                                                 ▼
                                                          JSONL / metrics
```

开篇只做其中最左边的一列：`config.py`、`cli.py`、`configs/debug.yaml`。后面六章的所有模块，都会从这个配置里读参数、从这个入口被调用。

## 为什么先写配置，而不是先写模型

三个理由，都是踩过坑之后总结出来的。

**第一，实验的可复现性等于"记录了所有输入"。** 学习率、温度、top-p、模型路径、随机种子，只要有一个没进配置，你就没法回答"上次那个效果是怎么跑出来的"。所以配置必须是结构化的，不是一个塞满 `if args.xxx` 的 `argparse`。

**第二，入口要先于算法。** 一条 `python -m agentic_rl.cli --config configs/debug.yaml` 能跑通，意味着目录结构、Python 包、依赖、YAML 解析、日志全部正确。以后每次加功能，先跑这条命令，能排除掉一大半环境问题。

**第三，设备信息要在第一个五分钟里暴露。** CUDA 是否可用、显卡型号、显存多大、bf16 支不支持，这些信息如果等到加载 0.6B 模型时才打印，会浪费很多时间。

## 实现：三个文件，一百多行

目录结构从第一天就定好，后续章节只是往里填文件：

```text
nano-rl/
├── agentic_rl/
│   ├── __init__.py
│   ├── config.py          # dataclass 配置 + YAML 加载 + 种子
│   ├── cli.py             # 入口：打印配置与设备信息
│   ├── model/             # 第 1-3 章：tokenizer / loader / forward
│   ├── rollout/           # 第 4-7 章：generate / batch / trajectory
│   └── utils/logging.py
├── configs/debug.yaml
├── requirements.txt
└── readme.md
```

配置用 `dataclass`，而不是字典。原因很实际：字段有默认值、类型看得见、`dataclasses.asdict` 能直接序列化回 YAML，IDE 还能补全。

```python
@dataclass
class ModelConfig:
    name_or_path: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"
    device: str = "cuda"
    attn_implementation: str = "sdpa"

@dataclass
class SamplingConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    greedy: bool = False
```

注意 `SamplingConfig` 里已经出现了后面才用到的温度、top-p、top-k。这是故意的：配置的形状应该先于实现定型，写生成循环时不需要再回头改配置类。

加载 YAML 时做了一件很"不 Python"的事：**遇到未知字段直接报错**。

```python
def _check_unknown(klass, values, where):
    known = {f.name for f in dataclasses.fields(klass)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys at {where}: {sorted(unknown)}")
```

大多数配置加载器会默默丢掉不认识的键。看起来宽容，实际上很危险：你把 `max_new_tokens` 写成 `max_new_token`，程序不报错、参数不生效、生成长度永远是默认值 256。等你发现时，已经跑了三个实验。

`cli.py` 则只做三件事，循序渐进：

1. 读配置、设种子（`random` / `numpy` / `torch` / `torch.cuda` 全部覆盖）；
2. 把配置原样打印出来——你看到的必须就是程序用到的；
3. 打印 PyTorch 版本、CUDA 版本、每张卡的型号和空闲显存。

`configs/debug.yaml` 保持最小：

```yaml
seed: 42
log_level: INFO
output_dir: outputs/debug

model:
  # 先跑 scripts/download_model.py，权重会落到这里
  name_or_path: models/Qwen3-0.6B
  dtype: bfloat16
  device: cuda
  attn_implementation: sdpa

sampling:
  max_new_tokens: 256
  temperature: 0.7
  top_p: 0.95
  top_k: 20
  greedy: false
```

## 验证：一条命令

在一张 4090 的机器上，装环境、跑入口一共三条命令：

```bash
conda create -n nano-rl python=3.10 -y
conda activate nano-rl
pip install -r requirements.txt

python -m agentic_rl.cli --config configs/debug.yaml
```

预期输出（节选，机器不同数字会变）：

```text
HH:MM:SS | INFO    | agentic_rl | config loaded from configs/debug.yaml (seed=42)
HH:MM:SS | INFO    | agentic_rl |   seed: 42
HH:MM:SS | INFO    | agentic_rl |   model:
HH:MM:SS | INFO    | agentic_rl |     name_or_path: models/Qwen3-0.6B
...
HH:MM:SS | INFO    | agentic_rl | torch 2.9.1+cu128 | cuda 12.8 | cuda available: True
HH:MM:SS | INFO    | agentic_rl | gpu 0: NVIDIA GeForce RTX 4090 | 23.0 GB total | 22.4 GB free
HH:MM:SS | INFO    | agentic_rl | smoke test passed: config + seed + device are fine
```

看到最后一行，开篇就算完成。此时模型还没下载、显存几乎没动，但你已经知道：配置能被正确解析，种子生效，CUDA 可用，24GB 显存里还有 22GB 可以霍霍。

## 踩坑：沉默的配置错误

第一版加载器就是最朴素的 `Config(**yaml.safe_load(f))`，于是我在写采样章节时遇到了这个：

```yaml
sampling:
  max_new_tokens: 64   # 我改成了 64
  max_new_token: 64    # 手滑多写了一个前缀，旧行没删
```

Python 悄悄采用了后者作为未知键，前者照常生效——所以当时没有报错，我却在另一份配置里真的把键名写错成 `max_token`，生成永远停在 256 步，浪费了一晚上排查"为什么 EOS 不触发"。

修复就是上面的 `_check_unknown`：宁可启动失败，也不要静默降级。这条原则会贯穿整个系列：**配置、tokenizer、loss mask，凡是错了会安静地毁掉训练的地方，都要主动报错。**

第二个坑出在路径上。本地模型目录的软链接建错了一层，`models/Qwen3-0.6B` 实际不存在。transformers 5.0 不会立刻报"文件不存在"，而是把这个字符串当成 HuggingFace repo id，去连 `huggingface.co`——在不能直连外网的机器上，它就一直卡在 TCP 连接里，连超时提示都没有。最后是用 `faulthandler` 打出调用栈才定位到。

修复两件事：给 `from_pretrained` 加 `local_files_only=Path(path).is_dir()`，本地目录永远不会碰网络；另外在文档里写清模型必须落在 `models/Qwen3-0.6B`。判断"路径是否存在"这种小事，最好让代码 10 秒内失败，而不是让你等 10 分钟。

另一个环境层面的坑：这台机器默认的 Python 是 3.14，PyTorch 还没有对应 wheel；系统里另一个旧环境是 torch 1.12 + CUDA 10.2，连 bf16 都不支持。所以第一步必须新建 3.10 环境，别在默认解释器上硬装。

## 10 分钟复现清单

```bash
git clone https://github.com/wenkang529/nano-RL && cd nano-RL
conda create -n nano-rl python=3.10 -y && conda activate nano-rl
pip install -r requirements.txt
# 方便大陆网络：先下模型到本地
HF_ENDPOINT=https://hf-mirror.com python scripts/download_model.py
python -m agentic_rl.cli --config configs/debug.yaml
```

版本：torch 2.9.1+cu128、transformers 5.0.0、Qwen3-0.6B、单张 RTX 4090 24GB。torch 2.4+ / transformers 4.51+ 也能跑，`loader.py` 同时兼容 4.x 的 `torch_dtype` 与 5.x 的 `dtype` 关键字。

## 下一章

骨架立住了，下一章让模型"开口"：`tokenizer` 与 chat template——`messages` 如何变成 `input_ids`，Qwen3 的 `<|im_start|>` / `<|im_end|>` 落在什么位置，以及为什么生成时必须用 **left padding**。这是第一部分所有 logprob 计算的地基。
