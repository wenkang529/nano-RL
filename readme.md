# 从零实现 Agentic RL：我教小模型用工具，它却学会了偷懒

代码库：https://github.com/wenkang529/nano-RL 
> 一系列循序渐进的文字教程：从零手写一个 Agentic RL 训练框架。
> 一张 4090，一个小模型，一条能跑通、能复现、能讲清楚的实现路线。

## 系列定位

- **形式**：纯文字教程，不配视频。每章独立可读，按顺序看能搭出完整框架。
- **硬件**：一张 RTX 4090 24GB，单卡跑完。
- **模型**：Qwen3-0.6B（小模型；换 1.5B/3B 不影响方法论）。
- **任务**：24 点 + 计算器起步，后续可换搜索、代码执行、浏览器操作。
- **交付**：约 1500–2500 行开源框架、可复现配置、训练曲线、模型权重。

## 技术栈与依赖策略

### 从零的边界

“从零实现 RL 框架”不等于“从零实现 Transformer、autograd、BPE”。本系列的边界：

- **用 HuggingFace 提供**：模型结构、权重加载、tokenizer、chat template。
- **全部手写**：环境、工具、多轮轨迹、loss mask、reward、优势、GRPO、训练循环、权重同步、日志。

这样 1500–2500 行代码里，90% 是 RL 框架自身的逻辑，而不是在重写模型和分词器。

### 最小依赖

```text
torch>=2.4
transformers>=4.44
safetensors>=0.4
pyyaml>=6.0
matplotlib>=3.8
```

不引入 Ray、Megatron-Core、Megatron-Bridge、SGLang、TransferMesh、TransformerEngine、Apex、Hydra、W&B、FastAPI、datasets。这些是 LoongSage 在多机、大模型场景下的答案，不是单卡教程的必需品。

### 三套依赖方案

| 方案 | 直接依赖 | 代码量 | 用途 |
|---|---|---|---|
| A 推荐主线 | torch + transformers + safetensors + pyyaml + matplotlib | 第一部分约 800–1200 行 | 第一部分主线 |
| B 去掉 transformers | torch + tokenizers + safetensors + jinja2 + pyyaml | 多 400–600 行 | 后续番外 |
| C 极限纯 PyTorch | torch + 标准库 + 字符级 tokenizer | 玩具级 | 开篇/生成原理演示 |

主线用 A，把篇幅留给 RL 逻辑；B 留到后面展示“连模型也手写”的代价；C 只用来讲清原理。

### 各章依赖引入节奏

| 阶段 | 新增依赖 | 说明 |
|---|---|---|
| 开篇 + 第 1–7 章 | torch、transformers、safetensors、pyyaml、matplotlib | 模型加载、生成、rollout；不引入新依赖 |
| 后续部分 | 按需引入 | 工具、训练、评估；vLLM 只在工程化部分 |

### 单卡 24GB 的取舍

- **第一部分只做推理**：0.6B 的 bf16 权重约 1.2GB，KV Cache 和激活占几 GB，24GB 很宽裕。
- **后续训练部分**：训练和推理同卡，分时复用；第一部分不引入 vLLM。
- **权重同步**：第一部分不需要；后续同进程直接 `load_state_dict`，分离进程用 `multiprocessing` + 共享内存/CUDA IPC。
- **优化器**：后续训练用 `AdamW` + bf16 autocast + gradient checkpointing + micro batch 1；0.6B 不需要 DeepSpeed 或 8-bit Adam。
- **后续工程化部分再上 vLLM/SGLang**：训练峰值约 15GB，给推理留 6–8GB。

### 不建议自己写的部分

autograd、Attention 内核（用 PyTorch SDPA）、优化器（用 AdamW）、BPE tokenizer、分布式通信（多卡用 `torch.distributed`）、模型结构（主线用 HF）。这几样自己写，投入产出比很低，而且容易和模型权重对不上。

### 风险清单

| 风险 | 后果 | 规避 |
|---|---|---|
| tokenizer / chat template 不一致 | 训练和推理的 token 对不上，logprob 全错 | 全程用同一个 tokenizer，保存实际 token 序列 |
| Qwen3 结构细节写错 | 权重加载后输出乱码 | 主线用 HF；手写模型只放后续番外 |
| bf16 logprob 数值误差 | ratio / KL 不稳 | 关键 logprob 用 fp32 算，监控 K3 KL |
| 多轮 loss mask 写错 | 把工具输出也算进 loss | 写一个 mask 调试器，打印哪些 token 参与 loss |
| 24GB OOM | 训练跑不起来 | 先 10 步 smoke test；gradient checkpointing；micro batch 1 |
| 生成太慢 | 一章实验跑几天 | 第一部分用小数据 + 短序列；后续工程化再上 vLLM |

## 第一部分 · 模型加载与推理 rollout

> **目标**：从权重文件出发，写出一条能用的单轮 rollout：
> tokenizer → model → forward → generate → logprob → trajectory。
> 这一部分不碰 reward、GRPO 和工具，先把“模型怎么说话、怎么把说的话记下来”搞明白。

### 开篇｜10 分钟把项目跑起来

**目标**：一个能启动、能打印配置、能判断 CUDA 是否可用的空壳。

- **代码产出**：`agentic_rl/__init__.py`、`config.py`、`cli.py`、`configs/debug.yaml`
- **关键内容**：
  - 目录结构：`model/`、`rollout/`、`train/`、`configs/`
  - dataclass 配置：模型路径、dtype、device、seed、max_new_tokens
  - 日志：打印 config、PyTorch/CUDA 版本、显存
- **验证**：`python -m agentic_rl.cli --config configs/debug.yaml`，看到配置和设备信息。
- **坑**：不要一上来写 Trainer；先把入口、配置、随机种子跑通。

### 第 1 章｜Tokenizer 与 chat template：把对话变成 token

**目标**：输入 `messages`，输出 `input_ids`、`attention_mask`，并能解码回文本。

- **代码产出**：`model/tokenizer.py` 的 `load_tokenizer()`、`encode_chat()`
- **关键内容**：
  - Qwen3 tokenizer 的加载与 special tokens
  - `apply_chat_template(..., add_generation_prompt=True)`
  - system / user / assistant 三种角色
  - padding side、truncation、max_length
- **验证**：打印一段对话的 token id、解码文本、角色 token 的位置。
- **坑**：chat template 版本不一致；BOS/EOS 重复；生成时用 left padding。

### 第 2 章｜模型加载：0.6B 权重、dtype 和显存

**目标**：加载 Qwen3-0.6B，能跑一次 forward，看到 logits 形状。

- **代码产出**：`model/loader.py` 的 `load_model()`
- **关键内容**：
  - `AutoModelForCausalLM.from_pretrained`
  - bf16、`eval()`、`requires_grad_(False)`
  - 参数量、权重显存、`use_cache`
  - tied embeddings / lm_head
- **验证**：`model(input_ids).logits.shape == [B, T, V]`；打印显存占用。
- **坑**：dtype 和 device 不一致；padding token 未设置；忘了 `eval()`。

### 第 3 章｜前向与 logits：一次 forward 到底输出了什么

**目标**：理解 logits、next-token 分布、temperature/top-p 的关系。

- **代码产出**：`model/forward.py` 的 `next_token_logits()`、`sample_next_token()`
- **关键内容**：
  - logits 形状 `[B, T, V]`，取最后一个有效 token
  - `log_softmax`、temperature、top-k、top-p
  - greedy vs sampling
- **验证**：给一个 prompt，打印 top-5 下一个 token 和概率。
- **坑**：logits 未归一化；padding 位置不能取；temperature=0 要特判。

### 第 4 章｜最简单的生成循环：不用 KV Cache 先跑通

**目标**：一个 20 行的 `generate_naive()`，能续写一段文本。

- **代码产出**：`rollout/generate.py` 的 `generate_naive()`
- **关键内容**：
  - prefill + 逐步 decode
  - 采样、append、EOS 停止、max_new_tokens
  - 每步都重算全序列（故意慢，先讲清楚）
- **验证**：prompt → continuation；打印每一步 token。
- **坑**：忘记 EOS；采样后没 append；max_new_tokens 和 max_length 混淆。

### 第 5 章｜KV Cache：把生成从 O(n²) 降到 O(n)

**目标**：实现带 KV Cache 的生成，和 naive 版对比速度和输出。

- **代码产出**：`rollout/generate.py` 的 `generate_with_cache()`
- **关键内容**：
  - `past_key_values`、prefill vs decode
  - attention_mask、position_ids、cache 长度
  - 显存换速度
- **验证**：同一 prompt，naive vs cache 的耗时、输出一致性。
- **坑**：position_ids 偏移；cache 和 padding 混用；`use_cache=True`。

### 第 6 章｜批量生成与 logprob：一次采样一组轨迹

**目标**：一个 batch 的 prompts，生成 G 条轨迹，并记录每条 token 的 logprob。

- **代码产出**：`rollout/batch.py` 的 `batch_generate()`、`compute_logprobs()`
- **关键内容**：
  - left padding、attention mask、变长序列
  - 每道题采样 G 条（GRPO 的组）
  - `log_softmax` + `gather` 取采样 token 的 logprob
  - 温度、top-p、随机种子
- **验证**：4 个 prompt × 2 条，打印 shape、logprob、解码文本。
- **坑**：left padding 的 position_ids；gather 索引错位；logprob 和 token 没对齐。

### 第 7 章｜Rollout 数据结构与单轮 rollout：把一条轨迹存下来

**目标**：`rollout(prompt) -> Trajectory`，包含 tokens、logprobs、loss_mask、reward 占位。

- **代码产出**：`rollout/trajectory.py`、`rollout/single_turn.py`
- **关键内容**：
  - `Trajectory` dataclass：prompt / response / tokens / logprobs / loss_mask
  - prompt token 不参与 loss，response token 参与
  - 保存为 JSONL，能重新加载
  - 打印“哪些 token 参与 loss”
- **验证**：一条完整轨迹；保存/加载一致；loss_mask 可视化。
- **坑**：prompt 和 response 分界；EOS 是否算 loss；logprob 长度和 response 对齐。

## 第一部分验收标准

- 一条命令：`python -m agentic_rl.rollout.demo --config configs/debug.yaml`
- 输出：一条完整轨迹（prompt、response、每 token logprob、loss_mask）
- 指标：生成 N 条轨迹的耗时、tokens/s、显存峰值
- 代码：不依赖 vLLM、Ray、Megatron；只用 torch + transformers

## 写作约定

每章必须包含：

1. 一个可运行的里程碑（代码或配置）。
2. 一张能单独传播的图（曲线、对比、翻车截图）。
3. 一个真实的失败或反直觉发现。
4. 一条 10 分钟可复现的命令。

## 每章结构

1. 开头 150 字：这一章要解决的具体问题，或一个反直觉现象。
2. 一张主图：本章模块在整体框架中的位置。
3. 原理：为什么需要它，不写会怎样。
4. 实现：从接口到关键代码，逐段讲。
5. 验证：跑一个最小例子，给出预期输出。
6. 踩坑：至少一个真实错误和修复。
7. 可复现：命令 + 配置 + 仓库链接。
8. 下一章预告：下一章会补上哪个零件。
