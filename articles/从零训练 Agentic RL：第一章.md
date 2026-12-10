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
2. **优势和梯度更新**：从头写一个损失函数
3. **权重同步**：用梯度下降更新模型权重
4. **多轮训练**：把自己的 Agent 训练出来

在这之后还会再出一期效率系列优化，这一期只是让模型训练跑起来，但怎么让模型训练跑的更快，跑的更稳，这都是下一期要解决的问题。



## 全部依赖的库

```
torch>=2.4
transformers>=4.51
safetensors>=0.4
pyyaml>=6.0
```

---


## 第一部分：推理采样

整个系列的目标是这样一个循环：

```
 采样轨迹  ──►  算 reward  ──►  估计优势  ──►  梯度更新  ──►  同步权重  ──► （回到采样）
 (part 1)      (后续)         (后续)        (后续)         (后续)
```

第一部分只做最左边、也是最容易被跳过的一块：**把模型采样成一条带 logprob 和 loss mask 的轨迹**。没有 reward、没有梯度、没有优化器。但后面每一个环节，都吃这里产出的数据。数据错了，训练再花哨也没用。

具体到 part 1，代码就是这条链路：

```
configs/train.yaml
        │  load_config()  ← config.py（dataclass + 设种子）
        ▼
     main.py
        │  load_tokenizer() / load_model()        ← model.py（本地加载、bf16、冻结参数）
        │  encode_batch()（chat template、left padding）← model.py
        ▼
   generate.py  ── KV Cache 逐 token 解码 ──►  tokens + 每 token 的 logprob
        │
        ▼
   rollout.py   ── Trajectory(prompt_ids, response_ids, logprobs, loss_mask)
        │
        ▼
   main.py 打印：tok/s、峰值显存、每条 response 与 loss mask
```

注意这里采用了**自顶向下**的组织方式：开篇先把整条链路跑通、看清全貌，后面的章节再逐个模块拆开讲「为什么这么写」。这样你一开始就知道每个零件的用途，而不是在空文件里盲写。

## 代码结构（与仓库完全一致）

仓库刻意保持最小：**没有 README、没有下载脚本、没有多余的包层级**，只有能跑的核心代码。

```
nano-rl/
├── main.py              # 入口：--rollout 加载模型、批量 rollout、打印轨迹（默认训练）
├── configs/train.yaml   # 全部可调参数（每项都有注释）
├── requirements.txt     # torch / transformers / safetensors / pyyaml
└── agentic_rl/
    ├── __init__.py
    ├── config.py        # 三组 dataclass + YAML 加载 + 设种子
    ├── model.py         # tokenizer / 模型加载 / chat 编码
    ├── generate.py      # 采样 + KV Cache 生成循环
    └── rollout.py       # Trajectory + 批量 rollout
```

每个文件的职责很单一：

- `config.py`：参数从哪来。三组配置（模型、采样、rollout）都是 `dataclass`。
- `model.py`：模型怎么加载、对话怎么变成 token。
- `generate.py`：token 怎么一步步采样出来，logprob 怎么记录。
- `rollout.py`：一次采样怎么变成一条训练用的 `Trajectory`。
- `main.py`：把上面这些串起来，并把结果打印到你眼前。

## 为什么从「配置」而不是「模型」开始

三个理由，都是踩坑之后总结出来的。

**第一，可复现性等于「记录了所有输入」。** 温度、top-p、模型路径、随机种子，只要有一个没进配置，你就没法回答「上次那个效果是怎么跑出来的」。所以配置必须是结构化的，而不是一个塞满 `if args.xxx` 的 `argparse`。

**第二，入口要先于算法。** 一条 `python main.py --config configs/train.yaml` 能跑通，意味着目录结构、Python 包、依赖、YAML 解析、显存分配全部正确。以后每次加功能，先跑这条命令，能排除掉一大半环境问题。

**第三，设备信息要在第一个五分钟里暴露。** CUDA 是否可用、显卡型号、参数量、显存占用——`main.py` 一上来就打印，不等到出错才让你猜。

## 实现要点

下面按数据流动的顺序，把 `config.py → model.py → generate.py → rollout.py → main.py` 逐段讲清楚，每段代码都能在仓库里找到对应实现。

### 1. 配置与加载

配置用 `dataclass`，字段有默认值、类型看得见、IDE 能补全：

```python
@dataclass
class ModelConfig:
    name_or_path: str = "models/Qwen3-0.6B"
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

`ModelConfig` 的 `dtype`、`device`、`attn_implementation` 分别控制权重精度、运行设备与注意力实现（`sdpa` 是 PyTorch 的融合内核）。`RolloutConfig` 管的是「采样几条、prompt 多长、要不要 thinking」，顶层 `Config` 再把三组参数和种子组合起来：

```python
@dataclass
class RolloutConfig:
    group_size: int = 2
    enable_thinking: bool = False
    include_eos_in_loss: bool = True
    max_prompt_length: int = 2048
    prompts: list[str] = field(default_factory=list)

@dataclass
class Config:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
```

加载 YAML 时，我们没有写一堆「未知字段校验」的代码，而是**利用 dataclass 构造函数天然拒绝未知键**这一点：

```python
def load_config(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sections = {name: _SECTIONS[name](**raw.pop(name, {}) or {}) for name in _SECTIONS}
    # dataclass 构造函数会拒绝未知键，写错参数名会直接抛 TypeError
    cfg = Config(**sections, **raw)
    set_seed(cfg.seed)
    return cfg
```

`configs/train.yaml` 保持最小，只有三组参数：

```yaml
# nano-rl 配置文件：所有可调参数集中在这里，改完直接重跑 `python main.py`
seed: 42                            # 全局随机种子；固定后采样结果可复现

model:
  name_or_path: models/Qwen3-0.6B   # 权重路径：本地目录即可离线加载；也可填 HF repo id（需联网）
  dtype: bfloat16                   # 权重精度：bf16 省显存且 4090 原生支持，可选 float16 / float32
  device: cuda                      # 运行设备：cuda 或 cpu
  attn_implementation: sdpa         # 注意力实现：sdpa 用 PyTorch 融合内核，又快又省显存

sampling:
  max_new_tokens: 256               # 每条响应最多生成的 token 数（上限；遇到 EOS 会提前结束）
  temperature: 0.7                  # 采样温度：越大越随机，越小越确定；0 等价于贪心
  top_p: 0.95                       # nucleus 采样阈值：只保留累计概率 0.95 以内的候选；1.0 表示不截断
  top_k: 20                         # 每步只在概率最高的 k 个 token 里采样；0 表示不限制
  greedy: false                     # true 时忽略 temperature / top-k / top-p，直接取概率最大的 token

rollout:
  group_size: 2                     # 每道题采样几条轨迹（GRPO 的组大小）
  enable_thinking: false            # Qwen3 是否输出思考过程；关闭后响应更短、更省 token
  include_eos_in_loss: true         # 结尾的 EOS 是否计入 loss_mask
  max_prompt_length: 2048           # prompt 的最大长度，超过则截断
  prompts:                          # 用于 rollout 的题目列表（可自由增删）
    - "What is 17 * 24? Answer with the number only."
    - "What is (12 + 9) * 3? Answer with the number only."
    - "I have 5 apples, eat 2, then buy 3 more. How many apples do I have now?"
    - "Which is larger: 2**10 or 10**3? Answer with the larger expression only."
```

### 2. Tokenizer 与 chat template：对话如何变成 token

`load_tokenizer` 只做三件小事，但每一件都影响后面的采样：

```python
def load_tokenizer(name_or_path):
    tokenizer = AutoTokenizer.from_pretrained(
        name_or_path, local_files_only=Path(name_or_path).is_dir()
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token   # Qwen 没有专用 pad，复用 EOS
    tokenizer.padding_side = "left"                 # 生成读最后一列，pad 必须放左边
    return tokenizer
```

**为什么必须用 left padding**：批量生成时，我们靠每行「最后一个位置」的 logits 决定下一个 token。right padding 会把 pad 补在右侧，最后一列变成 pad，取到的就是无效 logits；left padding 把 pad 补在左侧，让每个序列都以真实 token 结尾。

再往上一步，是把 `messages` 用 chat template 渲染成文本，再分词：

```python
def _render(tokenizer, messages, enable_thinking):
    return tokenizer.apply_chat_template(
        list(messages), tokenize=False,
        add_generation_prompt=True,        # 末尾补 <|im_start|>assistant，让模型接着写
        enable_thinking=enable_thinking,   # Qwen3 专有：是否先输出思考过程
    )
```

`encode_batch` 处理多条对话，用 `padding=True` 批量补齐，并设了 `add_special_tokens=False`，这点很关键：special token 已经由 chat template 写进文本了，再让 tokenizer 加一次会重复。

### 3. 模型加载：精度、设备与冻结

`load_model` 里有两个关键细节：本地目录绝不触网，以及兼容 transformers 4/5 的 dtype 关键字。

```python
def load_model(cfg):
    hf_logging.disable_progress_bar()          # 关掉逐权重加载的进度条噪音
    model = AutoModelForCausalLM.from_pretrained(
        cfg.name_or_path,
        attn_implementation=cfg.attn_implementation,
        local_files_only=Path(cfg.name_or_path).is_dir(),  # 本地目录永远不碰网络
        **{_DTYPE_KW: _DTYPES[cfg.dtype]},     # 4.x=torch_dtype / 5.x=dtype
    )
    model.to(cfg.device)
    model.eval()
    model.requires_grad_(False)                # 推理阶段不建计算图
    return model
```

### 4. 采样：temperature / top-k / top-p 与 logprob

`sample_next_token` 接收 `[B, V]` 的 logits，返回每行的 token 与 logprob：先缩放、再截断、最后采样。

```python
scaled = logits.float() / cfg.temperature            # greedy 分支则直接 log_softmax + argmax

if cfg.top_k and cfg.top_k > 0:                      # top-k：只保留概率最高的 k 个
    k = min(cfg.top_k, scaled.size(-1))
    kth = torch.topk(scaled, k, dim=-1).values[..., -1:]
    scaled = scaled.masked_fill(scaled < kth, float("-inf"))

if cfg.top_p < 1.0:                                  # top-p：只保留累计概率刚过阈值的一批
    sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    remove = sorted_probs.cumsum(dim=-1) - sorted_probs > cfg.top_p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

logprobs = torch.log_softmax(scaled, dim=-1)         # 在「截断后」的分布上算 logprob
tokens = torch.multinomial(logprobs.exp(), 1, generator=generator).squeeze(-1)
return tokens, logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
```

三点值得记住：temperature 最先作用，把 logits 除以 `T`；top-k 和 top-p 都把被抛弃的位置设成 `-inf`；最后用 `multinomial` 从**截断后的分布**采样，并 `gather` 出这个 token 的 logprob——这样存下的 logprob 与真正产生 token 的策略一致，训练回放时才不会对不上。

### 5. 生成循环：prefill 一次，之后逐步喂一个 token

`generate` 用 KV Cache，把「每步都重算全序列」换成「第一次 prefill + 之后单 token」：

```python
cur_ids, cur_mask = input_ids, attention_mask
cur_pos = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)   # 位置只数真实 token
past = None

for _ in range(sampling.max_new_tokens):
    out = model(input_ids=cur_ids, attention_mask=cur_mask,
                position_ids=cur_pos, past_key_values=past, use_cache=True)
    past = out.past_key_values
    tokens, logprobs = sample_next_token(out.logits[:, -1, :], sampling, generator)
    # ...把 token/logprob 写回结果、判断 EOS...
    feed = tokens                                  # 已结束的行改喂 pad，保持 batch 对齐
    cur_ids = feed.unsqueeze(-1)
    cur_mask = torch.cat([cur_mask, torch.ones_like(cur_ids)], dim=-1)
    cur_pos = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)[:, -1:]
```

几个容易写错的点：`position_ids` 只能用 `attention_mask.cumsum` 推，不能用 `arange`（否则 left padding 会让位置整体错位）；`past_key_values` 每步复用，所以 `cur_ids` 只传最新一个 token；某行输出 EOS 后仍要喂 pad 占位，但它不再写入结果；最后返回 `finish_reasons`，区分 `eos`（自然结束）和 `length`（撞到 `max_new_tokens`）。

### 6. Trajectory：把采样结果变成训练数据

`generate` 产出的是裸 token 和 logprob；`rollout_batch` 把它组装成带 loss mask 的 `Trajectory`：

```python
@dataclass
class Trajectory:
    prompt: list[dict]
    prompt_text: str
    prompt_ids: list[int]
    response_ids: list[int]
    response_text: str
    logprobs: list[float]
    loss_mask: list[int]
    meta: dict = field(default_factory=dict)

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / len(self.logprobs) if self.logprobs else 0.0
```

组装时有三件事必须对齐：

```python
loss_mask = [1] * len(response_ids)
if not cfg.rollout.include_eos_in_loss and response_ids and response_ids[-1] == tokenizer.eos_token_id:
    loss_mask[-1] = 0                                         # EOS 是否算 loss 由配置决定
prompt_ids = input_ids[i][attention_mask[i].bool()].tolist()  # 丢掉 left padding，只留真实 token
```

- `logprobs`、`loss_mask` 都与 `response_ids` 一一对应，长度必须相等；
- prompt 永远不参与 loss，所以只存 `prompt_ids`、不进 mask；
- `meta` 记录 `prompt_index / group_index / finish_reason`，后面算组内优势、排查 badcase 都靠它。

### 7. main.py：把整条链路串起来

`main.py` 只做编排：读配置 → 打印设备与参数量 → 加载 tokenizer/模型 → `rollout_batch` → 打印 tok/s、峰值显存，以及每条轨迹的 response 与 loss mask。它不藏任何额外逻辑，你看到的输出就是这条链路的真实结果。

## 验证：10 分钟跑起来

```bash
git clone https://github.com/wenkang529/nano-RL && cd nano-RL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 准备模型（仓库不带下载脚本，二选一）
# 1) 下载到本地：
HF_ENDPOINT=https://hf-mirror.com \
  huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
# 2) 或把已有权重软链接过来：
# mkdir -p models && ln -s /path/to/Qwen3-0.6B models/Qwen3-0.6B

# 找一张空闲卡再跑（多卡机器务必别用别人的卡）
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=2 python main.py --config configs/train.yaml --rollout
```

预期输出（节选，机器不同数字会变）：

```
torch 2.9.1+cu128 | cuda available: True
device: NVIDIA GeForce RTX 4090
parameters: 751.6M
32 trajectories | 1131 tokens | 3.34s | 338.9 tok/s
peak memory: 1.95 GB
========================================================================
traj 0 | prompt 0 sample 0 | eos | mean logp -0.143
response: '17 * 24 = 408.'
loss mask: 1111111111111
========================================================================
traj 2 | prompt 1 sample 0 | eos | mean logp -0.212
response: '(12 + 9) * 3  \n= (21) * 3  \n= 63  \n\nAnswer: 63'
loss mask: 1111111111111111111111111111111
```

怎么读这份输出：

- `parameters: 751.6M`：这是 Qwen3-0.6B 的实际参数量。
- `32 trajectories | 1131 tokens`：轨迹数 = 题目数 × `group_size`（`configs/train.yaml` 里 4 × 8 = 32），1131 是响应 token 总数。
- `tok/s`、`peak memory`：生成速度与峰值显存，用来判断你的机器够不够快、显存够不够。
- 每条 `traj` 的字段：`prompt` / `sample` 是组内编号，`eos` 表示自然结束（而非撞到 `max_new_tokens`），`mean logp` 是响应 token 的平均对数概率。
- `loss mask`：和响应 token 一一对应的 0/1 串，`1` 表示这个 token 参与后续训练。响应文本是否自然、有没有乱码，也在这里一眼可见。

看到 `response` 和 `loss mask` 对齐、文本正常，开篇就算完成：模型能说人话，轨迹能被记录下来，后面才有东西可训练。

## 踩坑：真实发生过的几件事

**坑一：模型路径不存在，程序却卡在网络上。**

`transformers` 发现 `models/Qwen3-0.6B` 不存在时，会把它当成 HuggingFace 的 repo id 去连 `huggingface.co`，在不能直连外网的机器上就一直卡在 TCP 连接里，连超时提示都没有。修复就是 `load_model` 里那行 `local_files_only=Path(cfg.name_or_path).is_dir()`：本地目录永远不会碰网络。判断「路径是否存在」这种小事，最好让代码 10 秒内失败，而不是让你等 10 分钟。

**坑二：跑到了别人正在用的卡上，直接 OOM。**

多卡机器上，`CUDA_VISIBLE_DEVICES=1` 只代表「物理 1 号卡映射成逻辑 0 号」，不代表这张卡空闲。试过刚把任务绑到某张卡上，几分钟后别人也上来了，于是：

```
torch.OutOfMemoryError: CUDA out of memory. ...
Process 2046350 has 16.96 GiB memory in use. ...
```

固定做法：先 `nvidia-smi` 看哪张卡 `memory.used` 小、`utilization` 低，再用 `CUDA_VISIBLE_DEVICES=<index>` 绑过去。别嫌麻烦，一次 OOM 排查比这贵得多。

**坑三：环境版本不对。**

这台机器默认 Python 是 3.14，PyTorch 还没有对应 wheel；另有一个旧环境是 torch 1.12 + CUDA 10.2，连 bf16 都不支持。所以第一步必须建一个干净环境，别在默认解释器上硬装。

> 顺带一提：加载时可能出现一条 `tie_word_embeddings` 提示（说 `embed_tokens` 与 `lm_head` 都存在于权重里、不会强行绑定）。它是无害的提示，不影响结果，可以先忽略。

## 验收标准

- 一条命令：`python main.py --config configs/train.yaml --rollout`
- 输出：每条轨迹的 `prompt / response / logprob / loss mask`，外加 tok/s 与峰值显存
- 文本正常、无乱码，`loss mask` 长度与响应 token 数对齐
- 代码只依赖 `torch + transformers + safetensors + pyyaml`，不依赖 vLLM / Ray / Megatron

## 下一章

推理采样跑通后，四个章节的第二站是**优势和 Loss 计算**。此时我们已经有了带 `logprobs` 和 `loss_mask` 的 `Trajectory`，但它还不知道自己「好不好」。下一章会补齐三件事：

1. **reward**：为 countDown 任务写一个判定函数，给每条轨迹打上对错分；
2. **优势**：把同一道题采样的 `group_size` 条轨迹放在一起做组内归一化，算出每个 token 的优势（GRPO 的核心）；
3. **loss**：从头写一个带 `loss_mask` 的策略损失，只在 response token 上计算，prompt 不参与。

你会在这一章第一次看到：一条 rollout 如何变成可以被反向传播的 loss——为随后的梯度更新打好基础。
