上一章我们把模型采样成了一条带 `logprobs` 和 `loss_mask` 的 `Trajectory`，但这条轨迹还不知道自己「好不好」——它没有分数，也不会告诉模型下次该怎么改。

第二章把一条轨迹变成**能真正训练模型的梯度**：先给轨迹打分（reward），再判断它比同组平均水平好多少（优势），把这件事写成一个可微的策略 loss，然后**前向、反向、梯度更新**，让参数真的动起来。做完这一章，你就拥有一个能跑通、能更新权重的极简 RL 训练闭环。

本篇你会依次看到：

- 怎么给 countdown 答案打一个**可验证**的分（安全 AST，不用 `eval`）；
- GRPO 怎么用**组内归一化**省掉 critic，算出每条轨迹的优势；
- 优势怎么**对齐**到 token，写出 `-A·logπ` 的策略 loss；
- 最后把它变成一次真正的**前向 → 反向 → AdamW 更新**。

> **系列导航**｜《从零训练 Agentic RL》共四篇：① 推理采样 → **② 优势、Loss 与梯度更新（本篇）** → ③ 权重同步 → ④ 多轮工具训练
>
> **项目地址**：https://github.com/wenkang529/nano-RL


---


具体到代码，本章新增这条链路（全部发生在单进程、单模型里）：

```
configs/train.yaml
        │  load_config()              ← config.py（新增 task / train 两组配置）
        ▼
   main.py  (OnlineTrainer.step)
        │  build_problems()           ← task.py（countdown 题目 + 可验证 reward）
        │  rollout_batch()            ← rollout.py（复用第一章：每题采 group_size 条）
        │  reward(problem, traj)      ← task.py（安全 AST 判分，0 或 1）
        ▼
   grpo.py ── group_advantages → collate_trajectories → select_loss_positions
        │                         → forward（带梯度的当前 logprob）→ policy_loss
        ▼
   loss.backward() → clip_grad_norm_() → AdamW.step()   ← 真正更新权重
```

`main.py` 默认就是**训练**；想看第一章那种采样输出，加 `--rollout`。

## GRPO 是什么

训练的目标，是让模型更愿意输出「得分高」的回答。强化学习里最经典的做法（PPO）会额外训一个价值网络（critic）去估计「这一步平均能得多少分」，再用「实际得分 − critic 估计」当优势。问题是 critic 要单独训、占显存、还常常估不准。

**GRPO（Group Relative Policy Optimization）把 critic 整个省掉**：同一道 countdown 题，一次采一组（`group_size` 条）回答，直接拿**这一组的平均分当 baseline**。于是每条回答的优势就是组内标准化：

```
A_i = (R_i − 组均值) / 组标准差
```

分数高于同组平均的，优势为正（提高它的概率）；低于平均的，优势为负（压低）；整组同分——全对或全错——没有「谁更好」的信息，优势直接记 0，这组不产生任何学习信号。

一句话：**GRPO = 组内比较 + 用优势加权的策略梯度**，不需要 critic。它天生适合 countdown 这种「同一道题能采很多次、对错又能精确验证」的任务。本章把这条链路从优势、loss 一路补到**反向传播和优化器更新**。

## 优化器：AdamW 在算什么

本章最后的梯度更新用 `torch.optim.AdamW`。它给**每个参数**单独维护两个滑动统计量，再用它们把更新归一化：

- 一阶矩（动量，梯度的指数滑动平均）：
  `m_t = β1 · m_{t-1} + (1 − β1) · g_t`
- 二阶矩（梯度平方的滑动均值，衡量梯度尺度）：
  `v_t = β2 · v_{t-1} + (1 − β2) · g_t²`
- 偏差修正（`m`、`v` 初值为 0，前期会偏小）：
  `m̂_t = m_t / (1 − β1ᵗ)`，`v̂_t = v_t / (1 − β2ᵗ)`
- 参数更新（权重衰减解耦，直接在权重上做）：
  `θ_t = θ_{t-1} − lr · m̂_t / (√v̂_t + ε) − lr · λ · θ_{t-1}`

四个参数（知乎表格易错位，这里用列表）：

- `lr`（学习率，每步的步长）：`1e-6`（0.6B 的安全区，`1e-5` 常一步就崩）
- `betas=(β1, β2)`（一阶/二阶矩的指数衰减率）：PyTorch 默认 `(0.9, 0.999)`
- `eps`（防止除零的数值稳定项）：默认 `1e-8`
- `weight_decay`（解耦的权重衰减 / L2 正则）：`0.0`（本章不用）

关键在分母 `√v̂_t + ε` 是**逐参数**的：梯度大的参数步长被压小、梯度小的被放大，于是每个参数的有效步长被拉到相近量级——这就是它比 SGD 稳的原因。AdamW 和 Adam 的唯一区别，就是把 `weight_decay` 从梯度里拆出来、直接衰减权重（decoupled）。

代码里只显式设了 `lr` 和 `weight_decay`，其余走默认：

```python
self.optimizer = torch.optim.AdamW(
    self.params,
    lr=float(cfg.train.lr),                       # 1e-6
    weight_decay=float(cfg.train.weight_decay),   # 0.0
)
```

后面的 §6 讲完前向、反向，`optimizer.step()` 用的就是这个 AdamW。

## 代码结构（与仓库完全一致）

在第一章的平面上，本章加了 task / grpo 两个纯计算模块，并把入口改造成「一个文件、两种用法」：

```
nano-rl/
├── main.py              # 唯一入口：默认训练；--rollout 采样并打印
├── configs/
│   └── train.yaml       # 三章共用的唯一配置（本章读取 task / train 段）
├── requirements.txt     # 无新增依赖（ast / fractions 都是标准库）
└── agentic_rl/
    ├── __init__.py
    ├── config.py        # 新增 TaskConfig / TrainConfig
    ├── model.py         # 不变
    ├── generate.py      # 不变
    ├── rollout.py       # 不变（本章直接复用）
    ├── task.py          # 新增：countdown 任务与可验证 reward
    └── grpo.py          # 新增：优势、对齐、当前 logprob(forward)、策略 loss
```

职责依旧单一：

- `task.py`：题目怎么造、答案怎么判、reward 怎么给。**与模型无关**。
- `grpo.py`：一堆纯函数——优势怎么算、token 怎么对齐、当前 logprob 怎么取、loss 长什么样。**与模型无关**。
- `rollout.py`：把第一章的采样封装成 `rollout_batch`，产出 `Trajectory`。
- `main.py`：`OnlineTrainer` 把「模型 + 任务 + grpo」串成一次完整迭代——**前向 + 反向 + 梯度更新**；`run_rollout` 负责第一章那种「采样看一眼」。

## 为什么任务是 countdown

系列要训练一个会玩 **countdown**（给定几个数，用 `+ - * /` 和括号凑出目标值）的小 Agent。选它有三个现实理由：

1. **reward 可以完全验证。** 对错不靠人、不靠另一个模型：拿答案表达式解析一下、算一下就行。这一类任务叫 **verifiable reward**，是当前 Agent RL 最常见、最可靠的信号来源。
2. **它能逼出「搜索 / 用工具」这类行为。** 4 个数凑 24 并不平凡，正好适合后面讲多轮工具调用。
3. **它天然有「组内比较」的需求。** 同一道题多采几次，有的对有的错——这正是 GRPO 组内优势的用武之地。

为了演示稳定，本章的配置里放了一组**固定的 3 数题**（`configs/train.yaml` 的 `task.puzzles`），并且都是可解的：

```yaml
task:
  name: countdown
  target: 24
  num_numbers: 3
  max_number: 9
  puzzles:                          # 固定题目：保证演示可复现
    - [9, 3, 2]                     # (9 + 3) * 2
    - [7, 5, 2]                     # (5 + 7) * 2
    - [6, 9, 2]                     # 6 + 9 * 2
    - [6, 6, 2]                     # (6 + 6) * 2
    - [6, 6, 3]                     # 6 + 6 * 3
    - [4, 8, 8]                     # 4 * 8 - 8
```

如果不填 `puzzles`，`task.py` 会用随机表达式树现场生成可解的题（`build_problems`）。

## 实现要点

按数据流动顺序，把 `task.py → grpo.py → main.py` 讲清楚。每段代码都能在仓库里找到对应实现。

### 1. 可验证 reward：解析答案，而不是「看着像」

判分的目标只有一个：**答案表达式恰好用完给定的每个数（各一次），并且恰好等于目标值**。两个「恰好」缺一不可。

最省事的写法是 `eval(模型输出)`——千万不要。模型输出是不可信输入，`eval` 等于把整台机器交出去。我们只做「解析」不做「执行」：用 Python 自带的 `ast` 把字符串变成语法树，然后**只认白名单里的节点**（数字、`+ - * /`、正负号、括号），遇到别的直接判错。

```python
_BIN_OPS = {
    ast.Add:  lambda a, b: a + b,
    ast.Sub:  lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div:  lambda a, b: a / b,
}

def _eval(node):
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) ...
        return Fraction(node.value)          # 关键：用分数，不用浮点
    raise ExpressionError("unsupported syntax")   # 其它节点一律判错
```

两个细节值得强调：

- **用 `Fraction` 而不是 `float`。** countdown 里全是整数之间的 `+ - * /`，用分数可以做到精确，不会出现 `0.30000000000000004` 这种把正确答案判错的尴尬；判断题必须「无误差」。
- **同时统计「用了哪些数」。** 判分时要求 `sorted(used) == sorted(给定的数)`，所以 `(6*6)+(2*2)` 这种多用了数的写法、以及 `6*6+2*2=40` 这种数值不对的写法，都会拒掉。

模型输出不会只有表达式，还可能带 `Answer:`、`=`、markdown 加粗、废话。所以我们先从文本里抽出候选（`Answer:` 后面的片段、等号左边、以及所有「看起来像表达式」的连续片段），逐个尝试解析，任意一个成立即算对：

```python
def judge(text, numbers, target):
    expected = sorted(Fraction(int(n)) for n in numbers)
    goal = Fraction(str(target))
    for candidate in _candidates(text):
        try:
            value, used = evaluate_expression(candidate)
        except ExpressionError:
            continue
        if sorted(used) == expected and value == goal:
            return True
    return False
```

`reward(problem, trajectory)` 就是一句 `judge(...) ? 1.0 : 0.0`。判分器最怕「静默判错」，所以务必先用一批正反例把它钉死（见踩坑三），包括 `__import__('os')` 和 `1/0` 这种坏输入。

### 2. 组内优势

前面把 GRPO 的直觉讲清了：同题采样 `group_size` 条，用组内平均当 baseline。落到代码，就是对一个 `[组数 × group_size]` 的张量按行做标准化：

```python
def group_advantages(rewards, group_size, eps=1e-6):
    values = torch.as_tensor(rewards, dtype=torch.float32)
    grouped = values.view(-1, group_size)               # 每道题一行
    mean = grouped.mean(dim=1, keepdim=True)
    std  = grouped.std(dim=1, unbiased=False, keepdim=True)
    advantage = torch.where(std > 0,
                            (grouped - mean) / (std + eps),
                            torch.zeros_like(grouped))   # 全对或全错 -> 优势 0
    return advantage.view(-1)
```

`A = (R - 组均值) / 组标准差`。为什么要归一化？因为 reward 的绝对尺度（0/1、还是 0 到 100）不该影响更新步长；组内标准化把所有题拉到同一个量纲。这也正是 GRPO 相对 PPO 的省事之处：**不需要单独训一个 critic（价值网络）来估 baseline**，用同组其他样本的均值当 baseline 就够了。

手算一道题体会一下。假设题目 `[9, 3, 2]`，采 8 条，只有 1 条对：

```
rewards   : [0, 0, 0, 0, 1, 0, 0, 0]
组均值 0.125，组标准差 0.331
对的那条：A = (1 - 0.125) / 0.331 = +2.65
错的七条：A = (0 - 0.125) / 0.331 = -0.38
```

注意组内优势之和恒为 0（`+2.65 + 7×(-0.38) ≈ 0`）。而如果一组**全对或全错**，`std == 0`，这个分支直接把整组优势设成 0——它们提供不了「谁更好」的信息，就不该产生梯度。

### 3. 对齐：response token 落在整段序列的哪个位置

这是全章最容易写错、也最该盯着看的地方。优势是「一条轨迹一个数」，但 loss 是「一个 token 一个数」，所以要把组级优势铺到 token 上，并且把每条 `Trajectory` 拼回 `prompt + response` 的整段序列。

规则只有一条：response 里第 `j` 个 token，在整段序列里的**目标位置**是

```
k = len(prompt_ids) + j
```

它由位置 `k - 1` 的隐藏状态预测。prompt 的 token 永远不进 loss，padding 更不进。训练时我们**右 padding**（生成时之所以用左 padding，是为了让「最后一列」是真实 token；训练是整段 forward，用 `attention_mask` 屏蔽右侧的 pad 即可，右 padding 更符合阅读顺序）。

```python
for b, traj in enumerate(trajectories):
    prompt_len = len(traj.prompt_ids)
    total = prompt_len + len(traj.response_ids)
    input_ids[b, :total]      = torch.tensor(traj.prompt_ids + traj.response_ids)
    attention_mask[b, :total] = 1
    for j, (logprob, keep) in enumerate(zip(traj.logprobs, traj.loss_mask)):
        if not keep:
            continue
        k = prompt_len + j
        loss_mask[b, k]     = True          # 只有这里为 True
        old_logp_grid[b, k] = logprob       # 把采样时的 logprob 摆到同一个位置
position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
```

`select_loss_positions` 再把 `[N, T]` 的 mask 压成一串 `[M]` 的 `(row, k)`——这 M 个 token 才是真正要算 loss 的。`old_logp_grid` 存的是第一章采样时记录的 logprob，用来做一致性校验（见踩坑二）。

### 4. 当前 logprob：只算需要的那几个位置（且要能反传）

算 loss 需要「当前权重下、这些被选中 token 的 logprob」。最直接的做法是整段 `model(...)` 拿到 `[N, T, V]` 的 logits——`V` 是词表大小（Qwen3 约 15 万），`N×T×V` 很容易几个 GB 直接爆显存。

我们换成更省的做法：只跑 decoder 拿到隐藏状态 `[N, T, H]`，把被选中位置（`k-1`）的隐藏状态**gather** 成 `[M, H]`，再用 `lm_head` **分块**投影到词表。函数就叫 `forward`：

```python
def forward(model, input_ids, attention_mask, position_ids, selection,
            temperature, chunk_tokens=1024):
    hidden = model.model(input_ids=..., attention_mask=..., position_ids=...,
                         use_cache=False).last_hidden_state
    selected = hidden[selection.rows, selection.pred_positions]   # [M, H]

    pieces = []
    for chunk in chunks(selected, chunk_tokens):
        logits = model.lm_head(chunk).float() / temperature       # 与采样同一温度
        log_probs = torch.log_softmax(logits, dim=-1)
        pieces.append(log_probs.gather(-1, targets.unsqueeze(-1)))
    return torch.cat(pieces, dim=0)                               # [M]
```

和第一章采样的两点区别，也是本章能训练的关键：

- **这里是带梯度的。** 它默认在 `torch.no_grad()` 之外被调用，所以整条 `decoder → lm_head → log_softmax` 的计算图都保留着，`loss.backward()` 才能把梯度一路回传到权重。
- **温度必须一致。** 第一章采样时，logprob 是在 `logits / temperature` 上算的；这里也要除以同一个 `temperature`，否则新旧分布对不上。

### 5. 策略损失：把优势乘进 logprob

最朴素、也最直观的策略梯度损失，就是把每个 token 的「负 logprob」按优势加权，再只在 `loss_mask` 选中的 token 上求和平均：

```python
def policy_loss(new_logprobs, advantages):
    return -(new_logprobs * advantages)        # 逐 token

# 标量：
loss = policy_loss(new_logprobs, selection.advantages).sum() / selection.num_tokens
```

也就是 `loss = - (Σ A_i · log π(token_i)) / M`。读它的梯度方向就懂了：

- `A > 0`（比平均好的样本）：希望 `log π` 变大 → 提高这些 token 的概率；
- `A < 0`（比平均差的样本）：希望 `log π` 变小 → 压低这些 token 的概率；
- `A = 0`（零方差组）：贡献恒为 0，白算也不算。

prompt 和 padding 根本不在 `selection` 里，所以永远不会被训练。这也是为什么第一章要那么认真地把 `loss_mask` 和 logprob 对齐——**这里少对齐一格，训练就在悄悄优化错误的位置**。

> 注：这里用的是「无裁剪」的 GRPO 目标；工业实现里的 PPO 比值 `ratio = exp(new - old)` 和 `clip(ratio, 1±ε)` 是为了防止一次更新步子太大，属于「跑得更稳」的工程细节，本章先不算它。

### 6. 前向 → 反向 → 梯度更新：让参数真的动

到上一步，`loss` 还只是个数。本章最后的、也是最关键的一跳，是把它变成一个真正改变权重的更新。`OnlineTrainer.step` 的尾段就是标准的训练三连：

```python
loss.backward()                                   # 反向：算每个参数的梯度
clip_grad_norm_(self.params, grad_clip)           # 梯度裁剪：防一次更新步子过大
self.optimizer.step()                             # 优化器：按梯度改权重
self.optimizer.zero_grad(set_to_none=True)        # 清梯度，进入下一轮
```

这里有几处「极简但正确」的工程选择，值得说清楚：

- **主权重用 fp32，计算用 bf16 autocast。** 模型按 `train.param_dtype: float32` 加载（fp32 master weights），前向/反向套一层 `torch.autocast(bfloat16)`，让矩阵乘这类重算子走 bf16 省显存提速；但**权重本身和优化器更新始终在 fp32**。原因见踩坑四：这次每步的更新量只有约 `1e-6`，bf16 存不下这么小的增量，会被直接舍掉。
- **梯度裁剪。** `grad_clip: 1.0` 限制总梯度范数，防止某个 batch 的极端样本把权重带飞。
- **梯度重算（gradient checkpointing）。** 配置里默认打开，用「反向时重算激活」换显存，让单卡能装下整段 forward。
- **在线、单进程。** 采样和训练是**同一个模型对象**：每一步先用当前权重 rollout 一批新数据，更新后再用新权重采下一批。没有单独的采样进程，也没有权重同步——这是本章「极简」的边界。

一次 step 下来，一组里「比平均好」的那条轨迹上的 token，概率会被推高一点；「比平均差」的被压低。单步的位移极小（实测 `max|Δθ|` 约 `1e-6`），但方向是对的，重复多步就会累积。

## 验证：一条命令跑起来

```bash
git clone https://github.com/wenkang529/nano-RL && cd nano-RL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 模型准备同第一章（仓库外层的共享目录 ../../models/Qwen3-0.6B）

# 跑一步在线训练（默认步数来自 config 的 train.steps）：
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml
```

框架是极简的，**训练默认不打印任何指标**，跑完只输出一行：

```
done
```

（如果你看到一条 `tie_word_embeddings` 的提示，那是 transformers 的加载告警，与本框架无关，忽略即可。）

想在终端「眼见为实」地确认权重真的动了，可以跑一个几行的小片段，对比某个参数 step 前后的最大差值：

```python
from agentic_rl.config import load_config
from agentic_rl.model import load_tokenizer
from main import OnlineTrainer

cfg = load_config("configs/train.yaml")
tr = OnlineTrainer(cfg, load_tokenizer(cfg.model.name_or_path))
before = tr.params[0].detach().clone()
tr.step()
print("max|Δθ| =", (tr.params[0].detach() - before).abs().max().item())   # 约 1e-6
```

想看采样本身，则用第一章那种「采样并打印」的模式：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --rollout
```

## 踩坑：真实发生过的几件事

**坑一：训练采样不能开 top-k / top-p。**

第一章的采样函数在开了 `top_k`/`top_p` 时，返回的 logprob 是**截断之后**那个分布的 `log_softmax`，不是模型完整的 softmax。可训练的 GRPO 要的正是「完整分布下的 `log π(token)`」。如果训练还沿用 `top_k=20, top_p=0.95`，你存下来的 logprob 和训练 forward 算出来的根本不是一个分布，梯度全乱。所以 `configs/train.yaml` 里明确写了：

```yaml
sampling:
  temperature: 0.7
  top_p: 1.0      # 关闭
  top_k: 0        # 关闭
```

规律记住：**训练采样只允许 `temperature > 0`，`top_k` / `top_p` 必须关掉。**

**坑二：采样 logprob 和训练 logprob 对不齐。**

同一份权重、同一段文本，第一章（逐 token、KV Cache 增量解码）和本章（整段 forward + bf16 autocast）算出来的 logprob 不会逐位相等，通常差在 `mean ~0.01` nat 量级。原因不是代码错，而是两套 kernel 的数值路径不同。

处理原则：**训练侧永远以自己 forward 出来的 logprob 为准**；采样时存的 logprob 主要用于一致性校验和后续可能的 PPO 比值。只要差异小，就说明 tokenizer、对齐、权重都没问题；若差异大得离谱，通常是 tokenizer 或权重加载出了错——这正是最该早发现的那类 bug。

**坑三：判分函数里 `type(node.op) in OPS` 的陷阱。**

写 AST 判分时，如果你把运算符表写成 `OPS = {"+": ast.Add, ...}`（字符串键），然后写 `type(node.op) in OPS`，`in` 查的是**字典的键**（字符串），永远为 `False`，于是所有表达式都被判成非法。调试时我一度以为是模型全错，其实是判分器自己坏了。修正方法是 `type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div)`，或者把表写成「以 AST 类为键」（本章就是后者）。这种「判分器 silent fail」最坑，先用正例把判分器钉死。

**坑四：bf16 存权重会把 `1e-6` 的更新抹掉。**

一开始图省事，想让主权重也用 bf16。结果训练像是「没反应」：`loss` 在变，但采样出来的回答一点没变。原因是 bf16 的有效精度只有约 8 位（相对误差 ~0.4%），对一个量级 ~0.02 的权重，分辨率约 `8e-5`；而这里每步的更新只有 `~1e-6`，比分辨率还小一个多数量级，**直接被舍入抹平**。

正确做法就是本章现在的配置：**fp32 主权重 + bf16 autocast**。权重和更新留在 fp32 才能累积这么小的步子，计算走 bf16 只为省显存。想省显存又全用 bf16，需要额外技巧（fp32 影子权重、随机舍入等），不如直接这样干净。

**坑五：学习率不能照抄大模型的直觉。**

`lr = 1e-5` 对 0.6B 的 RL 往往一步就把策略崩坏（回答退化成乱码）。本章用 `1e-6`。RL 的梯度噪声比 SFT 大得多，先把 lr 压小、确认能稳定更新，再谈「学得快」。

## 验收标准

- 一条命令能跑通在线训练：`python main.py --config configs/train.yaml`，最后打印 `done`，全程不报错
- 代码里能明确找到三件事：带梯度的 `forward`（`grpo.py`）、`loss.backward()`、`optimizer.step()`（`main.py` 的 `OnlineTrainer.step`）
- 权重确实在动：用上面那段小脚本可看到 `max|Δθ|` 约 `1e-6` 量级
- 采样与训练的 `temperature` 一致、`top_k`/`top_p` 关闭
- 代码只依赖 `torch + transformers + safetensors + pyyaml`，判分只用标准库 `ast` / `fractions`

## 下一章

本章把「采样 → 打分 → 优势 → loss → 反向 → 更新」做成了**单进程闭环**：同一个模型既采样又训练，一步到位。

但真实系统里，采样往往跑在独立的推理进程（甚至多卡、多副本）上，训练在另一处。下一章做这段工程：**把采样与训练拆开，用权重同步把更新后的权重送回采样侧**，保证「下一次采样的模型」就是「刚更新过的模型」；再往后则进入**多轮工具调用**，让 Agent 真的会「搜索 + 用工具」。

同时也会撞上一堵诚实的墙：**4 数凑 24 对 0.6B 是能力墙**，光靠 0/1 稀疏奖励很难训动，需要 SFT 冷启动、课程学习——这些会在后续单独展开。

```bash
# 现在就能复现本章：
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml
```

