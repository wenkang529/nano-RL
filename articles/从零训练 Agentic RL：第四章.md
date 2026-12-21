前三章，我们把「采样 → 打分 → 优势 → loss → 反向更新 → 两进程权重同步」串成了一条能跑的闭环。但这个 Agent 还只会「一口气把答案说完」：它不能在算到一半时停下来、借助工具、再把结果接回来继续推理。

真实 Agent 的核心恰恰是这个**循环**——思考、调用工具、看结果、再决定下一步。第四章就补上它：让模型写 `<calc>EXPRESSION</calc>` 让程序去算，把结果作为一个「观察」回灌给它，最多来回 `max_turns` 轮；并且只有**模型自己生成的 token** 进 loss，工具观察的 token 不进——否则模型会去「学习」工具算出来的数字，这在数学上是错的。

做完这一章，代码就真正是「多轮工具训练」的 Agent：采样、掩码、优势、梯度、权重同步，全都在多轮下成立。

本篇你会依次看到：

- 为什么 Agent 必须多轮、工具把「算」外包给确定性的程序；
- 一个极简到只用一行标签的协议：`<calc>EXPRESSION</calc>`；
- 一轮的 token 视图：为什么 observation 的 `loss_mask` 必须是 0；
- 全章最危险的坑：**多轮续写必须精确复刻 Qwen3 的 chat template**（think 块 / 特殊 token）；
- 怎么把它接进前三章的 GRPO + 两进程训练，且 reward 只看「最后一轮 assistant」；
- 在 0.6B 上的实测：把「3 个数 + 一个 target」当任务、**每步重新出题**，验证 reward 能真的涨起来，以及一个诚实的难度结论。

> **系列导航**｜《从零训练 Agentic RL》共四篇：① 推理采样 → ② 优势、Loss 与梯度更新 → ③ 权重同步与权重存档 → **④ 多轮工具训练（本篇）**
>
> **项目地址**：https://github.com/wenkang529/nano-RL


---


第四章把「单轮闭环」升级成「多轮 Agent 闭环」。训练侧仍是第三章的「trainer + rollout 两进程」，只是 rollout 侧每采一条轨迹，不再是「一次生成」，而是「生成 → 调工具 → 回灌 → 再生成」的循环：

```
一条轨迹（一个 row）的内部循环，最多 agent.max_turns 轮：
   conv_ids = prompt
   loop:
     generate(conv_ids, max_new_tokens_per_turn)        # 生成一段 assistant
     assistant_tokens  → response_ids, loss_mask=1
     calls = extract_calc_calls(assistant_text)         # 找 <calc>...</calc>
     if calls and turns < max_turns:
         obs = "Calculator result: " + calc.run(calls[0])
         continuation = <|im_start|>user\n obs <|im_end|> <|im_start|>assistant ...
         → response_ids, loss_mask=0, logprob=0.0         # 观察只进上下文，不进 loss
         continue
     else:
         final_text = assistant_text; break               # 没有工具调用 = 最后一轮
```

关键点：`Trajectory` 的结构一点没变——它依旧是**一条扁平的** `response_ids`，里面 assistant 的 token 和 observation 的 token 交错排着；只是 `loss_mask/logprobs` 把它们区分开。于是第二章的 `collate_trajectories`、`forward`、`policy_loss` 全都**原样复用**，不用为多轮改一行。

## 为什么多轮、为什么用工具

单轮模型只能「一口气答完」。可很多问题需要**把确定性的计算外包出去**：大数乘法、多步算术、验证一个子表达式是否等于某个值。让 0.6B 去「心算」这些，既慢又容易错；而一个 20 行的安全计算器，永远又快又准。

多轮的意义是**把工具当成外部记忆/外部算力**：模型负责「决定算什么、怎么组合」，工具负责「把这一步算准」，结果回灌后模型继续。这正是所有 Agent（搜索、代码执行、数据库查询）的共同骨架，本章只是把工具换成最朴素的 calculator。

## 极简协议：`<calc>EXPRESSION</calc>`

工业界的工具调用有 JSON schema、function-call 专用 token、tool 角色消息……为了「从零、极简」，本章只用一个文本标签：模型在 assistant 文本里写

```
<calc>4837 * 291</calc>
```

rollout 用一条正则把它抠出来：

```python
_CALL_RE = re.compile(r"<calc>\s*(.*?)\s*</calc>", re.DOTALL)
# extract_calc_calls("<calc>4837*291</calc>") -> ["4837*291"]
```

然后执行、把结果拼成一句观察，作为「用户」消息喂回去：

```python
observation = f"Calculator result: {calculator.run(expression)}"   # 例："Calculator result: 1407567"
```

没有任何新词表、没有新 token——纯文本协议。代价是可能需要提示引导模型去用（见下），好处是实现成本几乎为零，且对任意模型通用。

系统提示（`task.py` 的 `SYSTEM_PROMPT`）把这个任务讲清楚——用给定数字凑 target，可选用 `<calc>` 验算子表达式，最后给 `Answer`：

```
You are solving the countdown game. Use the given numbers exactly once each,
with + - * / and parentheses, to reach the target. You may verify subexpressions
with <calc>EXPRESSION</calc>. When you have a valid expression, end with a line:
Answer: EXPRESSION.
```

注意：工具是**可选**的。0.6B 在这个 countdown 提示下经常直接给答案（`turns=1`、`tool_calls=0`）；只有它想「验算子表达式」时才会发 `<calc>`。想让它更主动调用，把提示改成「要计算就必须 `<calc>`」的指令式即可（在纯算术题上实测工具率能接近 100%）。

## 一轮的 token 视图：assistant 是 1，observation 是 0

这是「训练不崩」的根本。多轮后一条轨迹的 `response_ids` 是交错的，但 `loss_mask` 只在模型自己生成的位置为 1：

```
[ assistant 第1轮 tokens ] [ observation/续写 tokens ] [ assistant 第2轮 tokens ]
         loss_mask = 1            loss_mask = 0              loss_mask = 1
       logprobs = 采样值          logprobs = 0.0            logprobs = 采样值
```

实测一条两条轮的轨迹，打印出来的 mask 就是这样（中间那串 0 就是 observation）：

```
11111111111111111111111100000000000000000000000111111111
        └─ assistant ─┘        └── observation ──┘   └assistant┘
```

为什么 observation 必须 mask 掉？因为那些 token（`Calculator result: 1407567`）不是模型生成的，是程序拼进去的。如果让它们进 loss，策略梯度会去「提高模型输出这些数字的概率」——但模型根本没输出它们，这会污染梯度。正确做法就是：**风险评估只针对模型的动作**，观察只是上下文。

`collate_trajectories` 本来就按 `loss_mask` 选位置（`if not keep: continue`），所以多轮不用改任何训练代码：

```python
for j, (logprob, keep) in enumerate(zip(traj.logprobs, traj.loss_mask)):
    if not keep:
        continue
    k = prompt_len + j          # 全序列里的目标位置
    loss_mask[b, k] = True
    old_logp_grid[b, k] = logprob
```

## 全章最危险的坑：续写必须精确复刻 Qwen3 模板

多轮最反直觉的一点：**不能**每轮把整段历史重新用 `apply_chat_template` 渲染一遍。原因是 Qwen3 在 `enable_thinking=False` 时，assistant 开头有一个空的 think 块：

```
<|im_start|>assistant
<think>

</think>

```

而 `apply_chat_template` 只在「生成下一个 assistant」时补这个 think 块**一次**；如果你把「用户 + 助手 + 观察」的完整历史再渲染一遍，模板**不会**在中间的 assistant 前补 think 块，于是第一次的 think 块被丢掉，位置全乱。

正确做法：**首轮用模板渲染一次，之后只「手工拼接」续写 token**，且拼接串必须和模板逐字一致：

```python
_THINK_BLOCK = "<think>\n\n</think>\n\n"

def _tool_continuation_ids(tokenizer, observation, enable_thinking, ended_with_eos):
    text = ""
    if not ended_with_eos:
        text += "<|im_end|>"                     # 没以 eos 结尾就先补一个
    text += f"\n<|im_start|>user\n{observation}<|im_end|>\n<|im_start|>assistant\n"
    if not enable_thinking:
        text += _THINK_BLOCK                     # 空 think 块，缺一不可
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])
```

两个「坑中坑」：

- **`<|im_end|>` 只在「上一轮没以 eos 结束」时才补**。如果模型自己已经生成了 `<|im_end|>`（`tokens[-1] in eos_ids`），你再补一个就重复了，直接错位。
- **`add_special_tokens=False`**。否则 `<|im_start|>` / `<|im_end|>` 可能被当成普通文本拆开，而不是单个特殊 token。

一个可写进自测的断言：续写串解出来的文本，必须**恰好**包含 2 个 `<|im_start|>` 和 2 个 `<|im_end|>`，且和模板逐字相等。这个坑不验证，训练不报错但学的是乱码位置。

## 安全求值：AST 白名单，绝不 `eval`

模型输出的表达式是不可信输入。`eval("<表达式>")` 等于把整台机器交出去。计算器只**解析**不**执行**：用 `ast.parse(expr, mode="eval")` 得到语法树，然后只认白名单节点（数字常量、`+ - * / ** %`、一元正负、括号）；遇到 `Call`/`Name`/`Attribute` 一律拒绝。再加几道保险：除零、`|指数| > 64`、非有限值、超长表达式，全部返回 `"Error: ..."` 而**不抛异常**（工具永远不能让 rollout 崩）。

```python
def safe_eval(expression):          # 只走 ast 白名单
    tree = ast.parse(expression.strip(), mode="eval")
    return _eval_node(tree)         # 非白名单节点 -> CalculatorError
```

`CalculatorTool.run` 把结果格式化（整数直接输出，其余保留 6 位有效数字），出错就返回错误文本——模型下轮看到 `Calculator result: Error: ...` 可以自行修正。

## 接进训练：reward 只看「最后一轮 assistant」

多轮带来一个新问题：判分到底看哪段文本？`response_text` 现在混着 observation 和 `<calc>` 调用，直接拿去判会误判。所以我们给每条轨迹记一个 `meta["final_text"]`——**最后一轮、没有任何工具调用的那条 assistant 消息**，reward 只判它：

```python
def reward(problem, trajectory):
    text = trajectory.meta.get("final_text") or trajectory.response_text
    return 1.0 if judge(text, problem.numbers, problem.target) else 0.0
```

observation 和中间的 `<calc>` 永远不会进判分器。

至于「怎么在多轮和训练之间切换」：本章把**多轮设为默认**，`worker` 里按 `cfg.agent.enabled` 分支，trainer 把 `system_prompt` 通过命令队列传给 worker：

```python
if cfg.agent.enabled:
    trajectories = rollout_batch_multi_turn(model, tokenizer, prompts, cfg,
                                            system_prompt=command.get("system_prompt"))
else:
    trajectories = rollout_batch(model, tokenizer, prompts, cfg)
```

想回到前三章的单轮行为，把 `configs/train.yaml` 的 `agent.enabled` 设成 `false` 即可。

训练数据就是**「3 个数 + 一个 target」**：题目要么在 `task.puzzles` 里以 `{numbers, target}` 逐题给出，要么留空由 `build_problems` **每步重新生成**一批（`task.count` 条，target 由随机组合得到、天然可解）。已不再有全局 `task.target`。`group_size` 因多轮 + 两进程同卡显存更紧，调成 4。

## 跑起来

`--rollout` 直接采样真实的 countdown 题（`build_problems`），题面里带各自的 target：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --rollout
```

```
32 trajectories | 478 tokens | 1.29s | 369.8 tok/s
traj 0 | prompt 0 sample 0 | eos | mean logp -0.132
turns=1 tool_calls=0 exprs=[]
final: 'Answer: 9 + 8 * 7 = 79.'
loss mask: 1111…1111（全是 1，这一段没有 observation）
```

这里模型直接答对（`9+8*7=79`），没调工具，所以 `turns=1`、mask 全是 1。当它真的发了 `<calc>` 时，你会看到 `turns=2`、`tool_calls=1`，且 mask 中间出现一串 **0**——那段就是 `Calculator result: ...` 观察，被排除出 loss。

训练（默认多轮 Agent）：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --steps 3
```
```
[worker] ready pid=... device=cuda:0 params=751.6M
[worker] applied v0
[worker] applied v1
[worker] applied v2
[worker] applied v3
[save] wrote outputs/checkpoints/model.pt (2.80 GB)
done
```

多轮轨迹照常走第三章的两进程 rollout、掩码、优势、反向、权重同步、存档——全链路成立。

## 实测：reward 能真的涨起来

这一版把数据做成「**3 个数 + 每题一个 target**」，并支持**每步重新出题**。在 0.6B（单卡 4090）上：

**固定 8 道题（每题一个 target）**：reward 从 `0.125` 稳步升到 `0.50`（约 12 步），随后平台——到「当前这批题的可解边界」后，每道题都被稳定背成「全对 / 全错」，组内又零方差，`advantage→0`，于是停住。

**每步重新出题（`task.count=8`，100 步）**：单步噪声大（每步题不同），但平均 solve rate 从 **0.156（前 10 步）升到 0.428（后 20 步）**，且 `advantage` 每步都非 0——不再塌死。说明策略在**泛化**到没见过的题，而不是背题。

两个诚实的点：

- **工具是可选的**：这套 countdown 提示下模型常直接作答，`tool_calls` 多为 0，`<calc>` 更像「按需验算」。工具本身能立刻被学会（算术题上接近 100% 工具率），但「找到正确表达式」是另一回事。
- **想继续往上**：加大 `task.count`、做难度课程、或 SFT 冷启动让「正确表达式」的初始概率更高。

每步指标会落盘到 `train.metrics_path`（**目录**，默认 `outputs/metrics`，写其中的 `metrics.jsonl`；每行一个 step），可直接画曲线：

```bash
pip install matplotlib   # 仅绘图需要
python scripts/plot_metrics.py outputs/metrics/metrics.jsonl outputs/metrics.png
```

## 验收标准

- `--rollout` 能打印 `turns / tool_calls / final`；直接作答时 mask 全 1，调用 `<calc>` 时 mask 中间出现 `0..0`（observation 被排除）
- 训练命令 `--steps 3` 跑通，`[worker] applied v0..v3`、`done`、存档正常；`outputs/metrics/metrics.jsonl` 每步追加一行
- 能明确找到：`extract_calc_calls` / `CalculatorTool`（`tools.py`）、`rollout_batch_multi_turn` + `_tool_continuation_ids`（`rollout.py`）、`reward` 里的 `meta["final_text"]`（`task.py`）、worker 的 `agent.enabled` 分支（`worker.py`）、每步重出题的 `build_problems(cfg, seed=...)`（`main.py`）
- observation 的 `loss_mask` 全 0、`logprob` 全 0，三张表（`response_ids/logprobs/loss_mask`）等长
- 续写 token 串与 Qwen3 模板逐字一致（2 个 `<|im_start|>`、2 个 `<|im_end|>`，think 块不缺）

## 收尾

四章下来，我们从零拼出了一个完整的极简 Agentic RL：

1. **推理采样**：带 KV Cache 的批量生成、token 级 logprob、`Trajectory`；
2. **优势与 Loss**：可验证 reward、GRPO 组内优势、对齐与策略梯度；
3. **梯度更新与权重同步**：fp32 主权重 + AdamW、两进程、共享内存权重传输、存档/读档；
4. **多轮工具训练**：`<calc>` 协议、observation 掩码、精确续写、reward 只看最后一轮。

整套代码不依赖任何 RL 框架，单卡可跑，每一步都能看见、能验证、能排障。剩下的，就是把工具换成搜索、代码执行，把数据换成更大更难的任务，把「会调用」变成「会解决」——那是真实 Agent RL 真正开始的地方。

```bash
# 现在就能复现本章：
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --rollout
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --steps 3
```
