上一章我们在**单进程、单模型**里把「采样 → 打分 → 优势 → loss → 反向 → AdamW 更新」跑通了。但有一个被「极简」刻意藏起来的现实：同一个模型对象既负责采样、又负责训练。

这在真实系统里几乎不成立。采样（rollout）和训练的对精度、显存、算子的要求完全不同，通常跑在两个进程、甚至两套框架里（一边 vLLM / SGLang 推理，一边 FSDP / Megatron 训练）。于是每更新一步，就必须把新权重**从训练侧同步到推理侧**——否则下一次采样用的还是旧策略，RL 直接学歪。

第三章就补这一跳：**把训练和推理拆成两个进程，用共享内存做权重传输，并让这份权重可存档、可读档**。做完这一章，你就有了一个可以真正「边训边采、越训越新」的极简 RL 系统。

本篇你会依次看到：

- 为什么真实系统一定要 **train / inference 分离**；
- 权重怎么用**一块扁平 buffer + 共享内存**在两个进程间高效传递；
- 怎么用**版本门控 + ack** 保证「下一次采样用的就是刚更新过的权重」；
- 怎么用 `torch.save` / `state_dict` 给权重**存档、读档**，并让 `--rollout` 直接加载训练后的模型。

> **系列导航**｜《从零训练 Agentic RL》共四篇：① 推理采样 → ② 优势、Loss 与梯度更新 → **③ 权重同步与权重存档（本篇）** → ④ 多轮工具训练
>
> **项目地址**：https://github.com/wenkang529/nano-RL


---


第三章把「单进程闭环」拆成「两进程闭环」：

```
        ┌─────────────────── trainer 进程（fp32）───────────────────┐
        │  OnlineTrainer.step                                        │
        │   1) client.rollout(version) ───────┐                      │
        │   2) reward → advantage → collate   │                      │
        │   3) forward → loss → backward      │  共享内存 buffer      │
        │   4) optimizer.step()               │  ▲ pack(fp32→推理精度)│
        │   5) version += 1 → _sync_weights() ┘  │                  │
        └──────────────────────────│──────────────┼──────────────────┘
                                   │ Queue（只传小 dict）                │
                                   ▼                                     │
        ┌─────────────────── rollout 进程（推理精度）──────────────┐    │
        │  rollout_worker_main                                     │    │
        │   • update: unpack_into(自己的模型) → 回 ack ────────────┼────┘
        │   • rollout: 断言 version 一致 → rollout_batch(model)     │
        └──────────────────────────────────────────────────────────┘
```

训练侧是 fp32 主权重 + 梯度 + AdamW；推理侧是独立的推理精度模型（通常 bf16），专门做带 KV Cache 的采样。两边除了控制消息走 `Queue`，**唯一的数据通道就是那块共享内存**。

## 为什么要 train / inference 分离

把两件事塞进一个模型，看似省事，但代价在真实场景里会放大：

- **精度不同。** 训练要好用的主权重得是 fp32（第二章踩坑四：bf16 会把 `1e-6` 的更新抹掉）；而推理用 bf16 就够，还省一半显存、更快。
- **显存与算子不同。** 训练要留梯度、AdamW 一/二阶矩、激活（还常开 gradient checkpointing）；推理只要权重 + KV Cache。两套东西混在一起，显存和调度都别扭。
- **引擎不同。** 工业界 rollout 常用 vLLM / SGLang 这种连续批处理引擎，训练侧是 DeepSpeed / Megatron，**根本不是同一个进程、甚至不是同一套代码**。两者唯一的纽带就是「把新权重送过去」。

所以分离之后，问题被收敛成一个非常干净的子问题：**怎么快速、正确、可验证地把几百 M 个浮点数从 A 进程搬到 B 进程**。本章就把它做到「极简但真实」。

## 权重怎么传：一块共享内存

### 1）先有一份「确定性的参数布局」

要跨进程搬参数，两边必须对「第几个数属于哪个参数」有完全一致的认识。我们从 `named_parameters()` 生成一份扁平布局：

```python
def build_layout(model, dtype="bfloat16"):
    specs, offset = [], 0
    for name, param in model.named_parameters():
        numel = param.numel()
        specs.append(ParamSpec(name, tuple(param.shape), numel, offset))
        offset += numel          # 每个参数占据 [offset, offset+numel) 一段
    return ParamLayout(tuple(specs), offset, dtype)
```

`named_parameters()` 默认会把**绑定权重去重**（某些模型 `embed_tokens` 和 `lm_head` 共享同一块存储）。两边用同一个模型、同一个调用，顺序天然一致；再加上 worker 启动时比对一次参数名与总元素数，就能在「搬运前」把布局错位这类灾难挡掉。

### 2）一块 CPU 张量（推理精度），`share_memory_()` 后被两个进程映射

```python
class SharedWeightBuffer:
    def __init__(self, layout, share=True):
        self.layout = layout
        # dtype 自动跟随 model.dtype（通常 bfloat16），无需单独配置
        self.tensor = torch.empty(layout.total_numel, dtype=_DTYPES[layout.dtype])
        if share:
            self.tensor.share_memory_()      # 关键：这块存储进 /dev/shm，可被 spawn 共享
```

为什么是 **CPU**、**推理精度**？

- CPU：跨进程共享最简单的就是 CPU 共享内存；GPU 显存默认不能直接跨进程映射（要走 IPC 或 NCCL，复杂得多）。
- 推理精度（通常 bf16）：正好等于推理侧的精度，体积只有 fp32 的一半；`copy_` 从 fp32 拷进来时会自动完成 cast。缓冲区和 rollout 模型都用 `model.dtype`，所以两边 dtype 天然一致。

于是「传输」就是两次 `copy_`：

```python
def pack(self, params):                 # trainer 侧：fp32 CUDA → 推理精度共享 CPU
    with torch.no_grad():
        for spec, view in self._views():
            view.copy_(params[spec.name].detach())

def unpack_into(self, params):          # worker 侧：共享 CPU → 推理精度 CUDA
    with torch.no_grad():
        for spec, view in self._views():
            params[spec.name].data.copy_(view)
```

`_views()` 把扁平 buffer 按 `offset/numel` 切成每个参数的零拷贝视图，`copy_` 一次搞定「设备搬运 + dtype 转换」。没有序列化、没有 pickle 大张量，传输成本基本就是一次 D2H + 一次 H2D。

### 3）版本门控：绝不用旧权重采样

worker 维护一个 `version`。每次 `update` 把版本推进，每次 `rollout` 都断言「请求的版本 == 我当前的版本」：

```python
if kind == "rollout":
    if int(command["version"]) != version:
        raise RuntimeError("version mismatch：绝不用旧权重采样")
    trajectories = rollout_batch(model, tokenizer, command["prompts"], cfg)
```

这样即使某次同步出问题，也不会出现「更新后的策略被旧权重的采样悄悄污染」这种最难查的 bug。

## 保存与加载：`torch.save` + `state_dict`

同步解决「进程间」，存档解决「进程重启」。`save_path` / `load_path` 都是**目录**，里面放一个 `model.pt`——这样将来能顺带塞优化器、分词器，而入口只认一个稳定的目录。写法用最朴素的 `state_dict`：

```python
# 存：训练结束，把 fp32 主权重写到 <save_path>/model.pt
out = Path(save_path); out.mkdir(parents=True, exist_ok=True)
torch.save(self.model.state_dict(), out / "model.pt")

# 读：训练前 / --rollout 前，从 <load_path>/model.pt 灌回模型（fp32→bf16 自动 cast）
state = torch.load(Path(load_path) / "model.pt", map_location="cpu")
self.model.load_state_dict(state)
```

刻意只存**权重**，不存优化器状态和步数——本章是教学里的「最小可信存档」。读档训练时 `weight_version` 从 0 重新计、AdamW 一/二阶矩重新累积，这在 demo 里完全够用；生产里要「断点续训」再把 optimizer state 和 step 一起存进去即可，机制一模一样。

存下来的 `outputs/checkpoints/model.pt` 是标准 `state_dict`，于是第一章那种采样也能直接吃它：把 `train.load_path` 指向目录 `outputs/checkpoints`，`--rollout` 就能用**训练之后**的权重采样。

## 代码结构（与仓库完全一致）

```
nano-rl/
├── main.py              # 唯一入口：默认训练（两进程）；--rollout 单进程采样
├── configs/
│   └── train.yaml       # 新增 weight_sync 段 + train.save_path / load_path
├── requirements.txt     # 无新增依赖（multiprocessing 是标准库）
└── agentic_rl/
    ├── __init__.py
    ├── config.py        # 新增 WeightSyncConfig；TrainConfig 加 save_path / load_path
    ├── model.py         # 不变
    ├── generate.py      # 不变
    ├── rollout.py       # 不变（worker 复用 rollout_batch）
    ├── task.py          # 不变
    ├── grpo.py          # 不变
    ├── weight_sync.py   # 新增：扁平布局 + 共享内存 buffer
    └── worker.py        # 新增：rollout 子进程 + trainer 侧 client
```

职责划分：

- `weight_sync.py`：只管「参数怎么摊平、怎么在共享内存里搬运」。**不认识训练和推理的业务**。
- `worker.py`：子进程持有一份 bf16 模型，跑 `update / rollout / shutdown` 命令循环；外加 trainer 侧的 `RolloutWorkerClient`（spawn、收发、超时、关闭）。
- `main.py`：`OnlineTrainer` 在 `__init__` 里 spawn worker 并推 v0；`step` 里先让 worker 采样、再训练、最后 `_sync_weights()` 推新权重。

## 实现要点

按「启动 → 每步 → 收尾」的顺序，把关键代码讲清楚。

### 1. 启动：先建 buffer，再 spawn，再推 v0

顺序不能乱：**共享内存必须在 `Process.start()` 之前创建**，再把 buffer 作为参数传进去，子进程才会映射到同一块存储。

```python
self.weight_version = 0
self.layout = build_layout(self.model, dtype=cfg.model.dtype)  # 布局；dtype 跟随推理精度
self.buffer = SharedWeightBuffer(self.layout)                  # share_memory_()
self.client = RolloutWorkerClient(cfg, self.buffer)            # spawn + 等 ready
ready = self.client.ready
if tuple(ready["param_names"]) != self.layout.names:
    raise RuntimeError("rollout 进程参数布局和 trainer 不一致")
self._sync_weights()                                           # 推 v0 并等 ack
```

rollout 进程自己的模型精度取 `model.dtype`（通常 bf16）、按 `weight_sync.rollout_device` 放卡，`use_cache=True`：

```python
model_cfg = replace(cfg.model, device=cfg.weight_sync.rollout_device)  # dtype 沿用 model.dtype
tokenizer = load_tokenizer(cfg.model.name_or_path)   # 在子进程里加载，不 pickle
model = load_model(model_cfg)
model.config.use_cache = True
```

> 注意一个容易踩的点：这里**不比较**「rollout 进程的初始权重和 trainer 是否相同」。因为一旦 trainer 用 `load_path` 读了存档，两边的起点本就不同；正确的握手是「trainer 直接推 v0，worker 应用后回 ack，trainer 收到 ack 才继续」。这样有存档 / 无存档两种情形一套逻辑通吃。

### 2. 每步：worker 采样 → 训练 → 推新权重

`step` 的前半段变成了「问 worker 要数据」：

```python
prompts = [p.prompt for p in self.problems]
trajectories = self.client.rollout(self.weight_version, prompts)   # 在 worker 里采样
# reward → advantage → collate → forward → loss → backward → clip → optimizer.step()
...
self.weight_version += 1
self._sync_weights()                                               # 把新权重推过去
```

`_sync_weights` 就是「pack → 发 update → 等 ack（顺带校验版本）」：

```python
def _sync_weights(self):
    self.buffer.pack(model_params(self.model))          # fp32 CUDA → 推理精度共享
    ack = self.client.update(self.weight_version)        # 发 update，等 worker 应用完回 ack
    if ack.get("version") != self.weight_version:
        raise RuntimeError("版本对不上")
```

### 3. worker 的命令循环

一个极简的「收命令 → 干活 → 回消息」循环：

```python
while True:
    command = command_queue.get(timeout=5)
    kind = command["type"]
    if kind == "shutdown":  break
    if kind == "update":
        buffer.unpack_into(params)          # 共享 buffer → rollout 模型
        torch.cuda.synchronize(device)
        version = int(command["version"])
        result_queue.put({"type": "update_ack", "version": version})
    if kind == "rollout":
        assert int(command["version"]) == version
        trajectories = rollout_batch(model, tokenizer, command["prompts"], cfg)
        result_queue.put({"type": "rollouts", "version": version, "trajectories": trajectories})
```

注意：**Queue 里只传小 dict**（`Trajectory` 是一堆 list / dict / float，pickle 很小），**绝不把 CUDA 张量塞进 Queue**。权重永远走那块共享内存。

### 4. 收尾：存档 + 关进程

```python
try:
    for _ in range(steps):
        trainer.step()
    if cfg.train.save_path:
        trainer.save(cfg.train.save_path)     # torch.save(state_dict)
finally:
    trainer.close()                           # 发 shutdown，join，必要时 terminate
print("done")
```

`finally` 保证异常时也不留下孤儿进程。`shutdown` 里对两个 Queue 做 `cancel_join_thread()` + `close()`，否则父进程退出时可能卡在队列刷新上。

## 验证：一条命令跑起来

```bash
git clone https://github.com/wenkang529/nano-RL && cd nano-RL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 模型准备同第一章（仓库外层的共享目录 ../../models/Qwen3-0.6B）

# 跑 3 步在线训练（train.save_path 默认目录 outputs/checkpoints）
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --steps 3
```

你会看到每一步 worker 应用新权重后回 ack（`[worker] applied vN`），trainer 等到 ack 才进入下一步：

```
[worker] ready pid=... device=cuda:0 params=751.6M
[worker] applied v0
[worker] applied v1
[worker] applied v2
[worker] applied v3
[save] wrote outputs/checkpoints/model.pt (2.80 GB)
done
```

读这组输出要抓一点：**每个训练步都对应一次 `[worker] applied vN`、版本号递增**——说明新权重逐步推到了 rollout 进程，下一次采样用的就是这份刚同步的权重（版本门控保证）。

存下来的 `outputs/checkpoints/model.pt` 约 2.8 GB（751.6M 个 fp32 参数）。再验证「存 → 取 → 采样」：把 `configs/train.yaml` 的 `train.load_path` 设为目录 `outputs/checkpoints`，然后：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --rollout
```

```
loaded weights from outputs/checkpoints/model.pt
parameters: 751.6M
32 trajectories | 1129 tokens | 3.37s | 334.9 tok/s
peak memory: 1.95 GB
```

采样出来的是**训练之后的策略**——存档、读档、跨进程同步这条链路就全打通了。

> 如果你看到 `tie_word_embeddings` 的提示，那是 transformers 的加载告警（该 checkpoint 同时存了 `embed_tokens` 与 `lm_head`），与本框架无关，忽略即可。

## 踩坑：真实发生过的几件事

**坑一：spawn 会重新 import 主模块，`if __name__ == "__main__"` 不能丢。**

子进程用 `spawn` 启动（CUDA 下不能用 `fork`），它会**重新 import 主脚本**。如果 `main.py` 在顶层直接调用训练，子进程一被 spawn 就会再跑一遍训练——套娃。所以 `if __name__ == "__main__": main()` 这道护栏必须保留。

**坑二：共享内存必须在 `Process.start()` 之前建好。**

`torch.empty(...).share_memory_()` 要在父进程里、spawn 之前完成；然后把 buffer 作为参数传给 `Process`，子进程才会映射到同一块 `/dev/shm`。如果到子进程里才建，两边各有一块，永远同步不上。

**坑三：绝对不要用 Queue 搬 CUDA 张量。**

`multiprocessing.Queue` 走 pickle，传 CUDA 张量要么直接报错、要么极慢且易错。我们的规矩是：**权重走共享内存，Queue 只传控制小消息**。这条边界一旦模糊，跨设备、跨进程的 bug 会非常难查。

**坑四：buffer 和 rollout 模型的精度必须一致——所以让它俩都跟随 `model.dtype`。**

缓冲区最终要放进 rollout 模型，两边 dtype 必须对得上（否则 `copy_` 会多套一层 cast，虽不报错但精度契约含糊）。本章干脆不让它成为配置项：`build_layout(..., dtype=cfg.model.dtype)`，rollout 模型也沿用 `cfg.model.dtype`（通常 bf16），两边天然一致。想要 fp32 推理，就把 `model.dtype` 改成 float32，buffer 会同步变 fp32（更占内存但正确）。

**坑五：更新必须等 ack，不能让下一步先采样。**

`client.update` 发完命令后要阻塞等 worker 回 `update_ack`，再继续。否则 trainer 可能在 worker 还没 `unpack_into` 完就进入下一步的 `rollout`，于是**用到旧权重**；worker 的版本门控会因此直接报 version mismatch。串行等待是正确性的前提，版本号只是最后一道保险。

**坑六：关进程时 Queue 不 close 会卡住退出。**

`shutdown` 里若只 `join` 不 `close` 队列，Python 解释器退出时可能卡在队列后台线程的 flush 上，进程「跑完了却不退」。补上 `cancel_join_thread()` + `close()` 即可。

## 验收标准

- 一条命令能跑通两进程训练：`python main.py --config configs/train.yaml --steps 3`，最后打印 `done`，全程不报错
- 每个训练步都能看到一次 `[worker] applied vN`（版本递增），trainer 收到 ack 才进入下一步
- 能明确找到三件事：`SharedWeightBuffer.pack/unpack_into`（`weight_sync.py`）、worker 的 `update` 分支（`worker.py`）、`_sync_weights()`（`main.py`）
- `outputs/checkpoints/model.pt` 正常落盘（约 2.8 GB），把 `train.load_path` 指向目录 `outputs/checkpoints` 后 `--rollout` 能打印 `loaded weights from ...` 并采样
- 代码只依赖 `torch + transformers + safetensors + pyyaml`，跨进程只用标准库 `multiprocessing`

## 下一章

本章把「单进程闭环」升级成「**train / inference 两进程 + 共享内存权重同步 + 可存档可读档**」。到这里，你已经拥有了真实 RL 系统最关键的基础设施：采样永远用最新策略，权重能被验证、能被持久化。

但我们的 Agent 还只会「一口气说完答案」。第四章往前一步：**多轮工具调用**——让模型在 countdown 里真的会「调用计算器、看结果、再修正」，把一次生成变成多轮「思考 + 用工具」的轨迹，并处理多轮下的 logprob / loss mask / 权重同步。这是把「单轮 RL」推向「Agentic RL」的最后一块拼图。

```bash
# 现在就能复现本章：
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/train.yaml --steps 3
```
