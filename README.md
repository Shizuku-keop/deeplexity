# deeplexity

可检查的检索内核。给 agent 用、给人审、能自己重放。

> 现在所有的 AI 搜索，输出的都是答案。deeplexity 输出的是答案，以及一条能倒查回原始网页字节的证据链。

## 演示动画

浏览器直接打开，无需服务。按 `R` 重播、空格暂停、`?t=秒` 定格某一帧。

| 版本 | 时长 | 内容 |
|---|---|---|
| [`docs/intro-riemann.html`](docs/intro-riemann.html) | 52s | **主推**。`dp ask "黎曼猜想真的被Claude证明了吗"` |
| [`docs/intro.html`](docs/intro.html) | 25s | 短版。`dp ask "黄仁勋回NVIDIA了吗"` |

### 黎曼那条为什么更好

媒体标题写「黎曼猜想被证明了」，而当事人阿尔珀格的原话是
**「*我相信*，我与 Claude 合作，发现了黎曼猜想的一个证明」**。

`dp verify` 能在原文里逐字找到这句话，也能逐字找到「这是尚未经数学家独立验证的草稿」。
两句话放在一起，答案是**不能称已被证明**。

更能说明问题的是它列出的 gaps，其中一条是：

> 形式化验证通过，是否等价于数学意义上的证明成立
> （Lean 中是否存在公理假设、`sorry` 占位等）

这不是随口能编的——它得知道 Lean 的 `sorry` 能让一个「已验证」的证明实际上是空的。

全部数据来自真实运行（`run_id 20261205-202959-22dab8`），14/14 事实可通过
`dp verify` 重放。

---

## 25 秒版（黄仁勋那条）

用的是真实跑过的一条查询 `dp ask "黄仁勋回NVIDIA了吗"`，真实数据：
他说愿意回，公司说不会让他回，两条事实互相矛盾，最后一条 `?` 直接承认不知道。

```
$ dp ask "黄仁勋回NVIDIA了吗"
[1] 黄仁勋：若董事会邀请，愿意重返英伟达任 CEO
    ↳ jingjiribao.cn
[2] 英伟达临时 CEO：公司不会让他回来
    ↳ chinadaily.com.cn
[3] 董事会主席：不打算让他复职，将另寻候选人
    ↳ cdsb.com

?  是否已实际回归 —— 资料未给出
事实 4 条通过校验 · 0 条挂不上证据 · 3 条未覆盖
```

然后镜头推近，把 [2] 拆成一条事实、连到原文、逐字对上「让我们向前看」
（let's move forward）。

动画本身也是例子：只用 `transform` 与 `opacity`，一个容器只入场一次，
装饰元素只淡出不动，`prefers-reduced-motion` 下位移归零。
设计依据写在文件顶部的注释里（Emil Kowalski 的 animate / choreograph 方法论）。

## 输出长什么样

```
$ ./dp ask "minimaxM4MoE 专家数量"

[1] M4 共有 384 个路由专家，另设 1 个共享专家
     ↳ https://github.com/MiniMax-AI/MiniMax-M4
[2] 每 token 激活 4 个路由专家 + 1 个共享专家，共 5 个
     ↳ https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m4-2-74t-a66b
...

推论（由上面的事实推出，不是原文逐字写的）：
  ~ 「专家数量」要区分总专家数与每 token 激活数：前者 385，后者 5。
    前者决定参数容量，后者决定单次前向的实际计算量。
     ⇐ 依据 [1][2]

资料未覆盖：
  · 技术报告原文中关于专家数量的逐字表述（当前只有二手架构解读）
  · 共享专家是否在全部 64 个 MoE 层中都存在

事实 12 条通过校验，0 条因挂不上证据被丢弃
推论 6 条成立，0 条因前提失效被丢弃
```

两点和普通 AI 搜索不一样：

- **`[n]` 是事实，`~` 是推论。** 事实必须逐字对得上原文；推论允许归纳，
  但必须写明它是由哪几条事实推出来的。事实一旦被丢弃，引用它的推论**自动失效**。
- **`dp verify <run_id>` 能把任何一次问答完整重放**，逐条核对 quote 是否仍在原文里。

## 它不做什么

模型是别人的，索引是别人的。这里没有重排模型、没有向量库、没有流式 UI、没有多轮对话。
底座只保证一件事：**每一句结论都能追溯到某一份已存证的正文。**

## 安装

只要 Python 3.10+ 和 `requests`。不需要编译，不需要虚拟环境。

```bash
git clone https://github.com/Shizuku-keop/deeplexity.git
cd deeplexity
pip install requests        # 或者用系统包

./dp ask "btrfs 的 CoW 省了什么开销"
```

第一次运行会让你贴 DeepSeek API key（[在这里申请](https://platform.deepseek.com/api_keys)）。
输入不回显，会问你要不要存下来。

也可以不用交互式输入，任选一种预先配好：

```bash
export DEEPSEEK_API_KEY=sk-...              # 环境变量
echo "DEEPSEEK_API_KEY=sk-..." > .env       # 项目根目录（已 gitignore）
echo "sk-..." > ~/.config/deeplexity/key    # 用户级，chmod 600
```

解析顺序：环境变量 → `.env` → `~/.config/deeplexity/key` → 交互式输入。
key 不会写进项目目录，也不会打日志。

## 用法

```bash
./dp search "DeepSeek V4 参数量"        # 只出候选，不抓正文
./dp fetch https://example.com/x        # 抓一页并存证
./dp ask "DeepSeek V4 上下文多长"        # 全链路，写 journal
./dp ask -c "那他为什么不公开原文"        # 追问：带上一次线程的上下文
./dp ask --thread 某课题 "..."           # 指定线程（同名则延续）
./dp thread                              # 看一条线程的全部轮次
./dp chat                               # 交互式追问，输编号看原文
./dp verify <run_id>                    # 重放校验证据链
./dp log                                # 历史问答
./dp stats                              # 看看库里有什么
```

`ask` 默认：多路召回 → 合并打分 + 相关性闸门 → 取前 6 篇（尽量不同域名）
→ 抓正文（9s 软截止 / 18s 硬截止）→ 结构化生成（**默认开 thinking**，10–16 条事实）
→ quote 校验。

**默认开 thinking**：关掉它快一倍（18s vs 31s），但答案明显更浅 ——
同一组材料，关掉时只会把三条同义事实并列，开着时会指出「这三处说法不一致」、
「这是不同币种不能换算」。这个项目卖的是准确性，不是速度。

要快用 `--fast`。其它调参：`--pick 8` 多抓两篇，`--max-claims 20` 放宽上限。

## 怎么保证不胡说

| 问题 | 做法 |
|---|---|
| 引用张冠李戴 | 生成时强制模型把支撑原句抄回来，落库前做子串匹配，对不上就丢 |
| 推论没有依据 | 每条推论必须指向存活的事实，前提失效则连带作废 |
| 排序信号不可信 | 不用官方的 `authority` / `rerank_score`，自己算多路召回共识分 |
| 资料不足却硬答 | `gaps` 是结构里的必填字段，不是 prompt 里的口头承诺 |
| 静默失败 | 解析失败、截断误判、超上限截断，各自单独计数，不许混进「幻觉」 |
| 一篇慢站拖垮整轮 | 两段式取数预算：9s 软截止够用就走，18s 硬截止；单 URL 12s 封顶 |
| 空查询/纯符号进检索 | 入口闸：去掉标点后不足 2 字符直接拒绝 |
| 来源只看译文转载 | 按来源分层：学术/通讯社/百科/一手源 加分，转载站减分，并在渲染时标出来源层级 |
| 读不懂的语种被丢掉 | 降权但不丢弃，外文页照样进候选，由读者决定看不看 |
| 追问时指代不明 | 改写前先带上本线程的历史，把「那他」补成具体人名再检索 |

为什么这么设计、哪些路走不通、踩过哪些坑，都在 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 实测

```
通过 6/6 条查询
事实 79/79 可倒查
推论 35 条成立，2 条因前提失效被丢弃
幻觉嫌疑 1 条（模型把英文原文翻译成中文当 quote 交，被正确拦下）
单条耗时 9–20 秒
```

小样本，只能说明链路是通的，不能说明答案好用。

同一道题（btrfs CoW）跟 Perplexity 做过对照：**那一题它明显赢，**因为它能讲机制，
而逐字校验压制了归纳。追平这一步的办法是 `inferences` 字段，见
[`bench/compare-btrfs-cow.md`](bench/compare-btrfs-cow.md)。

## 已知缺陷

- 虚假前提时容易退化成「资料 3 称……」的元描述，诚实但信息量低
- 单路检索时共识分退化（hits 恒 1），`search` 子命令就是这个状态
- 多样性选取会牺牲一点相关性，`per_site=2` 是拍的，没有数据支撑最优值
- 8000 字符截断会切掉正文后半，能识别但不自动重抓
- `date` 缺失率 0–45%，时效性问题只能软排序
- `--code` 是很粗的开关，会把 GitHub commit 页和十年前的翻译 Markdown 顶上来
- 引用校验靠字符匹配，无法区分「合法转述」和「张冠李戴」——这是方法本身的上限

完整清单在 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 目录

```
kernel/
  models.py     三个核心对象
  config.py     key 与数据目录
  store.py      证据库（sha256 内容寻址）+ journal
  retrieve.py   多路召回 + 共识分
  fetch.py      正文抓取 + 重试策略
  gens.py       改写 / 结构化生成 / quote 校验
  cli.py        命令行
dp              CLI 入口
docs/           设计说明与架构 PDF
probe/          检索信号分布的实测脚本与原始返回
data/           本地数据（gitignore）
```

## License

MIT
