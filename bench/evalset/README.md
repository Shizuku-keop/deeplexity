# 评测集（P3）

三套题，三个用途，边界是硬的：

| 文件 | 条数 | 用途 | 规则 |
|---|---|---|---|
| `dev.txt` | 60 | 日常调参 | 改动前后只在这套上比 |
| `holdout.txt` | 30 | 合并前一次性对照 | 平时不读、不跑；跑一次就换一批 |
| `noanswer.txt` | 20 | 该说不知道的时候说了没有 | 机械信号只算参考，结论必须人工复核 |

跑法：

```bash
python3 bench/evalset.py dev
python3 bench/evalset.py noanswer
python3 bench/evalset.py holdout --unseal    # 准备合并时才用
```

输出：

- `data/eval/`：独立的 evidence + journal，不污染日常 `data/`
- `data/eval/eval-<set>-<时间>.json`：逐条明细（含 run_id、池级、相关性、耗时；
  no-answer 集另存 verdict 和前 10 条 claim 文本，供人工判）

## 为什么 no-answer 集要人工判

`bench/judge.py` 在「必然没有答案」的题上，两个判模型的一致率只有 43%
（见 `docs/IMPL-2026-12-06.md` 第七节）。脚本能给出的只有
「有没有产出 claims」这个机械信号 —— 产出了不代表在编，拒答也不代表说对了
（可能是换个说法糊过去）。**这一集的验收结论由人下，不由脚本下。**

## 冻结规则

`holdout.txt` 一旦用来做过一次合并决策，就把这次结果写进 `docs/`，
然后换一批新题。同一批题用第二次就不叫 holdout 了。
