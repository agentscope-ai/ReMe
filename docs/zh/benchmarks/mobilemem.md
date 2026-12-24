# MobileMem-Omni

两张预约截图，一张是原定时间，另一张是改期确认单。要回答“明天几点到”，助手得找到最新截图，再分清签到和开始时间。

## 助手能看到哪些信息？

每位用户有独立工作区。助手按时间读取原始图文，整理记忆和作答时都看不到标准答案、证据位置、题型和图片说明。本次只评测 `visual_reasoning` 的 1,333 题，排除 `multi_visual_reasoning`。

## 为什么答了 1,332 题，还要除以 1,333？

Qwen3.8-Max 的历史评测用全部题数作分母。答对得一分，答错或未完成得零分。

| 方法 | 完成回答 | 答对 | 准确率 |
| --- | ---: | ---: | ---: |
| 完整图文历史 | 1,333 | 624 | 46.81% |
| ReMe Text | 1,330 | 511 | 38.33% |
| ReMe Image | 1,332 | 809 | 60.69% |

ReMe Image 的准确率为 809 ÷ 1,333 ≈ 60.69%。图片版缺 1 题，文字版缺 3 题。四题都已完成记忆整理，作答时多轮检索使后续请求超过模型输入上限。

## 先检查图片，再跑评测

在[历史版本 `02256ff1`](../research.md#reproduce) 根目录按[实验说明](#code)准备环境和模型。把 `--dataset` 换成数据集根目录，按消息中的相对路径确认能读到 `image/` 里的图。`--output` 指向结果目录，程序会在下面新建 `mobilemem/<模型名>`，同名子目录已存在时会报错。

```bash
python -m benchmark.mobilemem.run --dataset /path/to/omni --output /path/to/exp-xxxx
```

没有答案时先查失败阶段。整理历史时失败就检查原始文件。作答过程中失败，再核对每轮检索量和请求长度。

## 参考代码 {#code}

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/README_ZH.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/config.yaml)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/run.py)
- 检查样本 · [_audit.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/_audit.py)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/mobilemem-judge/src/judge_mobilemem/llm_judge.py)
- 核对题目范围 · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/docs/zh/evaluation.md)

[MemLens](../benchmarks/memlens.md) · [回到总览](../research.md)
