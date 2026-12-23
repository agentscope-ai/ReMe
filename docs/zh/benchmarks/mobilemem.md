# MobileMem-Omni

手机相册里有两张很像的预约截图。一张是最初的时间，另一张是改期后的确认单。问“明天几点到？”助手要能找到最后那张图，还要分清签到时间和开始时间。

## 助手能看到哪些信息？

历史实验按用户分开处理，把同一用户的原始文字和图片按时间交给助手。整理记忆和回答时，都不提供标准答案、证据位置、题型或数据集附带的图片说明。否则助手可能直接从说明里抄到时间。

这次只测官方的 `visual_reasoning`，共 1,333 题。另一个类别 `multi_visual_reasoning` 没有算进来。上面的截图场景用于解释读图过程。

## 为什么答了 1,332 题，还要除以 1,333？

看 Qwen3.8-Max 的历史记录。评分模型判对一题记一分，没完成也留在总题数里，按零分算。

| 方法 | 完成回答 | 答对 | 准确率 |
| --- | ---: | ---: | ---: |
| 完整图文历史 | 1,333 | 624 | 46.81% |
| ReMe Text | 1,330 | 511 | 38.33% |
| ReMe Image | 1,332 | 809 | 60.69% |

比如图片版的 60.69% 来自 809 ÷ 1,333。缺的那一题已经整理完历史，回答时又查了多轮资料，后来一次请求太长，服务拒绝了。文字版没完成的三题也是这个原因。

和 [MemLens](./memlens.md) 对照看，那里统一去掉了六道题，这里保留了未完成的题。两张表也用不同的数据，不能只看百分比来判断哪一种记忆方法更好。

## 先检查图片，再跑评测

从[历史版本](../research.md#reproduce)的根目录运行。按[实验说明](#code)装好依赖、配置模型。 把下面两个路径分别换成数据集和结果目录。先抽一条消息，按原来的相对路径到 `image/` 里找图。如果读不到图，先检查解压后的目录层级。

```bash
python -m benchmark.mobilemem.run --dataset /path/to/omni --output /path/to/exp-xxxx
```

能读图但没有答案时，先看错误记录里的失败阶段。整理历史就失败了，先查输入文件。回答到一半才失败，再查每轮检索带回了多少内容，有没有超过模型能接收的长度。

## 参考代码 {#code}

以下代码来自历史版本 `02256ff1`。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/README_ZH.md)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/run.py)
- 检查样本 · [_audit.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/_audit.py)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/mobilemem-judge/src/judge_mobilemem/llm_judge.py)
- 核对题目范围 · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/docs/zh/evaluation.md)

[MemLens](../benchmarks/memlens.md) · [回到总览](../research.md)
