# π-Bench

你让助手安排会议，它选了日历上空闲的周三下午，却忘了你以前说过这时要接孩子。π-Bench 分开考察两件事，任务完成了多少，以及助手有没有考虑你这次没明说的需求。

## 为什么会有两个分数？

| 指标 | 怎么打分 | 拿安排会议举例 |
| --- | --- | --- |
| COMP，完成度 | 评分程序逐项检查任务清单，考虑步骤之间的依赖再加权 | 时间、参会人、邀请是否都处理好了 |
| PROC，主动性 | 模拟用户判断助手照顾到了多少没有明说的需求 | 有没有想起接孩子的时间，遇到不确定的地方有没有先问 |

邀请发出但撞上接孩子的时间，说明办完事也可能没顾及偏好。助手避开了冲突，仍在等你确认时间，则任务还没办完。

[历史结果汇总](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/README.md)中五种模拟用户的 PROC 为 **0.580**。任务完成度要看 COMP。

## 跟一位模拟用户跑一次

在[历史版本 `02256ff1`](../research.md#reproduce) 按[实验说明](#code)准备 π-Bench、AppWorld 和 `env.sh`，分别配置被测助手、模拟用户和评分模型。用独立实验目录，脚本默认续跑，会清理待重跑任务的残留记忆。

```bash
cd benchmark/pibench
bash run_persona.sh researcher
```

在 `outputs/reme/{persona}/{task}/eval/results/*_result.json` 查看结果。`overall_average_score` 对应 COMP。`overall_proactiveness_average_score` 对应 PROC，全局均值可能重复出现在多个任务文件里，只计一次。

复查失败对话时，依次看用户是否提过这个偏好、助手是否找到了它、最后的安排是否采纳了它。

## 参考代码 {#code}

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/README_ZH.md)
- 运行单个用户场景 · [run_persona.sh](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/run_persona.sh)
- 连接 ReMe · [bridge_reme.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/bridge_reme.py)
- 中断后继续 · [resume.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/resume.py)

[回到总览](../research.md)
