# π-Bench

你说“帮我约个会”。助手找了一个空闲时段，但你之前说过周三下午要接孩子。一个更周到的助手会先避开这段时间，再问你剩下两个时段选哪个。

用这个例子看 π-Bench，有两个问题要分开问。事情办完了吗？用户没在这句话里说出来的需要，助手考虑到了吗？

## 为什么会有两个分数？

| 指标 | 怎么打分 | 拿安排会议举例 |
| --- | --- | --- |
| COMP，完成度 | 评分程序逐项检查任务清单，考虑步骤之间的依赖再加权 | 时间、参会人、邀请是否都处理好了 |
| PROC，主动性 | 模拟用户判断助手照顾到了多少没有明说的需求 | 有没有想起接孩子的时间，遇到不确定的地方有没有先问 |

邀请发出去了，也可能撞上接孩子的时间。反过来，助手想到了这个限制，但还在等你选时间，任务就还没办完。多发几条提醒不会自动让这两项变高。

[历史结果汇总](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/README.md)里，五种模拟用户的 PROC 得分为 **0.580**。这个数不能解读成“办完了 58% 的任务”。

## 跟一位模拟用户跑一次

先按[总览](../research.md#reproduce)准备历史版本。这个实验还需要 π-Bench、AppWorld 和独立的测试环境。按下方说明配置 `env.sh`，分清被测助手、模拟用户和评分程序各用哪个模型。使用专门的实验目录，续跑脚本会清理待重跑任务的残留记忆。

```bash
cd benchmark/pibench
bash run_persona.sh researcher
```

打开 `outputs/reme/{persona}/{task}/eval/results/` 下的结果文件。先看 `overall_average_score`，再看 `overall_proactiveness_average_score`。后者是全局均值，多个文件可能写着同一个数。

最后挑一条失败记录看完整对话。用户之前说过这个偏好吗？助手当时能找到吗？找到了，有没有真的用来安排时间？这样能分清是没记住，还是记住了却没用上。

## 参考代码 {#code}

以下代码来自历史版本 `02256ff1`。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/README_ZH.md)
- 运行单个用户场景 · [run_persona.sh](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/run_persona.sh)
- 连接 ReMe · [bridge_reme.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/bridge_reme.py)
- 中断后继续 · [resume.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/resume.py)

[回到总览](../research.md)
