# Remember Me, Refine Me

A mail client times out. The assistant sends the message again and the recipient gets two copies. What should the assistant remember next time?

“Message 42 went out twice” explains the incident. “After a timeout, check the message ID and retry only if the service confirms it was never sent” helps with the next email. The paper calls this kind of know-how **procedural memory**.

## Where does a procedure come from?

Here is how the paper’s three stages apply to this illustrative scenario.

| Stage | What the assistant does |
| --- | --- |
| Learn from outcomes | Compare a duplicate caused by an immediate retry with a case where a lookup showed prior acceptance. Identify the check that made the difference. |
| Adapt to a new task | Choose the new provider’s lookup method. If it has none, report the uncertainty. |
| Review its usefulness | Keep advice that helps on later tasks and revise or remove obsolete steps. |

## Did the experience actually help?

Change the message ID, recipient and service. Does the assistant check before retrying? Also test an explicit rejection. An assistant that always says “never resend” has missed the condition.

The authors evaluated tool calling on BFCL-V3 and task execution in AppWorld. They report settings where Qwen3-8B with ReMe outperformed Qwen3-14B without it. Retest when the model or task changes. The mail example illustrates the method.

## Paper and citation

[Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) · [BibTeX](https://aclanthology.org/2026.findings-acl.829.bib)

For experience specific to one tool, continue to [ExpG](./expg.md).

## Code references

The links below use historical revision `20b37414`. Use the code to understand the approach and check the paper for the exact experimental setup.

- Extract procedures · [procedural_summarizer.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_summarizer.py)
- Retrieve procedures · [procedural_retriever.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_retriever.py)
- Run an AppWorld example · [run_appworld.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/benchmark/appworld/run_appworld.py)

[Overview](../research.md)
