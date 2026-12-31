# Remember Me, Refine Me

An email request times out. The assistant retries immediately and the recipient gets two copies. Next time, check delivery by message ID before retrying. The paper calls reusable guidance like this **procedural memory**.

## Where does a procedure come from?

Here is how the three stages apply to the email example.

| Stage | Email example |
| --- | --- |
| Distill experience | Compare an immediate retry with a status check. Identify which step prevented a duplicate. |
| Adapt to the context | Use the new provider’s lookup method. If none exists, report that delivery is uncertain. |
| Refine by usefulness | Check later outcomes. Keep effective advice and remove obsolete interface details. |

## Did the experience actually help?

Try a new provider with two outcomes. A timeout calls for a status check. An explicit rejection calls for handling the stated cause. Always refusing to retry misses that distinction.

The email scenario illustrates the method. The authors evaluated tool calling on BFCL-V3 and task execution in AppWorld. They report settings where Qwen3-8B with ReMe outperformed Qwen3-14B without memory.

## Paper and citation

[Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) · [BibTeX](https://aclanthology.org/2026.findings-acl.829.bib)

For experience specific to one tool, continue to [ExpG](./expg.md).

## Code references {#code}

To try the retry rule in the current application, start with a [project task template](../manage_agent.md#task). The vector retrieval examples below use the historical code.

Code at `20b37414`. See the paper for the experimental setup.

- Extract procedures · [procedural_summarizer.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_summarizer.py)
- Retrieve procedures · [procedural_retriever.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_retriever.py)
- Run an AppWorld example · [run_appworld.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/benchmark/appworld/run_appworld.py)
