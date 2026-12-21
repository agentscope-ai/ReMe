"""Model-facing definitions for one Context Agent batch."""


class ContextTools:
    def __init__(self, agent):
        self.job_tools = agent.job_tools
        self.private_job = agent.app_context.jobs["read_inbox"]
        self.transcript = agent.uses_harness
