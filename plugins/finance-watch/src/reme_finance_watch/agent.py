"""Only verified input can produce a reminder. The model has no reminder tool."""

import json
import re
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from reme.components.context_agent import ContextAgent

from .connector import daily_change, now


class NewsAlert(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)
    news_id: str
    category: Literal["major_finance", "major_ai"]
    event_key: str = Field(max_length=120)
    confirmed: bool = Field(strict=True)
    broad_impact: bool = Field(strict=True)
    impact: str = Field(max_length=240)


class FinanceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alerts: list[NewsAlert]


class FinanceAgent(ContextAgent):
    recent = ()

    async def prepare(self, allowed):
        if allowed is not None or not self.inbox.control.enabled or self.active:
            return None
        state = await self.inbox.state()
        self.recent = list(state.get("finance_events", {}))
        # A failed or slow news review must not hold up a price alert.
        for item in state.get("pages", {}).get("finance_btc", []):
            if item["day"] == now().date().isoformat():
                change = daily_change(item["open"], item["close"])
                if abs(change) > 5:
                    await self._notify(
                        "btc:BTCUSDT:" + item["day"],
                        f"BTC 今日涨跌 {change:+.2f}%",
                        f'{item["day"]} 北京时间，币安 BTCUSDT 开盘 {item["open"]}，触发时 {item["close"]}。',
                    )
        if state.get("finance_pending"):
            await self._deliver(state["finance_pending"])
        return await super().prepare(allowed)

    def instructions(self, path, task):
        return (
            super().instructions(path, task)
            + f"\n北京时间 {now().isoformat()}。近期事件键（仅供核对）"
            + json.dumps(self.recent, ensure_ascii=False)
        )

    async def _notify(self, key, title, content):
        async with self.inbox.control.lock:
            if not self.inbox.control.enabled:
                raise PermissionError("Finance watch disabled")
            await self.personal.manage(
                "add",
                source=self.name,
                dedup_key=key,
                message={"priority": "P1", "title": title, "content": content},
            )

    async def _deliver(self, pending):
        for key, (published, title, content) in pending.items():
            if now() - datetime.fromisoformat(published) <= timedelta(hours=1):
                await self._notify("event:" + key, title, content)
        await self.inbox.update(self.inbox.state_path, lambda state: state.pop("finance_pending", None))

    async def reply(self, run):
        reply = await super().reply(run, output_schema=FinanceResult)
        if reply["status"] == "completed":
            run.validate()
            result = FinanceResult.model_validate(reply["structured_output"])
            await self._process_alerts(run, result.alerts)
        return reply

    async def _process_alerts(self, run, alerts):
        articles = {item["news_id"]: item for item in run.items if item["kind"] == "cls"}
        candidates = []
        for alert in alerts:
            row = articles.get(alert.news_id)
            if not row or not alert.confirmed or not alert.broad_impact:
                continue
            published = datetime.fromisoformat(row["published_at"])
            if not timedelta(0) <= now() - published <= timedelta(hours=1):
                continue
            if re.search(r"比特币|\bBTC(?:USDT)?\b|bitcoin", row["title"] + " " + row["content"], re.I | re.ASCII):
                continue
            key = re.sub(r"\s+", "", alert.event_key.casefold())
            if key:
                label = "重大金融" if alert.category == "major_finance" else "重要 AI"
                title = f"【{label}】" + (row["title"] or row["content"])[:100]
                content = f'{alert.impact}\n{row["published_at"]} {row["url"]}'
                candidates.append((key, alert.news_id, (row["published_at"], title, content)))
        if not candidates:
            return

        def stage(state):
            # Persist the decision with its aliases. Retries must not depend on another model verdict.
            events = state.setdefault("finance_events", {})
            pending = state.setdefault("finance_pending", {})
            for key, news_id, message in candidates:
                original = next((k for k, ids in events.items() if news_id in ids), key)
                if original not in events:
                    pending[original] = message
                ids = events.setdefault(original, [])
                if news_id not in ids:
                    ids.append(news_id)
                    del ids[:-32]
                if len(events) > 128:
                    del events[next(iter(events))]
            return pending

        run.validate()
        pending = await self.inbox.update(self.inbox.state_path, stage)
        await self._deliver(pending)
