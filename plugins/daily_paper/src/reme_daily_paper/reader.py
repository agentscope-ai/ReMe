"""Read a bounded range of pages from an identified arXiv paper."""

import asyncio
from io import BytesIO
import re

import httpx
from pypdf import PdfReader

from reme.steps.base_step import BaseStep

from .feed import ARXIV_ID


class ReadPaperStep(BaseStep):
    """Return numbered page excerpts for the paper-review skill."""

    @staticmethod
    def read_pages(payload: bytes, start_page: int) -> dict:
        """Keep page numbers and clipping explicit when returning PDF evidence."""
        pdf = PdfReader(BytesIO(payload))
        count = len(pdf.pages)
        if start_page > count:
            raise ValueError(f"Requested page {start_page} exceeds PDF page count {count}")
        pages = []
        for number in range(start_page, min(start_page + 2, count) + 1):
            text = (pdf.pages[number - 1].extract_text() or "").strip()
            pages.append({"page": number, "text": text[:4000], "truncated": len(text) > 4000})
        return {"total_pages": count, "pages": pages}

    async def execute(self):
        identifier = self.context.get("arxiv_id")
        page = self.context.get("start_page", 1)
        if not isinstance(identifier, str) or not re.fullmatch(ARXIV_ID, identifier):
            raise ValueError("Invalid arXiv ID")
        if type(page) is not int or page < 1:
            raise ValueError("start_page must be a positive integer")
        url = f"https://arxiv.org/pdf/{identifier}"
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                payload = bytearray()
                async for chunk in response.aiter_bytes():
                    payload.extend(chunk)
                    if len(payload) > self.max_file_bytes():
                        raise ValueError("Paper PDF exceeds max_file_bytes")
        result = await asyncio.to_thread(self.read_pages, bytes(payload), page)
        self.context.response.answer = {"arxiv_id": identifier, "url": url, **result}
        return self.context.response
