"""BM25 record and postings codec for the shared paged snapshot store."""

import asyncio
import json
import struct
from collections.abc import Mapping
from itertools import chain

from reme.core.schema.file_system_error import FileSystemError

from ..snapshot import InvalidSnapshot, SnapshotStore, bucket_for, encode

MAX_BUCKET_BYTES = 256 * 1024 * 1024


class SourceTable(Mapping):
    """Look up one source directly; publishing copies at most 256 bucket references."""

    def __init__(self, groups=None):
        self.groups = groups or {}

    def __getitem__(self, key):
        return self.groups[bucket_for(key)][key]

    def __iter__(self):
        return chain.from_iterable(self.groups.values())

    def __len__(self):
        return sum(map(len, self.groups.values()))

    def items(self):
        return chain.from_iterable(group.items() for group in self.groups.values())

    def replacing(self, changes):
        return SourceTable({bucket: group for bucket, group in (self.groups | changes).items() if group})


def pack(records, postings):
    header = encode(records)
    if 4 + len(header) + len(postings) > MAX_BUCKET_BYTES:
        raise FileSystemError("limit_exceeded", "encoded BM25 bucket exceeds its memory budget")
    return struct.pack(">I", len(header)) + header + postings


def unpack(data):
    if len(data) < 4:
        raise InvalidSnapshot("truncated bucket header")
    end = 4 + int.from_bytes(data[:4], "big")
    if end > len(data):
        raise InvalidSnapshot("truncated bucket records")
    return json.loads(data[4:end]), bytes(memoryview(data)[end:])


class KeywordSnapshot(SnapshotStore):
    async def read_bucket(self, pages):
        data = bytearray()
        for page in pages:
            part = await self.read_page(page)
            if len(part) > MAX_BUCKET_BYTES - len(data):
                raise InvalidSnapshot("BM25 bucket exceeds its memory budget")
            data.extend(part)
        return await asyncio.to_thread(unpack, data)

    async def stage_bucket(self, group, postings):
        data = await asyncio.to_thread(pack, group, postings)
        return await self.stage((data,))
