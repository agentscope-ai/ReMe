"""Scheduling and calendar dates share timezone rules even when OS data differs."""

# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring

from datetime import datetime, timedelta, timezone
from importlib.resources import files
from types import SimpleNamespace

import pytest

from reme.components.job import cron as cron_job
from reme.core.context import ApplicationContext
from reme.utils import timezone as timezone_utils


@pytest.mark.parametrize("localtime_path", ["etc/localtime", "usr/local/etc/localtime"])
def test_host_localtime_paths_preserve_dst_rules(tmp_path, monkeypatch, localtime_path):
    monkeypatch.delenv("TZ", raising=False)
    paths = tuple(tmp_path / path for path in ("etc/localtime", "usr/local/etc/localtime"))
    localtime = tmp_path / localtime_path
    localtime.parent.mkdir(parents=True)
    localtime.write_bytes(files("tzdata.zoneinfo.America").joinpath("New_York").read_bytes())
    monkeypatch.setattr(timezone_utils, "_LOCALTIME_PATHS", paths)
    monkeypatch.setattr(timezone_utils, "sys", SimpleNamespace(platform="linux"))
    fixed = datetime(2026, 3, 8, 6, 30, tzinfo=timezone.utc)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(fixed.timestamp(), tz or timezone(timedelta(hours=-5)))

        def astimezone(self, tz=None):
            return super().astimezone(tz or timezone(timedelta(hours=-5)))

    monkeypatch.setattr(timezone_utils, "datetime", FixedDatetime)
    monkeypatch.setattr(cron_job, "datetime", SimpleNamespace(datetime=FixedDatetime))
    context = ApplicationContext(workspace_dir=str(tmp_path), timezone=None)
    job = cron_job.CronJob(cron="0 3 * * *", app_context=context)
    assert job._next_fire_delay() == 1800
