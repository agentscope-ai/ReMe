"""Helpers for tests that require filesystem privileges."""

import pytest


@pytest.fixture
def symlink():
    def create(link, target):
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", exc.errno) == 1314:
                pytest.skip("Creating symbolic links requires Windows developer mode or a privilege")
            raise

    return create
