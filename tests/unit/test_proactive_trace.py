"""Source provenance preserves producer labels and Runtime-specific time identities."""

from copy import deepcopy

import pytest

from reme.schema.proactive_trace import SourceRef


@pytest.mark.parametrize(
    ("event", "agent_name", "expected"),
    [
        pytest.param({"source": "collector"}, "monitor", ("collector", "collector", "event"), id="event-defaults"),
        pytest.param(
            {"source": "collector", "metadata": {"source_ref": {"source_id": "custom", "name": "Original name"}}},
            "monitor",
            ("custom", "Original name", "event"),
            id="producer-labels",
        ),
        pytest.param(
            {"source": "collector", "metadata": {"source_ref": {"source_id": "", "name": 42}}},
            "monitor",
            ("collector", "collector", "event"),
            id="invalid-labels",
        ),
        pytest.param(
            {"source": "collector", "metadata": {"source_ref": ["unusable"]}},
            "monitor",
            ("collector", "collector", "event"),
            id="invalid-display",
        ),
        pytest.param({"source": "time"}, "first", ("time:first", "time", "time"), id="first-timer"),
        pytest.param({"source": "time"}, "second", ("time:second", "time", "time"), id="second-timer"),
        pytest.param(
            {"source": "time", "metadata": {"source_ref": {"name": "Schedule", "trigger_type": "event"}}},
            "monitor",
            ("time:monitor", "Schedule", "time"),
            id="partial-labels-preserve-trigger",
        ),
    ],
)
def test_source_ref_from_event_preserves_provenance(event, agent_name, expected):
    """Deriving provenance leaves the original observation unchanged."""
    original = deepcopy(event)
    reference = SourceRef.from_event(event, agent_name)
    assert (reference.source_id, reference.name, reference.trigger_type) == expected
    assert event == original
