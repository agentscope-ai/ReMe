"""Dream bucket enumeration module."""

from enum import Enum


class DreamBucketEnum(str, Enum):
    """Enumeration of digest memory buckets used by dream integration.

    Single source of truth for native dream folders. ``DreamIntegrateStep``
    derives its ``_allowed_write_paths`` write guardrail and prompt bucket list
    from this enum; adding or renaming a bucket also requires matching
    ``integrate_system_prompt_<bucket>`` entries in ``integrate.yaml``.
    """

    PROCEDURE = "procedure"
    PERSONAL = "personal"
    WIKI = "wiki"
