"""In-memory process supervision for the ReMe HTTP service."""

# The private worker channel carries readiness, then at most one JSON handoff.
WORKER_READY = b"R"
