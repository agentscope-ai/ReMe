# Protected-path workflow gate

Run `python -m benchmark.protected_paths` from an editable checkout. The command
creates and removes a temporary workspace, uses the real file-system Jobs and
prints a JSON report. Exit status is 1 if a check fails. No model, credentials,
network or existing workspace is required.

The synthetic workflow writes and reads a permitted note, tries to read and
overwrite a sibling outside the grant, and checks the protected bytes afterward.
The sibling has a similar name to catch path-prefix mistakes. Denials must carry
the permission error code, so an unrelated I/O failure cannot pass the gate.
The gate also narrows a trusted invocation grant, checks that a wider grant
cannot expand the application grant, and verifies the next call is unaffected.

This is a deterministic preliminary gate for the memory-quality work in #356.
It does not measure retrieval quality, personalization, proactive timing or
model behavior. A passing result covers this fixture and configuration only.
