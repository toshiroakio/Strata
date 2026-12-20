"""Pure shutdown policy helpers for the Strata server."""
from collections.abc import Sequence


def conversation_spill_quit_wait(
    args: Sequence[str], default_wait_s: int, persistent_wait_s: int = 300
) -> int:
    """Allow enough time for --conversation-spill-persist to flush parked sessions."""
    return persistent_wait_s if "--conversation-spill-persist" in args else default_wait_s
