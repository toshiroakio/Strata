"""Host-only tests for shutdown timeout selection."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.shutdown_policy import conversation_spill_quit_wait  # noqa: E402


class ConversationSpillQuitWaitTest(unittest.TestCase):
    def test_normal_shutdown_uses_default_timeout(self):
        self.assertEqual(conversation_spill_quit_wait([], 20, 300), 20)

    def test_persistent_spill_gets_extended_timeout(self):
        self.assertEqual(conversation_spill_quit_wait(["--conversation-spill-persist"], 20, 300), 300)

    def test_similarly_named_value_is_not_treated_as_the_flag(self):
        self.assertEqual(conversation_spill_quit_wait(["--conversation-spill-persist=false"], 20, 300), 20)


if __name__ == "__main__":
    unittest.main()
