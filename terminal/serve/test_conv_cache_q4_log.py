"""0.2.35: the Monitor's Conversation cache card reads the q4_lite engine's own SSD tier lines too (generate.cpp,
conversation_spill.hpp): the tier on at the start with its cap, a conversation spilled to it, one read back, the save
at the end of a persistent run - the same disk_* fields as strata-inkling's disk layer (test_conv_cache_ink_log.py)."""
import tempfile
import unittest
from pathlib import Path

from serve.server import ConvCacheLog
from serve.server_parts.engines import conversation_cache_view

TIER_ON = "strata serve: conversation cache: SSD tier in /var/tmp/strata-spill-x, up to 8192 MiB\n"
TIER_ON_CLEANED = "strata serve: conversation cache: SSD tier in /var/tmp/strata-spill-x, up to 8192 MiB, 3 folders of ended engines removed\n"
TIER_ON_ADOPTED = ("strata serve: conversation cache: SSD tier in /var/tmp/strata-spill-x, up to 8192 MiB, "
                   "kept across restarts: 2 conversations adopted from the last run, 640 MiB\n")
TIER_OFF = "strata serve: conversation cache: no SSD tier: the folder is not writable\n"
TIER_CLOSED = "strata serve: conversation cache: no SSD tier from now on: the model cannot be fingerprinted (x)\n"
SPILL = "strata serve: conversation cache: spilled 42000 tokens to the SSD tier (the RAM floor after the capture) in 12.3 ms; on SSD 1, 710 MiB\n"
SPILL_EVICTED = "strata serve: conversation cache: spilled 9000 tokens to the SSD tier (evicted from RAM, written in the background) in 4.0 ms; on SSD 2, 860 MiB\n"
READ = "strata serve: conversation cache: read 42000 tokens back from the SSD tier in 8.0 ms (this prompt starts with 40000 of them); on SSD 1, 710 MiB\n"
SAVED = "strata serve: conversation cache: saved for the next start in 1.5 s; on SSD 3, 2048 MiB\n"
FAILED_WRITE = "strata serve: conversation cache: could not spill 42000 tokens to the SSD tier (the RAM floor): no space left\n"
FAILED_READ = "strata serve: conversation cache: could not read 42000 tokens back from the SSD tier (a damaged file); the prompt is read again\n"


def poll(*lines):
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "engine.log"
        log.write_text("".join(lines), encoding="utf-8")
        return ConvCacheLog().poll(str(log), 0)


class Q4LiteSsdTier(unittest.TestCase):
    def test_the_tier_at_the_start_reports_its_cap(self):
        for line in (TIER_ON, TIER_ON_CLEANED):
            st = poll(line)
            self.assertTrue(st["disk_on"])
            self.assertEqual(st["disk_cap_mib"], 8192.0)
            self.assertEqual((st["disk_files"], st["disk_mib"]), (0, 0.0))

    def test_a_persistent_start_reports_what_was_adopted(self):
        st = poll(TIER_ON_ADOPTED)
        self.assertTrue(st["disk_on"])
        self.assertEqual((st["disk_files"], st["disk_mib"], st["disk_cap_mib"]), (2, 640.0, 8192.0))

    def test_no_tier_leaves_the_card_off(self):
        st = poll(TIER_OFF)
        self.assertFalse(st["disk_on"])
        self.assertFalse(conversation_cache_view({}, [], {}, st)["enabled"])

    def test_a_spill_counts_a_write_and_moves_the_totals(self):
        st = poll(TIER_ON, SPILL, SPILL_EVICTED)
        self.assertTrue(st["disk_on"])
        self.assertEqual((st["disk_writes"], st["disk_files"], st["disk_mib"]), (2, 2, 860.0))

    def test_a_read_back_counts_a_read_and_refreshes_the_totals(self):
        st = poll(TIER_ON, SPILL, READ)
        self.assertEqual((st["disk_writes"], st["disk_reads"], st["disk_files"], st["disk_mib"]), (1, 1, 1, 710.0))

    def test_the_save_at_the_end_reports_the_last_totals(self):
        st = poll(TIER_ON, SAVED)
        self.assertEqual((st["disk_files"], st["disk_mib"]), (3, 2048.0))

    def test_a_failed_write_or_read_counts_nothing(self):
        st = poll(FAILED_WRITE, FAILED_READ)
        self.assertFalse(st["disk_on"])
        self.assertEqual((st["disk_writes"], st["disk_reads"]), (0, 0))

    def test_a_runtime_close_turns_the_tier_off(self):
        st = poll(TIER_ON, SPILL, TIER_CLOSED)
        self.assertFalse(st["disk_on"])
        self.assertEqual((st["disk_files"], st["disk_mib"]), (0, 0.0))
        self.assertEqual(st["disk_writes"], 1)          # the writes that happened stay counted

    def test_the_card_is_on_with_the_ssd_tier_alone(self):
        view = conversation_cache_view({"slot_cache_mib": 0}, [], {}, poll(TIER_ON))
        self.assertTrue(view["enabled"])
        self.assertTrue(view["disk_on"])


if __name__ == "__main__":
    unittest.main()