"""Check cache occupancy behavior under a repeatable saturation trace."""
import unittest

from simulate import cache_trace, replay


class SimulationTests(unittest.TestCase):
    def test_reinserting_preamble_does_not_grow_capacity(self):
        ordinary = cache_trace(False, bulk_prefixes=1024, capacity=128)
        reserved = cache_trace(True, bulk_prefixes=1024, capacity=128)
        self.assertEqual(ordinary["probes"], 4)
        self.assertEqual(ordinary["hits"], 0)
        self.assertEqual(reserved["hits"], 4)

    def test_policies_replay_the_same_arrivals(self):
        expected = [row["arrival_ms"] for row in replay("fifo")["interactive"]]
        for policy in ("priority", "reserved", "chunked"):
            with self.subTest(policy=policy):
                self.assertEqual([row["arrival_ms"] for row in replay(policy)["interactive"]], expected)


if __name__ == "__main__":
    unittest.main()
