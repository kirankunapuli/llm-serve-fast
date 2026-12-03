"""Check cache occupancy behavior under a repeatable saturation trace."""
import unittest

from simulate import LRUCache, cache_trace, replay


class SimulationTests(unittest.TestCase):
    def test_reinserting_preamble_does_not_grow_capacity(self):
        ordinary = cache_trace(False, bulk_prefixes=1024, capacity=128)
        reserved = cache_trace(True, bulk_prefixes=1024, capacity=128)
        self.assertEqual(ordinary["probes"], 4)
        self.assertEqual(ordinary["hits"], 0)
        self.assertEqual(reserved["hits"], 4)

    def test_access_refreshes_recency_before_eviction(self):
        cache = LRUCache(capacity=2)
        cache.put("a")
        cache.put("b")
        self.assertTrue(cache.get("a"))
        cache.put("c")
        self.assertIn("a", cache.entries)
        self.assertNotIn("b", cache.entries)

    def test_pinned_key_survives_pressure_that_evicts_everything_else(self):
        cache = LRUCache(capacity=2, pinned=("preamble",))
        cache.put("preamble")
        for index in range(10):
            cache.put(index)
        self.assertEqual(list(cache.entries), ["preamble", 9])
        self.assertEqual(cache.evictions, 9)

    def test_policies_replay_the_same_arrivals(self):
        expected = [row["arrival_ms"] for row in replay("fifo")["interactive"]]
        for policy in ("priority", "reserved", "chunked"):
            with self.subTest(policy=policy):
                self.assertEqual([row["arrival_ms"] for row in replay(policy)["interactive"]], expected)


if __name__ == "__main__":
    unittest.main()
