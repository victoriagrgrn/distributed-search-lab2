from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from simulate import Config, Kademlia, Result, flood_distances, flood_lookup, online_history


CONFIG = Config(**json.loads(Path(__file__).with_name("variant20.json").read_text(encoding="utf-8")))


class ModelTest(unittest.TestCase):
    def test_failure_scenarios_follow_variant(self):
        churn = online_history(CONFIG, "churn", 17)
        mass = online_history(CONFIG, "mass", 17)
        shock = CONFIG.event_s // CONFIG.epoch_s
        self.assertTrue(all(int(mask.sum()) == 1152 for mask in churn))
        self.assertEqual(int((churn[shock - 1] & ~churn[shock]).sum()), 48)
        self.assertEqual(int(mass[shock - 1].sum()), 1200)
        self.assertEqual(int(mass[shock].sum()), 1152)
        self.assertEqual(int(mass[-1].sum()), 1200)

    def test_flood_does_not_forward_through_failed_peer(self):
        graph = csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        alive = np.array([True, False, True])
        distances = flood_distances(graph, alive, np.array([0]), ttl=5)[0]
        self.assertTrue(np.isinf(distances[2]))
        self.assertEqual(flood_lookup(CONFIG, 0, (2,), distances, 1), Result(False, None, 250, 1, None))
        full = flood_distances(graph, np.ones(3, dtype=bool), np.array([0]), ttl=5)[0]
        self.assertEqual(flood_lookup(CONFIG, 0, (2,), full, 2), Result(True, 2, 21, 4, 2))

    def test_kademlia_needs_referral_to_find_unknown_holder(self):
        cfg = replace(CONFIG, parallelism=1)
        network = Kademlia(cfg, [0, 7, 15], np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]]), 5)
        network.buckets = [{2: {1: None}}, {2: {0: None}, 3: {2: None}}, {3: {1: None}}]
        all_online = np.ones(3, dtype=bool)
        self.assertEqual(network.lookup(0, 15, (2,), all_online), Result(True, 2, 32, 4, 2))
        all_online[1] = False
        self.assertEqual(network.lookup(0, 15, (2,), all_online), Result(True, 1, 21, 2, 2))
        network.buckets[0] = {2: {1: None}}
        self.assertEqual(network.lookup(0, 15, (2,), all_online), Result(False, None, 90, 1, None))


if __name__ == "__main__":
    unittest.main()
