import importlib.util
from itertools import islice
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from zerohlm_bench.dagger_mixture import DaggerWindows, mix_weights, shuffled_windows


class Shards:
    def __init__(self, name, size=3, windows=1):
        self.name = name
        self.size = size
        self.windows = windows

    def __len__(self):
        return self.size

    def get_shard(self, index):
        return [(self.name, index)] * self.windows


@unittest.skipUnless(HAS_TORCH, "requires the training environment")
class MixtureTests(unittest.TestCase):
    def mixture(self, ratio, seed=17):
        return DaggerWindows(SimpleNamespace(
            datasets=[Shards("recovery", windows=4), Shards("pretrain", windows=4)],
            weights=mix_weights(ratio), seed=seed, rank=0, world_size=1,
        ))

    def test_relative_weights(self):
        self.assertEqual(mix_weights("1:2"), mix_weights("0.5:1"))
        self.assertEqual(mix_weights("2:3"), (0.4, 0.6))
        for ratio in ("0:0", "-1:2", "1", "1:2:3", "NaN:1", "1:inf"):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                mix_weights(ratio)

    def test_choice_is_per_window_and_uses_configured_weight(self):
        for ratio, expected in (("1:2", ["recovery", "pretrain"]), ("2:3", ["recovery", "recovery"]),
                                ("1:0", ["recovery", "recovery"]), ("0:1", ["pretrain", "pretrain"])):
            with self.subTest(ratio=ratio), patch("random.Random.random", side_effect=[0.2, 0.36]):
                self.assertEqual([name for name, _ in islice(self.mixture(ratio), 2)], expected)

    def test_shard_cycle_shared_by_ranks_and_workers(self):
        for size, lanes in ((5, 4), (2, 4)):
            streams = [shuffled_windows(Shards("test", size), "shard-seed", i, lanes) for i in range(lanes)]
            combined = [next(streams[i % lanes])[1] for i in range(size * 3)]
            for start in range(0, len(combined), size):
                self.assertEqual(sorted(combined[start:start + size]), list(range(size)))

    def test_reseed_replays_a_fresh_stream(self):
        data = self.mixture("1:2")
        first = list(islice(data, 10))
        data.reset_seed(31)
        restarted = list(islice(data, 10))
        self.assertEqual(restarted, list(islice(self.mixture("1:2", seed=31), 10)))
        self.assertNotEqual(first, restarted)
