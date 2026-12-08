"""Sample Task 1 recovery and pretraining data one action window at a time."""

from fractions import Fraction
from random import Random

from torch.utils.data import IterableDataset, get_worker_info


def mix_weights(ratio: str) -> tuple[float, float]:
    """Normalize the two relative weights without losing precision on input."""
    try:
        recovery, pretrain = (Fraction(value) for value in ratio.split(":"))
        total = recovery + pretrain
        if min(recovery, pretrain) < 0 or total == 0:
            raise ValueError
        return float(recovery / total), float(pretrain / total)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"Expected RECOVERY:PRETRAIN with nonnegative weights and a positive sum, got {ratio!r}") from None


def shuffled_windows(dataset, seed, lane, lanes):
    """Deal a common sequence of shuffled shards across all ranks and workers."""
    shard_count = len(dataset)
    if shard_count == 0:
        raise ValueError(f"No training shards in {dataset.dataset_path}")
    shard_rng = Random(seed)
    window_rng = Random(f"{seed}:windows:{lane}")
    offset = lane
    while True:
        order = list(range(shard_count))
        shard_rng.shuffle(order)
        for shard in order[offset::lanes]:
            windows = dataset.get_shard(shard)
            window_rng.shuffle(windows)
            yield from windows
            del windows
        # Continue striding across cycle boundaries when lanes do not divide the shard count.
        offset = (offset - shard_count) % lanes


class DaggerWindows(IterableDataset):
    def __init__(self, mixture):
        super().__init__()
        self.mixture = mixture
        (recovery, pretrain) = mixture.weights
        self.recovery_share = recovery / (recovery + pretrain)
        self.seed = mixture.seed

    def reset_seed(self, seed):
        # GR00T provides the same base seed + restored global step to every rank.
        self.seed = seed

    def get_initial_actions(self):
        return self.mixture.get_initial_actions()

    def __iter__(self):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        lane = self.mixture.rank * workers + worker_id
        lanes = self.mixture.world_size * workers
        choose = Random(f"{self.seed}:source:{lane}")
        recovery, pretrain = (
            shuffled_windows(dataset, f"{self.seed}:dataset:{index}", lane, lanes)
            for index, dataset in enumerate(self.mixture.datasets)
        )
        while True:
            source = recovery if choose.random() < self.recovery_share else pretrain
            yield next(source)
