"""Fine-tune the released Zero-HLM Task 1 checkpoint on recovery and pretraining windows."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TAG = "unitree_g1_sonic"


def dataset_view(source, cache, name):
    """Give GR00T writable metadata for derived statistics without modifying either input."""
    stamp = hashlib.sha256(os.fsencode(source))
    for meta in sorted((source / "meta").glob("*")):
        if meta.is_file():
            stamp.update(os.fsencode(meta.name))
            stamp.update(hashlib.sha256(meta.read_bytes()).digest())
    cache.mkdir(parents=True, exist_ok=True)
    view = cache / f"{name}-{stamp.hexdigest()[:16]}"
    with (cache / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not view.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                staged = Path(temporary) / "dataset"
                shutil.copytree(source / "meta", staged / "meta")
                for directory in ("data", "videos"):
                    (staged / directory).symlink_to(source / directory, target_is_directory=True)
                staged.rename(view)
    return view


def task_config(args):
    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.data.types import ModalityConfig

    checkpoint = args.checkpoint
    processor = json.loads((checkpoint / "processor_config.json").read_text())["processor_kwargs"]
    modes = processor["modality_configs"][TAG]
    if json.loads((checkpoint / "embodiment_id.json").read_text())[TAG] != 11:
        raise ValueError("Expected the Task 1 SONIC projector (11)")

    datasets = []
    for name, path, weight in zip(("recovery", "pretrain"), (args.recovery_data, args.pretrain_data), args.weights):
        info = json.loads((path / "meta/info.json").read_text())
        schema = json.loads((path / "meta/modality.json").read_text())
        if info["fps"] != 50:
            raise ValueError(f"Expected 50 Hz data in {path}")
        for field, size in (("state", 34), ("action", 66)):
            keys = modes[field]["modality_keys"]
            ranges = [(schema[field][k]["start"], schema[field][k]["end"]) for k in keys]
            if ranges[0][0] != 0 or ranges[-1][1] != size or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
                raise ValueError(f"Checkpoint {field} order does not match {path}")
        view = dataset_view(path, args.output_dir / "dataset_views", name)
        datasets.append({"dataset_paths": [str(view)], "mix_ratio": weight, "embodiment_tag": TAG})

    MODALITY_CONFIGS[TAG] = {k: ModalityConfig(**v) for k, v in modes.items()}
    cfg = get_default_config().load_dict({"data": {"datasets": datasets}})
    raw = json.loads((checkpoint / "config.json").read_text())
    cfg.model = Gr00tN1d7Config(**{k: v for k, v in raw.items() if k in Gr00tN1d7Config.__dataclass_fields__})
    cfg.model.use_relative_action = processor["use_relative_action"]
    cfg.model.use_albumentations_transforms = processor["use_albumentations"]
    cfg.model.image_crop_size = cfg.model.image_target_size = None
    cfg.model.shortest_image_edge = processor["shortest_image_edge"]
    cfg.model.crop_fraction = processor["crop_fraction"]
    cfg.data.modality_configs = {TAG: MODALITY_CONFIGS[TAG]}
    cfg.data.override_pretraining_statistics = False
    cfg.data.seed = args.seed
    cfg.data.video_backend = "decord"
    cfg.data.shard_size = 64
    # The factory initializes a native shard schedule. DAgger draws windows itself.
    cfg.data.num_shards_per_epoch = 1
    cfg.training.transformers_local_files_only = True
    cfg.training.start_from_checkpoint = str(checkpoint)
    cfg.training.skip_weight_loading = False
    cfg.training.output_dir = str(args.output_dir)
    cfg.training.optim = "adamw_torch"
    cfg.training.use_ddp = True
    cfg.training.num_gpus = int(os.environ.get("WORLD_SIZE", 1))
    cfg.training.global_batch_size = args.batch_per_gpu * cfg.training.num_gpus
    cfg.training.gradient_accumulation_steps = args.accumulate
    cfg.training.dataloader_num_workers = args.workers
    cfg.training.max_steps = args.max_steps
    cfg.training.learning_rate = args.learning_rate
    cfg.training.warmup_ratio = args.warmup_ratio
    cfg.training.save_steps = args.save_steps
    cfg.training.save_only_model = False
    cfg.training.use_wandb = False
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", default="1:2", metavar="RECOVERY:PRETRAIN",
                        help="Relative weights per training window, e.g. 1:2 (default), 2:3, or 1:0")
    parser.add_argument("--recovery-data", type=Path, default=Path("/data/ydl/dataset/recovery-sft-27-20261208"))
    parser.add_argument("--pretrain-data", type=Path, default=ROOT / "data/task1")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/task1")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-steps", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--batch-per-gpu", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from zerohlm_bench.dagger_mixture import DaggerWindows, mix_weights

    try:
        args.weights = mix_weights(args.mix)
    except ValueError as err:
        parser.error(str(err))
    if min(args.max_steps, args.batch_per_gpu, args.accumulate, args.save_steps) < 1 or args.workers < 0:
        parser.error("Expected positive steps, batch and accumulation, and nonnegative workers")
    if not 0 < args.learning_rate < float("inf") or not 0 <= args.warmup_ratio <= 1 or args.seed < 0:
        parser.error("Invalid learning rate, warmup ratio or seed")
    args.recovery_data = args.recovery_data.resolve()
    args.pretrain_data = args.pretrain_data.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    protected = (args.checkpoint, args.recovery_data, args.pretrain_data, ROOT / "outputs/task1-setup")
    if args.recovery_data == args.pretrain_data:
        parser.error("Recovery and pretraining data paths must be distinct")
    if any(args.output_dir == p or args.output_dir in p.parents or p in args.output_dir.parents for p in protected):
        parser.error("Choose a separate training output directory")

    from gr00t.experiment.experiment import run
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    from gr00t.model.registry import MODEL_REGISTRY

    class DaggerPipeline(Gr00tN1d7Pipeline):
        def _create_dataset(self, save_cfg_dir):
            mixture, evaluation = super()._create_dataset(save_cfg_dir)
            return DaggerWindows(mixture), evaluation

    cfg = task_config(args)
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"Window sampling (recovery:pretrain) {args.mix}; starting weights {args.checkpoint}", flush=True)
    # Select the data adapter for this launch, preserving the checkpoint's model class.
    key = type(cfg.model)
    original = MODEL_REGISTRY[key]
    MODEL_REGISTRY[key] = DaggerPipeline
    try:
        run(cfg)
    finally:
        MODEL_REGISTRY[key] = original


if __name__ == "__main__":
    main()
