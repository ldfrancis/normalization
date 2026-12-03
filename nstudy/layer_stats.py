"""Per-layer activation and weight-gradient sizes, and per-block cosine similarity, of several models.

At initialization, a preset of models built from the training configs:

    python nstudy/layer_stats.py --preset cifar10                # plain56, resnet56, +DyT, +dyscale, no norm
    python nstudy/layer_stats.py --preset imagenet data.root=/path/to/imagenet
    python nstudy/layer_stats.py --preset wmt14 --seeds 0 1 2    # Transformer base: LN, DyT, dyscale, none

Trained models, from the run directories of finished training runs
(``.hydra/config.yaml`` and ``checkpoint.pt``):

    python nstudy/layer_stats.py --out outputs/layer_stats/cifar10_trained \\
        --runs outputs/baselines/cifar10_resnet56_seed0 outputs/baselines/cifar10_resnet56_dyt_seed0

Every model sees the same batch: the data's fixed ``"probe"`` batch of training
examples (no augmentation), the size of one GPU's share of a training batch.
What is measured is in ``nstudy/core/layer_stats.py``. Extra ``key=value``
arguments are Hydra overrides applied to every model (for trained runs, to
their saved config), e.g. ``data.root=...``.

Writes to ``--out`` (default ``outputs/layer_stats/<preset>_init``):

* ``layers.csv``: one row per model, seed and layer;
* ``blocks.csv``: one row per model, seed and block (trained ResNets only);
* ``layers_l2.png``, ``layers_rms.png``: activation and weight-gradient size against depth;
* ``blocks_cosine.png``: cosine similarity of block input and output against the block
  (trained ResNets only);
* ``summary.json``: the models, their overrides or run directories, losses and settings;

and, unless ``--wandb disabled``, logs the figures, the tables and line plots to
one wandb run (job type ``layer_stats``).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from nstudy.core import layer_stats
from nstudy.core.norms import calibrate_unit_rms
from nstudy.core.trainer import pick_device

log = logging.getLogger("layer_stats")
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

# Models compared at initialization: base overrides and, per model, its own.
PRESETS: dict[str, dict[str, Any]] = {
    "cifar10": {
        "base": ["+experiment=cifar10_resnet", "model.depth=56"],
        "models": {
            "plain56": ["model.residual=false"],
            "resnet56": [],
            "resnet56_dyt": ["norm=dyt"],
            "resnet56_dyscale": ["norm=dyscale"],
            "resnet56_none": ["norm=none"],
        },
    },
    "imagenet": {
        "base": ["+experiment=imagenet_resnet", "model.depth=50"],
        "models": {
            "plain50": ["model.residual=false"],
            "resnet50": [],
            "resnet50_dyt": ["norm=dyt"],
            "resnet50_dyscale": ["norm=dyscale"],
            "resnet50_none": ["norm=none"],
        },
    },
    "wmt14": {
        "base": ["+experiment=wmt14_transformer_base"],
        "models": {
            "transformer_base": [],
            "transformer_base_dyt": ["norm=dyt"],
            "transformer_base_dyscale": ["norm=dyscale"],
            "transformer_base_none": ["norm=none"],
        },
    },
}
LAYER_FIELDS = ["model", "seed", "layer", "name", "activation_l2", "activation_rms",
                "grad_l2", "grad_rms", "weight_l2"]
BLOCK_FIELDS = ["model", "seed", "block", "name", "cosine", "cosine_std", "cosine_padded", "reshaped"]


def preset_configs(preset: str, models: list[str] | None, overrides: list[str]) -> dict[str, DictConfig]:
    """The training config of each model of a preset, composed as ``nstudy/main.py`` would."""
    spec = PRESETS[preset]
    names = models or list(spec["models"])
    unknown = sorted(set(names) - set(spec["models"]))
    if unknown:
        raise ValueError(f"{preset} has no models {unknown}; it has {list(spec['models'])}")
    configs = {}
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        for name in names:
            configs[name] = compose("config", overrides=[*spec["base"], *spec["models"][name], *overrides])
    return configs


def run_config(run_dir: Path, overrides: list[str]) -> DictConfig:
    """The saved config of a training run, with ``overrides`` (``key=value``) applied."""
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides)) if overrides else cfg


class Batches:
    """The probe batch and task of each data config, built once and shared by the models."""

    def __init__(self) -> None:
        self.cache: dict[str, tuple[Any, Any]] = {}

    def get(self, cfg: DictConfig) -> tuple[Any, Any]:
        key = OmegaConf.to_yaml(cfg.data) + OmegaConf.to_yaml(cfg.trainer.task)
        if key not in self.cache:
            loaders = instantiate(cfg.data)  # before the task: it may create the tokenizer
            batch = next(iter(loaders["probe"]))
            self.cache[key] = (batch, instantiate(cfg.trainer.task))
        return self.cache[key]


def build_model(
    cfg: DictConfig, seed: int, checkpoint: Path | None, device: torch.device,
    calibrate: Callable[[torch.nn.Module], Any] | None = None,
) -> tuple[torch.nn.Module, int]:
    """The model initialized from ``seed``, or loaded from ``checkpoint``, and its training step.

    ``calibrate(model)`` runs a forward pass that sets ``gamma`` of the
    ``gamma_init=unit_rms`` layers of a new model (see ``calibrate_unit_rms``).
    """
    torch.manual_seed(seed)
    model = instantiate(cfg.model)
    step = 0
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
        step = int(state["step"])
    model.to(device)
    if checkpoint is None and calibrate is not None:
        calibrate_unit_rms(model, calibrate)  # gamma_init=unit_rms, as main.py does before training
    return model, step


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def log_to_wandb(args, out: Path, results, layer_rows, block_rows, summary) -> None:
    from nstudy.core.tracking import WandbLogger

    try:
        logger = WandbLogger(
            out, config=summary, project=args.project, entity=args.entity,
            group=args.group or f"layer_stats_{summary['source']}", name=out.name,
            tags=["layer_stats", summary["source"], summary["mode"]], mode=args.wandb,
            job_type="layer_stats",
        )
    except Exception:
        log.exception("wandb did not start; the results are in %s", out)
        return
    import wandb

    try:
        data: dict[str, Any] = {
            "step": 0,  # WandbLogger plots everything against "step"
            "layers": wandb.Table(columns=LAYER_FIELDS, data=[[r[k] for k in LAYER_FIELDS] for r in layer_rows]),
            **{f"figure/{p.stem}": wandb.Image(str(p)) for p in sorted(out.glob("*.png"))},
        }
        if block_rows:
            data["blocks"] = wandb.Table(columns=BLOCK_FIELDS,
                                         data=[[r[k] for k in BLOCK_FIELDS] for r in block_rows])
        # Interactive line plots: the mean over seeds of each model.
        labels = list(results)
        for key in ("activation_l2", "activation_rms", "grad_l2", "grad_rms"):
            tables = [layer_stats.aggregate(results[label], "layers", [key]) for label in labels]
            data[f"line/{key}"] = wandb.plot.line_series(
                xs=tables[0]["index"], ys=[t[key]["mean"] for t in tables], keys=labels,
                title=f"{key} against layer", xname="layer")
        with_blocks = [label for label in labels if results[label][0].blocks]
        if with_blocks:
            tables = [layer_stats.aggregate(results[label], "blocks", ["cosine"]) for label in with_blocks]
            data["line/block_cosine"] = wandb.plot.line_series(
                xs=tables[0]["index"], ys=[t["cosine"]["mean"] for t in tables], keys=with_blocks,
                title="cosine(block input, block output)", xname="block")
        logger.run.log(data)
        logger.summary({f"loss/{label}": summary["models"][label]["loss"] for label in labels})
    finally:
        logger.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", choices=sorted(PRESETS), help="models at initialization")
    source.add_argument("--runs", nargs="+", type=Path, help="run directories of trained models")
    parser.add_argument("--models", nargs="+", help="only these models of the preset")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="initialization seeds (preset; default 0). Trained runs: their checkpoint")
    parser.add_argument("--mode", choices=layer_stats.MODES, default=None,
                        help="norm statistics: train (batch) or eval (running). "
                             "Default: train at initialization, eval for trained runs")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--project", default="nstudy")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--group", default=None, help="wandb group (default layer_stats_<source>)")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for every model, key=value")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s] %(message)s")

    trained = args.runs is not None
    mode = args.mode or ("eval" if trained else "train")
    if trained:
        if args.seeds:
            parser.error("--seeds is for --preset; a trained run has its own checkpoint")
        if args.out is None:
            parser.error("give --out for trained runs")
        configs = {run.name: run_config(run, args.overrides) for run in args.runs}
        checkpoints = {run.name: run / "checkpoint.pt" for run in args.runs}
        seeds = {run.name: [int(configs[run.name].seed)] for run in args.runs}
    else:
        configs = preset_configs(args.preset, args.models, args.overrides)
        checkpoints = {name: None for name in configs}
        seeds = {name: args.seeds or [0] for name in configs}
    out = args.out or Path("outputs/layer_stats") / f"{args.preset}_init"
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    batches = Batches()
    results: dict[str, list[layer_stats.Measurement]] = {}
    steps: dict[str, int] = {}
    layer_rows, block_rows = [], []
    for name, cfg in configs.items():
        batch, task = batches.get(cfg)
        results[name] = []
        for seed in seeds[name]:
            model, steps[name] = build_model(cfg, seed, checkpoints[name], device,
                                             calibrate=lambda m: task.forward(m, batch, device))
            measurement = layer_stats.measure(model, batch, task, device, mode)
            if not trained:  # the block cosine is for trained models only
                measurement.blocks = []
            results[name].append(measurement)
            layer_rows += [{"model": name, "seed": seed, **row} for row in measurement.layers]
            block_rows += [{"model": name, "seed": seed, **row} for row in measurement.blocks]
            log.info("%s seed %d: loss %.4f, %d layers, %d blocks", name, seed, measurement.loss,
                     len(measurement.layers), len(measurement.blocks))
            del model

    write_csv(out / "layers.csv", LAYER_FIELDS, layer_rows)
    if block_rows:
        write_csv(out / "blocks.csv", BLOCK_FIELDS, block_rows)
    when = "trained" if trained else "initialization"
    title = f"{args.preset or 'trained runs'} at {when} ({mode}-mode norms, probe batch)"
    for metric in ("l2", "rms"):
        layer_stats.plot_layers(results, out / f"layers_{metric}.png", metric, title)
    if block_rows:
        layer_stats.plot_blocks(results, out / "blocks_cosine.png", title)

    summary = {
        "source": args.preset or "trained",
        "when": when,
        "mode": mode,
        "overrides": args.overrides,
        "models": {
            name: {
                "seeds": seeds[name],
                "step": steps[name],
                "loss": sum(m.loss for m in results[name]) / len(results[name]),
                **({"run_dir": str(args.runs[i])} if trained else
                   {"overrides": [*PRESETS[args.preset]["base"], *PRESETS[args.preset]["models"][name]]}),
            }
            for i, name in enumerate(configs)
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log.info("wrote %s", out)
    if args.wandb != "disabled":
        log_to_wandb(args, out, results, layer_rows, block_rows, summary)


if __name__ == "__main__":
    main()
