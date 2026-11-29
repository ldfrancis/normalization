"""How signals and gradients change with depth: per-layer norms and per-block cosine similarity.

Two measurements on one batch, for initialized or trained models:

* **Layers** (``measure``): for each layer ``l = 1 .. L`` (``L`` outputs the
  logits), the size of its output activation ``h_l`` and of the gradient of
  the training loss with respect to its weights.

  - ResNet (and plain net): the layers are the convs and the final linear,
    counted as in "ResNet-56" (``nstudy.core.probes.weighted_layers``:
    projection shortcuts are not counted). ``h_l`` is what layer ``l`` hands
    on, after its norm and ReLU: the input of layer ``l + 1`` (inside a block,
    ``relu(norm(conv(x)))``; at the end of a block, the block's output, after
    the shortcut is added), and for the last layer the logits. The weight is
    the conv's (or the linear's) weight.
  - Transformer: the layers are the encoder layers, then the decoder layers,
    then the output projection (13 for the base model). ``h_l`` is a layer's
    output (the residual stream after it), and the logits for the last. The
    weights of a layer are all its linear maps (attention projections and
    feed-forward); the output projection's weight is the embedding matrix
    (they are tied), so its gradient includes that of the embeddings.

  Activation sizes are ``l2``: the L2 norm of one example's activation
  (ResNet: the whole ``C x H x W`` map; Transformer: one token's vector),
  averaged over the examples (tokens), and ``rms``: the root mean square of
  its elements, the typical size of one element, which compares layers of
  different sizes. Weight gradients have ``l2`` (Frobenius norm over all of
  the layer's weights) and ``rms``; ``weight_l2`` is the norm of the weights.
  Padded tokens are left out.

* **Blocks** (``measure``, ResNets only): for each residual block, the cosine
  similarity between its input ``x`` and its output ``y``, per example over
  all elements, averaged over the examples. Where a block changes the shape
  (more channels, half the resolution), the two are compared where the
  option A shortcut (``nstudy.core.model.ZeroPadShortcut``) carries ``x``:
  every ``stride``-th pixel of ``x`` against the first ``C_in`` channels of
  ``y`` (``cosine``, the intersection; ``y``'s new channels are left out).
  ``cosine_padded`` instead pads ``x`` with zero channels to ``y``'s shape, so
  those channels add nothing to ``x . y`` but count in ``||y||``. Both are the
  same where the shape does not change. This alignment is used for every
  model, plain nets and option B (projection) shortcuts included, so the
  numbers compare across models.

Modes (``mode``): ``"train"`` normalizes with batch statistics, as training
does (use it at initialization, when the running statistics are still 0 and
1); ``"eval"`` uses the running statistics, as the trained model is used.
Dropout is off in both, so the numbers do not depend on random masks. The
model's parameters and buffers are left as they were; the pass runs in fp32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nstudy.core.evaluator import Task
from nstudy.core.model import ResNet, Transformer
from nstudy.core.probes import weighted_layers

MODES = ("train", "eval")


@dataclass(eq=False)
class Layer:
    """One layer of the depth axis.

    Args:
        index: depth, from 1.
        name: label, such as ``"layer2.0.conv1"`` or ``"decoder.3"``.
        weights: the parameters whose gradient is measured.
        side: ``"encoder"`` or ``"decoder"`` for Transformer activations, whose
            padded tokens are left out; None otherwise.
    """

    index: int
    name: str
    weights: list[nn.Parameter]
    side: str | None = None


@dataclass
class Measurement:
    """Per-layer and per-block results of one pass, as lists of rows (dicts)."""

    loss: float
    layers: list[dict[str, Any]] = field(default_factory=list)
    blocks: list[dict[str, Any]] = field(default_factory=list)


def resnet_layers(model: ResNet) -> list[tuple[Layer, nn.Module]]:
    """The convs and the final linear in depth order, each with its module."""
    depth = weighted_layers(model)
    names = {module: name for name, module in model.named_modules()}
    ordered = sorted(depth, key=depth.get)
    return [(Layer(depth[m], names[m], [m.weight]), m) for m in ordered]


def transformer_layers(model: Transformer) -> list[tuple[Layer, nn.Module]]:
    """Encoder layers, decoder layers, then the output projection, each with its module."""
    modules = [(f"encoder.{i + 1}", layer, "encoder") for i, layer in enumerate(model.encoder)]
    modules += [(f"decoder.{i + 1}", layer, "decoder") for i, layer in enumerate(model.decoder)]
    modules.append(("logits", model.generator, "decoder"))
    layers = []
    for index, (name, module, side) in enumerate(modules, start=1):
        weights = [m.weight for m in module.modules() if isinstance(m, nn.Linear)]
        layers.append((Layer(index, name, weights, side), module))
    return layers


def resnet_blocks(model: ResNet) -> list[tuple[str, nn.Module]]:
    """Every residual block, named ``stage<s>.block<b>`` (from 1) as the probes do."""
    return [
        (f"stage{stage_name.removeprefix('layer')}.block{index + 1}", block)
        for stage_name in model.stage_names
        for index, block in enumerate(getattr(model, stage_name))
    ]


def to_shape_of(x: Tensor, y: Tensor) -> Tensor:
    """``x`` (B, C, H, W) mapped to the shape of ``y`` as the option A shortcut maps it.

    Every ``stride``-th pixel is kept and the new channels are zeros.
    """
    if x.shape == y.shape:
        return x
    stride = x.shape[-1] // y.shape[-1]
    if stride < 1 or x.shape[1] > y.shape[1]:
        raise ValueError(f"cannot map a block input {tuple(x.shape)} to its output {tuple(y.shape)}")
    x = x[:, :, ::stride, ::stride]
    return F.pad(x, (0, 0, 0, 0, 0, y.shape[1] - x.shape[1]))


def intersection(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """The elements of ``x`` and ``y`` (B, C, H, W) that the option A shortcut aligns.

    Every ``stride``-th pixel of ``x`` and the first ``C_in`` channels of ``y``;
    ``y``'s extra channels, which the shortcut fills with zeros, are left out.
    """
    if x.shape == y.shape:
        return x, y
    x = to_shape_of(x, y)[:, : x.shape[1]]
    return x, y[:, : x.shape[1]]


def cosine_per_example(x: Tensor, y: Tensor, eps: float = 1e-12) -> Tensor:
    """Cosine similarity of each example's ``x`` and ``y`` over all their elements, shape (B,)."""
    x, y = x.flatten(1).float(), y.flatten(1).float()
    return (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(eps)


def activation_stats(rows: Tensor) -> dict[str, float]:
    """``l2``: mean over rows (examples or tokens) of each row's L2 norm; ``rms`` over all elements."""
    rows = rows.detach().float()
    return {
        "activation_l2": rows.norm(dim=1).mean().item(),
        "activation_rms": rows.pow(2).mean().sqrt().item(),
    }


def gradient_stats(weights: list[nn.Parameter]) -> dict[str, float]:
    count = sum(w.numel() for w in weights)
    squares = [w.grad.detach().float().pow(2).sum() for w in weights if w.grad is not None]
    grad_l2 = torch.stack(squares).sum().sqrt().item() if squares else float("nan")
    weight_l2 = math.sqrt(sum(w.detach().float().pow(2).sum().item() for w in weights))
    return {"grad_l2": grad_l2, "grad_rms": grad_l2 / math.sqrt(count), "weight_l2": weight_l2}


def set_mode(model: nn.Module, mode: str) -> None:
    """Dropout off; norms with running statistics use batch statistics in ``"train"``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    model.eval()
    if mode == "train":
        for module in model.modules():
            if getattr(module, "track_running_stats", False):
                module.train()


def measure(model: nn.Module, batch: Any, task: Task, device: torch.device, mode: str = "train") -> Measurement:
    """Per-layer activation and weight-gradient sizes, and (ResNets) per-block cosine similarity.

    ``batch`` is one batch as ``task.forward`` takes it. See the module docstring.
    """
    if isinstance(model, ResNet):
        layers = resnet_layers(model)
    elif isinstance(model, Transformer):
        layers = transformer_layers(model)
    else:
        raise TypeError(f"no layers are defined for {type(model).__name__}")
    transformer = isinstance(model, Transformer)

    was_training = model.training
    state = {key: value.clone() for key, value in model.state_dict().items()}
    grads = {p: p.grad for p in model.parameters()}
    activations: dict[int, dict[str, float]] = {}
    blocks: list[dict[str, Any]] = []
    masks: dict[str, Tensor] = {}
    handles = []

    def rows_of(layer: Layer, tensor: Tensor) -> Tensor:
        if layer.side is not None:  # (B, T, D): the tokens that are not padding
            return tensor[masks[layer.side]]
        return tensor.flatten(1)

    def keep(layer: Layer, tensor: Tensor) -> None:
        with torch.no_grad():
            activations[layer.index] = activation_stats(rows_of(layer, tensor))

    def output_hook(layer: Layer) -> Callable:
        return lambda module, inputs, output: keep(layer, output)

    def input_hook(layer: Layer) -> Callable:
        return lambda module, inputs: keep(layer, inputs[0])

    def block_hook(index: int, name: str) -> Callable:
        def record(module: nn.Module, inputs: tuple, output: Tensor) -> None:
            with torch.no_grad():
                x = inputs[0]
                cosines = cosine_per_example(*intersection(x, output))
                padded = cosine_per_example(to_shape_of(x, output), output)
                blocks.append({
                    "block": index, "name": name, "cosine": cosines.mean().item(),
                    "cosine_std": cosines.std().item() if len(cosines) > 1 else 0.0,
                    "cosine_padded": padded.mean().item(),
                    "reshaped": x.shape != output.shape,
                })
        return record

    if transformer:
        # Layer outputs are the activations.
        for layer, module in layers:
            handles.append(module.register_forward_hook(output_hook(layer)))

        def keep_masks(module: nn.Module, inputs: tuple) -> None:
            src, tgt = inputs[:2]
            masks.update(encoder=src != model.pad_id, decoder=tgt != model.pad_id)

        handles.append(model.register_forward_pre_hook(keep_masks))
    else:
        # h_l is the input of layer l + 1; the last layer's is its output (the logits).
        for (layer, _), (_, next_module) in zip(layers, layers[1:]):
            handles.append(next_module.register_forward_pre_hook(input_hook(layer)))
        last, last_module = layers[-1]
        handles.append(last_module.register_forward_hook(output_hook(last)))
        for index, (name, block) in enumerate(resnet_blocks(model), start=1):
            handles.append(block.register_forward_hook(block_hook(index, name)))

    try:
        set_mode(model, mode)
        for p in model.parameters():
            p.grad = None
        with torch.enable_grad():
            logits, targets = task.forward(model, batch, device)
            loss = task.training_loss(logits.float(), targets)
            loss.backward()
        rows = []
        for layer, _ in layers:
            rows.append({"layer": layer.index, "name": layer.name,
                         **activations[layer.index], **gradient_stats(layer.weights)})
        return Measurement(loss=loss.item(), layers=rows, blocks=blocks)
    finally:
        for handle in handles:
            handle.remove()
        for p in model.parameters():
            p.grad = grads[p]
        model.load_state_dict(state)
        model.train(was_training)


# ---------------------------------------------------------------------------
# Several models (and seeds) side by side
# ---------------------------------------------------------------------------


def aggregate(measurements: list[Measurement], part: str, keys: list[str]) -> dict[str, Any]:
    """Mean, minimum and maximum over seeds of ``keys`` of ``part`` (``"layers"`` or ``"blocks"``)."""
    tables = [getattr(m, part) for m in measurements]
    first = tables[0]
    result: dict[str, Any] = {"index": [row["layer" if part == "layers" else "block"] for row in first],
                              "name": [row["name"] for row in first]}
    if part == "blocks":
        result["reshaped"] = [row["reshaped"] for row in first]
    for key in keys:
        values = torch.tensor([[row[key] for row in table] for table in tables], dtype=torch.float64)
        result[key] = {"mean": values.mean(0).tolist(), "min": values.min(0).values.tolist(),
                       "max": values.max(0).values.tolist()}
    return result


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _ticks(axis, names: list[str], indices: list[int]) -> None:
    """Transformer: label encoder/decoder layers and mark where the decoder starts."""
    if not any(name.startswith("encoder") for name in names):
        return
    labels = [name.replace("encoder.", "E").replace("decoder.", "D") for name in names]
    axis.set_xticks(indices, labels, fontsize=8)
    first_decoder = next(i for i, n in zip(indices, names) if n.startswith("decoder"))
    axis.axvline(first_decoder - 0.5, color="0.6", lw=0.8, ls="--")


def plot_layers(results: dict[str, list[Measurement]], path, metric: str = "l2", title: str = "") -> None:
    """Activation size and weight-gradient size against depth, one line per model.

    ``metric``: ``"l2"`` or ``"rms"`` (see the module docstring). With several
    seeds, the line is their mean and the band spans their minimum and maximum.
    """
    plt = _pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    panels = ((f"activation_{metric}", f"activation {metric} (output of layer l)"),
              (f"grad_{metric}", f"weight gradient {metric}"))
    for label, measurements in results.items():
        table = aggregate(measurements, "layers", [key for key, _ in panels])
        for axis, (key, _) in zip(axes, panels):
            line, = axis.plot(table["index"], table[key]["mean"], marker=".", ms=4, lw=1.2, label=label)
            if len(measurements) > 1:
                axis.fill_between(table["index"], table[key]["min"], table[key]["max"],
                                  color=line.get_color(), alpha=0.2, lw=0)
        for axis in axes:
            _ticks(axis, table["name"], table["index"])
    for axis, (_, ylabel) in zip(axes, panels):
        axis.set_yscale("log")
        axis.set_xlabel("layer l (the last outputs the logits)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_blocks(results: dict[str, list[Measurement]], path, title: str = "") -> None:
    """Cosine similarity of each block's input and output against the block, one line per model.

    Hollow markers are blocks that change the shape, compared on the elements the shortcut
    aligns (see the module docstring).
    """
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for label, measurements in results.items():
        if not measurements[0].blocks:
            continue
        table = aggregate(measurements, "blocks", ["cosine"])
        line, = axis.plot(table["index"], table["cosine"]["mean"], marker="o", ms=4, lw=1.2, label=label)
        if len(measurements) > 1:
            axis.fill_between(table["index"], table["cosine"]["min"], table["cosine"]["max"],
                              color=line.get_color(), alpha=0.2, lw=0)
        reshaped = [i for i, r in zip(table["index"], table["reshaped"]) if r]
        values = [v for v, r in zip(table["cosine"]["mean"], table["reshaped"]) if r]
        axis.scatter(reshaped, values, s=60, facecolors="none", edgecolors=line.get_color(), zorder=3)
    axis.set_xlabel("block (hollow: shape changes; shortcut-aligned elements only)")
    axis.set_ylabel("cosine similarity of block input and output")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    if title:
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
