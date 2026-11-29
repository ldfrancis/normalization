"""Tests for per-layer activation and gradient sizes and per-block cosine similarity."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nstudy import layer_stats as entry
from nstudy.core import evaluator, layer_stats
from nstudy.core.model import Transformer, ZeroPadShortcut, cifar_resnet, imagenet_resnet
from nstudy.core.norms import DynamicScale, DynamicTanh

CPU = torch.device("cpu")


def resnet(**kwargs):
    torch.manual_seed(0)
    return cifar_resnet(depth=8, num_classes=10, norm_layer=partial(nn.BatchNorm2d), **kwargs)


def images(count=6):
    torch.manual_seed(1)
    return torch.randn(count, 3, 32, 32), torch.randint(0, 10, (count,))


def test_shape_mapping_is_the_option_a_shortcut():
    x = torch.randn(2, 16, 8, 8)
    y = torch.randn(2, 32, 4, 4)
    assert torch.equal(layer_stats.to_shape_of(x, y), ZeroPadShortcut(16, 32, 2)(x))
    assert layer_stats.to_shape_of(x, x) is x


def test_cosine_per_example():
    x = torch.randn(3, 4, 2, 2)
    assert torch.allclose(layer_stats.cosine_per_example(x, 2 * x), torch.ones(3), atol=1e-6)
    assert torch.allclose(layer_stats.cosine_per_example(x, -x), -torch.ones(3), atol=1e-6)
    expected = F.cosine_similarity(x.flatten(1), x.flatten(1).roll(1, 1), dim=1)
    assert torch.allclose(layer_stats.cosine_per_example(x, x.flatten(1).roll(1, 1).view_as(x)), expected, atol=1e-6)


def test_resnet_layers_activations_and_gradients():
    model = resnet()
    batch = images()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = layer_stats.measure(model, batch, evaluator.classification(), CPU, mode="train")
    rows = result.layers
    assert [row["layer"] for row in rows] == list(range(1, 9))  # ResNet-8: 7 convs and fc
    assert rows[0]["name"] == "conv1" and rows[-1]["name"] == "fc"

    # The reference: train-mode BatchNorm, the same loss, plain autograd.
    reference = resnet()
    reference.train()
    x, labels = batch
    stem = reference.relu(reference.bn1(reference.conv1(x)))
    block = reference.layer1[0]
    inner = block.relu(block.bn1(block.conv1(stem)))
    logits = reference(x)
    F.cross_entropy(logits, labels).backward()
    assert rows[0]["activation_l2"] == pytest.approx(stem.flatten(1).norm(dim=1).mean().item(), rel=1e-5)
    assert rows[1]["activation_l2"] == pytest.approx(inner.flatten(1).norm(dim=1).mean().item(), rel=1e-5)
    assert rows[1]["activation_rms"] == pytest.approx(inner.pow(2).mean().sqrt().item(), rel=1e-5)
    assert rows[-1]["activation_l2"] == pytest.approx(logits.norm(dim=1).mean().item(), rel=1e-5)
    assert result.loss == pytest.approx(F.cross_entropy(logits, labels).item(), rel=1e-5)
    for row, module in zip(rows, [reference.conv1, block.conv1, block.conv2]):
        assert row["grad_l2"] == pytest.approx(module.weight.grad.norm().item(), rel=1e-4)
        assert row["grad_rms"] == pytest.approx(module.weight.grad.pow(2).mean().sqrt().item(), rel=1e-4)
        assert row["weight_l2"] == pytest.approx(module.weight.norm().item(), rel=1e-5)

    # Nothing about the model changed: buffers, gradients, mode.
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), key
    assert all(p.grad is None for p in model.parameters())
    assert model.training


def test_resnet_blocks_cosine_and_reshaped_blocks():
    model = resnet()
    result = layer_stats.measure(model, images(), evaluator.classification(), CPU)
    blocks = result.blocks
    assert [b["name"] for b in blocks] == ["stage1.block1", "stage2.block1", "stage3.block1"]
    assert [b["reshaped"] for b in blocks] == [False, True, True]
    assert all(-1 <= b["cosine"] <= 1 for b in blocks)

    # Block 2 by hand: its input is block 1's output.
    model.train()
    x, _ = images()
    captured = {}
    model.layer2[0].register_forward_hook(lambda m, i, o: captured.update(x=i[0].clone(), y=o.clone()))
    model(x)
    x_sub = captured["x"][:, :, ::2, ::2]  # (B, 16, 16, 16) against y's first 16 channels
    expected = F.cosine_similarity(x_sub.flatten(1), captured["y"][:, :16].flatten(1), dim=1).mean()
    assert blocks[1]["cosine"] == pytest.approx(expected.item(), rel=1e-4)
    padded = F.cosine_similarity(ZeroPadShortcut(16, 32, 2)(captured["x"]).flatten(1),
                                 captured["y"].flatten(1), dim=1).mean()
    assert blocks[1]["cosine_padded"] == pytest.approx(padded.item(), rel=1e-4)
    assert blocks[0]["cosine"] == pytest.approx(blocks[0]["cosine_padded"], rel=1e-6)


def test_intersection_leaves_out_the_new_channels():
    x = torch.randn(2, 4, 6, 6)
    y = torch.randn(2, 8, 3, 3)
    xs, ys = layer_stats.intersection(x, y)
    assert torch.equal(xs, x[:, :, ::2, ::2]) and torch.equal(ys, y[:, :4])
    same = torch.cat([x[:, :, ::2, ::2], torch.randn(2, 4, 3, 3)], 1)
    assert torch.allclose(layer_stats.cosine_per_example(*layer_stats.intersection(x, same)), torch.ones(2))


def test_plain_and_bottleneck_nets_have_blocks_too():
    plain = layer_stats.measure(resnet(residual=False), images(), evaluator.classification(), CPU)
    assert len(plain.blocks) == 3 and len(plain.layers) == 8
    torch.manual_seed(0)
    net = imagenet_resnet(depth=50, num_classes=5)
    result = layer_stats.measure(net, (torch.randn(2, 3, 64, 64), torch.tensor([0, 1])),
                                 evaluator.classification(), CPU)
    assert len(result.layers) == 50 and len(result.blocks) == 16
    # Every stage's first block changes the shape (64 -> 256 channels in stage 1).
    assert [b["reshaped"] for b in result.blocks].count(True) == 4


@pytest.mark.parametrize("norm", [nn.LayerNorm, partial(DynamicTanh, alpha_init=0.5), DynamicScale, nn.Identity])
def test_transformer_layers_leave_padding_out(norm):
    torch.manual_seed(0)
    model = Transformer(50, d_model=16, num_heads=2, num_layers=2, d_ff=32, norm_layer=norm, norm_first=True)
    src = torch.tensor([[5, 6, 7, 0], [8, 9, 0, 0]])
    tgt_in = torch.tensor([[1, 5, 6], [1, 7, 0]])
    tgt_out = torch.tensor([[5, 6, 2], [7, 2, 0]])
    batch = {"src": src, "tgt_in": tgt_in, "tgt_out": tgt_out}
    result = layer_stats.measure(model, batch, evaluator.translation(), CPU)
    names = [row["name"] for row in result.layers]
    assert names == ["encoder.1", "encoder.2", "decoder.1", "decoder.2", "logits"]
    assert result.blocks == []

    model.eval()
    logits = model(src, tgt_in)
    real = tgt_in != 0
    assert result.layers[-1]["activation_l2"] == pytest.approx(logits[real].norm(dim=1).mean().item(), rel=1e-5)
    memory = model.encoder[0](model.embed(src), model.source_mask(src))
    assert result.layers[0]["activation_l2"] == pytest.approx(memory[src != 0].norm(dim=1).mean().item(), rel=1e-5)
    # A layer's gradient covers all its linear maps: 4 attention projections and 2 feed-forward.
    layer = model.encoder[0]
    assert len(layer_stats.transformer_layers(model)[0][0].weights) == 6
    assert result.layers[0]["weight_l2"] == pytest.approx(
        sum(m.weight.pow(2).sum() for m in layer.modules() if isinstance(m, nn.Linear)).sqrt().item(), rel=1e-5)
    assert all(row["grad_l2"] > 0 for row in result.layers)


def test_aggregate_and_plots(tmp_path):
    runs = [layer_stats.measure(resnet(), images(), evaluator.classification(), CPU) for _ in range(2)]
    table = layer_stats.aggregate(runs, "layers", ["activation_l2"])
    assert table["index"] == list(range(1, 9))
    assert table["activation_l2"]["min"] == table["activation_l2"]["max"]  # the same model twice
    layer_stats.plot_layers({"a": runs, "b": runs[:1]}, tmp_path / "layers.png")
    layer_stats.plot_blocks({"a": runs}, tmp_path / "blocks.png")
    assert (tmp_path / "layers.png").stat().st_size > 0 and (tmp_path / "blocks.png").stat().st_size > 0


def test_presets_compose_the_training_configs():
    cifar = entry.preset_configs("cifar10", None, [])
    assert list(cifar) == ["plain56", "resnet56", "resnet56_dyt", "resnet56_dyscale", "resnet56_none"]
    assert cifar["resnet56_none"].model.norm_layer._target_ == "torch.nn.Identity"
    assert cifar["plain56"].model.residual is False and cifar["resnet56"].model.residual is True
    assert cifar["resnet56"].model.depth == 56
    assert cifar["resnet56_dyt"].model.norm_layer._target_.endswith("DynamicTanh")
    assert cifar["resnet56_dyscale"].model.norm_layer._target_.endswith("DynamicScale")
    imagenet = entry.preset_configs("imagenet", ["plain50", "resnet50_dyscale"], ["data.root=/somewhere"])
    assert imagenet["plain50"].model.depth == 50 and imagenet["plain50"].model.residual is False
    assert imagenet["resnet50_dyscale"].data.root == "/somewhere"
    wmt = entry.preset_configs("wmt14", None, [])
    assert wmt["transformer_base_none"].model.norm_layer._target_ == "torch.nn.Identity"
    assert wmt["transformer_base"].model.norm_first is True
    with pytest.raises(ValueError):
        entry.preset_configs("cifar10", ["resnet50"], [])


def test_run_config_applies_overrides(tmp_path):
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text("seed: 3\ndata:\n  root: data/x\n")
    cfg = entry.run_config(tmp_path, ["data.root=/elsewhere"])
    assert cfg.data.root == "/elsewhere" and cfg.seed == 3
