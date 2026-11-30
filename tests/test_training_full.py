from dataclasses import asdict

import pytest
import torch
from diffusers import UNet2DConditionModel

from pokemon_mosaic import train_full
from pokemon_mosaic.train_full import (
    TARGET_STEPS,
    Progress,
    build_optimizer,
    finish_optimizer_step,
    load_checkpoint,
    publish_unet,
    save_checkpoint,
)


def test_dense_cli_accepts_gen1_step_target_with_foreground_control(monkeypatch, tmp_path):
    received = {}

    def capture(data, output, config, **options):
        received.update(data=data, output=output, config=config, **options)

    monkeypatch.setattr(train_full, "train", capture)
    monkeypatch.setattr("sys.argv", [
        "train_full", "--data", str(tmp_path / "corpus"), "--output", str(tmp_path / "model"),
        "--steps", "100000", "--foreground-weight", "12", "--resume",
    ])
    train_full.main()
    assert received["target_steps"] == 100_000
    assert received["config"].foreground_weight == 12
    assert received["resume"] is True


@pytest.mark.parametrize("target_steps", [0, -1, True, 1.5])
def test_dense_training_rejects_invalid_target_before_initializing_run(tmp_path, target_steps):
    output = tmp_path / "must-remain-absent"
    with pytest.raises(ValueError, match="target_steps must be a positive"):
        train_full.train(tmp_path / "corpus", output, target_steps=target_steps)
    assert not output.exists()


def test_nonfinite_gradients_do_not_count_or_change_weights():
    parameters = [torch.nn.Parameter(torch.tensor([2.0]))]
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    progress = Progress()

    parameters[0].grad = torch.tensor([float("inf")])
    assert finish_optimizer_step(parameters, optimizer, 1.0, progress) is None
    assert parameters[0].item() == 2.0
    assert (progress.completed_steps, progress.attempted_steps, progress.skipped_steps) == (0, 1, 1)

    parameters[0].grad = torch.tensor([1.0])
    assert finish_optimizer_step(parameters, optimizer, 1.0, progress) == 1.0
    assert parameters[0].item() == pytest.approx(1.9)
    assert (progress.completed_steps, progress.attempted_steps, progress.skipped_steps) == (1, 2, 1)
    assert progress.consecutive_skips == 0


def test_training_requires_gradient_for_all_dense_parameters():
    parameters = [torch.nn.Parameter(torch.tensor([2.0])), torch.nn.Parameter(torch.tensor([4.0]))]
    parameters[0].grad = torch.ones(1)
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    with pytest.raises(RuntimeError, match="missing gradients"):
        finish_optimizer_step(parameters, optimizer, 1.0, Progress())
    assert [parameter.item() for parameter in parameters] == [2.0, 4.0]


def test_dense_checkpoint_restores_weights_counters_and_optimizer(tmp_path):
    model = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8,), down_block_types=("DownBlock2D",), up_block_types=("UpBlock2D",),
        mid_block_type=None, norm_num_groups=4, cross_attention_dim=8,
    )
    parameters = list(model.parameters())
    pristine_conv_weight = parameters[0].detach().clone()
    optimizer = build_optimizer(parameters, learning_rate=1e-3)
    progress = Progress()
    for parameter in parameters:
        parameter.grad = torch.full_like(parameter, 0.025)
    finish_optimizer_step(parameters, optimizer, 0.75, progress)
    assert not torch.equal(parameters[0], pristine_conv_weight)

    checkpoint = save_checkpoint(tmp_path, model, "test-run", progress, {"optimizer": optimizer.state_dict()})
    record, state = load_checkpoint(checkpoint, "test-run", TARGET_STEPS)
    restored = UNet2DConditionModel.from_pretrained(checkpoint, subfolder="unet")
    restored_optimizer = build_optimizer(list(restored.parameters()), learning_rate=1e-3)
    restored_optimizer.load_state_dict(state["optimizer"])

    assert record["progress"] == asdict(progress)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
    restored_conv = restored_optimizer.param_groups[0]["params"][0]
    assert restored_conv.shape == (8, 36)
    assert restored_optimizer.state[restored_conv]["step"] == 1
    assert restored_optimizer.state[restored_conv]["exp_avg_sq_row"].shape == (8,)
    assert restored_optimizer.state[restored_conv]["exp_avg_sq_col"].shape == (36,)
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(checkpoint, "different-run", TARGET_STEPS)
    export = tmp_path / "export"
    assert publish_unet(checkpoint, export) == {
        "unet_sha256": record["unet_sha256"], "unet_config_sha256": record["unet_config_sha256"],
    }
    exported = UNet2DConditionModel.from_pretrained(export, subfolder="unet")
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), exported.parameters()))

    resumed_parameters = list(restored.parameters())
    for a, b in zip(parameters, resumed_parameters):
        a.grad = torch.full_like(a, 0.0125)
        b.grad = a.grad.clone()
    finish_optimizer_step(parameters, optimizer, 0.75, progress)
    finish_optimizer_step(resumed_parameters, restored_optimizer, 0.75, Progress(**record["progress"]))
    assert all(torch.equal(a, b) for a, b in zip(parameters, resumed_parameters))
