import torch

from phase1.masking.model import ViTWithCNNClassifier
from phase1.masking.run_depth_experiments import (
    CONFIGS,
    _capture_layer_outputs,
    _mask_ablation_handles,
    model_for,
)


def test_six_depth_configurations_have_expected_heads_and_attention_shapes():
    images = torch.randn(1, 3, 96, 96)
    masks = torch.full((1, 36), 1.0 / 36)
    for config in CONFIGS:
        model = model_for(config)
        logits, _ = (
            model(images, mask=masks, return_attn=True)
            if config["masked"]
            else model(images, return_attn=True)
        )
        assert isinstance(model, ViTWithCNNClassifier)
        assert logits.shape == (1, 2)
        assert model.num_layers == config["depth"]
        assert model.num_learned_heads == 2
        assert model.num_mask_heads == (1 if config["masked"] else 0)
        assert len(model.layer_attention_maps) == config["depth"]
        expected_heads = 3 if config["masked"] else 2
        assert all(attention.shape == (1, expected_heads, 36, 36) for attention in model.layer_attention_maps)


def test_ablating_first_mask_head_changes_later_representation_and_learned_attention():
    torch.manual_seed(17)
    config = next(config for config in CONFIGS if config["name"] == "depth2_masked")
    model = model_for(config).eval()
    images = torch.randn(1, 3, 96, 96)
    masks = torch.zeros(1, 36)
    masks[:, :6] = 1.0 / 6.0

    normal_states, normal_handles = _capture_layer_outputs(model)
    with torch.no_grad():
        model(images, mask=masks, return_attn=True)
        normal_attention = [layer.clone() for layer in model.layer_attention_maps]
    for handle in normal_handles:
        handle.remove()

    altered_states, state_handles = _capture_layer_outputs(model)
    ablation_handles = _mask_ablation_handles(model, {0})
    try:
        with torch.no_grad():
            model(images, mask=masks, return_attn=True)
            altered_attention = [layer.clone() for layer in model.layer_attention_maps]
    finally:
        for handle in (*ablation_handles, *state_handles):
            handle.remove()

    assert not torch.allclose(normal_states[0], altered_states[0])
    assert not torch.allclose(normal_states[1], altered_states[1])
    assert torch.allclose(normal_attention[0], altered_attention[0])
    assert not torch.allclose(normal_attention[1][:, :2], altered_attention[1][:, :2])
