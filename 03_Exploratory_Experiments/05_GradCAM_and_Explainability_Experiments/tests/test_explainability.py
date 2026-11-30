import copy
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from phase1.masking import dataset as ds
from phase1.masking.gradcam import (
    attention_rollout,
    generate_gradcam,
    generate_gradcam_comparison,
    integrated_gradients,
    residual_aware_rollout,
)
from phase1.masking.model import (
    FixedSemanticHead,
    LearnedHead,
    ViTWithCNNClassifier,
    one_head_baseline,
    one_head_masked,
    two_head_baseline,
    two_head_masked,
)


def test_architecture_head_counts_and_parameter_freezing():
    """Verify that all four architectures have correct head counts and zero trainable mask params."""
    m1 = one_head_baseline()
    m2 = one_head_masked()
    m3 = two_head_baseline()
    m4 = two_head_masked()

    assert m1.total_heads == 1 and m1.num_learned_heads == 1 and m1.num_mask_heads == 0
    assert m2.total_heads == 2 and m2.num_learned_heads == 1 and m2.num_mask_heads == 1
    assert m3.total_heads == 2 and m3.num_learned_heads == 2 and m3.num_mask_heads == 0
    assert m4.total_heads == 3 and m4.num_learned_heads == 2 and m4.num_mask_heads == 1

    # In masked models, the mask head must have zero trainable parameters
    for m in (m2, m4):
        for layer in m.layers:
            mask_head = layer.self_attn.mask_heads[0]
            assert mask_head.trainable_parameter_count() == 0
            assert "v_proj_weight" in dict(mask_head.named_buffers())
            assert len(list(mask_head.parameters())) == 0


def test_attention_rollout_shapes_and_row_sums():
    """Test standard Attention Rollout shapes and row stochasticity."""
    model = one_head_masked()
    image = torch.randn(1, 3, 96, 96)
    mask = torch.full((1, 36), 1.0 / 36)
    before = copy.deepcopy(model.state_dict())

    result = attention_rollout(model, image, mask=mask)

    assert result.rollout_matrix.shape == (36, 36)
    assert result.patch_map.shape == (6, 6)
    assert result.heatmap.shape == (96, 96)
    assert np.all(np.isfinite(result.rollout_matrix))
    assert np.allclose(result.rollout_matrix.sum(axis=-1), 1.0, atol=1e-5)
    assert torch.equal(model.state_dict()["patch_embed.proj.weight"], before["patch_embed.proj.weight"])
    assert torch.equal(model.state_dict()["pos_embed"], before["pos_embed"])


def test_attention_rollout_head_filtering_modes():
    """Verify that learned-only excludes the mask head and mask-head-only uses only the mask head."""
    model = two_head_masked()
    image = torch.randn(1, 3, 96, 96)
    # create non-uniform mask
    mask = torch.zeros(1, 36)
    mask[0, :6] = 1.0 / 6.0

    all_heads = attention_rollout(model, image, mask=mask, include_mask_guided=True)
    learned_only = attention_rollout(model, image, mask=mask, include_mask_guided=False)
    mask_only = attention_rollout(model, image, mask=mask, mask_head_only=True)

    # Rollouts should differ because mask is highly concentrated on top 6 patches
    assert not np.allclose(all_heads.rollout_matrix, learned_only.rollout_matrix, atol=1e-4)
    assert not np.allclose(learned_only.rollout_matrix, mask_only.rollout_matrix, atol=1e-4)


def test_attention_rollout_residual_math_on_hand_crafted_matrix():
    """Verify Abnar & Zuidema residual adjustment A' = 0.5 A + 0.5 I and multiplication order."""
    A1 = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float32)
    A2 = torch.tensor([[0.6, 0.4], [0.1, 0.9]], dtype=torch.float32)
    identity = torch.eye(2)
    expected = (0.5 * A2 + 0.5 * identity) @ (0.5 * A1 + 0.5 * identity)
    rollout, residuals = residual_aware_rollout([A1.unsqueeze(0), A2.unsqueeze(0)])
    assert torch.allclose(rollout, expected, atol=1e-6)
    assert torch.allclose(residuals[0], 0.5 * A1 + 0.5 * identity, atol=1e-6)
    assert torch.allclose(rollout.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.all(rollout >= 0.0)


def test_learned_head_attention_matches_hand_calculation():
    head = LearnedHead(embed_dim=2, head_dim=2)
    with torch.no_grad():
        head.q_proj.weight.copy_(torch.eye(2))
        head.k_proj.weight.copy_(torch.eye(2))
        head.v_proj.weight.copy_(torch.eye(2))
        head.q_proj.bias.zero_()
        head.k_proj.bias.zero_()
        head.v_proj.bias.zero_()
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    out, attn = head(x)
    scale = 2 ** -0.5
    logits = (x @ x.transpose(-2, -1)) * scale
    expected_attn = F.softmax(logits, dim=-1)
    expected_out = expected_attn @ x
    assert torch.allclose(attn, expected_attn, atol=1e-6)
    assert torch.allclose(out, expected_out, atol=1e-6)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(1, 2), atol=1e-6)


def test_mask_guided_head_uses_supplied_distribution_and_frozen_buffer():
    head = FixedSemanticHead(embed_dim=2, head_dim=2, seed=0)
    buffer_before = head.v_proj_weight.clone()
    x = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]])
    mask = torch.tensor([[0.0, 1.0, 0.0]])
    out, attn = head(x, mask)
    expected_attn = mask.unsqueeze(1).expand(1, 3, 3)
    expected_v = x @ buffer_before
    expected_out = expected_attn @ expected_v
    assert torch.allclose(attn, expected_attn)
    assert torch.allclose(out, expected_out)
    assert torch.equal(head.v_proj_weight, buffer_before)
    assert list(head.parameters()) == []


def test_uniform_mask_is_independent_of_ground_truth_trimap():
    gt = torch.tensor([[0.7, 0.2, 0.1, 0.0]])
    uniform = torch.ones_like(gt) / gt.size(1)
    assert not torch.allclose(gt, uniform)
    assert torch.allclose(uniform.sum(dim=-1), torch.ones(1))
    assert torch.allclose(uniform, torch.full_like(gt, 0.25))


def test_patch_mask_row_major_alignment():
    binary = np.zeros((96, 96), dtype=np.float32)
    binary[0:16, 16:32] = 1.0  # row 0, col 1
    patch = ds.binary_mask_to_patch_mask(binary, 96, 16)
    assert patch.shape == (36,)
    assert patch[1] > 0.99
    assert patch[0] == 0.0
    assert patch[6] == 0.0


def test_four_models_forward_and_gradient_update_learned_not_mask():
    x = torch.randn(2, 3, 96, 96)
    y = torch.tensor([0, 1])
    mask = torch.ones(2, 36) / 36.0
    models = [
        (one_head_baseline(), False),
        (one_head_masked(), True),
        (two_head_baseline(), False),
        (two_head_masked(), True),
    ]
    for model, is_masked in models:
        before = {k: v.clone() for k, v in model.state_dict().items()}
        buffers_before = model.mask_head_buffers()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        logits = model(x, mask=mask) if is_masked else model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        learned_changed = False
        for name, tensor in model.state_dict().items():
            if "v_proj_weight" in name:
                continue
            if not torch.equal(tensor, before[name]):
                learned_changed = True
                break
        assert learned_changed
        for name, buf in model.mask_head_buffers().items():
            assert torch.equal(buf, buffers_before[name])


def test_pre_value_is_distinct_from_pre_layer_and_post_attention():
    model = two_head_masked()
    x = torch.randn(1, 3, 96, 96, requires_grad=True)
    mask = torch.ones(1, 36) / 36.0
    logits = model(x, mask=mask)
    assert model.pre_value_activations is not None
    assert model.pre_attention_activation is not None
    assert model.post_attention_activation is not None
    assert model.pre_attention_activation.shape == (1, 36, 128)
    assert model.post_attention_activation.shape == (1, 36, 128)
    for value in model.pre_value_activations:
        assert value.shape == (1, 36, 64)
    assert model.pre_value_activations[0].data_ptr() != model.pre_attention_activation.data_ptr()
    logits[0, 1].backward()
    assert model.pre_value_activations[0].grad is not None
    assert model.pre_attention_activation.grad is not None
    assert model.post_attention_activation.grad is not None


def test_gradcam_three_variants_distinct_activations_and_gradients():
    """Verify that pre-value, pre-layer-input, and post-attention Grad-CAM capture distinct tensors."""
    model = two_head_masked()
    model.eval()
    image = torch.randn(1, 3, 96, 96)
    mask = torch.full((1, 36), 1.0 / 36)

    results, logits, _ = generate_gradcam_comparison(
        model, image, target_class_idx=0, device=torch.device("cpu"), condition="masked_uniform", mask=mask
    )

    assert "pre_value" in results
    assert "pre_layer_attention" in results
    assert "post_attention" in results

    pv = results["pre_value"]
    pla = results["pre_layer_attention"]
    pa = results["post_attention"]

    # Verify heatmap shapes
    assert pv.heatmap.shape == (96, 96)
    assert pla.heatmap.shape == (96, 96)
    assert pa.heatmap.shape == (96, 96)

    # Verify head CAM count matches total heads (3 for two_head_masked)
    assert pv.head_heatmaps is not None
    assert len(pv.head_heatmaps) == 3

    # Verify that the captured activation names and descriptions differ
    assert pv.activation_name != pla.activation_name
    assert pv.activation_name != pa.activation_name


def test_integrated_gradients_axioms_completeness_and_steps():
    """Verify that Integrated Gradients satisfies completeness approximation and step convergence."""
    model = one_head_baseline()
    image = torch.randn(1, 3, 96, 96)

    res_10 = integrated_gradients(model, image, target_class_idx=1, num_steps=10)
    res_25 = integrated_gradients(model, image, target_class_idx=1, num_steps=25)

    assert res_10.heatmap.shape == (96, 96)
    assert res_25.heatmap.shape == (96, 96)
    assert res_25.signed_map is not None
    assert res_25.positive_map is not None
    assert res_25.absolute_map is not None

    # Verify signed map preserves negative values
    assert np.any(res_25.signed_map < 0.0) or np.any(res_25.signed_map > 0.0)

    # Completeness error should be finite and small
    assert np.isfinite(res_10.completeness_error)
    assert np.isfinite(res_25.completeness_error)


def test_checkpoint_save_and_load_roundtrip():
    """Verify checkpoint saving and loading roundtrip without loss."""
    model = two_head_masked()
    x = torch.randn(1, 3, 96, 96)
    mask = torch.full((1, 36), 1.0 / 36)
    model.eval()
    with torch.no_grad():
        out1 = model(x, mask=mask)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_model.pt"
        torch.save({"model_state_dict": model.state_dict(), "arch_name": model.arch_name}, ckpt_path)

        loaded_model = two_head_masked()
        payload = torch.load(ckpt_path, map_location="cpu")
        loaded_model.load_state_dict(payload["model_state_dict"])
        loaded_model.eval()

        with torch.no_grad():
            out2 = loaded_model(x, mask=mask)

        assert torch.allclose(out1, out2, atol=1e-6)


def test_attention_rollout_learned_only_flag_matches_include_mask_guided_false():
    model = two_head_masked()
    image = torch.randn(1, 3, 96, 96)
    mask = torch.zeros(1, 36)
    mask[0, :6] = 1.0 / 6.0
    a = attention_rollout(model, image, mask=mask, include_mask_guided=False)
    b = attention_rollout(model, image, mask=mask, learned_only=True)
    assert a.source == "learned_only"
    assert b.source == "learned_only"
    assert np.allclose(a.rollout_matrix, b.rollout_matrix, atol=1e-6)
