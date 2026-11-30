"""Safe synthetic and validation-config checks for the Experiment C pipeline."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from . import aggregate_experiment_c as agg
from . import experiment_a_matrix_alignment as exp
from . import experiment_c_explanations as ec
from . import run_experiment_b_remedies as remedies


class ExperimentCPipelineTests(unittest.TestCase):
    def test_protocol_enumerates_fixed_27_cells_and_methods(self):
        plan = ec.protocol()
        ec.validate_protocol(plan)
        self.assertEqual(len(plan["evaluation_cells"]), 27)
        self.assertEqual(len(plan["training_matrix"]), 18)
        self.assertEqual(plan["counts"]["new_training_runs"], 12)
        self.assertEqual(len(plan["explanation_test_ids"]), 100)
        self.assertEqual(len(set(plan["explanation_test_ids"])), 100)
        self.assertEqual(len(plan["validation_explanation_ids"]), 40)
        for cell in plan["evaluation_cells"]:
            self.assertEqual(tuple(cell["localization_methods"]), ec.METHODS)
            self.assertEqual(tuple(cell["faithfulness_methods"]), ec.FAITHFULNESS_METHODS)
            self.assertIn(cell["inference_condition"], {"ordinary", "uniform", "trimap"})

    def test_test_split_is_rejected_for_threshold_selection(self):
        row = {
            "maps": {"learned_attention": np.zeros((96, 96), dtype=np.float32)},
            "foreground": np.zeros((96, 96), dtype=bool),
        }
        with self.assertRaisesRegex(ValueError, "validation data only"):
            ec.fit_localization_thresholds([row], "test")
        y = np.asarray([0, 1, 0, 1])
        p = np.asarray([0.2, 0.8, 0.3, 0.7])
        with self.assertRaisesRegex(ValueError, "validation data only"):
            remedies.select_cat_recall_threshold(y, p, source_split="test")

    def test_localization_threshold_tie_selects_first_grid_threshold(self):
        row = {
            "maps": {"learned_attention": np.zeros((96, 96), dtype=np.float32)},
            "foreground": np.zeros((96, 96), dtype=bool),
        }
        selected, scores = ec.fit_localization_thresholds([row], "validation")
        self.assertEqual(selected["learned_attention"], 0.05)
        self.assertEqual(scores["learned_attention"], 0.0)

    def test_localization_metrics_match_hand_computed_masks(self):
        heat = np.zeros((96, 96), dtype=np.float32)
        heat[:2, :2] = 1.0
        foreground = np.zeros((96, 96), dtype=bool)
        foreground[:2, :1] = True
        result = ec.safe_localization_metrics(heat, foreground, 0.5)
        self.assertAlmostEqual(result["iou"], 0.5)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["dice"], 2 / 3)
        self.assertAlmostEqual(result["foreground_mass"], 0.5)
        self.assertAlmostEqual(result["background_mass"], 0.5)

    def test_cat_recall_threshold_is_deterministic_and_constrained(self):
        y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        p = np.asarray([0.39, 0.42, 0.47, 0.55, 0.60, 0.72, 0.85, 0.91])
        first = remedies.select_cat_recall_threshold(y, p, source_split="validation")
        second = remedies.select_cat_recall_threshold(y, p, source_split="validation")
        self.assertEqual(first, second)
        threshold, record = first
        self.assertGreaterEqual(threshold, 0.10)
        self.assertLessEqual(threshold, 0.90)
        self.assertGreaterEqual(
            record["selected_threshold_metrics"]["macro_f1"],
            record["argmax_metrics"]["macro_f1"] - 0.01 - 1e-12,
        )

    def test_patch_order_ties_are_stable_and_perturbations_use_normalized_zero(self):
        constant_map = np.ones((96, 96), dtype=np.float32)
        order = ec.patch_order(constant_map)
        np.testing.assert_array_equal(order, np.arange(36))
        image = torch.ones((1, 3, 96, 96), dtype=torch.float32)
        deleted, inserted, counts = ec.perturbation_batches(image, order)
        self.assertEqual(deleted.shape, (11, 3, 96, 96))
        self.assertEqual(inserted.shape, (11, 3, 96, 96))
        self.assertEqual(int(counts[0]), 0)
        self.assertEqual(int(counts[-1]), 36)
        self.assertTrue(torch.equal(deleted[0], image[0]))
        self.assertEqual(float(deleted[-1].abs().sum()), 0.0)
        self.assertEqual(float(inserted[0].abs().sum()), 0.0)
        self.assertTrue(torch.equal(inserted[-1], image[0]))
        self.assertEqual(float(deleted[1, :, :16, :16].abs().sum()), 0.0)
        self.assertTrue(torch.equal(inserted[1, :, :16, :16], image[0, :, :16, :16]))
        graded = np.zeros((96, 96), dtype=np.float32)
        graded[:16, :16] = 5.0
        self.assertEqual(int(ec.patch_order(graded)[0]), 0)

    def test_trimap_mask_is_held_fixed_and_uniform_is_normalized(self):
        trimap = torch.zeros((1, 36), dtype=torch.float32)
        trimap[0, 0] = 0.75
        trimap[0, 1] = 0.25
        fixed = ec.fixed_condition_masks("trimap", trimap, 11)
        self.assertTrue(torch.equal(fixed, trimap.repeat(11, 1)))
        uniform = ec.fixed_condition_masks("uniform", trimap, 11)
        self.assertTrue(torch.allclose(uniform, torch.full((11, 36), 1 / 36)))
        self.assertTrue(torch.allclose(uniform.sum(dim=1), torch.ones(11)))
        self.assertIsNone(ec.fixed_condition_masks("ordinary", trimap, 11))

    def test_faithfulness_curve_uses_fixed_trimap_and_expected_auc_order(self):
        class MaskAwareMeanModel:
            def __init__(self):
                self.seen_masks = []

            def __call__(self, image, mask=None):
                self.seen_masks.append(mask.detach().clone())
                score = image.mean(dim=(1, 2, 3))
                return torch.stack([score, torch.zeros_like(score)], dim=1)

        image = torch.ones((1, 3, 96, 96), dtype=torch.float32)
        trimap = torch.zeros((1, 36), dtype=torch.float32)
        trimap[:, 0] = 0.75
        trimap[:, 1] = 0.25
        attribution = np.zeros((96, 96), dtype=np.float32)
        attribution[:16, :16] = 1.0
        maps = {method: attribution for method in ec.METHODS}
        model = MaskAwareMeanModel()
        metrics, curves = ec.faithfulness_curves(
            model, image, trimap, maps, "synthetic_cat_1", target=0,
            condition="trimap", masked=True,
        )
        self.assertEqual(len(metrics), 6)
        self.assertEqual(len(curves), 66)
        self.assertEqual(curves[0]["patch_count"], 0)
        self.assertEqual(curves[10]["patch_count"], 36)
        for seen in model.seen_masks:
            self.assertTrue(torch.equal(seen, trimap.repeat(seen.shape[0], 1)))
        learned_curve = [row for row in curves if row["method"] == "learned_attention"]
        self.assertGreater(learned_curve[0]["deletion_probability"], learned_curve[-1]["deletion_probability"])
        self.assertLess(learned_curve[0]["insertion_probability"], learned_curve[-1]["insertion_probability"])
        self.assertTrue(all(0.0 <= row["deletion_auc"] <= 1.0 for row in metrics))

    def test_ground_truth_label_is_attribution_target_even_when_model_disagrees(self):
        self.assertEqual(ec.ground_truth_target(0), 0)
        self.assertEqual(ec.ground_truth_target(1), 1)

    def test_attribution_calls_receive_ground_truth_target(self):
        class FakeModel:
            def __call__(self, image, return_attn=False):
                self.layer_attention_maps = [torch.full((1, 2, 36, 36), 1 / 36)]
                logits = torch.tensor([[0.0, 3.0]])
                return (logits, self.layer_attention_maps) if return_attn else logits

            def eval(self):
                return self

        image = torch.zeros((1, 3, 96, 96), dtype=torch.float32)
        mask = torch.full((1, 36), 1 / 36, dtype=torch.float32)
        heat = np.ones((96, 96), dtype=np.float32)
        seen = {}

        def fake_cam(model, image, target_class_idx, device, condition, mask=None):
            seen["cam_target"] = target_class_idx
            cam = SimpleNamespace(heatmap=heat)
            return {"pre_value": cam, "post_attention": cam}, torch.zeros(1), torch.zeros(1)

        def fake_ig(model, image, target_class_idx, mask=None, num_steps=15):
            seen["ig_target"] = target_class_idx
            return SimpleNamespace(
                positive_map=heat,
                absolute_map=heat,
                target_score=1.0,
                baseline_score=0.0,
                completeness_error=0.0,
            )

        with patch.object(ec, "attention_rollout", return_value=SimpleNamespace(heatmap=heat)), patch.object(
            ec, "generate_gradcam_comparison", side_effect=fake_cam
        ), patch.object(ec, "integrated_gradients", side_effect=fake_ig):
            maps, details, prediction, _ = ec.make_attributions(
                FakeModel(), image, mask, 0, "ordinary", masked=False
            )
        self.assertEqual(seen, {"cam_target": 0, "ig_target": 0})
        self.assertEqual(details["target_class"], 0)
        self.assertEqual(prediction, 1)  # model predicts Dog, but maps target the GT Cat.
        self.assertEqual(set(maps), set(ec.METHODS))

    def test_cached_preprocessing_contract_on_synthetic_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "american_bulldog_999.jpg"
            trimap_path = root / "american_bulldog_999.png"
            image = np.zeros((96, 96, 3), dtype=np.uint8)
            image[:, :48, 0] = 255
            trimap = np.full((96, 96), 2, dtype=np.uint8)
            trimap[:, :48] = 1
            Image.fromarray(image, mode="RGB").save(image_path)
            Image.fromarray(trimap, mode="L").save(trimap_path)
            cached = exp.CachedMatrixDataset([(str(image_path), 1, str(trimap_path))], False)
            x, mask, label, pixel_foreground, _ = cached[0]
            ec.validate_preprocessed_sample(x, mask, pixel_foreground.numpy())
            self.assertEqual(label, 1)
            self.assertTrue(torch.allclose(mask.sum(), torch.tensor(1.0), atol=1e-5))
            self.assertEqual(int(pixel_foreground.sum()), 48 * 96)
            expected_red = (1.0 - 0.485) / 0.229
            self.assertAlmostEqual(float(x[0, 10, 10]), expected_red, delta=0.08)

    def test_frozen_output_write_is_rejected_before_file_open(self):
        target = remedies.FROZEN_INPUT_ROOT / "unit_test_should_not_be_created.csv"
        with self.assertRaisesRegex(RuntimeError, "frozen Experiment B"):
            ec.write_csv(target, [{"x": 1}])
        self.assertFalse(target.exists())
        with self.assertRaisesRegex(RuntimeError, "overlaps frozen Experiment B"):
            remedies.assert_safe_output(remedies.FROZEN_INPUT_ROOT / "tables/new.csv")
        accepted = remedies.assert_safe_output(remedies.OUTPUT_ROOT / "tables/synthetic.csv")
        self.assertTrue(accepted.is_relative_to(remedies.OUTPUT_ROOT))
        self.assertFalse(remedies.OUTPUT_ROOT.exists())

    def test_paired_bootstrap_is_deterministic_for_matching_ids(self):
        values = {
            42: {"a": 1.0, "b": 2.0, "c": 3.0},
            43: {"a": 2.0, "b": 2.0, "c": 4.0},
            44: {"a": 3.0, "b": 4.0, "c": 5.0},
        }
        result1 = agg.paired_bootstrap_by_seed(values, "synthetic")
        result2 = agg.paired_bootstrap_by_seed(values, "synthetic")
        self.assertEqual(result1, result2)
        self.assertEqual(result1["n_images"], 3)
        self.assertEqual(result1["n_seeds"], 3)

    def test_aggregation_reports_image_and_seed_spread(self):
        rows = []
        for seed, mean in ((42, 0.5), (43, 0.7), (44, 0.6)):
            for sample_id, value in (("cat_1", mean - 0.1), ("dog_1", mean + 0.1)):
                rows.append(
                    {
                        "cell_id": f"cell{seed}", "run_name": f"run{seed}",
                        "architecture": "reference_baseline", "remedy": "cross_entropy_control",
                        "seed": str(seed), "condition": "ordinary", "method": "learned_attention",
                        "sample_id": sample_id, "class": "0" if sample_id.startswith("cat") else "1",
                        "iou": str(value),
                    }
                )
        per_seed = agg.summarize_per_seed(rows, ("iou",), "localization")
        self.assertEqual(len(per_seed), 9)  # overall, Cat and Dog strata for each seed
        overall = [row for row in per_seed if row["stratum"] == "overall"]
        self.assertAlmostEqual(overall[0]["mean"], 0.5)
        self.assertAlmostEqual(overall[0]["sample_sd_across_images"], 0.1414213562)
        across = agg.summarize_across_seeds(overall)
        self.assertAlmostEqual(across[0]["mean_across_seeds"], 0.6)
        self.assertAlmostEqual(across[0]["sample_sd_across_seeds"], 0.1)


if __name__ == "__main__":
    unittest.main()
