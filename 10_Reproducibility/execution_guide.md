# Execution guide

1. Create a Python 3.12 environment using `requirements.txt`. The recorded reference stack is PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu; CUDA was unavailable in the archived run environment.
2. Install Oxford-IIIT Pet into the `images/` and `trimaps/` layout described in `dataset_setup.md`; set `BTP_DATA_ROOT`.
3. For baseline, fixed-mask and KL training/evaluation, use the model-local `code/train.py` and `code/evaluate.py` launchers. The KL launcher defaults to λ=0.40. Reproduction runs write under `results/checkpoints/reproduced_run/`; change `--output-dir` in the shared runner if retaining multiple runs.
4. For SM-ViT-inspired saliency generation, set `U2NET_WEIGHTS`, then run `code/generate_u2net_saliency.py`. Set `BTP_SALIENCY_CACHE` to its `results/saliency_maps/cache/` folder when training or evaluating the SM model.
5. Train SM using `code/train_sm.py`; train multi-task using `code/train_multitask.py` (λ_seg=1.0). Each launcher calls the shared frozen-split training implementation.
6. The five-model test evaluator is `04_Final_Comparisons_and_Visualizations/code/evaluate_d2_test.py`. It uses the frozen test IDs and the packaged selected checkpoints. SM evaluation requires the saliency cache. The multi-task wrapper saves predicted segmentations under the model's `results/evaluation/segmentation/` path.
7. Do not overwrite archived metrics. Use a new output directory for additional runs.

This workspace did not expose a runnable Python interpreter during packaging. The new launchers and checkpoint loading therefore remain unexecuted here; do not interpret the archived environment record as a new smoke-test result.
