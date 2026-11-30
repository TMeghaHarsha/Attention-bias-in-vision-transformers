# Project overview

This BTP investigates cat/dog classification and spatial localization on Oxford-IIIT Pet using a custom D2 Vision Transformer and CNN classification head. Development progressed from classifier and architecture trials to fixed-mask attention, KL alignment, image-derived saliency guidance, multi-task segmentation/classification and explanation-method evaluation.

The authoritative project split contains 5,164 train / 1,112 validation / 1,114 test IDs (7,390 total), which is 41 more than the commonly reported 7,349-image canonical distribution. The manifest discrepancy is recorded; dataset IDs are not silently dropped.

See the PDFs here for chronology, methodology and model-level comparison. The detailed source report and audit notes are included beside them.
