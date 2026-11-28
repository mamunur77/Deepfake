# Research plan: reliable deepfake image and video screening

## Research position

Treat this work as an empirical evaluation and system paper, not as a claim that a new transformer architecture has been invented. The repository combines pretrained visual backbones with project-trained classification heads/checkpoints, face localization, frame sampling, aggregation, explanation views, and an interactive demo. The paper must identify which components were trained here, which weights came from external sources, and which results were measured by the authors.

## Proposed research question

How reliably do fine-tuned vision backbones distinguish real and manipulated facial media under source and post-processing shift, and how do face-crop policy and video score aggregation affect that reliability?

This is a tractable question for the existing implementation. A stronger claim about detecting all current generative models would require a substantially broader, continuously updated benchmark and is not supported by the current repository alone.

## System architecture

```text
Input image or video
  ├─ Image: MTCNN face localization → context-expanded crop → resize/normalize
  └─ Video: uniform frame sampling → MTCNN per frame → crop/resize/normalize
       ↓
Fine-tuned image classifier (DINOv2 / DeiT / EfficientNet; external HF detector as a separate baseline)
       ↓
Fake probability per image or detected video frame
       ↓
Image: thresholded model estimate
Video: mean of valid frame probabilities (current app; not temporal sequence inference)
       ↓
Gradio result, sampled-frame score plot, Grad-CAM / attention views
```

The DINOv2, DeiT, ViT, and EfficientNet feature extractors start from externally pretrained weights. The project-specific contribution is the data and training pipeline, binary classification checkpoints, face/video inference workflow, comparison/evaluation code, and application. Report training runs, datasets, and checkpoint provenance explicitly.

## Experimental protocol to complete before writing results

1. **Freeze the data protocol.** Record dataset version, source video/identity IDs, labels, preprocessing, exclusions, and counts. Split by source video or identity before extracting frames so related frames cannot cross splits. Save split manifests and hashes.
2. **Use three evaluation settings.** (a) source-disjoint in-domain test set, (b) cross-dataset test set with no training overlap, and (c) robustness subsets with JPEG compression, resizing, blur, and varied face size. State clearly which setting each result represents.
3. **Compare controlled baselines.** Evaluate the project-trained DINOv2 ViT-B/14, DINOv2 ViT-S/14, DeiT-S, and EfficientNet-B0 with the same split and input pipeline. Evaluate the external Hugging Face detector separately and label it as an external pretrained baseline, not a model trained by this project.
4. **Report useful metrics.** Include ROC-AUC, PR-AUC, balanced accuracy, F1, precision, recall, false-positive rate, and confusion matrix. Report both frame-level and video-level metrics where relevant, plus sample counts. Provide confidence intervals from bootstrap resampling at the video/source level.
5. **Choose thresholds without test leakage.** Select an operating threshold on validation data, freeze it, then report test metrics at that threshold. Also show threshold-free ROC-AUC/PR-AUC. Do not call raw sigmoid probability a calibrated confidence unless calibration has been measured.
6. **Test the actual video method.** The current app averages independently scored sampled frames. Evaluate that aggregation against max and median pooling offline, and call it frame-score aggregation. Do not claim temporal inconsistency detection unless a sequence model is used and evaluated.
7. **Measure failure cases.** Break down recall by manipulation source, compression, face size, pose/occlusion, and detector success. Preserve false positives and false negatives for qualitative analysis. Grad-CAM and attention rollout are visual diagnostics, not evidence that the highlighted pixels caused manipulation.
8. **Record reproducibility details.** Publish seeds, config files, package/CUDA versions, hardware, checkpoint hashes, training duration, and inference latency methodology. Keep the test split untouched while making model or threshold decisions.

## Immediate engineering checklist

- [x] Bind each selectable architecture to its own trained checkpoint; fail loudly on missing or incompatible weights.
- [x] Make the fine-tuned DINOv2 ViT-B/14 checkpoint the demo default and name the external detector as an external baseline.
- [x] Return a clear no-face result instead of silently classifying the full image when face cropping is enabled.
- [x] Present output as a model estimate rather than proof of authenticity/manipulation.
- [ ] Validate the live app against a fixed, labeled smoke-test set and record results.
- [ ] Reconcile benchmark values across README, output reports, and evaluation guide from the actual metrics files.
- [ ] Add a dataset/split manifest and verify source-level disjointness for every reported experiment.
- [ ] Add threshold selection, calibration analysis, confidence intervals, and cross-dataset results.
- [ ] Make the interface show selected model/checkpoint, detected-face status, number of analyzed frames, and score limitations.
- [ ] Archive the exact code/config/checkpoint version used for every paper table and figure.

## Paper outline

1. **Abstract:** problem, evaluated pipeline, datasets, protocol, principal measured results, limitations.
2. **Introduction:** why source shift matters; narrow research questions and contributions.
3. **Related work:** deepfake image/video detection, pretrained vision transformers, cross-dataset evaluation, interpretability limitations.
4. **Method:** face detector/crop policy, model backbones and fine-tuning, image score, current video aggregation, implementation.
5. **Experimental setup:** datasets and licenses, source-disjoint splits, metrics, threshold policy, hardware and software.
6. **Results:** matched baselines, cross-dataset and robustness tables, confidence intervals, latency, failure analysis.
7. **Discussion:** domain shift, demographic/detection bias, compression sensitivity, false alarms, score calibration, external validity.
8. **Conclusion:** evidence-supported findings and next steps; avoid universal or forensic-certainty claims.

## Claims to avoid until demonstrated

- “Works perfectly,” “detects all deepfakes,” or “forensic proof.”
- “Temporal detection” while the app only pools independent frame scores.
- “State of the art” without a comparable, current benchmark and protocol.
- “100% accurate” without sample counts, source-disjoint split details, and independent reproduction.
- “Confidence” for an uncalibrated sigmoid score.

## Minimum defensible contribution

A publishable contribution can be a transparent, reproducible comparison of pretrained-backbone fine-tuning choices under source-disjoint and cross-dataset evaluation, plus a documented analysis of face-crop and frame-pooling effects. The novelty should come from the question, protocol, and evidence—not from describing pretrained weights as newly invented.
