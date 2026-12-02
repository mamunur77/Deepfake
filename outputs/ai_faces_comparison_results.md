# 📊 Deepfake Detection: Comparative Experiment Results

Generated automatically from evaluation metrics in `outputs`.

| Experiment      | Backbone        | Mode     | Test Dataset   |   Frame Acc (%) |   Frame AUC |   Frame F1 |   Video Acc (%) |   Video AUC |   Video F1 |
|:----------------|:----------------|:---------|:---------------|----------------:|------------:|-----------:|----------------:|------------:|-----------:|
| dinov2_partial  | dinov2_vitb14   | partial  | in_domain      |          100    |      1      |      1     |          100    |      1      |      1     |
| efficientnet_b0 | efficientnet_b0 | finetune | in_domain      |           92.75 |      0.9819 |      0.927 |           92.75 |      0.9819 |      0.927 |

---
*Note: Video-level metrics are computed by aggregating per-frame probabilities.*