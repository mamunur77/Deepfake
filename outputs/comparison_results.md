# 📊 Deepfake Detection: Comparative Experiment Results

Generated automatically from evaluation metrics in `outputs`.

| Experiment          | Backbone        | Mode             | Test Dataset   |   Frame Acc (%) |   Frame AUC |   Frame F1 |   Video Acc (%) |   Video AUC |   Video F1 |
|:--------------------|:----------------|:-----------------|:---------------|----------------:|------------:|-----------:|----------------:|------------:|-----------:|
| dinov2_partial      | dinov2_vitb14   | partial          | in_domain      |           98.33 |      0.999  |     0.9779 |          100    |      1      |     1      |
| efficientnet_b0     | efficientnet_b0 | finetune         | in_domain      |           91.89 |      0.9756 |     0.8946 |           94.67 |      0.9877 |     0.9344 |
| video_dinov2_cached | dinov2_vits14   | cached_embedding | in_domain      |           90    |      0.952  |     0.88   |           90    |      0.952  |     0.88   |
| dinov2_frozen       | dinov2_vits14   | frozen           | in_domain      |           81.8  |      0.8597 |     0.7614 |           84.67 |      0.8941 |     0.813  |

---
*Note: Video-level metrics are computed by aggregating per-frame probabilities.*