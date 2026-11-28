---
title: Deepfake ViT & DINOv2 Detector
emoji: 🛡️
colorFrom: indigo
colorTo: slate
sdk: gradio
sdk_version: 6.30.0
app_file: app.py
pinned: false
license: mit
---

# Deepfake Detection Web Application (Gradio)
## Vision Transformers (ViT, DeiT) & Self-Supervised DINOv2

This research prototype estimates whether face images or sampled video frames resemble manipulated examples in its training data. Its output is a model estimate, not proof of authenticity or manipulation. Grad-CAM and attention maps are diagnostic visualizations, not forensic evidence.

---

### 🌟 Key Features

1. **🖼️ Image Analysis Tab**:
   - Automatic MTCNN face detection with 20% margin.
   - Explicit no-face response when automatic face cropping is enabled and no face is found.
   - Binary model score for Real/Fake classes (not a calibrated confidence).
   - Side-by-side visual explanations:
     - **Grad-CAM**: Visualizes regions associated with the selected model score.
     - **Attention Rollout**: Visualizes patch attention flow across transformer blocks.

2. **🎥 Video Analysis Tab**:
   - Uniform sampling of 16 frames across the video duration.
   - Per-frame MTCNN face extraction and model inference.
   - Frame-score plot for uniformly sampled frames.
   - Video estimate uses the mean of detected-face frame scores; the app does not currently run temporal sequence inference.
   - Highest-anomaly frame inspection with Grad-CAM heatmap overlay.

3. **⚙️ Multi-Backbone Comparison**:
   - Dynamically switch between:
     - `DINOv2-B/14` (project fine-tuned, ViT-Base patch 14)
     - `DINOv2-S/14` (project fine-tuned, ViT-Small patch 14)
     - `DeiT-S/16` (Supervised Distilled ViT-Small patch 16)
     - `EfficientNet-B0` (CNN baseline)
     - `sota_vit_detector` (external Hugging Face pretrained baseline; not trained by this project)
   - Defaults to the project fine-tuned DINOv2 ViT-B/14 checkpoint. Other project-trained checkpoints are selected by architecture; the external baseline is labeled separately.

---

### 🚀 Running Locally

```bash
# 1. From repository root, install dependencies:
pip install -r app/requirements.txt

# 2. Launch the Gradio web server:
python app/app.py

# 3. Specify custom checkpoint or port if desired:
python app/app.py --checkpoint outputs/dinov2_frozen/best_model.pt --port 7860
```
Open `http://localhost:7860` in your web browser.

---

### 🌐 Deploying to Hugging Face Spaces

1. Create a new Space on [Hugging Face](https://huggingface.co/new-space).
2. Choose **Gradio** as the Space SDK.
3. Push the repository files to the Space git remote:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   git push space main
   ```
4. The Space will automatically install dependencies from `requirements.txt` and launch `app/app.py`.
