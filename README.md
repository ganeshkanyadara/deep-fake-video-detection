# Deepfake Video Forensic Platform 🕵️‍♂️🎥

**A Production-Ready Temporal Deepfake Forensic Platform**

This project is a comprehensive, end-to-end deepfake video forensic analysis platform built on a vulnerability-aware **TimeSformer** (TimeViT) backbone. It bridges the gap between research-grade spatial-temporal models and real-world deployment by providing a robust temporal inference pipeline, deep explainability, and an interactive web dashboard.

---

## 🌟 Key Features & Capabilities

- **10-Stage Temporal Inference Pipeline**: Instead of analyzing isolated clips, the platform scans the entire video using overlapping stride-1 sliding windows, applies 1D Gaussian temporal smoothing ($\sigma = 2.0$), and utilizes adaptive peak detection to pinpoint manipulated video segments.
- **Gradient × Attention Explainability**: Implements a 12-layer relevance propagation rollout (based on Chefer et al.) to generate highly accurate $14 \times 14$ spatial attribution heatmaps, highlighting exactly *where* the manipulation occurred.
- **Anatomical Facial Region Breakdown**: Decomposes attribution maps into 8 distinct facial regions (Left Eye, Right Eye, Nose, Mouth, Left Cheek, Right Cheek, Forehead, Chin) using the MediaPipe 478-landmark Face Mesh.
- **Multi-Scale Face Inference**: Utilizes dual-scale MTCNN detection ($1.3\times$ and $1.5\times$ enlargement) to maintain robustness across various compressions, face sizes, and blending boundaries.
- **Production-Ready FastAPI Backend**: Asynchronous job handling, background thread analysis, Server-Sent Events (SSE) streaming for real-time progress, and automatic TTL job cleanup (30-minute retention).
- **Interactive Forensic Dashboard**: A professional glassmorphic UI featuring SVG verdict rings, real-time progress bars, temporal timelines, and drill-down clip-level heatmap grids.

---

## 🏗 Core Architecture & Methodology

### 1. The TimeViT Backbone
The platform leverages a **123.6M-parameter Vision Transformer (ViT-Base/16)** featuring **Divided Space-Time Attention**. By separating temporal attention (motion dynamics) from spatial attention (intra-frame artifacts), it dramatically reduces computational complexity while capturing both spatial anomalies and temporal inconsistencies.

### 2. Three-Head Multi-Task Formulation
The network directs attention towards artifact-prone regions using three specialized output heads:
1. **Classification Head**: Provides a binary FAKE/REAL clip-level decision.
2. **Spatial Heatmap Head**: Generates a $14\times14$ per-frame vulnerability map.
3. **Temporal Localization Head**: Predicts frame-wise manipulation probabilities across a 4-frame input clip.

### 3. Video-Level Temporal Inference
1. **Frame Sampling**: Uniform frame sampling at 10 FPS.
2. **Sliding Windows**: Overlapping 4-frame clips generated with a stride of 1.
3. **Multi-Scale Inference**: Face detection at $1.3\times$ and $1.5\times$ scales. Best scale selected per clip.
4. **Aggregation**: Ensemble-averaged per-frame scores across overlapping clips.
5. **Smoothing**: 1D Gaussian smoothing to filter high-frequency noise.
6. **Peak Detection**: Adaptive peak detection with simultaneous constraints (height $\ge 0.6$, prominence $\ge 0.05$, inter-peak distance $\ge 5$ frames).
7. **Segment Construction & Scoring**: Boundary expansion and robust video scoring using top-$K$ mean and 90th-percentile aggregation.

### 4. Facial Region Attribution Metrics
For semantic interpretability, the Grad $\times$ Attention heatmaps are mapped to 8 facial regions, computing three complementary metrics per region:
- **Attribution Percentage**: Fraction of total fake evidence in the region.
- **Attribution Density**: Ratio of mean regional attribution to global mean (detects over-focused regions).
- **Area Percentage**: Fraction of the face area covered by the region.

---

## 📂 Project Structure

```text
btech-project/
├── app.py                      # FastAPI web server, SSE streams & pipeline orchestrator
├── inference.py                # TimeViT model architecture & core inference functions
├── explainability.py           # Gradient × Attention 12-layer rollout implementation
├── fakest_frame_finder.py      # Full-video Fakest Frame scanner module
├── temporal_inference.py       # 10-stage temporal inference pipeline
├── facial_region_breakdown.py  # MediaPipe facial region attribution analysis
├── face_landmarker.task        # MediaPipe face landmark model weights
├── requirements.txt            # Python dependencies
├── static/                     # Frontend UI (index.html, styles, JS)
├── pretrainedmodel/            # Model weights directory (C0 and C23)
├── uploads/                    # Temporary video uploads (Auto-cleaned)
└── results/                    # Analysis results & generated heatmaps (Auto-cleaned)
```

---

## ⚙️ Setup & Installation

### Hardware Requirements
Due to the computationally intensive nature of the TimeViT backbone and the sliding-window temporal inference, an **NVIDIA GPU with CUDA support** is strictly recommended. 
- **Minimum**: NVIDIA GPU with at least 8GB VRAM (e.g., RTX 3060, RTX 2070).
- **Recommended**: NVIDIA GPU with 12GB+ VRAM (e.g., RTX 3080, RTX 4090, or professional A-series/RTX GPUs) for full-video temporal analysis without memory bottlenecks.
*(Note: CPU inference is supported as a fallback but will result in substantially slower processing times).*

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Deepfake-Forensic-Platform.git
cd Deepfake-Forensic-Platform
```

### 2. Install Dependencies
It is highly recommended to use a Python virtual environment (Python 3.8+).

**For Linux and macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**For Windows (Command Prompt / PowerShell):**
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download Pre-trained Weights
The system uses two pre-trained model variants:
- **Model C0**: Trained on lossless videos (suitable for high-quality footage).
- **Model C23**: Trained on compressed videos (suitable for social media and real-world compression).

Create a folder named `pretrainedmodel` in the root of the project directory. Download the model weights from the link below and place the `.pth` files inside this folder:

[https://www.dropbox.com/scl/fo/elk2szqf0du4l6zm5job9/AAdVmNH--6ywHBZGNQJlR5o?rlkey=j8xesf2fu4ahxdw99w5ndrkb2&st=fe6drzpx&dl=0]

---

## 🚀 Usage Guide

### Starting the Server
Run the FastAPI application. The server will load the PyTorch models onto the available device (CUDA/CPU) and optimize threads.

```bash
python3 app.py
```

Open your browser and navigate to:
```
http://localhost:8000
```

### Dashboard Analysis Modes
1. **Quick Analysis**: Upload a video and get an immediate FAKE/REAL verdict along with baseline spatial heatmaps for a sampled clip.
2. **Fakest Frame Finder**: Scans the entire video uniformly and localizes the single most manipulated frame with high precision, complete with heatmap overlays.
3. **Temporal Analysis**: Runs the full sliding-window pipeline, mapping confidence scores over time on an interactive chart, isolating the most suspicious segments, and providing per-segment drill-down analytics.

### API Endpoints
- `POST /api/analyze`: Quick clip-level analysis.
- `POST /api/analyze-fakest`: Full video fakest frame scan.
- `POST /api/analyze-temporal`: Complete temporal pipeline analysis.


---

## 🧠 Limitations & Future Work
- **High Computational Cost**: Transformer-based video processing and overlapping clip inference are computationally expensive. A full-video scan may take ~40-60 seconds on a GPU.
- **Single Face Handling**: Currently optimized for single-face dominant videos. Multi-person scenes require identity association tracking.
- **Future Work**: Integration of multi-face tracking, real-time streaming inference, and federated learning optimizations.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments & References
- **TimeSformer Backbone**: Inspired by "Is Space-Time Attention All You Need for Video Understanding?" (Bertasius et al., 2021).
- **Explainability**: Implementation of the Gradient $\times$ Attention rollout is based on Transformer Interpretability by [Chefer et al. (CVPR 2021)](https://github.com/hila-chefer/Transformer-Explainability).
- **Face Detection**: Powered by [facenet-pytorch (MTCNN)](https://github.com/timesler/facenet-pytorch).
- **Facial Landmarking**: Powered by [Google MediaPipe](https://developers.google.com/mediapipe).
