# 🚥 German Traffic Sign Recognition Benchmark (GTSRB)
An end-to-end Deep Learning and Data Preparation project building a robust 43-class traffic sign classifier. This project covers data quality auditing, track-aware validation splitting, multi-model benchmarking (Baseline MLP vs. Custom CNN vs. MobileNetV2 Transfer Learning), Explainable AI (Grad-CAM), environmental robustness stress-testing, and real-world out-of-distribution inference.
## 📦 Technologies
- `Python`
- `TensorFlow 2.21.0`
- `KaggleHub`
- `Pandas`
- `NumPy`
- `Scikit-Learn`
- `Matplotlib`
- `Pillow (PIL)`
- `Grad-CAM (OpenCV)`
- `Protobuf`
## 🦄 Features
Here's what you can do with this project pipeline:
- **Automated Data Quality Audit:** Programmatically validates missing values, duplicate entries, image file corruption, and verifies bounding-box spatial integrity ($X_2 > X_1$, $Y_2 > Y_1$, no negative coordinates).
- **Track-Aware Cross-Validation:** Implements group-aware splitting based on video sequence tracks to eliminate data leakage between training and validation sets.
- **Multi-Model Benchmark Pipeline:** Trains and compares three neural network architectures (Baseline MLP, Custom Deep CNN, and MobileNetV2 Transfer Learning).
- **Explainable AI (Grad-CAM & Feature Maps):** Visualizes convolutional filter activations and feature focus maps to verify model reasoning.
- **Stress-Test Robustness Auditing:** Tests model performance degradation under simulated physical conditions (low light, extreme glare, motion blur, rotation, and Gaussian noise).
- **Out-of-Distribution Inference:** Validates real-world deployment readiness by classifying unseen traffic sign images fetched directly from external web sources.
## 📌 Benchmark Performance Summary
Key results evaluated on the held-out GTSRB test set:
- **Custom Deep CNN (Best Model):** **98.30% Test Accuracy** | **0.9672 Macro-F1** | **0.9827 Weighted-F1**
- **Baseline MLP:** **84.32% Test Accuracy** | **0.7812 Macro-F1** | **0.8403 Weighted-F1**
- **MobileNetV2 (Transfer Learning):** **75.80% Test Accuracy** | **0.6777 Macro-F1** | **0.7527 Weighted-F1**
## 👥 Team & Contribution Breakdown
This project was developed as a team of 4. Tasks were divided across key stages of the data science and deep learning pipeline:
1. Le, Thi Thuc Trang and I : Data Description and Preperation
2. Hamal, Subash, Kumar, Ajay and I : Models (3 models)
3. Hamal, Subash, Kumar, Ajay : Which models worked and how well did they work
4. I : Computational results and Outlook

---
## 👨‍🍳 The Process
* **Data Ingestion & Audit:** Ingested the GTSRB dataset (43 classes) via KaggleHub, verified zero missing/corrupted values, and confirmed valid bounding boxes.
* **Smart Data Splitting:** Implemented track-aware splitting to prevent consecutive video frames from leaking into the validation set.
* **Preprocessing & Augmentation:** Standardized images to $32 \times 32$ resolution, normalized pixels to $[0, 1]$, and applied a real-time augmentation pipeline (rotation, zoom, brightness).
* **Model Benchmarking:** Built and tested three architectures: a baseline MLP, a custom 3-block CNN, and a fine-tuned MobileNetV2 (transfer learning).
* **Evaluation & Explainability:** Used Grad-CAM heatmaps to confirm focus on sign pictograms, stress-tested under 5 adverse driving conditions, and validated on unseen real-world images.
---
## 📚 What I Learned
During this project, I strengthened key skills in deep learning, computer vision, data auditing, and explainable AI:
### 🧠 Track-Aware Data Splitting:
- **Data Leakage Prevention:** Learned that standard random splitting leaks sequential video frames into validation, inflating accuracy metrics artificially. Group-aware track splitting guarantees unbiased validation.
### 📐 Spatial Convolutions vs. Flattened MLPs:
- **Receptive Field Topology:** Observed how flattened MLPs destroy 2D spatial relationships (84.32% test accuracy), whereas 2D convolutions preserve hierarchical spatial patterns, boosting accuracy to 98.30%.
### 🔄 Transfer Learning Constraints:
- **Spatial Resolution Bottleneck:** Discovered that deep backbones like MobileNetV2 (optimized for $224 \times 224$ images) suffer performance drops (75.80% accuracy) on small $32 \times 32$ crops due to aggressive early downsampling.
### 🛡️ Environmental Robustness Stress-Testing:
- **Graceful Performance Degradation:** Audited model stability across adverse physical conditions (Low-light: 97.5%, Motion Blur: 97.5%, Tilt/Rotation: 94.0%, Noise: 74.5%) for safety-critical readiness.
### 🔍 Explainable AI (Grad-CAM) & Confidence Calibration:
- **Visual Attention Verification:** Used Grad-CAM heatmaps to confirm the network focuses on sign symbols rather than background artifacts.
- **Uncertainty Calibration:** Verified that the model demonstrates high average confidence when correct (99.4%) and low confidence when wrong (63.5%).
---
## 📈 Overall Growth:
This project enhanced my capabilities as a Data Analyst and ML Engineer in building end-to-end computer vision pipelines. From rigorous raw data validation and leakage-free splitting to multi-architecture benchmarking and explainability auditing, I developed a production-oriented approach to building reliable AI systems.
## 💭 How can it be improved?
- Implement Class-Weighted Loss or Focal Loss to improve recall on underrepresented traffic sign classes.
- Integrate a Spatial Transformer Network (STN) to automatically rectify geometrically skewed signs before classification.
- Upsample input image dimensions to $128 \times 128$ to unlock the full feature-extraction potential of pre-trained backbones like MobileNetV2 or EfficientNet.
- Export the optimized model to ONNX / TensorRT formats for real-time edge deployment on automotive hardware (e.g., NVIDIA Jetson).
## 🚦 Running the Project
To run the project in your local environment, follow these steps:
1. Clone the repository to your local machine.
2. Install required dependencies:
   ```bash
   pip install kagglehub "tensorflow==2.21.0" scikit-learn "protobuf>=6.31.1" pandas numpy matplotlib pillow opencv-python
   ```
3. Open Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
4. Open and execute `Data_Preparation_Mod-4_FIXED_v3(without Weight class).ipynb` sequentially.
