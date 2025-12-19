# 🔬 Diabetic Retinopathy Classification System

## Multi-Model Deep Learning Pipeline with External Validation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29%2B-brightgreen.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

* [Overview](#overview)
* [Key Features](#key-features)
* [Performance Metrics](#performance-metrics)
* [Architecture](#architecture)
* [Installation](#installation)
* [Quick Start](#quick-start)
* [Usage](#usage)
* [Dataset](#dataset)
* [Results](#results)
* [Documentation](#documentation)
* [Citation](#citation)
* [License](#license)

---

## 🎯 Overview

A comprehensive deep learning system for automated **Diabetic Retinopathy (DR)** classification using a **multi-stage pipeline**:

1. **Stage 1:** U-Net Denoising Autoencoder for retinal image enhancement
2. **Stage 2:** Conditional GAN (cGAN) for synthetic data generation and class imbalance mitigation
3. **Stage 3:** Teacher–Student Knowledge Distillation (VGG16 → MobileNetV2)

**External Validation:** Evaluated on the **MESSIDOR-2** dataset (1,744 images), achieving **63.07% overall accuracy** with **95.1% recall for No_DR**, demonstrating strong screening capability and cross-dataset generalization.

---

## ✨ Key Features

### 🔥 Multi-Model Architecture

* **VGG16 Classifier (Teacher):** 63.07% accuracy on MESSIDOR-2
* **MobileNetV2 Student:** ~97% of teacher performance, **39× smaller** and **5× faster**
* **U-Net Denoising Autoencoder:** Improved retinal image quality (validation loss: 2.27)
* **Conditional GAN:** Synthetic image generation for minority DR classes (Severe & PDR)

### 📊 Interactive Web Interface

* **Two Streamlit Applications:**

  * **Basic App:** Single-image inference with Grad-CAM visualization
  * **Advanced App:** Batch processing, model comparison, CSV/HTML report generation

### 🔬 Comprehensive Validation

* **Internal Training:** 7,754 fundus images
* **External Validation:** MESSIDOR-2 (1,744 unseen images)
* **Cross-Dataset Robustness:** No major performance degradation

### 🎓 Research-Oriented Design

* Knowledge Distillation (Teacher → Student)
* Class imbalance handling (SMOTE + cGAN)
* Grad-CAM explainability
* Detailed per-class metrics and confusion matrices

---

## 📈 Performance Metrics

### MESSIDOR-2 External Validation

| Model                 | Accuracy   | F1-Score   | Cohen’s Kappa | Model Size | Speed |
| --------------------- | ---------- | ---------- | ------------- | ---------- | ----- |
| **VGG16 (Final)**     | **63.07%** | **0.4530** | **0.2976**    | 138 MB     | 1×    |
| Teacher               | 59.46%     | 0.3283     | 0.1786        | 138 MB     | 1×    |
| Student (MobileNetV2) | 61.41%     | 0.3123     | 0.1709        | 3.5 MB     | 5×    |

### Per-Class Performance (VGG16)

| Class                | Precision | Recall    | F1-Score  | Support |
| -------------------- | --------- | --------- | --------- | ------- |
| **No_DR**            | **74.3%** | **95.1%** | **83.4%** | 1,017   |
| Mild                 | 8.9%      | 8.5%      | 8.7%      | 270     |
| Moderate             | 53.8%     | 20.2%     | 29.4%     | 347     |
| Severe               | 73.3%     | 29.3%     | 41.9%     | 75      |
| **Proliferative_DR** | **81.8%** | **51.4%** | **63.2%** | 35      |

---

## 🏗️ Architecture

### Multi-Stage Pipeline

```
Input Fundus Image
        ↓
U-Net Denoising Autoencoder
        ↓
Conditional GAN (Data Augmentation)
        ↓
VGG16 Teacher Classifier
        ↓
MobileNetV2 Student (Knowledge Distillation)
```

---

## 🚀 Installation

### Prerequisites

* Python ≥ 3.8
* pip
* Minimum 8 GB RAM
* ~10 GB disk space

### Setup

```bash
git clone https://github.com/AIStrikerX/Multi-Model-Deep-Learning-for-Diabetic-Retinopathy-Classification-with-External-Validation.git
cd Multi-Model-Deep-Learning-for-Diabetic-Retinopathy-Classification-with-External-Validation
pip install -r requirements_streamlit.txt
```

---

## 🎮 Quick Start

```bash
streamlit run app_dr_classification.py
```

Access the application at: **[http://localhost:8501](http://localhost:8501)**

---

## 📊 Dataset

### Training Data (7,754 Images)

* **Holy Family Hospital Dataset** – clinical retinal images
* **Public Colored DR Dataset** – labeled fundus images

### External Validation Dataset

* **MESSIDOR-2** (1,744 images, fully independent)

Classes:

* No_DR
* Mild
* Moderate
* Severe
* Proliferative_DR

---

## 📚 Documentation

All documentation is available in the `Documentation/` directory:

* START_HERE.md
* MESSIDOR2_VALIDATION_COMPLETE.md
* STREAMLIT_INTEGRATION_GUIDE.md
* QUICKSTART.md

---

## 🎓 Citation

If you use this work, please cite:

```bibtex
@article{dr_multimodel_2025,
  title={Multi-Model Deep Learning Pipeline for Diabetic Retinopathy Classification with External Validation},
  author={Striker, A.},
  institution={National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad},
  year={2025}
}
```

---

## 📝 License

This project is licensed under the **MIT License**.

---

## ⚠️ Disclaimer

This project is a **research prototype only**:

* ❌ Not FDA/CE approved
* ❌ Not intended for clinical diagnosis
* ✅ For academic and research use only

---

## 📞 Contact

**Author:** A. Striker
**Email:** [octablood@gmail.com](mailto:octablood@gmail.com)
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad
**GitHub:** [https://github.com/AIStrikerX](https://github.com/AIStrikerX)
**Project Repository:** [https://github.com/AIStrikerX/Multi-Model-Deep-Learning-for-Diabetic-Retinopathy-Classification-with-External-Validation](https://github.com/AIStrikerX/Multi-Model-Deep-Learning-for-Diabetic-Retinopathy-Classification-with-External-Validation)

---

<div align="center">
<strong>Made with ❤️ for advancing automated diabetic retinopathy screening</strong><br>
<sub>95.1% No_DR Recall | 63.07% External Validation Accuracy | 39× Model Compression</sub>
</div>
