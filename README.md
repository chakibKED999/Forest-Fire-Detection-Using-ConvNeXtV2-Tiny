# 🔥 Forest Fire Detection using ConvNeXt V2 Tiny

> A deep learning image classification system for automatic forest fire detection using a fine-tuned ConvNeXt V2 Tiny model with transfer learning, threshold optimization, and Test-Time Augmentation (TTA).

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![ConvNeXtV2](https://img.shields.io/badge/ConvNeXtV2-Tiny-green)
![timm](https://img.shields.io/badge/timm-Pretrained_Models-orange)
![Master](https://img.shields.io/badge/Master-MIV-lightgrey)

---

# 📖 Overview

This project implements an end-to-end **Forest Fire Detection** system based on **ConvNeXt V2 Tiny**, a modern convolutional neural network architecture pretrained on ImageNet.

Using **transfer learning**, the model learns to classify aerial and ground images into two categories:

- 🔥 Fire
- 🌲 No Fire

The complete pipeline includes dataset preparation, data augmentation, model training, fine-tuning, evaluation, threshold optimization, Test-Time Augmentation (TTA), and model export.

The project was developed as part of the **Deep Learning / Computer Vision** coursework in the **Master's Program in Image Processing & Artificial Intelligence (MIV)** at **USTHB**.

---

# ✨ Features

- 🌲 Binary forest fire classification
- 🧠 ConvNeXt V2 Tiny pretrained on ImageNet
- 🔄 Transfer Learning
- 🎯 Fine-tuning of pretrained backbone
- 🖼️ Advanced data augmentation
- 📈 Training & validation monitoring
- 📊 Accuracy and loss visualization
- ✅ Threshold optimization
- 📉 Confusion Matrix generation
- 🔍 Precision, Recall and F1-score evaluation
- 🚀 Test-Time Augmentation (TTA)
- 💾 Automatic best model saving
- 📂 Batch prediction on unseen testing images

---

# 🧠 Methodology

The system follows a standard deep learning image classification workflow.

## Image Preprocessing

Before training, each image undergoes several preprocessing steps:

- Resize
- Normalization using ImageNet statistics
- Random horizontal flip
- Random rotation
- Random color augmentation
- Random crops

These transformations improve the model's robustness and generalization.

---

# 🏗️ Project Pipeline

## 1️⃣ Dataset Preparation

### Responsibilities

- Load images from the dataset
- Automatically assign labels
- Split data into training and validation sets
- Verify dataset integrity

Supported classes:

```
fire
nofire
```

---

## 2️⃣ Data Augmentation

To reduce overfitting, several augmentation techniques are applied during training:

- Random Horizontal Flip
- Random Rotation
- Random Crop
- Color Jitter
- Image Normalization

---

## 3️⃣ Model Construction

The project uses the pretrained

```python
ConvNeXt V2 Tiny
```

architecture provided by the **timm** library.

The original classification head is replaced by a custom binary classifier.

Transfer learning significantly reduces training time while improving accuracy.

---

## 4️⃣ Model Training

Training is performed in two stages.

### Phase 1

Train only the classifier head while freezing the pretrained backbone.

### Phase 2

Fine-tune the entire ConvNeXt V2 Tiny network using a lower learning rate.

This strategy allows the network to adapt to forest fire imagery while preserving pretrained visual features.

---

## 5️⃣ Model Evaluation

Several performance metrics are computed:

- Accuracy
- Precision
- Recall
- F1-score
- ROC Threshold Optimization
- Confusion Matrix

Training history is also visualized using:

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy

---

## 6️⃣ Test-Time Augmentation (TTA)

During inference, multiple augmented versions of the same image are evaluated.

The predictions are averaged to produce a more stable and reliable final prediction.

This improves robustness on challenging images.

---

## 7️⃣ Model Export

The best-performing model is automatically saved for future inference.

Typical saved files include:

```
best_model.pth
training_history.png
confusion_matrix.png
```

---

# 📂 Project Structure

```text
Forest-Fire-Detection/

│
├── convnext_v2_tiny_results.ipynb
│
├── models/
│   └── best_model.pth
│
├── results/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── predictions.csv
│   └── evaluation_metrics.txt
│
├── Testing/
├── Training/
│
└── README.md
```

---

# ▶️ Running the Project

Install the required dependencies

```bash
pip install torch torchvision timm matplotlib scikit-learn pandas pillow
```

Run the notebook

```bash
jupyter notebook convnext_v2_tiny_results.ipynb
```

or open it directly in **Google Colab**.

---

# 📊 Model Evaluation

The trained model is evaluated using multiple complementary metrics:

| Metric | Description |
|---------|-------------|
| Accuracy | Overall classification performance |
| Precision | Reliability of fire predictions |
| Recall | Ability to detect actual fire images |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Detailed class-wise performance |

Threshold optimization is also performed to maximize classification performance.

---

# ✅ Strengths

- Modern ConvNeXt V2 architecture
- Transfer Learning from ImageNet
- Two-stage fine-tuning strategy
- Robust data augmentation
- Threshold optimization for better predictions
- Test-Time Augmentation improves inference robustness
- Modular and reproducible training pipeline
- Automatic model checkpointing

---

# ⚠️ Limitations

- Binary classification only
- Performance depends on dataset diversity
- Requires GPU for efficient training
- Sensitive to severe smoke occlusion and poor image quality

---

# 🚀 Future Improvements

- Multi-class wildfire severity classification
- Real-time video fire detection
- Object detection using YOLO
- Semantic segmentation of fire regions
- Mobile deployment with ONNX or TensorRT
- Integration with UAV and satellite imagery
- Explainability using Grad-CAM

---

# 🛠️ Technologies Used

- Python
- PyTorch
- timm
- ConvNeXt V2 Tiny
- NumPy
- Pandas
- Matplotlib
- Pillow
- Scikit-learn
- Google Colab

---

# 📚 References

- Liu et al. — *A ConvNet for the 2020s (ConvNeXt)*
- ConvNeXt V2: *Co-designing and Scaling ConvNets with Masked Autoencoders*
- PyTorch Documentation
- timm Model Library
- ImageNet Dataset
- Scikit-learn Documentation

---

# 👨‍💻 Author

**Chakib Kedjour**

Master's Student in Image Processing & Artificial Intelligence (MIV)

USTHB — Algeria
