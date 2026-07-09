# 🔥 Forest Fire Detection using ConvNeXt V2 Tiny

> A deep learning-based wildfire image classification system using ConvNeXt V2 Tiny, transfer learning, fine-tuning, threshold optimization, and Test-Time Augmentation (TTA).

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![ConvNeXtV2](https://img.shields.io/badge/ConvNeXtV2-Tiny-green)
![timm](https://img.shields.io/badge/timm-Pretrained_Models-orange)
![Master](https://img.shields.io/badge/Master-MIV-lightgrey)

---

# 📖 Overview

This project presents an end-to-end **deep learning pipeline** for **wildfire image classification** using the **ConvNeXt V2 Tiny** architecture. The objective is to automatically determine whether an input image contains **fire** or **no fire**.

The model leverages **transfer learning** from ImageNet and is further optimized through **fine-tuning**, **threshold optimization**, and **Test-Time Augmentation (TTA)** to achieve robust performance on unseen wildfire images.

This project was developed as part of the **Master's Program in Image Processing & Artificial Intelligence (MIV)** at **USTHB**.

---

# ✨ Features

- 🔥 Binary wildfire image classification
- 🧠 ConvNeXt V2 Tiny pretrained on ImageNet
- 🔄 Transfer Learning
- 🎯 Fine-Tuning
- 🖼️ Advanced data augmentation
- 📈 Training and validation visualization
- 📊 Accuracy, Precision, Recall and F1-score evaluation
- 📉 Confusion Matrix generation
- ✅ Threshold optimization
- 🚀 Test-Time Augmentation (TTA)
- 💾 Automatic best model saving

---

# 📑 Project Report

## Project Objective

Wildfires represent one of the most destructive natural disasters, causing severe environmental, economic, and human losses every year. Early detection is essential for limiting their impact and enabling rapid emergency response.

The goal of this project is to design an intelligent computer vision system capable of automatically detecting the presence of wildfire from images using modern deep learning techniques.

The problem is formulated as a **binary image classification task**, where each image belongs to one of two categories:

- 🔥 Fire
- 🌲 No Fire

The resulting model can be integrated into surveillance cameras, drones, autonomous monitoring systems, or satellite image analysis pipelines.

---

# 🧠 Why ConvNeXt V2 Tiny?

Choosing an appropriate neural network architecture is one of the most important aspects of any deep learning project.

For this work, **ConvNeXt V2 Tiny** was selected because it combines the strengths of classical Convolutional Neural Networks with several improvements inspired by Vision Transformers.

Compared with traditional CNN architectures such as **AlexNet**, **VGG**, or **ResNet**, ConvNeXt V2 offers:

- Higher classification accuracy
- Better feature extraction capability
- Improved optimization during training
- Excellent generalization performance
- Lower computational complexity compared to larger models

The **Tiny** version was specifically chosen because it provides an excellent balance between accuracy, inference speed, and GPU memory consumption.

Although larger ConvNeXt models may achieve slightly better accuracy, they require significantly more computational resources.

ConvNeXt V2 Tiny is therefore well suited for:

- Research projects
- Medium-sized datasets
- GPU-limited environments
- Real-time applications

---

# 🔬 Why Transfer Learning?

Training a deep neural network from scratch requires millions of labeled images and extensive computational resources.

Instead, this project uses **Transfer Learning**.

The ConvNeXt V2 Tiny model is initialized with weights pretrained on the **ImageNet** dataset, allowing the network to reuse previously learned visual representations such as:

- Edges
- Corners
- Shapes
- Textures
- Object parts
- High-level semantic features

Only the final classification layers are adapted to the wildfire detection task.

Transfer Learning offers several important advantages:

- Faster convergence
- Less training time
- Higher accuracy
- Better generalization
- Reduced overfitting

---

# ⚙️ Training Strategy

The model is trained in two stages.

## Stage 1 — Feature Extraction

The pretrained ConvNeXt backbone is frozen.

Only the new classification head is trained.

This allows the classifier to learn the wildfire categories while preserving the pretrained visual features.

---

## Stage 2 — Fine-Tuning

The backbone is gradually unfrozen and trained using a smaller learning rate.

Fine-tuning enables the network to specialize its learned representations for wildfire imagery while retaining the knowledge acquired from ImageNet.

---

# 📊 Evaluation Strategy

The trained model is evaluated using multiple complementary metrics.

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Threshold Optimization
- Test-Time Augmentation (TTA)

Instead of relying solely on accuracy, these metrics provide a comprehensive assessment of the model's performance.

Threshold optimization identifies the probability threshold that maximizes classification quality, while Test-Time Augmentation improves prediction robustness by averaging multiple augmented predictions.

---

# 🏗️ Pipeline

## 1️⃣ Dataset Preparation

- Load wildfire image dataset
- Assign class labels
- Split into training and validation sets
- Verify dataset consistency

---

## 2️⃣ Data Augmentation

Several augmentation techniques are applied during training:

- Random Horizontal Flip
- Random Rotation
- Random Crop
- Color Jitter
- Image Normalization

These augmentations improve model generalization and reduce overfitting.

---

## 3️⃣ Model Construction

The project uses the pretrained

```python
ConvNeXt V2 Tiny
```

architecture available in the **timm** library.

The original ImageNet classification head is replaced by a custom binary classifier.

---

## 4️⃣ Model Training

The network is trained using transfer learning followed by full fine-tuning.

Training includes:

- Loss computation
- Backpropagation
- Optimizer updates
- Learning rate scheduling
- Validation after each epoch

The best-performing model is automatically saved.

---

## 5️⃣ Model Evaluation

Performance metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Training history is visualized using:

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy

---

## 6️⃣ Test-Time Augmentation

During inference, several augmented versions of each image are generated.

Predictions are averaged to produce a more stable and reliable final prediction.

---

# 📂 Project Structure

```text
Forest-Fire-Detection-Using-ConvNeXtV2-Tiny/

│
├── convnext_v2_tiny_results.ipynb
│
├── models/
│   └── best_model.pth
│
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── evaluation_metrics.txt
│   └── predictions.csv
│
├── Training/
├── Testing/
│
└── README.md
```

---

# ▶️ Running the Project

Install the required packages

```bash
pip install torch torchvision timm matplotlib scikit-learn pandas pillow
```

Launch Jupyter Notebook

```bash
jupyter notebook convnext_v2_tiny_results.ipynb
```

or open the notebook in Google Colab.

---

# ✅ Strengths

- State-of-the-art ConvNeXt V2 architecture
- Efficient transfer learning
- Robust fine-tuning strategy
- Advanced data augmentation
- Test-Time Augmentation
- Threshold optimization
- Comprehensive evaluation metrics
- Automatic checkpoint saving

---

# ⚠️ Limitations

- Binary classification only
- Performance depends on dataset quality
- Requires GPU for efficient training
- Difficult smoke conditions may reduce accuracy

---

# 🚀 Future Improvements

- Multi-class wildfire severity classification
- Real-time wildfire video detection
- YOLO-based fire localization
- Semantic segmentation
- Edge-device deployment
- ONNX and TensorRT optimization
- Grad-CAM visualization
- Integration with UAV and satellite imagery

---

# 🛠️ Technologies Used

- Python
- PyTorch
- timm
- ConvNeXt V2 Tiny
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Google Colab

---

# 📚 References

- Liu et al. — A ConvNet for the 2020s (ConvNeXt)
- ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders
- PyTorch Documentation
- timm Documentation
- ImageNet Dataset
- Scikit-learn Documentation

---

# 👨‍💻 Author

**Chakib Kedjour**

Master's Student in Image Processing & Artificial Intelligence (MIV)

USTHB — Algeria
