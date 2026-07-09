---

# 📑 Project Report

## Project Objective

The objective of this project is to develop an intelligent image classification system capable of automatically detecting the presence of wildfire in photographs. Early wildfire detection is essential for reducing environmental damage, protecting human lives, and enabling rapid emergency response.

Rather than relying on handcrafted image processing techniques, this project leverages **Deep Learning** to automatically learn discriminative visual features directly from large collections of labeled images.

The task is formulated as a **binary image classification problem**, where each input image is assigned to one of two classes:

- 🔥 Fire
- 🌲 No Fire

The final system can be integrated into surveillance cameras, drones, monitoring stations, or satellite image analysis pipelines.

---

# 🧠 Why ConvNeXt V2 Tiny?

Selecting an appropriate neural network architecture is one of the most important design decisions in any deep learning project.

For this work, **ConvNeXt V2 Tiny** was chosen because it combines the efficiency of traditional Convolutional Neural Networks (CNNs) with many architectural improvements inspired by Vision Transformers.

Compared with older CNNs such as ResNet or VGG, ConvNeXt V2 provides:

- Higher image classification accuracy
- Better feature representation
- Improved training stability
- Strong generalization to unseen data
- Efficient computation despite its high performance

The **Tiny** variant was selected because it offers an excellent trade-off between computational cost and predictive accuracy. It is significantly lighter than larger ConvNeXt models while still achieving state-of-the-art performance on many computer vision benchmarks.

This makes it particularly suitable for university research projects and deployment on GPUs with limited memory.

---

# 🔬 Why Transfer Learning?

Training a modern deep neural network entirely from scratch requires millions of labeled images and extensive computational resources.

Instead, this project employs **Transfer Learning**, where the ConvNeXt V2 Tiny model is initialized with weights pretrained on the **ImageNet** dataset.

These pretrained weights already contain rich representations of:

- Edges
- Textures
- Shapes
- Object parts
- High-level semantic patterns

Only the final classification layers are adapted to the wildfire detection task through fine-tuning.

This approach offers several advantages:

- Faster convergence
- Reduced training time
- Better performance with relatively small datasets
- Lower risk of overfitting
- Improved generalization on unseen images

---

# ⚙️ Training Strategy

The model was trained using a two-stage fine-tuning strategy.

### Stage 1 — Feature Extraction

Initially, the pretrained ConvNeXt backbone was frozen, and only the newly added classification head was trained.

This allows the classifier to learn the wildfire categories without altering the pretrained visual representations.

### Stage 2 — Fine-Tuning

After the classifier stabilized, the backbone layers were gradually unfrozen and trained using a smaller learning rate.

Fine-tuning enables the network to adapt its learned visual features specifically to wildfire imagery while preserving the useful knowledge acquired from ImageNet.

---

# 📈 Evaluation Strategy

Model performance was evaluated using several complementary metrics rather than relying solely on accuracy.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Threshold Optimization
- Test-Time Augmentation (TTA)

Threshold optimization was performed to identify the probability threshold that maximizes classification performance, while Test-Time Augmentation improves robustness by averaging predictions from multiple augmented versions of the same image.

---

# 🎯 Conclusion

The proposed system demonstrates that transfer learning with **ConvNeXt V2 Tiny** provides an effective solution for wildfire image classification.

By combining a modern convolutional architecture, pretrained ImageNet weights, fine-tuning, and robust evaluation techniques, the model achieves high classification performance while remaining computationally efficient.

The resulting pipeline can serve as a strong foundation for future work, including real-time wildfire monitoring, drone-based detection systems, satellite image analysis, and edge-device deployment.
