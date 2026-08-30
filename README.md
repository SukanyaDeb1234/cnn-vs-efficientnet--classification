# Comparative Waste Image Classification using CNN and EfficientNet

A deep learning project for **multi-class waste image classification**, comparing a custom Convolutional Neural Network (CNN) with a pretrained **EfficientNetB0** model. The project focuses on understanding how a conventional CNN compares with a transfer-learning-based architecture when trained on the same waste image classification task.

## Overview

Automated waste classification can help organize different categories of waste and support intelligent waste-management systems.

In this project, two deep learning approaches are evaluated:

* **Custom CNN** – a conventional convolutional neural network used as the baseline model.
* **EfficientNetB0** – a pretrained ImageNet model adapted to the waste classification task using transfer learning and fine-tuning.

Both models are evaluated within a consistent classification framework using the same dataset and class structure.

## Waste Categories

The classification pipeline supports the following categories:

* Cardboard
* Glass
* Metal
* Paper
* Plastic
* Trash

## Project Workflow

```text
Waste Image Dataset
        │
        ▼
Data Loading & Class Detection
        │
        ▼
Image Preprocessing
        │
        ├── Resize to 224 × 224
        └── Dataset Preparation
        │
        ▼
Data Augmentation
        │
        ├── Horizontal Flip
        ├── Rotation
        ├── Zoom
        ├── Translation
        └── Contrast Adjustment
        │
        ▼
 ┌───────────────────────┐
 │                       │
 ▼                       ▼
Custom CNN          EfficientNetB0
(Baseline)          (Transfer Learning)
 │                       │
 │                       ▼
 │                  Fine-Tuning
 │                       │
 └───────────┬───────────┘
             ▼
     Model Evaluation
             │
             ├── Precision
             ├── Recall
             ├── F1-Score
             └── Confusion Matrix
             │
             ▼
      Comparative Analysis
```

## Key Features

### Data Preprocessing

Images are resized to **224 × 224 pixels** and converted into batches using TensorFlow's image dataset utilities.

The pipeline can automatically detect common dataset organizations, including datasets that are already divided into training, validation, and test folders.

### Data Augmentation

To improve generalization and reduce overfitting, the training pipeline applies:

* Random horizontal flipping
* Random rotation
* Random zoom
* Random translation
* Random contrast adjustment

### Class Imbalance Handling

Class frequencies are calculated from the training set and **class weights** are incorporated during training so that underrepresented categories have a greater contribution to the learning process.

### EfficientNet Transfer Learning

The EfficientNet implementation uses a pretrained **EfficientNetB0** backbone with ImageNet weights.

Initially, the backbone is frozen and a task-specific classification head is trained. The upper portion of the backbone is then unfrozen for **progressive fine-tuning** using a lower learning rate.

### Training Improvements

The training pipeline incorporates several techniques:

* Transfer learning
* Progressive fine-tuning
* Class-weighted learning
* Label smoothing
* Dropout regularization
* L2 regularization
* Learning-rate scheduling
* Early stopping
* Best-model checkpointing
* Mixed-precision training where supported

### Evaluation

Model performance is examined using:

* Precision
* Recall
* F1-score
* Confusion matrix
* Class-wise performance analysis

Test-Time Augmentation (TTA) is also used during evaluation by generating predictions from multiple augmented versions of the input and averaging the resulting probabilities.

## Model Comparison

The main objective of this project is to compare a conventional CNN baseline with a modern transfer-learning architecture.

| Aspect             | Custom CNN             | EfficientNetB0         |
| ------------------ | ---------------------- | ---------------------- |
| Architecture       | Conventional CNN       | EfficientNet           |
| Pretrained weights | No                     | ImageNet               |
| Transfer learning  | No                     | Yes                    |
| Fine-tuning        | —                      | Yes                    |
| Data augmentation  | Yes                    | Yes                    |
| Class weighting    | Yes                    | Yes                    |
| Label smoothing    | —                      | Yes                    |
| Evaluation         | Classification metrics | Classification metrics |

The comparison helps analyze the differences between a model trained from scratch and a pretrained architecture designed for efficient image recognition.

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* scikit-learn
* EfficientNetB0
* Jupyter Notebook / Kaggle

## Dataset Structure

The code supports either a pre-split dataset:

```text
dataset/
├── train/
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
│
├── val/
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
│
└── test/
    ├── cardboard/
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── trash/
```

It can also work with a single class-organized directory, where a validation split is created automatically.

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/waste-image-classification.git
cd waste-image-classification
```

Install the required libraries:

```bash
pip install tensorflow numpy scikit-learn
```

## Usage

1. Place the dataset in the configured dataset directory.
2. Update the dataset path in the notebook/script.
3. Run the preprocessing and dataset preparation cells.
4. Train the CNN baseline.
5. Train the EfficientNetB0 model.
6. Evaluate both models using the generated classification reports and confusion matrices.
7. Compare class-wise performance between the two architectures.

## Model Output

The trained EfficientNet model is saved in Keras format:

```text
checkpoints/
└── trash_classifier_final.keras
```

Intermediate best-performing checkpoints are also stored during the warm-up and fine-tuning stages.

## Research Objective

The central objective of the project is to investigate:

> **How does a pretrained EfficientNet architecture compare with a conventional CNN for multi-class waste image classification?**

The comparison considers not only overall model performance, but also **class-level behavior and the trade-offs associated with transfer learning and fine-tuning**.

## Future Improvements

Possible extensions include:

* Hyperparameter optimization
* Additional pretrained architectures such as ResNet
* Explainability using Grad-CAM
* Deployment as a web-based classification application
* Lightweight model optimization for edge deployment
* More extensive testing on unseen waste images

## Author

**Sukanya Deb**

This project was developed as part of a deep learning study focused on image classification, transfer learning, and comparative model evaluation.
