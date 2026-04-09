# LeafGuard

LeafGuard is a computer vision project that classifies tomato leaf images into healthy or diseased categories using deep learning models. The project compares a baseline CNN model with a transfer learning approach based on MobileNetV2 and provides a working Streamlit application for image-based prediction.

## Project Goal

The goal of this project is to build an intelligent application that:
- accepts a tomato leaf image from the user
- predicts the disease class
- shows confidence scores
- compares baseline CNN and transfer learning performance

## Course Track

**Track 2: Computer Vision**

## Problem Definition

Tomato leaf diseases can reduce crop quality and productivity if they are not recognized early. This project aims to classify tomato leaf images into one of five categories using convolutional neural networks and transfer learning techniques.

## Selected Classes

- Tomato_Bacterial_spot
- Tomato_Early_blight
- Tomato_Late_blight
- Tomato_Leaf_Mold
- Tomato_healthy

## Dataset

This project uses a subset of the **PlantVillage** dataset, focusing only on tomato leaf classes.  
The selected subset contains 5 classes and is split into:
- 70% training
- 15% validation
- 15% test

## Models Used

### 1. Baseline CNN
A custom convolutional neural network was trained as the first reference model.

### 2. Transfer Learning Model
A MobileNetV2-based transfer learning model was trained using ImageNet pretrained weights.

## Results Summary

### Baseline CNN
- Test Accuracy: **0.9167**

### Final Model Selection

The **Baseline CNN** model was selected as the final model for the application. Although the Transfer Learning model showed a slightly higher overall accuracy, the Baseline CNN achieved significantly higher **recall** (0.95 vs 0.61) for critical disease classes like Early Blight. In agricultural diagnostics, high recall is prioritized to ensure that no diseases are missed.

## Evaluation

The project includes:
- accuracy
- precision
- recall
- F1-score
- confusion matrix
- training and validation accuracy/loss curves

## Application

A Streamlit app is included for interactive testing. The app is powered by the **Baseline CNN** model for maximum diagnostic reliability.
- upload a tomato leaf image
- receive a predicted class
- view confidence scores
- inspect per-class probabilities

## Project Structure

```text
leafguard/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── architecture.md
│   ├── project_overview.md
│   └── report_notes.md
├── models/
│   ├── checkpoints/
│   └── final/
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_baseline_cnn.ipynb
│   ├── 03_transfer_learning.ipynb
│   └── 04_gradcam_analysis.ipynb
├── reports/
│   └── figures/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── split_dataset.py
│   ├── train.py
│   ├── train_transfer.py
│   └── utils.py
├── tests/
│   ├── conftest.py
│   └── test_smoke.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt