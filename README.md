# Face Image Dataset Preparation and Training Pipeline

## Overview

This project provides a pipeline for collecting, preprocessing, and training a face recognition model from webcam images. It includes scripts to:

- Record face images from a live webcam.
- Organize and split the dataset into training, validation, and test sets with proper class folders.
- Train a convolutional neural network (CNN) model on the prepared dataset.

---

## Input Specification

- **Source:** Live webcam video stream capturing multiple faces.
- **Raw Data Format:**  
  Images saved as JPEG files (.jpg) organized per subject in folders under `face_dataset/all_images/subject_xx/`.
- **Image Properties:**  
  - Resolution: typically 224×224 pixels (cropped and aligned faces).  
  - Color space: RGB.

---

## Output Specification

- **Dataset Splits:**  
  Images automatically split into `train/`, `val/`, and `test/` folders inside `face_dataset/`, preserving class folders (one per subject).

- **Trained Model:**  
  A CNN model saved as `face_model.keras` after training, ready for face recognition tasks.

- **Metadata (optional):**  
  During preprocessing, metadata such as bounding boxes, landmarks, and quality scores can be stored for future use (if implemented).

---

## Folder Structure

Before splitting, organize your raw images as follows:

```
face_dataset/
└── all_images/
    ├── subject_01/
    │   ├── img1.jpg
    │   ├── img2.jpg
    ├── subject_02/
        ├── img3.jpg
        ├── img4.jpg
```

After running the dataset splitting script, the folder structure will be:

```
face_dataset/
├── train/
│   ├── subject_01/
│   ├── subject_02/
├── val/
│   ├── subject_01/
│   ├── subject_02/
├── test/
    ├── subject_01/
    ├── subject_02/
```

---

## Scripts

### 1. `face_record.py`

- Captures face images from a webcam.
- Saves images into a designated folder (e.g., `face_dataset/all_images/subject_xx`).
- Ensures images are organized per subject for classification.

### 2. `data_preparation.py`

- Splits the raw dataset (`all_images`) into `train`, `val`, and `test` folders.
- Preserves class subfolders (subjects) in each split.
- Usage: Run this script after collecting all raw images.

### 3. `train_model.py`

- Defines and trains a CNN model for face recognition.
- Uses Keras `ImageDataGenerator` with augmentation.
- Reads images from the structured `train` and `val` folders.
- Saves the best model checkpoint.

---

## How to Use

1. **Collect images:**

   Use `face_record.py` to capture and save images per subject inside `face_dataset/all_images/subject_xx/`.

2. **Prepare dataset:**

   Run `data_preparation.py` to split the dataset into training, validation, and test sets with proper folder structure.

   ```bash
   python data_preparation.py
   ```

3. **Train model:**

   Run `train_model.py` to train the CNN model on the prepared dataset.

   ```bash
   python train_model.py
   ```

---

## Notes

- Ensure all dependencies are installed, e.g., TensorFlow, scikit-learn.
- The dataset splitting ratios can be adjusted inside `data_preparation.py`.
- The model architecture and training parameters can be customized in `train_model.py`.
- This pipeline assumes a classification task where each subject is a separate class.

---


