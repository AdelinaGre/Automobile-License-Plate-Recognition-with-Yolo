# 🚗 Automatic License Plate Detection System using YOLOv8

A complete, end-to-end Machine Learning pipeline for training and deploying a state-of-the-art object detection model. This project automates the entire workflow—from fetching raw data to deploying a fine-tuned **YOLOv8** model capable of detecting license plates with high accuracy.

## 📖 Project Overview

This system is designed to solve the challenge of automatic license plate recognition (ALPR) in unstructured environments. Instead of relying on manual data handling, the project uses a script-first approach to build a reproducible training pipeline.

**What the project does:**
1.  **Ingests Data:** Automatically connects to KaggleHub to retrieve the raw "License Plate Detection" dataset https://www.kaggle.com/datasets/andrewmvd/car-plate-detection.
2.  **Transforms Data:** Parses raw XML annotations and image files, restructuring them into the standardized YOLO directory format (`images/train`, `labels/val`, etc.) and generating the necessary `data.yaml` configuration.
3.  **Trains AI:** Fine-tunes the **YOLOv8 Nano (`yolov8n`)** model—optimized for speed and edge deployment—using Transfer Learning.
4.  **Visualizes Intelligence:** Runs inference on unseen validation data and plots bounding boxes with confidence scores to verify model performance visually.

## 🛠️ Technologies & Tools Applied

The project leverages a modern Python stack focused on Computer Vision and MLOps:

| Technology | Purpose in Project |
| :--- | :--- |
| **Python 3.x** | Core logic for the ETL (Extract, Transform, Load) pipeline and orchestration. |
| **Ultralytics YOLOv8** | The state-of-the-art Object Detection framework used for model training and inference. |
| **Transfer Learning** | Technique applied to fine-tune the pre-trained COCO model specifically for license plates. |
| **KaggleHub API** | Automated the programmatic download of datasets, ensuring the data is always fresh. |
| **OpenCV (`cv2`)** | Used for image pre-processing and reading image arrays for the visualization module. |
| **Matplotlib** | Created custom visualization grids to display side-by-side comparisons of Ground Truth vs. Model Predictions. |
| **PyYAML** | dynamic generation of the model configuration files required by the YOLO architecture. |


### 🔄 The Automated Pipeline Steps

1.  **📥 Download:** The script queries **KaggleHub** and caches the dataset locally.
2.  **⚙️ Pre-processing:** It scans the raw directories, splits data into `train` (80%) and `val` (20%) sets, and moves files to the `datasets/` folder.
3.  **🧠 Training:** **YOLOv8n** initiates training for **10 epochs** (configurable) with an image size of `640px`.
4.  **📈 Evaluation:** The script calculates **mAP** (mean Average Precision) and loss metrics on the validation set.
5.  **👁️ Inference:** Finally, it displays a grid of random test images with predicted bounding boxes.

## 📊 Results & Model Artifacts

Upon completion, the training artifacts are saved in the `runs/detect/train` directory. You will find:

* **`weights/best.pt`**: The fine-tuned model weights with the highest validation accuracy. **(This is the file you deploy)**.
* **`results.png`**: Comprehensive graphs showing the decline of Box Loss and Class Loss over epochs.
* **`confusion_matrix.png`**: A visualization of how often the model correctly identified a license plate vs. background.
* **`val_batch0_pred.jpg`**: A snapshot of the model's predictions on a full batch of validation data.

### 📈 Sample Metrics (Expected)

* **mAP@50:** High accuracy in detecting the general location of the plate.
* **Inference Speed:** `<10ms` per image (using YOLOv8 Nano), suitable for real-time video processing.
## 🚀 Installation & Setup

### Prerequisites
* Python 3.8 or higher
* A Kaggle account (optional, but recommended for API access)

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/license-plate-yolo.git](https://github.com/your-username/license-plate-yolo.git)
cd license-plate-yolo
