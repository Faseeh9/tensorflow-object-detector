# Custom Object Detection with TensorFlow

This repository contains a complete pipeline for building and training an Object Detector from scratch. Unlike standard image classifiers, this model performs dual-task learning: identifying the class of an object and localizing its position within an image using bounding boxes.

## 🚀 Key Features
- **Multi-Output Neural Network:** Implements a custom CNN architecture that branches into two heads:
  1. **Classification Head:** Categorizes objects (Person, Car, Dog).
  2. **Regression Head:** Predicts precise $(xmin, ymin, xmax, ymax)$ coordinates.
- **Custom Data Pipeline:** Processes raw images and `.csv` labels into optimized TensorFlow tensors.
- **Performance Evaluation:** Includes automated IoU (Intersection over Union) calculation to measure localization accuracy.
- **Pre-trained Weights:** Includes a serialized `.keras` model file for immediate inference.

## 🧠 Model Architecture
The detector utilizes a Convolutional Neural Network (CNN) backbone for feature extraction, followed by:
- **Global Average Pooling:** To reduce spatial dimensions.
- **Dense Layers:** For high-level feature learning.
- **Dual Output Layers:** Softmax for classification and Linear activation for bounding box regression.



## 🛠️ Technical Stack
- **Framework:** TensorFlow 2.x, Keras
- **Libraries:** NumPy, OpenCV (cv2), Matplotlib, PIL
- **Dataset:** Custom dataset with VOC-style labeling via `labels.csv`.

## 📂 Project Structure
- `Object_Detector_1.ipynb`: Full training workflow, from data augmentation to model evaluation.
- `simple_object_detector.keras`: The trained model ready for deployment.
- `labels.csv`: Ground truth annotations for the training set.
- `test10.jpg`: Sample inference image used for testing the detector.

## ⚙️ How to Use
1. **Environment Setup:** Ensure you have TensorFlow and OpenCV installed:
   ```bash
   pip install tensorflow opencv-python matplotlib
