# AI-Based Chest X-ray Pneumonia Detection

## Project Overview
This project uses Deep Learning and Transfer Learning to classify chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

A pretrained ResNet50 model is used to perform image classification. Grad-CAM is implemented to visualize image regions that influence the model's predictions.

## Objectives
- Build an AI-based chest X-ray classification system.
- Apply transfer learning using ResNet50.
- Evaluate model performance using classification metrics.
- Visualize model attention using Grad-CAM.
- Develop an interactive prediction interface using Gradio.

## Dataset
**Source:** Hugging Face – `hf-vision/chest-xray-pneumonia`

| Dataset | Images |
|---|---:|
| Training | 5,216 |
| Validation | 16 |
| Testing | 624 |
| **Total** | **5,856** |

**Classes:**
- NORMAL
- PNEUMONIA

## Technologies Used
- Python
- PyTorch
- ResNet50
- Hugging Face Datasets
- Scikit-learn
- NumPy
- Matplotlib
- Seaborn
- Grad-CAM
- Gradio
- Google Colab

## Methodology
1. Dataset loading and exploration.
2. Image preprocessing, resizing and normalization.
3. ResNet50 transfer learning with pretrained weights.
4. Class-weighted model training.
5. Model evaluation using accuracy, precision, recall and F1-score.
6. Confusion matrix visualization.
7. Grad-CAM explainability.
8. Interactive prediction interface using Gradio.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 87.82% |
| Weighted Precision | 88.83% |
| Weighted Recall | 87.82% |
| Weighted F1-score | 87.36% |

### Class-wise Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| NORMAL | 95.40% | 70.94% | 81.37% |
| PNEUMONIA | 84.89% | 97.95% | 90.95% |

## Project Files
- `chest_xray_evaluation.csv` – Overall evaluation metrics.
- `chest_xray_classification_report.csv` – Detailed classification report.
- `chest_xray_confusion_matrix.png` – Confusion matrix visualization.
- `chest_xray_gradcam.png` – Grad-CAM visualization.
- `chest_xray_resnet50.pth` – Trained model weights.

## Limitations
- The model performs differently across the two classes.
- NORMAL class recall requires improvement.
- The validation dataset is very small.
- Grad-CAM visualizations are approximate explanations and do not establish medically meaningful localization.
- Further validation on independent datasets is required.

## Disclaimer
This project is developed for educational and research purposes only. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

## Author
**Kanishkha J**

B.Tech – Computer Science and Engineering
