# CNN Image Classification (PyTorch)

Image classifier for natural scene photos, built to stay reliable when lighting, orientation, image quality and scale change.

**The notebook `cnn_image_classification.ipynb` is self-contained.** It holds the full workflow with explanations and saved outputs: preprocessing, model architectures, training log, evaluation, error analysis, Grad-CAM, robustness tests and predictions. This README is only a short overview.

## Overview
- **Data:** Intel Image Classification ([Kaggle: puneet6060/intel-image-classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)): 150x150 photos in 6 classes (buildings, forest, glacier, mountain, sea, street).
- **Preprocessing:** resize, ImageNet normalisation, and training augmentation (random crop, flip, small rotation, colour jitter, blur).
- **Models:** a custom 4-block CNN trained from scratch, and an ImageNet-pretrained MobileNetV2 fine-tuned for 6 classes.
- **Training:** Adam and cross-entropy, with the checkpoint chosen by lowest validation loss. All hyperparameters are listed in a table in the notebook.
- **Evaluation:** consolidated comparison table, class-wise metrics, confusion matrices, misclassified images and Grad-CAM heatmaps.
- **Robustness:** accuracy re-measured on darker, brighter, rotated, blurred, low-resolution and zoomed test images.
- **Prediction:** predicted class with confidence on unlabelled photos.

## Results (test set)
| Model | Test accuracy | Macro F1 |
|---|---|---|
| Custom CNN (from scratch) | 84.4% | 0.847 |
| MobileNetV2 (fine-tuned) | 93.2% | 0.933 |

MobileNetV2 is the selected model and loses less accuracy than the custom CNN under every image change. Blur and low resolution hurt both models most, and the main confusions are between visually similar classes (glacier and mountain, street and buildings).

## Run it
Open `cnn_image_classification.ipynb` in Google Colab with a GPU runtime (Runtime > Change runtime type > T4 GPU) and run all cells top to bottom. The first cell downloads the dataset with `kagglehub`; if that asks for credentials, the cell comments explain the manual alternative.

## Limitations
One dataset of natural scenes, synthetic robustness tests, and a single training run per model with no hyperparameter tuning.
