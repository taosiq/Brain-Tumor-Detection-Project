# Brain Tumor Classification from MRI (ResNet50)

Classifies brain MRI scans into four classes (glioma, meningioma, pituitary tumor and no tumor) with ResNet50 transfer learning. Built as the Artificial Intelligence course project at NUST.

## Results

On a held-out test set of 1,311 images:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Glioma | 0.99 | 0.97 | 0.98 |
| Meningioma | 0.97 | 0.99 | 0.98 |
| No tumor | 1.00 | 1.00 | 1.00 |
| Pituitary | 1.00 | 1.00 | 1.00 |
| **Overall** | | | **98.9% accuracy, 0.99 weighted F1** |

Validation accuracy was 97.81%. The notebook also plots the learning curves, a confusion matrix, per-class ROC curves and sample predictions.

## Pipeline

1. **Cropping** ([`Brain Tumor Cropping of images.ipynb`](Brain%20Tumor%20Cropping%20of%20images.ipynb)): each scan is blurred and thresholded, the largest contour is found, and the image is cropped to the brain's extreme points to remove the black border.
2. **Preprocessing:** bilateral filtering to reduce noise, a bone colour map, and resizing to 200×200.
3. **Split:** 5,712 training images, split 80/20 into 4,569 for training and 1,143 for validation, plus 1,311 test images.
4. **Augmentation:** random rotation, shifts and horizontal flips.
5. **Model:** ResNet50 pre-trained on ImageNet with every layer fine-tuned, then global average pooling, dropout of 0.4 and a 4-class softmax layer.
6. **Training:** Adam with a learning rate of 1e-4, 50 epochs, batch size 64, learning-rate reduction on plateau, and the best checkpoint kept by validation loss.

## Running it

The notebooks were written for Google Colab with the dataset in Google Drive.

1. Download a four-class brain tumor MRI dataset (glioma, meningioma, no tumor, pituitary) with `Training` and `Testing` folders, such as the Brain Tumor MRI Dataset on Kaggle.
2. Upload it to Google Drive at `MyDrive/brain_tumour/`, or change the paths in the notebooks.
3. Run the cropping notebook, then [`Brain_Tumor_classification.ipynb`](Brain_Tumor_classification.ipynb), on a GPU runtime.

## Tech stack

Python, TensorFlow, Keras, OpenCV, scikit-learn, NumPy, Matplotlib, Google Colab.
