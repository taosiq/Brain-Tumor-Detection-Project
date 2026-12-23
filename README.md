# Brain Tumor Classification from MRI (ResNet50)

Classifies brain MRI scans into four classes (glioma, meningioma, pituitary tumor and no tumor) with ResNet50 transfer learning. Built as the Artificial Intelligence course project at NUST.

![Sample predictions on test images, with the true label in brackets](assets/sample-predictions.png)

*Predictions on 12 random test scans. The true label is in brackets.*

## Results

The model classified 1,296 of 1,311 test images correctly (**98.9% accuracy**).

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Glioma | 0.99 | 0.97 | 0.98 | 300 |
| Meningioma | 0.97 | 0.99 | 0.98 | 306 |
| No tumor | 1.00 | 1.00 | 1.00 | 405 |
| Pituitary | 1.00 | 1.00 | 1.00 | 300 |
| **Weighted average** | **0.99** | **0.99** | **0.99** | **1,311** |

Validation accuracy was 97.81% at the end of training (epoch 50). The saved model is from epoch 20, which had the lowest validation loss and 98.08% validation accuracy.

| Confusion matrix (test set) | Accuracy during training |
|---|---|
| ![Confusion matrix](assets/confusion-matrix.png) | ![Training and validation accuracy over 50 epochs](assets/accuracy-curves.png) |

The most common mistake was labelling a glioma as a meningioma (7 of the 15 errors). Two scans with a tumor were labelled as having none.

## How it works

![The four cropping steps](assets/cropping-steps.png)

1. **Cropping:** each scan is blurred and thresholded, the largest contour is found, and the image is cropped to its extreme points to remove the black border.
2. **Preprocessing:** bilateral filtering to reduce noise, a bone colour map, and resizing to 200×200.
3. **Split:** 5,712 training images, split 80/20 into 4,569 for training and 1,143 for validation, plus 1,311 separate test images.
4. **Augmentation:** random rotation, shifts and horizontal flips.
5. **Model:** ResNet50 pre-trained on ImageNet with every layer fine-tuned, then global average pooling, dropout of 0.4 and a 4-class softmax layer.
6. **Training:** Adam with a learning rate of 1e-4, 50 epochs, batch size 64, and a lower learning rate whenever validation loss stops improving.

## Repository contents

| File | Purpose |
|---|---|
| [`Brain Tumor Cropping of images.ipynb`](Brain%20Tumor%20Cropping%20of%20images.ipynb) | Crops the scans. Run this first. |
| [`Brain_Tumor_classification.ipynb`](Brain_Tumor_classification.ipynb) | Preprocessing, training and evaluation, with saved outputs |
| [`requirements.txt`](requirements.txt) | Python packages |
| `assets/` | Figures from the notebook, used on this page |

## Dataset

The file names and image counts match the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle. The images are not included here. After downloading, arrange them like this:

```
brain_tumour/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    └── (the same four folders)
```

## Running it

The classification notebook was written for Google Colab with a GPU, and reads the data from `MyDrive/brain_tumour/` in Google Drive.

1. Install the packages with `pip install -r requirements.txt` (Python 3.9 to 3.11).
2. Run the cropping notebook from the folder that contains `brain_tumour/`. It creates `brain_tumour/cropped/`.
3. Run the classification notebook. Outside Colab, skip the Google Drive cells and change the `/content/drive/...` paths to your own.

## Limitations

- The model was only tested on images from the same dataset it was trained on. It has not been tried on scans from another hospital or scanner.
- The notebook does not check whether scans of the same patient appear in both the training and test sets. If they do, the accuracy is higher than it would be on new patients.
- This is a student project, not a medical device, and must not be used for diagnosis.

## Credits

The cropping, data loading, augmentation, model and learning-curve code follows [Brain-Tumor-MRI-Classification](https://github.com/masoudnick/Brain-Tumor-MRI-Classification) by Masoud Nickparvar, who also published the dataset.

## Licence

[MIT](LICENSE)
