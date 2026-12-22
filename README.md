# Facial Emotion Detection with CNNs

Capstone project for the MIT Professional Education *Applied AI & Data Science Program* (delivered with Great Learning), 2026.

A compact convolutional neural network, trained from scratch, classifies 48 × 48 grayscale face images into four emotions: **happy, neutral, sad and surprise**. It recognizes the right emotion about 4 times in 5, which is more than three times the chance level of 25%.

## Problem

Organizations want to know how people react to a service, a product or a conversation with a virtual assistant. In research and clinical settings, they want to follow those reactions over time. Facial expressions carry much of that information, but reading them by hand is slow, costly and inconsistent between observers.

This project frames the task as supervised, multi-class image classification. The measure of success is the **macro F1 score on the validation set**, so that each emotion counts the same.

## Data

- 20,214 labeled face images, 48 × 48 pixels, grayscale.
- Split into training (15,109), validation (4,977) and test (128) sets.
- The images were provided by the course. Their original source and labeling process are not documented, so **the dataset is not included in this repository**.

The exploratory analysis also audited data quality. 9.4% of the files have an identical copy. 306 validation images and 17 test images have a copy in another split, most of them labeled surprise. There are also 7 groups of identical images with conflicting labels and 5 images with no face. These issues make the reported results slightly optimistic, above all for surprise.

## Method

Eight models were trained and compared on the same validation set:

- **CNN 1:** a base CNN, in grayscale and in rgb.
- **CNN 2:** four blocks of two 3 × 3 convolutions with batch normalization, in grayscale and in rgb.
- **CNN 3:** a larger CNN, 6.7 times the size of CNN 2.
- **Transfer learning:** frozen ImageNet backbones (VGG16, ResNet101 V2 and EfficientNetV2-B2) with new classification heads.

All models used data augmentation (mirror, rotation, shift and zoom), dropout, early stopping and a learning rate that is halved when the validation loss stalls. The selection rule, highest validation macro F1, was fixed before training.

## Results

The final model is **CNN 2 (rgb)**, with 1.77 million parameters (about 7 MB).

| Metric | Validation (4,977 images) | Test (128 images) |
|---|---|---|
| Accuracy | 79.0% | 81.25% |
| Macro F1 | 0.781 | 0.805 |

Recall by emotion on the validation set: surprise 89.0%, happy 86.8%, neutral 76.8% and sad 61.9%.

Key findings:

1. **Architecture mattered more than size.** Two convolutions per block with batch normalization added about 0.06 of macro F1 over the base CNN. The larger CNN 3 did no better (0.777).
2. **Transfer learning underperformed.** The frozen ImageNet networks underfit and stayed 10 to 13 points of accuracy below CNN 2.
3. **Color mode made little difference.** The images are grayscale, so rgb only copies the gray channel three times. It added 0.009 of macro F1 for CNN 2.
4. **Most errors are between sad and neutral.** 28.4% of sad faces are predicted neutral. Together, the two confusions account for about 45% of all validation errors.

## Recommendations

The model is suited to a supervised pilot that measures emotions **in aggregate**, not to decisions about individual people. The next investment should go to the labels of the sad and neutral classes, to a tuned decision threshold for sad, and to a fairness check on a dataset with consented demographic information. Any deployment should also review the applicable privacy rules, including Brazil's LGPD and the EU AI Act, which restricts emotion recognition in workplaces and schools.

The notebook opens with a full report for decision-makers: an executive summary, a problem and solution summary, and recommendations for implementation.

## How to run

1. Open `Facial_Emotion_Detection.ipynb` in Google Colab. A GPU runtime is recommended; training CNN 2 took about 9 minutes on an A100.
2. Place the course image archive, `Facial_emotion_images.zip`, in your Google Drive and update the path in the data-loading cell.
3. Run the cells from top to bottom.

Main libraries: TensorFlow / Keras, scikit-learn, NumPy, pandas, Matplotlib, seaborn and Pillow (see `requirements.txt`).

## Repository contents

| File | Description |
|---|---|
| `Facial_Emotion_Detection.ipynb` | Full analysis, model training and final report, with outputs |
| `requirements.txt` | Python libraries used |

## Author

Eric Haas
