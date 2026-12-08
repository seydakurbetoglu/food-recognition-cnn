[🇹🇷 Türkçe için tıklayın](README.tr.md)

# Food Recognition CNN (Food-101) with a Tkinter GUI

A lightweight convolutional neural network trained from scratch to classify food photos into the **101 classes of the Food-101 dataset**, plus a small Tkinter desktop app: pick an image and see the predicted dish and the model's confidence.

Built during a summer internship (June–July 2025), TensorFlow / Keras.

![GUI demo](screenshots/gui-demo.png)

## Model

Input 224×224×3 (pixels rescaled to 0–1):

`Conv2D(16) → MaxPool → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64, ReLU) → Dense(101, softmax)`

About 2.8 million parameters. Adam optimizer, categorical cross-entropy, batch size 32, 20 epochs, trained on CPU. No data augmentation, no dropout, no pretrained weights.

## Dataset

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., ETH Zürich): 101 classes × 1,000 images = 101,000 images.

- The dataset is **not included** in this repository (about 4.8 GB, and the photos come from Foodspotting users under that site's terms). Download it from the official page.
- The official train/test split files were not used. All 101,000 images were loaded from the class folders and split randomly 80 / 20 with Keras `validation_split=0.2` (about 80,800 for training and 20,200 for validation).

## Results

Read from the saved training plots in `results/` (20 epochs):

| Metric | Value |
|---|---|
| Final training accuracy | ≈ 94% |
| Final validation accuracy | ≈ 10% (peak ≈ 17% early in training, around epoch 3) |
| Validation loss | ≈ 3.6 at its lowest (epoch 2), ≈ 18 at epoch 20 |
| Random-guess level (101 classes) | ≈ 1% |

![Accuracy](results/train_accuracy.png) ![Loss](results/train_loss.png)

### How to read these numbers

- This is **strong overfitting**: the model memorizes the training images, and validation accuracy is far from usable (about ten times better than guessing, but still low).
- The GUI shows the top-1 softmax probability. A high value such as 99% on one picture is **not an accuracy measurement**, especially if that picture was part of the training data.
- No evaluation on the official Food-101 test split was done.

Ideas to improve it: data augmentation, dropout / weight decay, a deeper network, transfer learning from a pretrained model (for example MobileNetV2 or EfficientNet), training on a GPU, and evaluating on the official test split.

## Project structure

```
train_model.py     builds the generators, trains the CNN, saves model.h5 and the plots
gui_app.py         Tkinter app: choose an image, get the predicted class and confidence
model.h5           trained weights (saved without optimizer state)
classes.txt        the 101 class names (alphabetical, same order as the model output)
results/           training accuracy and loss plots
requirements.txt
```

## Getting started

Developed with Python 3.10 and TensorFlow 2.19.0.

```bash
pip install -r requirements.txt
python gui_app.py
```

`gui_app.py` needs `model.h5` in the same folder. Tkinter comes with the standard Python installer.

To retrain, download Food-101 and place the class folders under `Dataset/images/<class_name>/`, then run:

```bash
python train_model.py
```

## AI usage

AI assistants were used to help write this documentation. The model, training and results are my own work and are reported as measured, including the limitations above.

## Author

Şeydanur Kurbetoğlu, Computer Engineering graduate, Bitlis Eren University
