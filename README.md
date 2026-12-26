# Plant Disease Detection

A leaf photo in, a diagnosis out: 15 classes of plant / disease from the
PlantVillage dataset, using a MobileNetV3-Small fine-tuned from ImageNet
weights. Trained and evaluated end to end in this repo, on a plain CPU, in
about a minute.

**Measured on the dataset's own held-out test split (375 images, 25 per class):
94.1% accuracy, 0.940 macro F1.** Those numbers come from
`reports/metrics.json`, produced by the run described below - they are not
copied from a paper.

![sample predictions](reports/sample_predictions.png)

## Results

| | |
| --- | --- |
| Test accuracy | 94.1% |
| Macro F1 | 0.940 |
| Test images | 375 (25 per class, never seen in training) |
| Training images | 1500 (100 per class) |
| Model | MobileNetV3-Small, ImageNet weights, last block + head fine-tuned |
| Parameters | 1.53 M |
| Training time | 59.8 s on CPU (6 epochs, batch 32, 160 px) |

Per-class precision, recall and F1 are in `reports/metrics.json`; the full
confusion matrix is below. The weak spot is Apple scab: 19 of 25 correct, with
confusions into Apple healthy and the cherry classes, which look similar at
160 px.

![confusion matrix](reports/confusion_matrix.png)

![training curve](reports/training_curve.png)

## Quick start

```bash
pip install -r requirements.txt
python download_data.py --per-class 100 --test-per-class 25   # ~250 MB download, then 1500 + 375 images
python train.py --epochs 6                                    # ~1 minute on CPU
python evaluate.py                                            # re-score the saved model, redraw reports
python predict.py --image my_leaf.jpg --save out.png
```

`models/plant_disease.pt` (6 MB) is committed, so `predict.py` works without
training first.

### On a phone (Google Colab)

`colab/Plant_Disease_Detection.ipynb` installs the dependencies, downloads the
data, trains, shows the confusion matrix and lets you upload a leaf photo to
classify it. No local setup.

## How it works

1. `download_data.py` pulls the public Hugging Face dataset
   [`GVJahnavi/Plant_village_subset`](https://huggingface.co/datasets/GVJahnavi/Plant_village_subset)
   - a PlantVillage subset with 15 classes and its own train/test split - as one
   parquet file, then samples the same number of images per class and resizes
   them to 160 px.
2. `train.py` freezes the MobileNetV3-Small backbone, trains the new classifier
   head for two epochs, then unfreezes the last backbone block at a lower
   learning rate. Augmentation: random resized crop, horizontal flip, 15 degree
   rotation, colour jitter.
3. `evaluate.py` re-scores the saved weights on the test split and rewrites the
   reports, so the numbers in this README can be reproduced from the committed
   model.

## What this model does not do

- **It knows 15 classes of three crops** (apple, blueberry, cherry, corn, grape).
  It is not a general plant doctor; a tomato leaf will be forced into one of the
  fifteen labels. A full 38-class PlantVillage model would need the full dataset
  and longer training.
- **PlantVillage photos are lab-style**: one leaf, plain background, even light.
  On a phone photo of a leaf on a plant, in sunlight, accuracy will drop. That
  gap is the honest limitation of this dataset, and fixing it needs field data,
  not more epochs.
- **No severity estimate, no treatment advice.** It classifies, it does not
  prescribe.
- **No object detection.** The photo is assumed to be mostly one leaf.

## Project layout

```
download_data.py    fetch and balance the dataset
train.py            fine-tune, checkpoint, metrics, figures
evaluate.py         re-score the saved model and redraw reports
predict.py          classify one or more images, print top-k, save an annotated copy
models/             plant_disease.pt (committed) + checkpoint.pt (git-ignored)
reports/            metrics.json, confusion matrix, training curve, sample predictions
tests/              pytest suite
colab/              Colab notebook: train and predict from a browser
```

## Tests

```bash
python -m pytest tests -q
```

They check the label mapping, the transform output shape, that the committed
model loads and returns 15 probabilities that sum to 1, and that
`predict.py`'s top-k ordering is right.

## Data credit

PlantVillage (Hughes and Salathé, 2015), distributed here through the Hugging
Face dataset `GVJahnavi/Plant_village_subset`. Check the dataset card for its
licence before redistributing the images; this repo does not commit them.
