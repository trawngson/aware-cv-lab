# AWARE CV lab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/trawngson/aware-cv-lab/blob/main/lab.ipynb)

A classroom lab for an introduction to computer vision: train an object detector for
**pens, glasses and calculators** on Google Colab in 3 minutes, then test it on your desk
with the webcam.

## For students

1. Click **Open in Colab** above and sign in with your Google account.
2. Open **Runtime › Change runtime type**, choose **T4 GPU**, and click **Save**.
3. Run the cells one at a time, in order, with **Shift + Enter**.
4. When the browser asks to use your camera, click **Allow**. No webcam? The notebook has an upload cell instead.

## What's here

| File | What it does |
|---|---|
| `lab.ipynb` | The class notebook: look at the data, try a ready-made model, train for 3 minutes, test with the webcam. |
| `lab_utils.py` | Helpers the notebook downloads: dataset download and checksum, webcam capture, pictures and plots. |
| `tools/build_dataset.py` | Builds the dataset zip from Open Images. Run once; the class never needs it. |

The notebook uses [Ultralytics YOLO](https://docs.ultralytics.com) 8.4.226 and the YOLO26n model.

## Dataset

`desk-objects-v1.zip` is attached to the [dataset-v1 release](https://github.com/trawngson/aware-cv-lab/releases/tag/dataset-v1):
564 photos (444 for training, 120 for validation) with 682 boxes: 281 pen, 253 glasses, 148 calculator.
Labels are in YOLO format. The notebook checks the zip's SHA-256 before it unpacks it.

Photos were selected from the training split of [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)
by `tools/build_dataset.py` (seed 2026) and resized to at most 512 px. The box annotations are by Google, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each photo is by its Flickr author, under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); `ATTRIBUTION.csv` in the zip names the author and
original page of every photo.

To rebuild it:

```bash
python tools/build_dataset.py --out build
```
