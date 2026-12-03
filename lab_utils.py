"""Helpers for lab.ipynb: dataset download, webcam capture and pictures.

The notebook keeps the machine-learning code in view; this file hides the plumbing.
"""

import base64
import csv
import hashlib
import os
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

DATASET_URL = "https://github.com/trawngson/aware-cv-lab/releases/download/dataset-v1/desk-objects-v1.zip"
DATASET_SHA256 = "9cc3feb584ff98a81c755258efefe2bdb109dd1949e2a34de03df21f0bcbd824"
WORK = Path(os.environ.get("LAB_WORK", "/content"))
DATA_DIR = WORK / "desk-objects-v1"
DATA = str(DATA_DIR / "data.yaml")
NAMES = ["pen", "glasses", "calculator"]
COLORS = ["#E8590C", "#1971C2", "#2F9E44"]
IN_COLAB = "google.colab" in sys.modules


def setup():
    """Check for a GPU, then download and unpack the dataset (about 25 MB)."""
    import torch

    if not torch.cuda.is_available() and not os.environ.get("LAB_NO_GPU_OK"):
        raise SystemExit("No GPU found. Open Runtime > Change runtime type, pick T4 GPU, "
                         "save, then run this cell again.")
    if not (DATA_DIR / "data.yaml").exists():
        zip_path = WORK / "desk-objects-v1.zip"
        source = os.environ.get("LAB_DATASET_ZIP")
        if source:
            zip_path = Path(source)
        else:
            print("Downloading the dataset...")
            urllib.request.urlretrieve(DATASET_URL, zip_path)
        digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if digest != DATASET_SHA256:
            raise SystemExit(f"The download is damaged (checksum {digest[:12]}...). Run this cell again.")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(WORK)
    (DATA_DIR / "data.yaml").write_text(
        f"path: {DATA_DIR}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    n_train = len(list((DATA_DIR / "images" / "train").glob("*.jpg")))
    n_val = len(list((DATA_DIR / "images" / "val").glob("*.jpg")))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"Ready. GPU: {gpu}. Photos: {n_train} for training, {n_val} for checking.")
    print("Classes: " + ", ".join(NAMES))


def _draw_labels(image_path, label_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    w, h = image.size
    for line in Path(label_path).read_text().splitlines():
        c, x, y, bw, bh = line.split()
        c = int(c)
        x0, y0 = (float(x) - float(bw) / 2) * w, (float(y) - float(bh) / 2) * h
        x1, y1 = (float(x) + float(bw) / 2) * w, (float(y) + float(bh) / 2) * h
        draw.rectangle([x0, y0, x1, y1], outline=COLORS[c], width=4)
        top = max(0, y0 - 24)
        text_w = draw.textlength(NAMES[c], font=font)
        draw.rectangle([x0, top, x0 + text_w + 10, top + 24], fill=COLORS[c])
        draw.text((x0 + 5, top + 2), NAMES[c], fill="white", font=font)
    return image


def show_examples(n=6, seed=None):
    """Show n training photos with the boxes a person drew on them."""
    photos = sorted((DATA_DIR / "images" / "train").glob("*.jpg"))
    random.Random(seed).shuffle(photos)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(16, 8))
    for ax, photo in zip(axes.flat, photos[:n]):
        label = DATA_DIR / "labels" / "train" / (photo.stem + ".txt")
        ax.imshow(_draw_labels(photo, label))
        ax.set_title(photo.name, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    print("The label file for the last photo (class, x centre, y centre, width, height):")
    print(label.read_text())


def take_photo(filename="photo.jpg"):
    """Show the webcam with a Capture button and save one photo."""
    if not IN_COLAB:
        return os.environ.get("LAB_TEST_PHOTO", str(next((DATA_DIR / "images" / "val").glob("*.jpg"))))
    from google.colab.output import eval_js
    from IPython.display import Javascript, display

    display(Javascript("""
    async function takePhoto() {
      const box = document.createElement('div');
      const video = document.createElement('video');
      video.style.cssText = 'display:block; max-width:520px; transform:scaleX(-1); border-radius:8px';
      const button = document.createElement('button');
      button.textContent = 'Capture';
      button.style.cssText = 'margin-top:8px; font-size:18px; padding:8px 24px; cursor:pointer';
      box.append(video, button);
      document.body.appendChild(box);
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({video: {width: 1280, height: 720}});
      } catch (e) {
        box.remove();
        return 'ERROR ' + e.name;
      }
      video.srcObject = stream;
      await video.play();
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
      await new Promise(resolve => button.onclick = resolve);
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getTracks().forEach(t => t.stop());
      box.remove();
      return canvas.toDataURL('image/jpeg', 0.9);
    }
    """))
    data = eval_js("takePhoto()")
    if data.startswith("ERROR"):
        raise SystemExit("The camera is blocked or missing. Allow the camera (the icon at the right of the "
                         "address bar), then run the cell again. No camera? Use upload_photo() instead.")
    Path(filename).write_bytes(base64.b64decode(data.split(",", 1)[1]))
    return filename


def upload_photo():
    """Pick a photo from your computer instead of using the webcam."""
    if not IN_COLAB:
        return take_photo()
    from google.colab import files

    uploaded = files.upload()
    return next(iter(uploaded))


def show(results):
    """Draw what the model found and list it with its confidence."""
    result = results[0]
    plt.figure(figsize=(10, 7))
    plt.imshow(result.plot()[:, :, ::-1])
    plt.axis("off")
    plt.show()
    if len(result.boxes) == 0:
        print("Nothing found.")
    for box in result.boxes:
        print(f"{result.names[int(box.cls)]}: {float(box.conf):.0%} sure")


def plot_training(run_dir):
    """Plot the losses and the score from the training run."""
    with open(Path(run_dir) / "results.csv") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    epochs = [int(float(r["epoch"])) for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.5))
    left.plot(epochs, [float(r["train/box_loss"]) for r in rows], label="box loss (where)")
    left.plot(epochs, [float(r["train/cls_loss"]) for r in rows], label="class loss (what)")
    left.set_xlabel("epoch (one pass over all training photos)")
    left.set_title("Error on the training photos")
    left.legend()
    right.plot(epochs, [float(r["metrics/mAP50(B)"]) for r in rows], color="#2F9E44")
    right.set_ylim(0, 1)
    right.set_xlabel("epoch")
    right.set_title("Score on photos it never trained on (mAP50)")
    plt.tight_layout()
    plt.show()
    print(f"Epochs: {len(rows)}. Final score: {float(rows[-1]['metrics/mAP50(B)']):.2f} (1.00 is perfect).")


def random_val_photo():
    """A photo from the validation set, which the model never trained on."""
    return str(random.choice(sorted((DATA_DIR / "images" / "val").glob("*.jpg"))))
