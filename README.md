# Surface Defect Inspection

An API that looks at a photo of a magnetic tile, classifies it as defect-free or as one of 5 defect types (blowhole, break, crack, fray, uneven), and decides whether it can pass automatically or needs a human inspector.

Built on the public [magnetic tile defect dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.) (1,344 grayscale images). The same setup applies to any visual inspection line: welds, pipes, castings, panels.

**Live demo:** https://surface-defect-inspection.onrender.com · **API docs:** https://surface-defect-inspection.onrender.com/docs

## The problem

A factory inspects every part by eye. Most parts are fine (about 70% here), so inspectors spend most of their time looking at good parts. The goal is to:

1. Let clearly good tiles pass automatically
2. Send anything uncertain to a person
3. Never quietly pass a defective tile

So the key numbers are **defect recall** (share of defective tiles caught) and **how many good tiles still go to review**, not only accuracy.

## The leakage I found first

The dataset photographs each tile several times under different exposures, and the copies have different file names. With a normal random split, **140 of 202 test images had a near-identical copy in the training set**.

A simple HOG + logistic regression baseline scored **98.0% accuracy** on that random split. After grouping near-duplicates (images whose thumbnails have cosine similarity above 0.97) and keeping each group in one split, the same model dropped to **80.1% accuracy**, and its defect recall fell from 96.6% to 56.9%. The 98% was the model recognising tiles it had already seen.

All results below use the grouped split, saved in `splits/tile_splits.csv` so every model is tested on exactly the same images.

## Models compared

| Model | What it is |
|---|---|
| HOG + logistic regression | Classical features, no deep learning; trains in under a second on a CPU |
| Small CNN | 4 conv blocks trained from scratch |
| MobileNetV3-Small | ImageNet-pretrained, fine-tuned; built for phones and edge devices |
| ResNet18 | ImageNet-pretrained, fine-tuned; larger and slower |

Training choices: augmentation (flips, small rotations and shifts, brightness and contrast), class-weighted loss because some defect types have only about 30 images, and the epoch with the best validation macro F1 is kept. The test set is used once per model. The deployed model is chosen on validation macro F1; on a near tie (within 0.01), the faster model wins.

## Results

Test set: 211 tiles (146 defect-free, 65 defective), all models trained and timed on the same Colab machine (T4 GPU for training, CPU for latency).

| Model | Pretrained | Accuracy | Macro F1 | Defect recall | False alarm rate | CPU latency | Size |
|---|---|---|---|---|---|---|---|
| HOG + logistic regression | no | 79.6% | 0.695 | 56.9% | 8.9% | 10.6 ms | 0.2 MB |
| Small CNN (from scratch) | no | 68.2% | 0.136 | 1.5% | 1.4% | 32.7 ms | 1.6 MB |
| MobileNetV3-Small | yes | **86.7%** | **0.787** | **72.3%** | 3.4% | **7.9 ms** | 6.2 MB |
| ResNet18 (deployed) | yes | 85.3% | 0.765 | 61.5% | 3.4% | 34.9 ms | 44.8 MB |

**With the review policy** (a tile passes only if the model is at least 90% sure it is defect-free), ResNet18 catches 86.2% of defective tiles and sends 24.0% of good tiles to an inspector; MobileNetV3 catches 87.7% and sends 19.2%. At 97%, both catch 93.8% of defects (4 missed out of 65), at the cost of reviewing 34% to 40% of good tiles.

What I took from it:

- **Transfer learning made the difference.** The small CNN trained from scratch never learned to find defects on about 920 training images; it called almost everything defect-free. The same data with ImageNet-pretrained weights reached 85% to 87% accuracy in under a minute of GPU training.
- **The bigger model wasn't better.** MobileNetV3 beat ResNet18 on test while being 4.4x faster on CPU and 7x smaller.
- **Model selection on a small validation set is noisy.** ResNet18 was chosen because of one epoch with a high validation score (0.832, versus 0.737 for MobileNetV3). I kept the rule I set before looking at the test set and deployed ResNet18, but with only 70 defective validation images, a single lucky epoch decides the choice. Next time I'd choose with cross-validation or average the last few epochs.
- **Blowholes are the hardest defect** (40% recall for HOG, MobileNetV3 and ResNet18): they are small dark spots that look like normal surface texture at 160 pixels.

Full tables, including recall per defect type and the review policy for every model, are in `reports/results.md`.

## Serving

- The chosen model is exported to **ONNX** and served with **onnxruntime**, so the server doesn't need PyTorch. The export step checks that ONNX and PyTorch give the same prediction on every test image.
- A tile **passes only if the model is at least 90% sure it is defect-free** (`PASS_THRESHOLD`). Everything else goes to an inspector. This is a business setting, so it's an environment variable, and `reports/results.md` shows defects missed vs good tiles sent to review at several thresholds.

## Limitations

- The test set is small: 5 fray and 9 crack images. Per-class numbers for those can swing a lot with one image.
- Near-duplicates were found with a simple thumbnail similarity; a few may remain.
- All images come from one dataset and camera setup. A real line would need images from its own cameras before trusting the pass rate.

## Run it

Training (a GPU makes the CNNs take minutes; the Colab notebook `notebooks/train_models_colab.ipynb` runs everything):

```bash
pip install -e ".[train,dev]"
python -m defect_inspection.classic_baseline
python -m defect_inspection.train --model small_cnn
python -m defect_inspection.train --model mobilenet_v3_small
python -m defect_inspection.train --model resnet18
python -m defect_inspection.export --model auto     # pick on validation, export to ONNX, check parity
python -m defect_inspection.compare                 # write reports/results.md
```

Serving:

```bash
pip install -e ".[dev]"
pytest -q
uvicorn defect_inspection.api:app --reload    # open http://localhost:8000
# or: docker build -t surface-defect-inspection . && docker run -p 8000:8000 surface-defect-inspection
```

```bash
curl -X POST localhost:8000/inspect -F "image=@static/samples/crack_1.jpg"
```

## Project layout

```
src/defect_inspection/
  data.py              download, near-duplicate grouping, grouped split
  preprocess.py        one preprocessing function for training and serving
  classic_baseline.py  HOG + logistic regression
  train.py             CNN training and evaluation
  metrics.py           accuracy, defect recall, review policy
  export.py            choose on validation, export to ONNX, check parity
  compare.py           comparison report
  api.py               FastAPI service (onnxruntime)
splits/                the fixed grouped split
static/                demo page and 12 test images
notebooks/             Colab notebook to train everything on a GPU
```

Dataset: Huang, Qiu and Yuan, "Surface defect saliency of magnetic tile", The Visual Computer, 2020. The images are downloaded at training time; only 12 test images are included for the demo.
