# Face Authentication + Amazon Scraper

This repository contains two tasks required for the assignment:

Task 1: Amazon scraper
- `task1_amazon_scraper.py` — scrapes Amazon.in search results for "laptops" and writes a timestamped CSV.

Task 2: Face Authentication (Face Verification)
- `train_model.py` — training script that builds an encodings DB from a dataset folder and saves `encodings.pkl`.
- `predict.py` — provides `verify_faces(img1, img2)` which detects faces, extracts embeddings and returns verification result, similarity score, and bounding boxes.
- `main-t2.py` — FastAPI app exposing `/verify-face` that accepts two images and returns verification result.

Note: the implementation now uses `facenet-pytorch` (MTCNN + InceptionResnetV1) instead of `face_recognition`/`dlib` to avoid building dlib from source.

Quick setup

1. Create and activate virtualenv:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

Run Amazon scraper (Task 1):

```bash
python3 task1_amazon_scraper.py
```

Train encodings DB (optional for known identities):

```bash
python3 train_model.py --data-dir ./dataset --out encodings.pkl
```

Run FastAPI app (Task 2):

```bash
uvicorn main-t2:app --reload --port 8000
```

Then POST two images to `http://localhost:8000/verify-face` using `multipart/form-data` fields `face1` and `face2`.

Notes

- `predict.py` uses `face_recognition` (dlib) for detection and embeddings. Installation may require build tools on macOS (Xcode command-line tools).
- The verification uses cosine similarity; threshold default is 0.5 and can be adjusted in `predict.verify_faces`.

- `predict.py` and `train_model.py` now use `facenet-pytorch` (no dlib required). On macOS install with pip may still require a proper Python wheel for `torch` — if you encounter issues, follow PyTorch install instructions at https://pytorch.org.
 - The verification uses cosine similarity; threshold default is 0.5 and can be adjusted in `predict.verify_faces`.

