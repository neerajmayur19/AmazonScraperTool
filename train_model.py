"""Training script using facenet-pytorch.

Computes one averaged embedding per identity folder and saves a pickle file.

Usage:
  python3 train_model.py --data-dir ./dataset --out encodings.pkl
"""

import argparse
import pickle
from pathlib import Path
import numpy as np
from typing import Dict, List
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(keep_all=False, device=device)  # single-face crop
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)


def compute_encoding(image_path: str):
    img = Image.open(image_path).convert('RGB')
    face_tensor = mtcnn(img)  # returns tensor (3,160,160) or None
    if face_tensor is None:
        return None
    face_tensor = face_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        emb = resnet(face_tensor)
    return emb.cpu().numpy().flatten()


def build_encodings_db(data_dir: str) -> Dict[str, np.ndarray]:
    data_dir = Path(data_dir)
    enc_db: Dict[str, List[np.ndarray]] = {}

    for person_dir in [p for p in data_dir.iterdir() if p.is_dir()]:
        name = person_dir.name
        enc_list = []
        for img_path in person_dir.glob("*.*"):
            try:
                e = compute_encoding(str(img_path))
                if e is not None:
                    enc_list.append(e)
            except Exception:
                continue
        if len(enc_list) > 0:
            enc_db[name] = np.mean(np.stack(enc_list), axis=0)

    return enc_db


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="dataset", help="Dataset folder")
    parser.add_argument("--out", default="encodings.pkl", help="Output pickle file")
    args = parser.parse_args()

    enc_db = build_encodings_db(args.data_dir)
    with open(args.out, "wb") as f:
        pickle.dump(enc_db, f)

    print(f"Saved {len(enc_db)} identities to {args.out}")


if __name__ == "__main__":
    main()
