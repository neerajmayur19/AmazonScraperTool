import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time

headers = {
    "User-Agent": "Mozilla/5.0"
}

url = "https://www.amazon.in/s?k=laptops"

response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

products = []

items = soup.find_all("div", {"data-component-type": "s-search-result"})

for item in items:
    try:
        title = item.h2.text.strip()
    import numpy as np
    from typing import Tuple, List
    from PIL import Image
    import torch
    from facenet_pytorch import MTCNN, InceptionResnetV1

    # Initialize models (will download weights on first run)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)


    def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
        return img[:, :, ::-1]


    def detect_and_encode(img: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """Detect faces using MTCNN and compute embeddings with InceptionResnetV1.

        Returns (encodings_list, boxes_list) where boxes are (x, y, w, h).
        """
        if img is None:
            return [], []

        rgb = _bgr_to_rgb(img)
        pil = Image.fromarray(rgb)

        # Get face tensors (N,3,160,160) or None
        face_tensors = mtcnn(pil, return_prob=False, keep_all=True)
        boxes, probs = mtcnn.detect(pil)

        if boxes is None or face_tensors is None:
            return [], []

        # Ensure tensor shape (N,3,160,160)
        if face_tensors.ndim == 3:
            face_tensors = face_tensors.unsqueeze(0)

        face_tensors = face_tensors.to(device)
        with torch.no_grad():
            embeddings = resnet(face_tensors)

        embeddings = embeddings.cpu().numpy()

        boxes_xywh = []
        for (left, top, right, bottom) in boxes:
            x = int(left)
            y = int(top)
            w = int(right - left)
            h = int(bottom - top)
            boxes_xywh.append((x, y, w, h))

        enc_list = [emb for emb in embeddings]
        return enc_list, boxes_xywh


    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = a.flatten()
        b = b.flatten()
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


    def verify_faces(img1: np.ndarray, img2: np.ndarray, threshold: float = 0.5) -> Tuple[str, float, List[Tuple[int,int,int,int]], List[Tuple[int,int,int,int]]]:
        enc1, boxes1 = detect_and_encode(img1)
        enc2, boxes2 = detect_and_encode(img2)

        if len(enc1) == 0:
            return "no_face_image1", 0.0, boxes1, boxes2
        if len(enc2) == 0:
            return "no_face_image2", 0.0, boxes1, boxes2

        e1 = enc1[0]
        e2 = enc2[0]
        score = cosine_similarity(e1, e2)
        result = "same person" if score >= threshold else "different person"
        return result, score, boxes1, boxes2


    if __name__ == '__main__':
        print('Module provides verify_faces(img1, img2) using facenet-pytorch')
