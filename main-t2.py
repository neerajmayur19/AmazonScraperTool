from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
from predict import verify_faces

app = FastAPI()


@app.post("/verify-face")
async def verify(face1: UploadFile = File(...), face2: UploadFile = File(...)):
    """Accept two image files and return verification result, score and face boxes."""
    img1 = cv2.imdecode(np.frombuffer(await face1.read(), np.uint8), cv2.IMREAD_COLOR)
    img2 = cv2.imdecode(np.frombuffer(await face2.read(), np.uint8), cv2.IMREAD_COLOR)

    result, score, boxes1, boxes2 = verify_faces(img1, img2)

    return {
        "verification_result": result,
        "similarity_score": score,
        "boxes_image1": boxes1,
        "boxes_image2": boxes2
    }
