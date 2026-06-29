import cv2
import numpy as np
from fastapi import HTTPException, UploadFile


async def decode_upload(file: UploadFile) -> np.ndarray:
    """Read an uploaded image/frame and return a BGR numpy array."""
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image — send JPEG or PNG.")
    return img
