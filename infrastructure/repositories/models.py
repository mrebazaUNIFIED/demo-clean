from contextlib import redirect_stderr
import os
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
from PIL import Image
import cv2
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
# Cargar TrOCR models (una vez)
with open(os.devnull, 'w') as f, redirect_stderr(f):
    processor_printed = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model_printed = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-printed").to(device).eval()
    processor_hand = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    model_hand = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(device).eval()

def printed(cv2_image: np.ndarray, type_: str) -> str:
    pil_image = Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
    try:
        pixel_values = processor_printed(images=pil_image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model_printed.generate(pixel_values, max_new_tokens=64)
        text = processor_printed.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return ' '.join(text.split()) if text else ""
    except Exception as e:
        print(f"Error TrOCR ({type_}): {e}")
        return ""
    

def hand(cv2_image: np.ndarray, type_: str) -> str:
    pil_image = Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
    try:
        pixel_values = processor_hand(images=pil_image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model_printed.generate(pixel_values, max_new_tokens=64)
        text = model_hand.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return ' '.join(text.split()) if text else ""
    except Exception as e:
        print(f"Error TrOCR ({type_}): {e}")
        return ""