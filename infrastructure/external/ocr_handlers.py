import cv2
import numpy as np
from ultralytics import YOLO
from doctr.models import ocr_predictor
import re
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from contextlib import redirect_stderr
import os
from transformers.utils import logging
from pathlib import Path

logging.set_verbosity_error()

CONFIDENCE = 0.25
DOCTR_PREDICTOR = ocr_predictor(det_arch='db_resnet50', reco_arch='crnn_vgg16_bn', pretrained=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_CACHE_DIR = Path.home() / ".fci_models_cache"

# Cargar TrOCR models (una vez)
with open(os.devnull, 'w') as f, redirect_stderr(f):
    processor_printed = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model_printed = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-printed").to(device).eval()
    processor_hand = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    model_hand = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(device).eval()

def detect_unique_classes(images: list, model_path: str) -> list:
    model = YOLO(model_path)
    all_raw_detections = []
    for page_num, img in enumerate(images, 1):
        results = model(img, conf=CONFIDENCE, verbose=False)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                detection = {
                    'class': cls_name, 'confidence': conf, 'bbox': [x1, y1, x2, y2],
                    'page': page_num, 'page_index': page_num - 1
                }
                all_raw_detections.append(detection)
    
    best_detections = {}
    for det in all_raw_detections:
        cls_name = det['class']
        if cls_name not in best_detections or det['confidence'] > best_detections[cls_name]['confidence']:
            best_detections[cls_name] = det
    return list(best_detections.values())

def extract_field_data(images: list, detection: dict, field_type: str) -> str:
    page_idx = detection['page_index']
    x1, y1, x2, y2 = detection['bbox']
    img = images[page_idx]
    roi = img[y1:y2, x1:x2]

    if field_type == 'bankType':
        return extract_bank_type(roi)
    elif field_type == 'paymentDay':
        return extract_payment_day(roi)
    elif field_type == 'routing':
        return process_label_value(roi, "routing").get("routing")
    elif field_type == 'account':
        return process_label_value(roi, "account").get("account")
    return None

def extract_bank_type(roi_image: np.ndarray) -> str:
    if len(roi_image.shape) == 3:
        gray = cv2.cvtColor(roi_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = roi_image.copy()
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    marked_checkboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if 10 < area < 500:
            aspect_ratio = w / float(h) if h > 0 else 0
            if 0.5 < aspect_ratio < 2.0:
                roi = thresh[y:y+h, x:x+w]
                if roi.size > 0:
                    filled_ratio = cv2.countNonZero(roi) / (w * h)
                    if filled_ratio > 0.3:
                        marked_checkboxes.append({'x': x, 'y': y, 'w': w, 'h': h, 'filled': filled_ratio})
    if not marked_checkboxes:
        return None
    roi_width = roi_image.shape[1]
    leftmost_checkbox = min(marked_checkboxes, key=lambda cb: cb['x'])
    return 'Checking' if leftmost_checkbox['x'] < roi_width * 0.5 else 'Saving'

def extract_payment_day(roi_image: np.ndarray) -> str:
    try:
        result = DOCTR_PREDICTOR([roi_image])
        full_text = ''
        json_export = result.export()
        for page in json_export['pages']:
            for block in page['blocks']:
                for line in block['lines']:
                    for word in line['words']:
                        full_text += word['value'] + ' '
                    full_text += '\n'
        day_patterns = [
            r'\b(\d{1,2})(st|nd|rd|th|ST|ND|RD|TH)\b',
            r'\b(1st|1ST|2nd|2ND|15th|15TH|30th|30TH)\b'
        ]
        for pattern in day_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            if matches:
                day_value = ''.join(matches[0]) if isinstance(matches[0], tuple) else matches[0]
                return day_value
        return None
    except Exception:
        return 'ERROR'

def improve_tone(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def classify_text_type(cv2_image: np.ndarray) -> str:
    gray = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    variance = np.var(gray)
    return "handwritten" if edge_density > 0.07 or variance > 800 else "printed"

def clean_numbers(text: str) -> str:
    replacements = {'O': '0', 'o': '0', 'I': '1', 'l': '1', '|': '1', '/': '1', ',': '', '. ': '', ' ': '', '‘': '1', '“': '1'}
    for k, v in replacements.items():
        text = text.replace(k, v)
    return ''.join([c for c in text if c.isdigit()])

def ocr_trocr(cv2_image: np.ndarray, type_: str) -> str:
    pil_image = Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
    try:
        if type_ == "printed":
            processor = processor_printed
            model = model_printed
        else:
            processor = processor_hand
            model = model_hand
        pixel_values = processor(images=pil_image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=64)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return ' '.join(text.split()) if text else ""
    except Exception as e:
        print(f"Error TrOCR ({type_}): {e}")
        return ""

def process_label_value(input_image, type_: str) -> dict:
    if isinstance(input_image, str):
        if not os.path.exists(input_image):
            print(f"No existe la imagen: {input_image}")
            return {type_: None}
        image = cv2.imread(input_image)
    else:
        image = input_image

    if image is None or image.size == 0:
        print("Imagen vacía o inválida")
        return {type_: None}

    improved_image = improve_tone(image)
    model = YOLO(str(MODEL_CACHE_DIR / "ach_detectorlabel_111025.pt"))
    results = model.predict(source=improved_image, conf=CONFIDENCE, verbose=False)

    best_conf = 0
    best_value = ""
    for result in results:
        for box in result.boxes:
            class_ = result.names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = improved_image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if class_ == "value" and conf > best_conf:
                text_type = classify_text_type(crop)
                ocr_text = ocr_trocr(crop, text_type)
                ocr_text = clean_numbers(ocr_text)
                if ocr_text:
                    best_value = ocr_text
                    best_conf = conf
    return {type_: best_value if best_value else None}