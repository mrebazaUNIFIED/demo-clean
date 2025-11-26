import os
import cv2
import numpy as np
import fitz
import ocrmypdf
import shutil

DPI = 300

def correct_pdf_orientation(pdf_path: str, threshold: float = 3.0) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")
    
    directory = os.path.dirname(pdf_path)
    file_name = os.path.basename(pdf_path)
    temp_path = os.path.join(directory, f"_temp_{file_name}")
    
    try:
        ocrmypdf.ocr(
            pdf_path, temp_path, rotate_pages=True, rotate_pages_threshold=threshold,
            deskew=True, skip_text=True, progress_bar=False, quiet=True
        )
        shutil.move(temp_path, pdf_path)
        return pdf_path
    except ocrmypdf.exceptions.PriorOcrFoundError:
        ocrmypdf.ocr(
            pdf_path, temp_path, rotate_pages=True, rotate_pages_threshold=threshold,
            deskew=True, redo_ocr=True, progress_bar=False, quiet=True
        )
        shutil.move(temp_path, pdf_path)
        return pdf_path
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return pdf_path

def pdf_to_images(pdf_path: str, dpi: int = DPI) -> list:
    images = []
    doc = fitz.open(pdf_path)
    for page_num in range(doc.page_count):
        page = doc[page_num]
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        images.append(img)
    doc.close()
    return images