import json
from typing import Dict, List
import numpy as np

from domain.entities.ach_entities import ExtractedACHData
from domain.repositories.model_repository import ModelRepository

class ExtractACHDataUseCase:
    def __init__(self, model_repo: ModelRepository, pdf_to_images_func, correct_orientation_func, 
                 detect_unique_classes_func, extract_field_data_func):
        self.model_repo = model_repo
        self.pdf_to_images = pdf_to_images_func
        self.correct_orientation = correct_orientation_func
        self.detect_unique_classes = detect_unique_classes_func
        self.extract_field_data = extract_field_data_func

    def execute(self, pdf_path: str, fix_orientation: bool = True) -> str:
        model_paths = self.model_repo.load_models()
        model_path = str(model_paths["ach_detector_111025_v1.pt"])

        if fix_orientation:
            pdf_path = self.correct_orientation(pdf_path)

        images = self.pdf_to_images(pdf_path)
        detections = self.detect_unique_classes(images, model_path)
        extracted_data = self._extract_fields(images, detections)

        result = ExtractedACHData(
            ACHAccountNumber=extracted_data.get('account'),
            ACHBankAccountType=extracted_data.get('bankType'),
            ACHPaymentDay=extracted_data.get('paymentDay'),
            ACHReceivingDFI=extracted_data.get('routing')
        )
        return json.dumps(result.__dict__, ensure_ascii=False, indent=4)

    def _extract_fields(self, images: List[np.ndarray], detections: List[Dict]) -> Dict[str, str]:
        extracted = {}
        for det in detections:
            cls_name = det['class']
            try:
                value = self.extract_field_data(images, det, cls_name)
                extracted[cls_name] = value
            except Exception:
                extracted[cls_name] = "ERROR"
        return extracted