from fastapi import APIRouter, HTTPException, Form
import os
import json

from application.use_cases.extract_ach_data_use_case import ExtractACHDataUseCase
from infrastructure.repositories.model_repository_impl import ModelRepositoryImpl
from infrastructure.external.pdf_processors import correct_pdf_orientation, pdf_to_images
from infrastructure.external.ocr_handlers import detect_unique_classes, extract_field_data
from api.responses.ach_responses import ExtractionACHResponse

router = APIRouter(prefix="/api/services/ach")

# Inyección de dependencias
model_repo = ModelRepositoryImpl()
use_case = ExtractACHDataUseCase(
    model_repo=model_repo,
    pdf_to_images_func=pdf_to_images,
    correct_orientation_func=correct_pdf_orientation,
    detect_unique_classes_func=detect_unique_classes,
    extract_field_data_func=extract_field_data
)

@router.post("/extract", response_model=ExtractionACHResponse)
async def extract_document_data(path: str = Form(...)):
    if not path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="El archivo debe ser un PDF")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Archivo no encontrado: {path}")
    try:
        json_result = use_case.execute(path)
        if not json_result:
            raise HTTPException(status_code=500, detail="No se pudo procesar el documento ACH")
        result_dict = json.loads(json_result)
        return ExtractionACHResponse(**result_dict)
    except Exception as e:
        print(f"Error procesando ACH {path}: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando documento ACH: {str(e)}")