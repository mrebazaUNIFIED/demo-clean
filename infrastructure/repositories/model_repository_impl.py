from pathlib import Path
from domain.repositories.model_repository import ModelRepository
# Asumiendo fci_common del original; adáptalo si es necesario
from fci_common import model_loader

ACH_MODELS = ["ach_detector_111025_v1.pt", "ach_detectorlabel_111025.pt"]
MODEL_CACHE_DIR = Path.home() / ".fci_models_cache"

class ModelRepositoryImpl(ModelRepository):
    def load_models(self):
        model_paths = {}
        for name in ACH_MODELS:
            model_path = MODEL_CACHE_DIR / name
            if not model_path.exists():
                print(f"Descargando modelo {name} desde Azure...")
                model_loader.load_model(name)
            else:
                print(f"Modelo {name} ya disponible en caché.")
            model_paths[name] = model_path
        return model_paths