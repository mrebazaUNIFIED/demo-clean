from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

class ModelRepository(ABC):
    @abstractmethod
    def load_models(self) -> Dict[str, Path]:
        """Carga y retorna paths de modelos ACH."""
        pass