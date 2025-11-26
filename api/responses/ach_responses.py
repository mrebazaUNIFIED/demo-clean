from pydantic import BaseModel
from typing import Optional

class ExtractionACHResponse(BaseModel):
    ACHAccountNumber: Optional[str] = None
    ACHBankAccountType: Optional[str] = None
    ACHPaymentDay: Optional[str] = None
    ACHReceivingDFI: Optional[str] = None