from dataclasses import dataclass
from typing import Optional

@dataclass
class ExtractedACHData:
    ACHAccountNumber: Optional[str] = None
    ACHBankAccountType: Optional[str] = None
    ACHPaymentDay: Optional[str] = None
    ACHReceivingDFI: Optional[str] = None