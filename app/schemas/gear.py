from pydantic import BaseModel
from datetime import datetime

class Gear(BaseModel):
    id: str
    name: str
    brand_name: str
    model_name: str
    gear_type: str
    is_primary: bool
    max_mileage: float
    total_mileage: float
    is_retired: bool
    initial_date: datetime | None
    created_date: datetime
    
class CreateGearRequest(BaseModel):
    name: str
    brand_name: str = ""
    model_name: str = ""
    gear_type: str = "shoes"
    is_primary: bool = True
    initial_date: datetime | None = None
    max_mileage: float = 0.0
    
class UpdateGearRequest(BaseModel):
    name: str | None = None
    is_primary: str | None = None
    is_retired: str | None = None
    max_mileage: float | None = None