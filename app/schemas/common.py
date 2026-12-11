from pydantic import BaseModel, ConfigDict, Field

class BaseSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

class PaginatedRequest(BaseModel):
    page: int = Field(default=1, ge=1)
    per_page: int = Field(default=20, ge=1, le=100)
    sort_order: str = "newest"

class CursorPaginationRequest(BaseModel):
    cursor: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    sort_order: str | None = "newest"

class PaginatedResponseMetadata(BaseModel):
    page: int
    per_page: int
    total_items: int
    total_pages: int

class SuccessResponse(BaseModel):
    success: bool = True
    error_message: str | None = None

class DynamicActivityMetric(BaseModel):
    key: str
    value: float
    source: str
    unit: str
    display_name: str

class DynamicDistributionBucket(BaseModel):
    min_value: float
    max_value: float
    time_seconds: int

class DynamicActivityDistribution(BaseModel):
    key: str
    display_name: str
    unit: str
    buckets: list[DynamicDistributionBucket]

class ZoneData(BaseModel):
    zone_index: int
    min_value: float
    max_value: float
    time_seconds: int

class DynamicActivityZone(BaseModel):
    key: str
    display_name: str
    unit: str
    reference_value: float | None = None
    reference_name: str | None = None
    zones: list[ZoneData]

class Message(BaseModel):
    detail: str