from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.common import (
    BaseSchema, 
    DynamicActivityMetric, 
    DynamicActivityDistribution,
    DynamicActivityZone
)

class SummaryActivity(BaseModel):
    id: str
    user_id: str
    name: str
    activity_type: str
    distance: float #km
    moving_time: int
    start_date: datetime
    polyline_summary: str | None = None
    device_name: str = ""
    visibility: str
    metrics_visibility: str
    like_count: int
    comment_count: int
    is_liked: bool
    metrics: list[DynamicActivityMetric]
    
class DetailedActivity(BaseModel):
    id: str
    user_id: str
    name: str
    description: str
    activity_type: str
    distance: float
    moving_time: int
    elapsed_time: int
    start_date: datetime
    polyline: str | None = None
    device_name: str
    gear_id: str | None
    perceived_effort: int | None
    visibility: str
    metrics_visibility: str
    like_count: int
    comment_count: int
    is_liked: bool
    metrics: list[DynamicActivityMetric]
    distributions: list[DynamicActivityDistribution]
    zones: list[DynamicActivityZone]
    laps: list["Lap"]
    splits: list["Split"]
    
class Lap(BaseModel):
    id: str
    lap_index: int
    name: str
    start_date: datetime
    elapsed_time: int
    moving_time: int
    distance: float
    average_speed: float
    
class Split(BaseModel):
    index: int
    distance: float
    elapsed_time: int
    elevation_difference: float
    average_speed: float
    metrics: list[DynamicActivityMetric]
    
class PowerCurveValues(BaseModel):
    time_interval_seconds: int
    power_watts: float
    
class PowerCurve(BaseModel):
    curve_values: list[PowerCurveValues]
    
class Stream(BaseModel):
    metric_key: str
    stream_type: str
    data: list[float]
    axis: list[float]
    axis_type: str
    original_size: int = 0
    resolution: str = "high"
    
class GetStreamRequest(BaseModel):
    streams: list[str] = Field(default_factory=list)
    resolution: str = "high"
    start_date: datetime | None = None
    end_date: datetime | None = None
    
class CreateActivityRequest(BaseModel):
    name: str
    activity_type: str = "run"
    start_date: datetime
    elapsed_time: int
    distance: float
    description: str = ""
    perceived_effort: int | None = None
    gear_id: str | None = None
    visibility: str | None = None
    metrics_visibility: str | None = None
    metrics: list[DynamicActivityMetric] = Field(default_factory=list)
    
class UpdateActivityRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    gear_id: str | None = None
    visibility: str | None = None
    metrics_visibility: str | None = None
    
class CropActivityRequest(BaseModel):
    start_index: int
    end_index: int