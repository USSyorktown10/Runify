from datetime import datetime, timezone
from sqlalchemy import (
    DateTime, 
    ForeignKey, 
    String, 
    Text, 
    Float, 
    Integer,
    DateTime,
    Boolean,
    JSON,
    func,
    CheckConstraint
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base, new_uuid

class Activity(Base):
    __tablename__ = "activities"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), default="Untitled Run")
    description: Mapped[str] = mapped_column(Text, default="")
    activity_type: Mapped[str] = mapped_column(String(32), default="run")
    distance: Mapped[float] = mapped_column(Float, default=0.0)
    moving_time: Mapped[int] = mapped_column(Integer, default=0)
    elapsed_time: Mapped[int] = mapped_column(Integer, default=0)
    start_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    polyline: Mapped[str] = mapped_column(Text, default="")
    polyline_summary: Mapped[str] = mapped_column(Text, default="")
    device_name: Mapped[str] = mapped_column(String(128), default="")
    gear_id: Mapped[str | None] = mapped_column(ForeignKey("gear.id", ondelete="SET NULL"), nullable=True)
    perceived_effort: Mapped[int | None] = mapped_column(Integer, nullable=True)
    visibility: Mapped[str] = mapped_column(String(16), default="followers")
    metrics_visiblity: Mapped[str] = mapped_column(String(16), default="followers")
    like_count: Mapped[int] = mapped_column(Integer, default=0)
    comment_count: Mapped[int] = mapped_column(Integer, default=0)
    raw_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    metrics: Mapped[list["ActivityMetric"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    distributions: Mapped[list["ActivityDistribution"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    zones: Mapped[list["ActivityZones"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    streams: Mapped[list["ActivityStreams"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    laps: Mapped[list["ActivityLap"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    splits: Mapped[list["ActivitySplit"]] = relationship(back_populates="activity", cascade="all, delete-orphan")
    
    
class ActivityMetric(Base):
    __tablename__ = "activity_metrics"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    activity_id: Mapped[str | None] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True, nullable=True)
    split_id: Mapped[str | None] = mapped_column(ForeignKey("activity_splits.id", ondelete="CASCADE"), index=True, nullable=True)
    key: Mapped[str] = mapped_column(String(64), index=True)
    value: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))
    unit: Mapped[str] = mapped_column(String(32))
    display_name: Mapped[str] = mapped_column(String(128))
    activity: Mapped["Activity | None"] = relationship(back_populates="metrics")
    split: Mapped["ActivitySplit | None"] = relationship(back_populates="metrics")
    __table_args__ = (
        CheckConstraint(
            "(activity_id IS NOT NULL)::int + (split_id IS NOT NULL)::int = 1",
            name="ck_activity_metric_single_parent",
        ),
    )
    
class ActivityDistribution(Base):
    __tablename__ = "activity_distribution"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    activity_id: Mapped[str] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True)
    key: Mapped[str] = mapped_column(String(64), index=True)
    display_name: Mapped[str] = mapped_column(String(128))
    unit: Mapped[str] = mapped_column(String(32))
    buckets: Mapped[list] = mapped_column(JSON, default=list)
    activity: Mapped["Activity"] = relationship(back_populates="distribution")
    
class ActivityZones(Base):
    __tablename__ = "activity_zones"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    key: Mapped[str] = mapped_column(String(64), index=True) #I need key for zone service to schema... might find fix
    activity_id: Mapped[str] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True)
    display_name: Mapped[str] = mapped_column(String(128))
    unit: Mapped[str] = mapped_column(String(32))
    reference_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    zones: Mapped[list] = mapped_column(JSON, default=list)
    activity: Mapped["Activity"] = relationship(back_populates="zones")
    
class ActivityStreams(Base):
    __tablename__ = "activity_streams"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    activity_id: Mapped[str] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True)
    metric_key: Mapped[str] = mapped_column(String(64), index=True)
    stream_type: Mapped[str] = mapped_column(String(16))
    axis_type: Mapped[str] = mapped_column(String(16))
    resolution: Mapped[str] = mapped_column(String(16))
    original_size: Mapped[int] = mapped_column(Integer, default=0)
    data: Mapped[list] = mapped_column(JSON, default=list)
    axis: Mapped[list] = mapped_column(JSON, default=list)
    activity: Mapped["Activity"] = relationship(back_populates="streams")
    
class ActivityLap(Base):
    __tablename__ = "activity_laps"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    activity_id: Mapped[str] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True)
    lap_index: Mapped[int] = mapped_column(Integer, default=0)
    name: Mapped[str] = mapped_column(String(128), default="")
    start_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    elapsed_time: Mapped[int] = mapped_column(Integer)
    moving_time: Mapped[int] = mapped_column(Integer)
    distance: Mapped[float] = mapped_column(Float)
    average_speed: Mapped[float] = mapped_column(Float)
    activity: Mapped["Activity"] = relationship(back_populates="laps")
    
class ActivitySplit(Base):
    __tablename__ = "activity_splits"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    activity_id: Mapped[str] = mapped_column(ForeignKey("activities.id", ondelete="CASCADE"), index=True)
    index: Mapped[int] = mapped_column(Integer, default=0)
    distance: Mapped[float] = mapped_column(Float)
    elapsed_time: Mapped[int] = mapped_column(Integer)
    elevation_difference: Mapped[float] = mapped_column(Float, default=0.0)
    average_speed: Mapped[float] = mapped_column(Float)
    metrics: Mapped[list["ActivityMetric"]] = relationship(back_populates="splits", cascade="all, delete-orphan")
    activity: Mapped["Activity"] = relationship(back_populates="splits")
    
class Upload(Base):
    __tablename__ = "uploads"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    file_path: Mapped[str] = mapped_column(String(512))
    file_name: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(32), default="queued")
    activity_id: Mapped[str | None] = mapped_column(ForeignKey("activities.id", ondelete="SET NULL"), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)