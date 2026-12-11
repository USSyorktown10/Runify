from app.models.activity import (
    Activity,
    ActivityMetric,
    ActivitySplit,
    ActivityStreams,
    Upload,
)
from app.schemas.activity import (
    DetailedActivity,
    Lap,
    PowerCurve,
    Split,
    Stream,
    SummaryActivity,
    PowerCurveValues,
    CreateActivityRequest,
    UpdateActivityRequest
)
from app.models.user import UserPreferences
from app.models.social import Like
from app.schemas.common import (
    DynamicActivityMetric,
    DynamicActivityDistribution,
    DynamicActivityZone
)
from datetime import datetime
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from app.core.security import get_password_hash, verify_password
from app.models.user import User
from app.schemas.auth import SignupRequest
from app.services.metrics_engine.formulas import power_curve as calculate_power_curve

class ActivityService:
    
    def _is_liked(self, db: Session, user_id: str | None, activity_id: str) -> bool:
        if not user_id:
            return False
        return db.scalar(
            select(Like).where(
                Like.user_id == user_id,
                Like.target_type == "activity",
                Like.target_id == activity_id,
            )
        ) is not None
    
    def _summary_metrics(self, metrics: list[ActivityMetric]) -> list[DynamicActivityMetric]:
        common = {"distance", "avg_speed", "avg_hr", "elevation_gain", "vo2_max"}
        return [
            DynamicActivityMetric(
                key=m.key, value=m.value, source=m.source, unit=m.unit, display_name=m.display_name
            )
            for m in metrics
            if m.key in common
        ]
    
    def to_summary(self, db: Session, activity: Activity, viewer_id: str | None) -> SummaryActivity:
        return SummaryActivity(
            id=activity.id,
            user_id=activity.user_id,
            name=activity.name,
            activity_type=activity.activity_type,
            distance=activity.distance,
            moving_time=activity.moving_time,
            start_date=activity.start_date,
            polyline_summary=activity.polyline_summary,
            device_name=activity.device_name,
            visibility=activity.visibility,
            metrics_visibility=activity.metrics_visiblity,
            like_count=activity.like_count,
            comment_count=activity.comment_count,
            is_liked=self._is_liked(db, viewer_id, activity.id),
            metrics=self._summary_metrics(activity.metrics)
        )

    def to_detailed(self, db: Session, activity: Activity, viewer_id: str | None) -> DetailedActivity:
        return DetailedActivity(
            id=activity.id,
            user_id=activity.user_id,
            name=activity.name,
            description=activity.description,
            activity_type=activity.activity_type,
            distance=activity.distance,
            moving_time=activity.moving_time,
            elapsed_time=activity.elapsed_time,
            start_date=activity.start_date,
            polyline=activity.polyline,
            device_name=activity.device_name,
            gear_id=activity.gear_id,
            perceived_effort=activity.perceived_effort,
            visibility=activity.visibility,
            metrics_visibility=activity.metrics_visiblity,
            like_count=activity.like_count,
            comment_count=activity.comment_count,
            is_liked=self._is_liked(db, viewer_id, activity.id),
            metrics=[
                DynamicActivityMetric(key=m.key, value=m.value, source=m.source, unit=m.unit, display_name=m.display_name)
                for m in activity.metrics
            ],
            distributions=[
                DynamicActivityDistribution(key=d.key, display_name=d.display_name, unit=d.unit, buckets=d.buckets)
                for d in activity.distributions
            ],
            zones=[
                DynamicActivityZone(key=z.key, display_name=z.display_name, unit=z.unit, reference_value=z.reference_value, reference_name=z.reference_name, zones=z.zones)
                for z in activity.zones
            ],
            laps=[
                Lap(id=l.id, lap_index=l.lap_index, name=l.name, start_date=l.start_date, elapsed_time=l.elapsed_time, moving_time=l.moving_time, distance=l.distance, average_speed=l.average_speed)
                for l in activity.laps
            ],
            splits=[
                Split(
                    index=s.index,
                    distance=s.distance,
                    elapsed_time=s.elapsed_time,
                    elevation_difference=s.elevation_difference,
                    average_speed=s.average_speed,
                    metrics=[
                        DynamicActivityMetric(
                            key=m.key,
                            value=m.value,
                            source=m.source,
                            unit=m.unit,
                            display_name=m.display_name,
                        )
                        for m in s.metrics
                    ],
                )
                for s in activity.splits
            ]
        )
        
    #keep viewer id for visibility for now (update later for pref)
    def list_activities(self, db: Session, user_id: str, viewer_id: str | None, page: int, per_page: int, sort_order: str):
        stmt = (
            select(Activity)
            .options(selectinload(Activity.metrics))
            .where(Activity.user_id == user_id)
        )
        if sort_order == "oldest":
            stmt.order_by(Activity.start_date.asc())            
        elif sort_order == "fastest":
            stmt.order_by((Activity.elapsed_time / Activity.distance).desc())
        elif sort_order == "longest":
            stmt.order_by(Activity.distance.desc())
        else:
            stmt.order_by(Activity.start_date.desc())
        return stmt
        
    def create_manual(self, db: Session, user_id: str, data: dict) -> tuple[bool, str | None, str | None]:
        preferences = db.query(UserPreferences).filter_by(user_id=user_id).first()
        activity = Activity(
            user_id=user_id,
            name=data["name"],
            description=data.get("description", ""),
            activity_type=data.get("activity_type", "run"),
            distance=data["distance"],
            moving_time=data["moving_time"],
            elapsed_time=data["elapsed_time"],
            start_date=datetime.fromisoformat(data["start_date"]),
            gear_id=data.get("gear_id"),
            perceived_effort=data.get("perceived_effort"),
            visibility=data.get("visibility") or (preferences.activity_visibility if preferences else "followers"),
            metrics_visibility=data.get("metrics_visibility") or (preferences.metrics_visibility if preferences else "followers"),
        )
        db.add(activity)
        db.flush()
        for m in data.get("metrics", []):
            db.add(
                ActivityMetric(
                    activity_id=activity.id,
                    key=m["key"] if isinstance(m, dict) else m.key,
                    value=m["value"] if isinstance(m, dict) else m.value,
                    source=m.get("source", "raw") if isinstance(m, dict) else m.source,
                    unit=m.get("unit", "") if isinstance(m, dict) else m.unit,
                    display_name=m.get("display_name", m["key"]) if isinstance(m, dict) else m.display_name,
                )
            )
        db.commit()
        return True, activity.id, None
    
    #add something with visibility permissions, not sure if thats processed here or elsewhere
    def get_activity(self, db: Session, viewer_id: str | None, activity_id: str) -> Activity:
        activity=db.scalar(
            select(Activity)
            .options(
                selectinload(Activity.metrics),
                selectinload(Activity.distributions),
                selectinload(Activity.zones),
                selectinload(Activity.laps),
                selectinload(Activity.splits).selectinload(ActivitySplit.metrics),
            )
            .where(Activity.id == activity_id)
        )
        if not activity:
            raise FileNotFoundError("Activity not found")
        
        viewer_prefs = None #use for imperial vs metric
        if viewer_id:
            viewer_prefs = db.scalar(
                select(UserPreferences).where(UserPreferences.user_id == viewer_id)
            )
        return activity
    
    def update(self, db: Session, activity_id: str, user_id: str, data: dict) -> tuple[bool, str | None]:
        activity = self.get_activity(db, None, activity_id)
        if activity.user_id != user_id:
            return False, "Aint your account big dawg"
        for field in ("name", "description", "gear_id", "visibility", "metrics_visibility"):
            if field in data and data[field] is not None:
                setattr(activity, field, data[field])
        db.commit()
        return True, None
    
    def delete(self, db: Session, activity_id: str, user_id: str) -> tuple[bool, str | None]:
        activity = self.get_activity(db, None, activity_id)
        if activity.user_id != user_id:
            return False, "Aint your account big dawg"
        db.delete(activity)
        db.commit()
        return True, None
    
    def get_streams(self, db: Session, activity_id: str, keys: list[str], resolution: str) -> list[Stream]:
        stmt = select(ActivityStreams).where(
            ActivityStreams.activity_id == activity_id,
            ActivityStreams.resolution == resolution, 
        )
        if keys:
            stmt = stmt.where(ActivityStreams.metric_key.in_(keys))
        streams = db.scalars(stmt).all()
        return[
            Stream(
                metric_key=s.metric_key,
                stream_type=s.stream_type,
                data=s.data,
                axis=s.axis,
                axis_type=s.axis_type,
                original_size=s.original_size,
                resolution=s.resolution,
            )
            for s in streams
        ]
    
    def get_power_curve(self, db: Session, activity_id: str) -> PowerCurve:
        stream = db.scalar(
            select(ActivityStreams).where(
                ActivityStreams.activity_id == activity_id,
                ActivityStreams.metric_key == "power",
                ActivityStreams.resolution == "high",
            )
        )
        if not stream or not stream.data:
            return PowerCurve(curve_values=[])
        values = calculate_power_curve(stream.data)
        return PowerCurve(
            curve_values=[PowerCurveValues(**v) for v in values]
        )
        
    def get_splits(self, db: Session, activity_id: str) -> list[Split]:
        splits = db.scalars(
            select(ActivitySplit).where(ActivitySplit.activity_id == activity_id).order_by(ActivitySplit.index)
        ).all()
        return[
            Split(
                index=s.index,
                distance=s.distance,
                elapsed_time=s.elapsed_time,
                elevation_difference=s.elevation_difference,
                average_speed=s.average_speed,
                metrics=[
                    DynamicActivityMetric(
                        key=m.key,
                        value=m.value,
                        source=m.source,
                        unit=m.unit,
                        display_name=m.display_name,
                    )
                    for m in s.metrics
                ],
            )
            for s in splits
        ]