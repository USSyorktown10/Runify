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
)
from app.models.social import (
    Like
)
from app.schemas.common import (
    DynamicActivityMetric
)
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.core.security import get_password_hash, verify_password
from app.models.user import User
from app.schemas.auth import SignupRequest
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

    