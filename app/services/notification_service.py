from app.schemas.notification import (
    NotificationPayload,
    NotificationTarget
)
from app.schemas.notification import Notification as NotificationSchema
from app.models.social import (
    Notification
)
from sqlalchemy import select
from sqlalchemy.orm import Session

class NotificationService:
    def create(self, db: Session, user_id: str, type: str, sender_id: str | None, payload: dict) -> Notification:
        notif = Notification(
            user_id=user_id,
            type=type,
            sender_id=sender_id,
            payload=payload
        )
        db.add(notif)
        db.flush
        return notif
    
    def list(self, db: Session, user_id: str, page: int, per_page: int):
        return(
            select(Notification)
            .where(Notification.user_id == user_id)
            .order_by(Notification.created_at.desc())
        )