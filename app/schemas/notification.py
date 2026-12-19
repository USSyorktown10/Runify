from pydantic import BaseModel
from datetime import datetime

from app.schemas.user import SummaryUser
from app.schemas.common import PaginatedResponseMetadata

class NotificationPayload(BaseModel):
    follower_id: str | None = None
    activity_id: str | None = None
    comment_id: str | None = None
    club_id: str | None = None
    post_id: str | None = None
    
class NotificationTarget(BaseModel): #summary source of notification
    id: str
    kind: str #club, post, comment, activity
    title: str
    subtitle: str | None = None
    details: str | None = None
    image_url: str | None = None
    activity_type: str | None = None
    
class Notification(BaseModel):
    id: str
    type: str #follow, activity, comment, club, post
    is_read: bool = False
    created_at: datetime
    sender_id: str | None = None #who done it
    sender: SummaryUser | None = None #who done it pt2
    message: str
    link_path: str
    target: NotificationTarget | None = None
    payload: NotificationPayload
    
class PaginatedNotificationResponse(BaseModel):
    pagination: PaginatedResponseMetadata
    items: list[Notification]
    
class UnreadCountResponse(BaseModel):
    unread_count: int
    
class MarkReadRequest(BaseModel):
    notification_ids: list[str]