from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.club import SummaryClub
from app.schemas.user import SummaryUser

class Comment(BaseModel):
    id: str
    author: SummaryUser
    target_type: str #post vs activity
    target_id: str #activity vs post ID
    text: str
    created_at: datetime
    like_count: int
    is_liked: bool = False
    
# potential future problem: tags, pins
#type may come later for events and polls
class Post(BaseModel):
    id: str
    author: SummaryUser
    club: SummaryClub | None = None
    club_role: str | None = None
    title: str | None = None
    text: str
    media: list[str] | None = None
    created_at: datetime
    like_count: int
    comment_count: int
    is_liked: bool = False
    
class Like(BaseModel):
    id: str
    user_id: str
    target_type: str #comment, post, activity
    target_id: str
    created_at: datetime
    
class Follow(BaseModel):
    id: str
    follower_id: str #request maker
    following_id: str #target
    status: str
    created_at: datetime
    
class Block(BaseModel):
    id: str
    blocker_id: str
    blocked_id: str
    created_at: datetime
    
class Report(BaseModel):
    id: str
    reporter_id: str | None = None
    target_type: str #post, user, activity, club
    target_id: str
    reason: str
    details: str
    status: str
    created_at: datetime

class UpdatePostRequest(BaseModel):
    title: str | None = None
    text: str | None = None
    media: list[str] | None = None
    
class CreatePostRequest(BaseModel):
    club_id: str | None = None #posting directly to club
    title: str | None = None
    text: str
    media: list[str] | None = None