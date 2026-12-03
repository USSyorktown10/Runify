from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.activity import SummaryActivity
from app.schemas.user import SummaryUser

class Comment(BaseModel):
    id: str
    author: SummaryUser
    text: str
    created_at: datetime
    like_count: int
    is_liked: bool
    
class Post(BaseModel):
    id: str
    author: SummaryUser
    title: str | None = None
    text: str
    media: list[str] | None = None
    created_at: datetime
    like_count: int
    comment_count: int
    is_liked: bool
    
class UpdatePostRequest(BaseModel):
    title: str | None = None
    text: str | None = None
    media: list[str] | None = None
    
class CreatePostRequest(BaseModel):
    title: str | None = None
    text: str
    media: list[str] | None = None