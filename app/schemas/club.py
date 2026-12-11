from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.user import SummaryUser
from app.schemas.common import PaginatedResponseMetadata

class SummaryClub(BaseModel):
    id: str
    name: str
    profile_picture_url: str | None = None
    member_count: int
    private: bool

class DetailedClub(BaseModel):
    id: str
    name: str
    profile_picture_url: str | None = None
    banner_picture_url: str | None = None
    description: str
    member_count: int
    private: bool
    owner_id: str
    created_at: datetime
    admins: list[str]
    member_count: int
    tags: list[str]
    is_member: bool = False
    pending_join_request: bool = False
    pending_invite_request: bool = False
    
class ClubLeaderboardEntry(BaseModel):
    rank: int | None = None
    user: SummaryUser
    distance: float = 0.0
    time: int = 0
    elev_gain: float = 0.0
    avg_pace: float | None = None
    longest_distance: float = 0.0
    longest_time: int = 0
    
class PaginatedLeaderboardResponse(BaseModel):
    pagination: PaginatedResponseMetadata
    items: list[ClubLeaderboardEntry]
    viewer_summary: ClubLeaderboardEntry | None = None 
    
class PaginatedMemberResponse(BaseModel):
    pagination: PaginatedResponseMetadata
    items: list[SummaryUser]
    
class CreateClubRequest(BaseModel):
    name: str
    description: str = ""
    private: bool = False
    tags: list[str] = Field(default_factory=list)
    
class UpdateClubPreferencesRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    profile_picture_url: str | None = None
    banner_picture_url: str | None = None
    private: bool | None = None
    tags: list[str] | None = None
    
class PaginatedClubsResponse(BaseModel):
    pagination: PaginatedResponseMetadata
    items: list[SummaryClub]