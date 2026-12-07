from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.user import SummaryUser

class SummaryClub(BaseModel):
    id: str
    name: str
    profile_picture_url: str
    member_count: int
    private: bool

class DetailedClub(BaseModel):
    id: str
    name: str
    profile_picture_url: str
    banner_picture_url: str
    description: str
    member_count: int
    private: bool
    owner_id: str
    created_at: datetime
    admins: list[str]
    #members: list[str] #may remove for storage, may keep for member list, may keep in other schema
    member_count: int
    tags: list[str]
    is_member: bool = False
    pending_join_request: bool = False
    pending_invite_request: bool = False
    
class ClubLeaderboardEntry(BaseModel):
    club_id: str
    user_id: str
    rank: int
    user: SummaryUser
    week_distance: list[float] #km, list of weeks
    week_time: list[int]
    week_elev_gain: list[float]
    week_pace: list[float] #avg can be determined by set inetrval that frontend designates
    longest_distance: float #all-time
    longest_time: int #all-time    
    
class ClubLeaderboardSummary(BaseModel): #based on one week
    rank: int
    distance: float
    time: int
    elev_gain: float
    pace: float
    
class CreateClubRequest(BaseModel):
    name: str
    description: str = ""
    is_private: bool = False
    tags: list[str] = []
    
class UpdateClubPreferencesRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    profile_picture_url: str | None = None
    banner_picture: str | None = None
    is_private: bool | None = None
    tags: list[str] | None = None