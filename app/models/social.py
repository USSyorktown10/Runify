from datetime import datetime, timezone
from sqlalchemy import (
    DateTime, 
    ForeignKey, 
    String, 
    Text, 
    UniqueConstraint, 
    Integer,
    Boolean,
    JSON,
    func,
    Index
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base, new_uuid
from app.models.user import User

class Comment(Base):
    __tablename__ = "comments"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    author_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    author: Mapped["User"] = relationship("User", foreign_keys=[author_id])
    target_type: Mapped[str] = mapped_column(String(16)) #post vs activity
    target_id: Mapped[str] = mapped_column(String(36), index=True)
    text: Mapped[str] = mapped_column(Text)
    like_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
class Post(Base):
    __tablename__ = "posts"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    author_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    author: Mapped["User"] = relationship("User", foreign_keys=[author_id])
    club_id: Mapped[str | None] = mapped_column(ForeignKey("clubs.id", ondelete="CASCADE"), index=True, nullable=True)
    club_member: Mapped["ClubMember | None"] = relationship("ClubMember", primaryjoin="and_(Post.club_id == ClubMember.club_id, Post.author_id == ClubMember.user_id)", foreign_keys="[Post.club_id, Post.author_id]", viewonly=True)    
    #type for post vs event vs poll? make edit to social schema
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    media: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    like_count: Mapped[int] = mapped_column(Integer, default=0)
    comment_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    
    club: Mapped["Club | None"] = relationship("Club", foreign_keys=[club_id])
    
    #make author id the index if there is no club id, if there is a club id, user id is not index
    __table_args__ = (
        Index(
            "ix_posts_author_id_no_club",
            "author_id",
            postgresql_where=club_id.is_(None),
            sqlite_where=club_id.is_(None),
            mssql_where=club_id.is_(None),
        ),
        Index(
            "ix_posts_club_id",
            "club_id",
            postgresql_where=club_id.is_not(None),
            sqlite_where=club_id.is_not(None),
        ),
    )
    #define if club post and if admin or not
    @property
    def club_role(self) -> str | None:
        return self.club_member.role if self.club_member else None
    
class Like(Base):
    __tablename__ = "likes"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    target_type: Mapped[str] = mapped_column(String(16)) #comment, post, activity
    target_id: Mapped[str] = mapped_column(String(36), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
class Follow(Base):
    __tablename__ = "follows"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    follower_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    following_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="following") #pending, following, denied? probally not denied
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
class Block(Base):
    __tablename__ = "blocks"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    blocker_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    blocked_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
class Report(Base):
    __tablename__ = "reports"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    reporter_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True) #nullable so if account gets deleted, report stays
    target_type: Mapped[str] = mapped_column(String(16))
    target_id: Mapped[str] = mapped_column(String(36))
    reason: Mapped[str] = mapped_column(String(128))
    details: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="pending") #reviewed, etc
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    
class Club(Base):
    __tablename__ = "clubs"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(Text, default="")
    profile_picture_url: Mapped[str] = mapped_column(String(512), default="")
    banner_picture_url: Mapped[str] = mapped_column(String(512), default="")
    private: Mapped[bool] = mapped_column(Boolean, default=False)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    tags: Mapped[list] = mapped_column(JSON, default=list)
    member_count: Mapped[int] = mapped_column(Integer, default=1)
    admin_members: Mapped[list["ClubMember"]] = relationship("ClubMember", primaryjoin="and_(Club.id == ClubMember.club_id, ClubMember.role.in_(('admin', 'owner')))", viewonly=True, overlaps="members")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    members: Mapped[list] = relationship("ClubMember", back_populates="club", cascade="all, delete-orphan")
    
    #feed club schema list of user str
    @property
    def admins(self) -> list[str]:
        return [m.user_id for m in self.admin_members]
    
class ClubMember(Base):
    __tablename__ = "club_members"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    club_id: Mapped[str] = mapped_column(ForeignKey("clubs.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16), default="member")
    joined_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    club: Mapped["Club"] = relationship("Club", back_populates="members")
    
    #protects from double clicks?
    __table_args__ = (
        UniqueConstraint("club_id", "user_id", name="uq_club_member"),
    )
    
class ClubInvite(Base):
    __tablename__ = "club_invites"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    club_id: Mapped[str] = mapped_column(ForeignKey("clubs.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    invited_by: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(16), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        UniqueConstraint("club_id", "user_id", name="uq_club_invite"),
    )
    
class ClubJoinRequest(Base):
    __tablename__ = "club_join_requests"
    
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    club_id: Mapped[str] = mapped_column(ForeignKey("clubs.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        UniqueConstraint("club_id", "user_id", name="uq_club_join_request"),
    )

class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(32)) #follow, activity, comment, club, post
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    sender_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False) #carry NotificationPayload, message, and everything else
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)