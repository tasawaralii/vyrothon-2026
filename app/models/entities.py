from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Image(Base):
    __tablename__ = "images"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    mappings: Mapped[list["ImageIdentity"]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan",
    )


class Identity(Base):
    __tablename__ = "identities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    grab_id: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, index=True)
    embedding: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    mappings: Mapped[list["ImageIdentity"]] = relationship(
        back_populates="identity",
        cascade="all, delete-orphan",
    )


class ImageIdentity(Base):
    __tablename__ = "image_identities"
    __table_args__ = (
        UniqueConstraint(
            "image_id",
            "identity_id",
            "box_top",
            "box_right",
            "box_bottom",
            "box_left",
            name="uq_image_identity_box",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("images.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    identity_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("identities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    box_top: Mapped[int] = mapped_column(Integer, nullable=False)
    box_right: Mapped[int] = mapped_column(Integer, nullable=False)
    box_bottom: Mapped[int] = mapped_column(Integer, nullable=False)
    box_left: Mapped[int] = mapped_column(Integer, nullable=False)
    match_distance: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    image: Mapped[Image] = relationship(back_populates="mappings")
    identity: Mapped[Identity] = relationship(back_populates="mappings")
