from __future__ import annotations 
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Boolean, DateTime, Integer, func

class Base(DeclarativeBase):
    pass

class Email(Base):
    __tablename__ = "emails"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    sender: Mapped[str] = mapped_column(String, nullable=False)
    recipient: Mapped[str] = mapped_column(String, nullable=False)

    subject: Mapped[str] = mapped_column(String, nullable=False)
    body: Mapped[str] = mapped_column(String, nullable=False)

    timestamp: Mapped = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    read: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
