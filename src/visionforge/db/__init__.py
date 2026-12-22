from datetime import datetime, timezone
from sqlalchemy import JSON, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from ..core.config import DATABASE_URL

engine = create_engine(DATABASE_URL)
Session = sessionmaker(engine)
now = lambda: datetime.now(timezone.utc)

class Base(DeclarativeBase):
    pass

class Inspection(Base):
    __tablename__ = "inspections"
    id: Mapped[str] = mapped_column(primary_key=True)
    pcb_subset: Mapped[str]
    image_path: Mapped[str]
    anomaly_status: Mapped[str | None]
    anomaly_score: Mapped[float | None]
    findings: Mapped[list] = mapped_column(JSON, default=list)
    report: Mapped[dict | None] = mapped_column(JSON)
    review: Mapped[dict | None] = mapped_column(JSON)
    versions: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(default=now)

class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[str]
    event: Mapped[str]
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=now)

def init_db():
    Base.metadata.create_all(engine)
