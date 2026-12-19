"""Frozen initial durable lifecycle schema."""

"""SQLite durable state. JSON payload columns are integration extension points."""
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from contextlib import contextmanager
from sqlalchemy import (
    MetaData,
    Table,
    Column,
    String,
    Integer,
    JSON,
    ForeignKey,
    UniqueConstraint,
    CheckConstraint,
    create_engine,
    event,
    select,
    func,
)
from sqlalchemy.engine import URL

metadata = MetaData()


def uid():
    return str(uuid4())


def now():
    return datetime.now(timezone.utc).isoformat()


def common():
    return [
        Column("id", String, primary_key=True, default=uid),
        Column("payload", JSON, nullable=False, default=dict),
        Column("created_at", String, nullable=False, default=now),
        Column("updated_at", String, nullable=False, default=now),
    ]


documents = Table(
    "documents",
    metadata,
    *common(),
    Column("paper_id", String, unique=True),
    Column("filename", String),
    Column("status", String, default="pending", nullable=False),
    Column("deleted_at", String),
)
document_versions = Table(
    "document_versions",
    metadata,
    *common(),
    Column(
        "document_id",
        String,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("status", String, default="pending", nullable=False),
    Column("content_hash", String),
    Column("parser", String),
)
index_versions = Table(
    "index_versions",
    metadata,
    *common(),
    Column("status", String, default="pending", nullable=False),
)
settings = Table(
    "settings",
    metadata,
    Column("key", String, primary_key=True),
    Column("value", JSON, nullable=True),
)
sessions = Table(
    "sessions",
    metadata,
    *common(),
    Column("title", String, nullable=False, default="New session"),
)
runs = Table(
    "runs",
    metadata,
    *common(),
    Column(
        "session_id",
        String,
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("question", String, nullable=False),
    Column("mode", String, nullable=False),
    Column("idempotency_key", String),
    Column("status", String, nullable=False, default="pending"),
    Column("index_version_id", String, ForeignKey("index_versions.id")),
    Column("excluded_paper_ids", JSON, nullable=False, default=list),
    Column("result", JSON),
    Column("error", String),
    UniqueConstraint("session_id", "idempotency_key"),
)
messages = Table(
    "messages",
    metadata,
    *common(),
    Column(
        "session_id",
        String,
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("run_id", String, ForeignKey("runs.id", ondelete="CASCADE")),
    Column("role", String, nullable=False),
    Column("content", String, nullable=False),
    UniqueConstraint("run_id", "role"),
)
events = Table(
    "events",
    metadata,
    Column("id", String, primary_key=True, default=uid),
    Column("run_id", String, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("seq", Integer, nullable=False),
    Column("kind", String, nullable=False),
    Column("data", JSON, nullable=False),
    Column("created_at", String, nullable=False, default=now),
    UniqueConstraint("run_id", "seq"),
)
jobs = Table(
    "jobs",
    metadata,
    *common(),
    Column("queue", String, nullable=False),
    Column("kind", String, nullable=False),
    Column("status", String, nullable=False, default="pending"),
    Column("attempts", Integer, nullable=False, default=0),
    Column("max_attempts", Integer, nullable=False, default=3),
    Column("dispatch_state", String, nullable=False, default="pending"),
    Column("dispatched_at", String),
    Column("heartbeat_at", String),
    Column("claim_token", String),
    Column("started_at", String),
    Column("finished_at", String),
    Column("error", String),
    CheckConstraint(
        "status IN ('pending','running','succeeded','failed','interrupted')"
    ),
)


from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    metadata.create_all(op.get_bind())


def downgrade():
    metadata.drop_all(op.get_bind())
