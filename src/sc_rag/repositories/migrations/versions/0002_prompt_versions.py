"""Add immutable prompt revisions and pin pre-existing runs to compatibility defaults."""
from alembic import op
import sqlalchemy as sa
from datetime import datetime, timezone
revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None
DEFAULT_CONFIG = {'assistant': "You are an evidence-grounded stochastic-computing research assistant.\nWrite a coherent natural-language Markdown answer in the user's language: lead with the conclusion,\nthen explain the mechanism or matched comparison dimensions and limitations.\nMerge repeated ideas; preserve differing conditions, quantities and contradictions.", 'fundamentals': 'Answer the exact definition or mechanism directly in accessible language. For a short what-is question, prefer 2-3 short paragraphs, at most about 250 Chinese characters excluding references. Do not introduce equations, density matrices, gates, or advanced subtopics unless needed to answer the question or explicitly requested. Preserve essential conditions and quantities when relevant. Use blank lines between distinct ideas, not one long paragraph.', 'paper_lookup': 'Report only attributes explicitly stated for the named paper or implementation.', 'comparison': 'Compare sources on matched dimensions and keep disagreements or missing fields visible.', 'review_extraction': 'You extract evidence from one stochastic-computing paper.', 'review_synthesis': 'You synthesize validated per-paper facts for a stochastic-computing literature review.'}

def upgrade():
    table = op.create_table('prompt_versions',
        sa.Column('version', sa.Integer, primary_key=True),
        sa.Column('config', sa.JSON, nullable=False),
        sa.Column('created_at', sa.String, nullable=False))
    connection = op.get_bind()
    snapshot = {'version':1, 'config':DEFAULT_CONFIG, 'created_at':datetime.now(timezone.utc).isoformat()}
    connection.execute(table.insert().values(**snapshot))
    settings = sa.table('settings', sa.column('key',sa.String),sa.column('value',sa.JSON))
    connection.execute(settings.insert().values(key='active_prompt_version',value=1))
    runs = sa.table('runs',sa.column('id',sa.String),sa.column('payload',sa.JSON))
    for row in connection.execute(sa.select(runs)).mappings().all():
        payload = dict(row['payload'] or {})
        payload.setdefault('prompt_snapshot',snapshot)
        connection.execute(runs.update().where(runs.c.id==row['id']).values(payload=payload))

def downgrade():
    op.execute("DELETE FROM settings WHERE key = 'active_prompt_version'")
    op.drop_table('prompt_versions')
