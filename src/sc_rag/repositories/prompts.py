"""Read and update the current prompt version in the caller's transaction."""

from sqlalchemy import select

from .schema import now, prompt_versions, settings


def snapshot(connection, version=None):
    if version is None:
        version = connection.execute(
            select(settings.c.value).where(settings.c.key == "active_prompt_version")
        ).scalar_one()
    row = (
        connection.execute(select(prompt_versions).where(prompt_versions.c.version == version))
        .mappings()
        .one()
    )
    return dict(row)


def versions(connection):
    statement = select(prompt_versions).order_by(prompt_versions.c.version.desc())
    return [dict(row) for row in connection.execute(statement).mappings()]


def save(connection, base_version, config):
    if snapshot(connection)["version"] != base_version:
        raise ValueError("version conflict: 配置已在其他页面更新，请重新加载后保存")
    version = base_version + 1
    connection.execute(prompt_versions.insert().values(version=version, config=config, created_at=now()))
    connection.execute(
        settings.update().where(settings.c.key == "active_prompt_version").values(value=version)
    )
    return snapshot(connection, version)
