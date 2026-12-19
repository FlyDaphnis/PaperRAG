"""Read and version the editable prompt sections."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import managed

router = APIRouter()


class PromptSettingsUpdate(BaseModel):
    base_version: int = Field(ge=1)
    config: dict[str, str]


@router.get("/prompt-settings")
def read_prompt_settings():
    from ..prompt_settings import PromptStore, default_config, generic_config, LABELS

    return {
        **PromptStore(managed.get_database()).current(),
        "defaults": default_config(),
        "generic_preset": generic_config(),
        "labels": LABELS,
        "protocol": "JSON 输出结构、引用标识、证据约束、历史对话边界和修复校验由程序固定。综述维度固定为 method、bitstream、hardware、evaluation、limitations。",
    }


@router.put("/prompt-settings")
def save_prompt_settings(request: PromptSettingsUpdate):
    from ..prompt_settings import PromptStore

    try:
        return PromptStore(managed.get_database()).save(request.base_version, request.config)
    except ValueError as error:
        raise HTTPException(409 if str(error).startswith("version conflict") else 422, str(error)) from None


@router.get("/prompt-settings/versions")
def list_prompt_versions():
    from ..prompt_settings import PromptStore

    return PromptStore(managed.get_database()).versions()
