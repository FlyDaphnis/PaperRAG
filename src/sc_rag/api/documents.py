"""HTTP endpoints for the managed PDF lifecycle."""

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from ..repositories.schema import documents
from . import managed

router = APIRouter()


class RebuildInput(BaseModel):
    parser: str = "pymupdf"


@router.post("/documents", status_code=202)
async def upload_document(file: UploadFile = File(...), parser: str = Form(default="pymupdf")):
    limit = managed.get_settings().upload_limit_mib * 1024 * 1024
    content = bytearray()
    try:
        while block := await file.read(1024 * 1024):
            content.extend(block)
            if len(content) > limit:
                raise HTTPException(413, "PDF exceeds upload limit")
        try:
            result = await asyncio.to_thread(
                managed.document_service().upload, file.filename or "", bytes(content), parser=parser
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        await asyncio.to_thread(managed.dispatch)
        return result
    finally:
        await file.close()


@router.get("/documents")
def list_documents():
    return managed.document_service().list_documents()


@router.get("/documents/{document_id}")
def get_document(document_id: str):
    managed.require_row(documents, document_id)
    return managed.document_service().get_document(document_id)


@router.post("/documents/{document_id}/rebuild", status_code=202)
def rebuild_document(document_id: str, request: RebuildInput):
    managed.require_row(documents, document_id)
    try:
        result = managed.document_service().rebuild(document_id, parser=request.parser)
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    managed.dispatch()
    return result


@router.delete("/documents/{document_id}", status_code=202)
def delete_document(document_id: str):
    managed.require_row(documents, document_id)
    result = managed.document_service().delete(document_id)
    managed.dispatch()
    return result
