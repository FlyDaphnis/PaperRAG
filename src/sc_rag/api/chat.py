"""Search, synchronous answers, SSE answers and literature review endpoints."""

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from ..answering import OpenAICompatibleChatClient
from ..events import answer_events
from ..literature_review import LiteratureReviewService
from ..models import (
    AnswerRequest,
    AnswerResponse,
    LiteratureReviewRequest,
    LiteratureReviewResponse,
    SearchResponse,
)
from . import managed

router = APIRouter()


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(min_length=2),
    limit: int = Query(default=8, ge=1, le=20),
) -> SearchResponse:
    from . import request_index

    try:
        return request_index().search(q, limit)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/answer", response_model=AnswerResponse)
def answer(request: AnswerRequest) -> AnswerResponse:
    from . import get_answer_service
    from .managed import managed_enabled, submit_compat, wait_result

    if managed_enabled():
        return AnswerResponse.model_validate(wait_result(submit_compat(request)["id"]))
    try:
        return get_answer_service().answer(request.question, request.mode)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/answer/stream")
def answer_stream(request: AnswerRequest) -> StreamingResponse:
    from . import get_answer_service
    from ..durable_events import event_stream

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if managed.managed_enabled():
        run = managed.submit_compat(request)
        headers["X-Run-ID"] = run["id"]
        events = event_stream(managed.get_database(), run["id"], redis_url=managed.get_settings().redis_url)
    else:
        events = answer_events(
            lambda emit, delta: get_answer_service().answer(
                request.question,
                request.mode,
                on_step=emit,
                on_delta=delta,
            ),
            stream_text=True,
        )
    return StreamingResponse(events, media_type="text/event-stream", headers=headers)


@router.post("/literature-review", response_model=LiteratureReviewResponse)
def literature_review(request: LiteratureReviewRequest) -> LiteratureReviewResponse:
    from . import get_literature_review_service, request_index
    from ..prompt_settings import PromptStore

    try:
        if managed.managed_enabled():
            snapshot = PromptStore(managed.get_database()).current()
            service = LiteratureReviewService(
                request_index(),
                OpenAICompatibleChatClient.from_env(),
                prompt_snapshot=snapshot,
            )
        else:
            service = get_literature_review_service()
        return service.review(request.topic, request.aliases, request.chunks_per_paper)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
