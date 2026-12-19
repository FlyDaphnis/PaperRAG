"""Classify transient ingestion errors."""


def is_transient_error(error):
    """Inspect typed causes, never infer retryability from exception messages."""
    from urllib.error import HTTPError, URLError
    import httpx

    try:
        import grpc
    except ImportError:
        grpc = None
    try:
        from qdrant_client.http.exceptions import ResponseHandlingException
    except ImportError:
        ResponseHandlingException = ()
    seen = set()
    pending = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, HTTPError):
            # HTTPError is also URLError; permanent HTTP errors must not retry.
            if current.code in (408, 429) or 500 <= current.code < 600:
                return True
            continue
        if isinstance(
            current, (TimeoutError, ConnectionError, URLError, httpx.TimeoutException, httpx.NetworkError)
        ):
            return True
        if grpc is not None and isinstance(current, grpc.RpcError):
            if current.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                return True
        if isinstance(current, ResponseHandlingException):
            source = getattr(current, "source", None)
            if isinstance(source, BaseException):
                pending.append(source)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        elif not current.__suppress_context__ and current.__context__ is not None:
            pending.append(current.__context__)
    return False
