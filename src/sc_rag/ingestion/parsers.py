"""Strict, page-preserving PDF extraction independent of ingestion."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import json
import math
import time

import fitz


class ParserError(ValueError):
    """A document cannot provide reliable text for every physical page."""


@dataclass
class ParsedDocument:
    pages: list[tuple[int, str]]
    parser: str
    version: str
    warnings: list[str] = field(default_factory=list)
    attachments: list[dict[str, object]] = field(default_factory=list)


def parse_pdf(
    path: Path, parser: str = "pymupdf", *, docreader_address: str = "127.0.0.1:50051", timeout: float = 120
) -> ParsedDocument:
    """Extract 1-based physical pages; reject incomplete or unreadable PDFs."""
    if parser == "docreader":
        parser = "weknora"
    if parser not in {"pymupdf", "weknora"}:
        raise ValueError(f"Unknown parser: {parser}")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")
    try:
        with fitz.open(path) as document:
            if not document.is_pdf:
                raise ParserError("Input is not a PDF")
            if document.is_encrypted or document.needs_pass:
                raise ParserError("encrypted PDF is unsupported")
            if document.is_repaired:
                raise ParserError("corrupt PDF required repair")
            if not document.page_count:
                raise ParserError("PDF has no pages")
            pages = []
            warnings = ["Images and charts are not interpreted; only PDF text is extracted"]
            for number, page in enumerate(document, 1):
                # Image area says nothing about whether a scientific page has
                # usable text. Reject image-only / invisible-OCR-only pages instead.
                visible_text = any(
                    span["type"] != 3
                    and span.get("opacity", 1) > 0
                    and (fitz.Rect(span["bbox"]) & page.rect).get_area() > 0
                    and any(chr(char[0]).strip() for char in span["chars"])
                    for span in page.get_texttrace()
                )
                if not visible_text:
                    raise ParserError(f"page {number} is empty or scanned without visible text")
                text = page.get_text("text")
                if not text.strip():
                    raise ParserError(f"page {number} is empty or scanned")
                pages.append((number, text))
            if document.embfile_count():
                warnings.append("Embedded attachments were not extracted")
            if parser == "weknora":
                frames, version = _read_docreader(path.read_bytes(), path.name, docreader_address, timeout)
                return _adapt_stream(frames, len(pages), version, warnings)
            return ParsedDocument(pages, "pymupdf", fitz.VersionBind, warnings)
    except ParserError:
        raise
    except Exception as exc:
        raise ParserError(f"Cannot parse PDF: {exc}") from exc


DOCREADER_COMMIT = "cbdcebabf48c5ee2d6868b370326aa8341703f62"


def _read_docreader(content, name, address, timeout):
    """Optional transport; share one deadline across identity and stream RPCs."""
    try:
        import grpc
        from ..proto import docreader_pb2 as pb
    except ImportError as exc:
        raise ParserError("docreader requires grpcio and protobuf; see parser-comparison.md") from exc
    deadline = time.monotonic() + timeout
    with grpc.insecure_channel(address) as channel:
        info_rpc = channel.unary_unary(
            "/docreader.DocReader/GetInfo",
            request_serializer=pb.GetInfoRequest.SerializeToString,
            response_deserializer=pb.GetInfoResponse.FromString,
        )
        info = info_rpc(pb.GetInfoRequest(), timeout=timeout)
        if info.commit_id != DOCREADER_COMMIT:
            raise ParserError("docreader build does not match pinned protocol")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ParserError("docreader deadline exceeded")
        read = channel.unary_stream(
            "/docreader.DocReader/ReadStream",
            request_serializer=pb.ReadRequest.SerializeToString,
            response_deserializer=pb.ReadStreamResponse.FromString,
        )
        request = pb.ReadRequest(
            file_content=content,
            file_name=name,
            file_type="pdf",
            config=pb.ReadConfig(parser_engine="builtin"),
        )
        return list(read(request, timeout=remaining)), info.version + "@" + info.commit_id


def _adapt_stream(frames, page_count, version, warnings):
    if not frames or frames[0].WhichOneof("payload") != "meta":
        raise ParserError("docreader stream must start with metadata")
    meta = frames[0].meta
    if meta.error:
        raise ParserError(f"docreader: {meta.error}")
    if int(meta.metadata.get("page_count", "-1")) != page_count:
        raise ParserError("docreader page count mismatch")
    if int(meta.metadata.get("scanned_page_count", "-1")) != 0:
        raise ParserError("docreader detected scanned pages or omitted scan status")
    text = meta.markdown_content
    parts = {page: [] for page in range(1, page_count + 1)}
    end = 0
    previous_page = 1
    for block in meta.source_blocks:
        locator = json.loads(block.locator_json)
        page = locator.get("page")
        if (
            locator.get("type") != "pdf"
            or type(page) is not int
            or page not in parts
            or page < previous_page
            or locator.get("mapping", "exact") != "exact"
            or not end <= block.start < block.end <= len(text)
            or text[end : block.start].strip()
        ):
            raise ParserError("docreader has unreliable page mapping")
        parts[page].append(text[block.start : block.end])
        end, previous_page = block.end, page
    if text[end:].strip():
        raise ParserError("docreader has unmapped text")
    pages = []
    for page, segments in parts.items():
        normalized = "\n\n".join(segments)
        if not normalized.strip() or not re.sub(r"!\[[^\]]*\]\([^)]*\)", "", normalized).strip():
            raise ParserError(f"docreader page {page} has no text")
        pages.append((page, normalized))
    attachments = []
    for frame in frames[1:]:
        if frame.WhichOneof("payload") != "image":
            raise ParserError("docreader stream contains unexpected frame")
        image = frame.image
        attachments.append(
            dict(
                filename=image.filename,
                original_ref=image.original_ref,
                mime_type=image.mime_type,
                storage_key=image.storage_key,
                data=image.image_data,
            )
        )
    if meta.image_count and meta.image_count != len(attachments):
        raise ParserError("docreader image stream is incomplete")
    if attachments:
        warnings = [*warnings, "Image attachments retained without OCR or VLM"]
    return ParsedDocument(pages, "weknora", version, warnings, attachments)
