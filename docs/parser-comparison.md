# Independent PDF parser adapters

```python
from pathlib import Path
from sc_rag.parsers import parse_pdf
result = parse_pdf(Path('paper.pdf'))
result = parse_pdf(Path('paper.pdf'), parser='weknora',
                   docreader_address='127.0.0.1:50051', timeout=120)
```

`ParsedDocument` provides `pages: list[tuple[int, str]]`, `parser`, `version`,
`warnings`, and `attachments`. Page numbers are 1-based physical PDF ordinals.
Neither adapter runs OCR/VLM or changes ingestion/answering.

| Property | pymupdf (default) | weknora (optional) |
| --- | --- | --- |
| Extraction | Existing `get_text('text')` behavior | WeKnora builtin PDF engine, ReadStream |
| Dependencies | Existing PyMuPDF | Additionally grpcio >= 1.85.1, protobuf >= 7.35.1, < 8 |
| Page mapping | Physical pages | Validated Unicode source ranges and PDF JSON locators |
| Attachments | Embedded files skipped with warning | Image frames retained as metadata and bytes; never written or fetched |
| Service | None | Local gRPC service; plaintext, loopback deployment |

Both adapters reject encrypted files, corrupt or repaired PDFs, non-PDF files,
and pages without usable text. A bibliography-only page is valid.
A figure-heavy page with visible, extractable text is accepted. Image-only pages and pages containing only invisible
OCR text are rejected using text rendering information, regardless of image size.
This is a text-availability check, not a definitive test of scan provenance.
Both adapters explicitly warn that images/charts are not interpreted. WeKnora
must additionally return usable text for every physical page with reliable source
mapping; a server that replaces a page with a scanned-image placeholder cannot
provide that guarantee and is rejected without silently substituting local text.
`weknora` is the canonical parser name; `docreader` remains an input alias and
also returns `ParsedDocument.parser == "weknora"`. `docreader_address` remains
the transport address keyword for compatibility.
Both adapters retain bibliography text. The v3 splitter finds bibliography
regions across pages and associates numbered entries with their source pages.

Docreader requires exact build identity, page count and zero scanned pages. It
rejects missing, overlapping, out-of-range, reordered or non-PDF locators, unmapped
non-whitespace text, absent physical pages, duplicate metadata and incomplete image
streams. It never guesses pages from markdown headings or silently falls back.
Unicode offsets are code points, not bytes. The timeout is shared between GetInfo
and ReadStream; local validation time is additional. Stream frames are accumulated
in memory, so large PDFs/images require sufficient client memory. There is no retry.

## Reproducible source selection

Vendored `src/sc_rag/proto/docreader.proto` is unchanged from official commit
`cbdcebabf48c5ee2d6868b370326aa8341703f62`; `docreader_pb2.py` was generated using
grpcio-tools 1.85.1 (protobuf generator 7.35.1):

```sh
python -m grpc_tools.protoc -I src/sc_rag/proto \
  --python_out=src/sc_rag/proto src/sc_rag/proto/docreader.proto
```

Sources: [protocol](https://github.com/Tencent/WeKnora/blob/cbdcebabf48c5ee2d6868b370326aa8341703f62/docreader/proto/docreader.proto),
[official Dockerfile](https://github.com/Tencent/WeKnora/blob/cbdcebabf48c5ee2d6868b370326aa8341703f62/docker/Dockerfile.docreader),
[PDF routing](https://github.com/Tencent/WeKnora/blob/cbdcebabf48c5ee2d6868b370326aa8341703f62/docreader/parser/pdf_parser.py),
[upstream license](https://github.com/Tencent/WeKnora/blob/cbdcebabf48c5ee2d6868b370326aa8341703f62/LICENSE).

Compose builds the official Dockerfile from that immutable Git commit and passes
its build identity through the upstream VERSION_ARG/COMMIT_ID_ARG mechanism.
The image name is a **local build tag**, not an invented published image or digest.
This pins application source and protocol, not every base image/OS download;
upstream uses a Python base tag and apt downloads, so builds are not bit-reproducible.

```sh
python -m pip install 'grpcio>=1.85.1' 'protobuf>=7.35.1,<8'
docker compose -f docker-compose.docreader.yml up --build -d
python -m pytest tests/test_parsers.py -q
```

The official lightweight docreader has no OCR/VLM; no Go app is deployed here.
Heading promotion is disabled so plain reference headings retain normalization.
Vector figure rendering is disabled. Image attachments are returned without analysis.

## Validation

Tests cover real generated PDFs, encrypted/corrupt/empty inputs, scan with hidden
text, Unicode offsets, malformed mapping/streams, attachments, timeout propagation,
and real localhost gRPC serialization against a controlled service. New transport
and scan tests were observed failing before implementation and then passing.
The initial local adapter's first run was blocked by missing pytest (not a true red).
Compose configuration validates and the Docker builder resolves the pinned Git SHA.
Full upstream container startup and real upstream extraction are environment-dependent;
the controlled gRPC test is not evidence of an upstream end-to-end pass.

Final result after canonical naming and figure-heavy PDF regression fixes: **30 passed**. Docker build reached the official base image but
failed fetching an anonymous Docker Hub token (`auth.docker.io`, TCP timeout).
Thus the actual upstream container smoke test remains unverified; retry the
Compose command when registry connectivity is restored. No service was started.

## Synthetic comparison fixtures

Run `python scripts/compare_parsers.py --output-dir /tmp/sc-rag-parser-comparison`
to regenerate five two-page fixtures and JSON measurements. Add `--weknora` only
when testing a running pinned service. See [measured results](parser-comparison-results.md)
for local timings, per-page/text statistics and explicit upstream test limitations.
