#!/usr/bin/env python3
"""Generate public synthetic fixtures and measure adapters; no OCR or paid APIs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sc_rag.ingestion.parsers import ParserError, parse_pdf

REVIEWS = {
    'plain_text': ['Check paragraph continuity and page labels.', 'Verify no missing or duplicated sentences.'],
    'two_column': ['Read left column fully before right column.', 'Check for row-wise interleaving across columns.'],
    'table_dense': ['Check each row label remains associated with its numeric cells.', 'Plain text does not preserve table structure; inspect against the PDF.'],
    'formula_dense': ['Check superscript/subscript association and operator order.', 'Extracted text is not LaTeX or mathematical semantics.'],
    'scanned': ['Expected: explicit rejection without OCR.', 'Do not count image-only rejection as successful text extraction.'],
}


def generate_fixtures(directory: Path) -> list[dict]:
    """Two pages per case, fixed drawing order/metadata, no random PDF IDs."""
    directory.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, review in REVIEWS.items():
        markers = []
        with fitz.open() as doc:
            for number in (1, 2):
                page = doc.new_page(width=595, height=842)
                label = f'{name} page {number}'
                markers.append({'page': number, 'text': label})
                page.insert_text((40, 40), label, fontsize=14)
                if name in ('plain_text', 'scanned'):
                    for row in range(24):
                        page.insert_text((40, 75 + row * 24),
                            f'Paragraph {row + 1:02}: Synthetic research data has no private content.', fontsize=11)
                elif name == 'two_column':
                    for col, x in [('LEFT', 40), ('RIGHT', 315)]:
                        for row in range(24):
                            token = f'{col}-{row + 1:02}'
                            page.insert_text((x, 75 + row * 24), f'{token} Independent sentence.', fontsize=10)
                            markers.append({'page': number, 'text': token})
                elif name == 'table_dense':
                    for row in range(26):
                        y = 65 + row * 25
                        for col, x in enumerate((40, 170, 300, 430)):
                            value = f'row-{row:02}' if col == 0 else str(number * 1000 + row * 10 + col)
                            page.insert_text((x + 4, y + 16), value, fontsize=10)
                            page.draw_rect(fitz.Rect(x, y, x + 125, y + 25), width=0.5)
                            markers.append({'page': number, 'text': value})
                else:
                    for row in range(20):
                        y = 80 + row * 32
                        token = f'Eq-{row + 1:02}'
                        page.insert_text((40, y), token, fontsize=10)
                        page.insert_text((105, y), 'E = mc', fontsize=12)
                        page.insert_text((146, y - 6), '2', fontsize=8)
                        page.insert_text((195, y), 'x', fontsize=12)
                        page.insert_text((202, y + 4), 'i', fontsize=8)
                        page.insert_text((215, y), '= (a + b) / (1 + t)', fontsize=12)
                        markers.append({'page': number, 'text': token})
            if name == 'scanned':
                with fitz.open() as raster:
                    for page in doc:
                        image = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                        target = raster.new_page(width=595, height=842)
                        target.insert_image(target.rect, pixmap=image)
                    path = directory / f'{name}.pdf'
                    raster.save(path, deflate=True, no_new_id=True)
            else:
                path = directory / f'{name}.pdf'
                doc.save(path, deflate=True, no_new_id=True)
        cases.append(dict(name=name, path=path, expected_pages=[1, 2],
                          expected_rejection=name == 'scanned', markers=markers,
                          manual_review=review))
    return cases


def measure(case, parser, repeats, address, timeout):
    elapsed, outcomes, result, errors = [], [], None, []
    for _ in range(repeats):
        start = time.perf_counter()
        try:
            result = parse_pdf(case['path'], parser, docreader_address=address, timeout=timeout)
            outcomes.append('parsed')
        except ParserError as exc:
            outcomes.append('rejected' if case['expected_rejection'] else 'error')
            errors.append(str(exc))
        elapsed.append((time.perf_counter() - start) * 1000)
    status = outcomes[0] if len(set(outcomes)) == 1 else 'inconsistent'
    record = dict(status=status, elapsed_ms=elapsed, median_ms=statistics.median(elapsed),
                  expected_outcome_met=(status == ('rejected' if case['expected_rejection'] else 'parsed')),
                  errors=errors)
    if result is not None:
        pages = dict(result.pages)
        missing = [marker for marker in case['markers'] if marker['text'] not in pages.get(marker['page'], '')]
        record.update(parser=result.parser, version=result.version,
            page_numbers=list(pages), page_mapping_matches_expected=list(pages) == case['expected_pages'],
            total_characters=sum(len(text) for text in pages.values()),
            total_words=sum(len(text.split()) for text in pages.values()),
            pages=[dict(page=page, characters=len(text), words=len(text.split()), text=text)
                   for page, text in result.pages], missing_markers=missing,
            warnings=result.warnings, attachment_count=len(result.attachments))
    return record


def evaluate(cases, *, repeats=3, weknora=False, address='127.0.0.1:50051', timeout=120):
    if repeats < 1:
        raise ValueError('repeats must be positive')
    output = dict(schema_version=1, fixture_version=1,
                  measured_at=datetime.now(timezone.utc).isoformat(),
                  environment=dict(python=platform.python_version(), platform=platform.platform(),
                                   pymupdf=fitz.VersionBind), repeats=repeats, cases=[])
    for case in cases:
        local = measure(case, 'pymupdf', repeats, address, timeout)
        remote = (measure(case, 'weknora', repeats, address, timeout) if weknora else
                  dict(status='not_tested', reason='Not requested; use --weknora with a running pinned service.'))
        comparable = local['status'] == remote['status'] == 'parsed'
        output['cases'].append(dict(name=case['name'], fixture=str(case['path']),
            sha256=hashlib.sha256(case['path'].read_bytes()).hexdigest(),
            expected_pages=case['expected_pages'], expected_rejection=case['expected_rejection'],
            manual_review=case['manual_review'], parsers=dict(pymupdf=local, weknora=remote),
            comparison=dict(page_numbers_equal=local['page_numbers'] == remote['page_numbers'] if comparable else None,
                text_equal=local['pages'] == remote['pages'] if comparable else None,
                quality_verdict='manual_review_required' if comparable else 'not_comparable')))
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-dir', type=Path, required=True, help='Generated PDFs and results.json directory')
    cli.add_argument('--repeats', type=int, default=3)
    cli.add_argument('--weknora', action='store_true', help='Attempt real WeKnora calls; errors are recorded')
    cli.add_argument('--docreader-address', default='127.0.0.1:50051')
    cli.add_argument('--timeout', type=float, default=120)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error('--repeats must be positive')
    cases = generate_fixtures(args.output_dir / 'fixtures')
    result = evaluate(cases, repeats=args.repeats, weknora=args.weknora,
                      address=args.docreader_address, timeout=args.timeout)
    destination = args.output_dir / 'results.json'
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
