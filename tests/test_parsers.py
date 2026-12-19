from pathlib import Path

import fitz
import pytest

from sc_rag.parsers import ParserError, parse_pdf


def pdf(tmp_path, texts):
    path = tmp_path / 'sample.pdf'
    with fitz.open() as doc:
        for text in texts:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(path)
    return path


def test_pages_and_normalization(tmp_path):
    result = parse_pdf(pdf(tmp_path, ['Body\nReferences\nCitation', 'Second page']))
    assert result.pages == [(1, 'Body\nReferences\nCitation\n'), (2, 'Second page\n')]
    assert result.parser == 'pymupdf'
    assert result.version
    assert result.attachments == []


@pytest.mark.parametrize('texts', [[''], ['Body', '']])
def test_empty_pages_rejected(tmp_path, texts):
    with pytest.raises(ParserError, match='page'):
        parse_pdf(pdf(tmp_path, texts))


def test_reference_only_page_is_preserved(tmp_path):
    result = parse_pdf(pdf(tmp_path, ['Body', 'References\nCitation', 'Appendix']))
    assert result.pages[1] == (2, 'References\nCitation\n')
    assert result.pages[2][0] == 3
    assert not any('reference-only' in warning for warning in result.warnings)


def test_corrupt(tmp_path):
    path = tmp_path / 'bad.pdf'
    path.write_bytes(b'not a pdf')
    with pytest.raises(ParserError):
        parse_pdf(path)


def test_encrypted(tmp_path):
    path = tmp_path / 'encrypted.pdf'
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), 'Body')
        doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw='owner', user_pw='reader')
    with pytest.raises(ParserError, match='encrypted'):
        parse_pdf(path)


def test_unknown_parser(tmp_path):
    with pytest.raises(ValueError, match='Unknown parser'):
        parse_pdf(Path('unused'), parser='unknown')

from sc_rag import parsers
from sc_rag.proto import docreader_pb2 as pb


def frames(text='First\n\nSecond', blocks=None, **metadata):
    if blocks is None:
        blocks = [(0, 5, 1), (7, 13, 2)]
    import json
    return [pb.ReadStreamResponse(meta=pb.ReadStreamMeta(
        markdown_content=text,
        metadata={'page_count': '2', 'scanned_page_count': '0', **metadata},
        source_blocks=[pb.SourceBlock(start=s, end=e, locator_json=json.dumps(
            {'type': 'pdf', 'page': p})) for s, e, p in blocks]))]


def mock_reader(monkeypatch, response):
    def read(content, name, address, timeout):
        assert content.startswith(b'%PDF')
        assert address == 'test:50051'
        assert timeout == 12
        return response, 'test-build'
    monkeypatch.setattr(parsers, '_read_docreader', read)


def test_docreader_mapping(tmp_path, monkeypatch):
    mock_reader(monkeypatch, frames())
    result = parse_pdf(pdf(tmp_path, ['First', 'Second']), 'docreader',
                       docreader_address='test:50051', timeout=12)
    assert result.pages == [(1, 'First'), (2, 'Second')]
    assert result.version == 'test-build'


@pytest.mark.parametrize('response', [
    [], frames(blocks=[]), frames(blocks=[(0, 5, 0), (7, 13, 2)]),
    frames(blocks=[(0, 5, 1)]), frames(blocks=[(0, 8, 1), (7, 13, 2)]),
    frames(scanned_page_count='1'), frames(page_count='3'),
    frames() + frames(), [pb.ReadStreamResponse(image=pb.ImageRef())],
    frames(blocks=[(0, 5, 2), (7, 13, 1)]),
])
def test_docreader_rejects_unreliable_mapping(tmp_path, monkeypatch, response):
    mock_reader(monkeypatch, response)
    with pytest.raises(ParserError):
        parse_pdf(pdf(tmp_path, ['First', 'Second']), 'docreader',
                  docreader_address='test:50051', timeout=12)


def test_wire_transport(tmp_path):
    """Real localhost gRPC with protobuf serialization and a controlled service."""
    import grpc
    from concurrent.futures import ThreadPoolExecutor
    requests = []
    def read(request, context):
        requests.append(request)
        yield from frames()
    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('docreader.DocReader', {
        'GetInfo': grpc.unary_unary_rpc_method_handler(
            lambda request, context: pb.GetInfoResponse(version='test', commit_id=parsers.DOCREADER_COMMIT),
            request_deserializer=pb.GetInfoRequest.FromString,
            response_serializer=pb.GetInfoResponse.SerializeToString),
        'ReadStream': grpc.unary_stream_rpc_method_handler(read,
            request_deserializer=pb.ReadRequest.FromString,
            response_serializer=pb.ReadStreamResponse.SerializeToString),
    }),))
    port = server.add_insecure_port('127.0.0.1:0')
    server.start()
    try:
        result = parse_pdf(pdf(tmp_path, ['First', 'Second']), 'docreader',
                           docreader_address=f'127.0.0.1:{port}')
        assert result.pages == [(1, 'First'), (2, 'Second')]
        assert requests[0].config.parser_engine == 'builtin'
        assert requests[0].file_type == 'pdf'
    finally:
        server.stop(0).wait()


def test_attachment_and_unicode(tmp_path, monkeypatch):
    response = frames('中文\n\nSecond', [(0, 2, 1), (4, 10, 2)])
    response[0].meta.image_count = 1
    response.append(pb.ReadStreamResponse(image=pb.ImageRef(filename='../figure.png', image_data=b'png')))
    mock_reader(monkeypatch, response)
    result = parse_pdf(pdf(tmp_path, ['First', 'Second']), 'docreader',
                       docreader_address='test:50051', timeout=12)
    assert result.pages[0] == (1, '中文')
    assert result.attachments[0]['data'] == b'png'
    assert result.warnings


def test_timeout_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise TimeoutError('deadline exceeded')
    monkeypatch.setattr(parsers, '_read_docreader', fail)
    with pytest.raises(ParserError, match='deadline'):
        parse_pdf(pdf(tmp_path, ['Text']), 'docreader')


@pytest.mark.parametrize('timeout', [0, -1, float('inf'), float('nan')])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match='timeout'):
        parse_pdf(Path('unused'), timeout=timeout)


def test_scan_with_text_layer_rejected(tmp_path):
    path = tmp_path / 'scan.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        page.insert_image(page.rect, pixmap=pix)
        page.insert_text((72, 72), 'Hidden OCR layer', render_mode=3)
        doc.save(path)
    with pytest.raises(ParserError, match='scanned'):
        parse_pdf(path)


@pytest.mark.parametrize('parser', ['weknora', 'docreader'])
def test_weknora_canonical_name(tmp_path, monkeypatch, parser):
    mock_reader(monkeypatch, frames())
    result = parse_pdf(pdf(tmp_path, ['First', 'Second']), parser,
                       docreader_address='test:50051', timeout=12)
    assert result.parser == 'weknora'


@pytest.mark.parametrize('parser', ['pymupdf', 'weknora'])
def test_large_figure_with_visible_text(tmp_path, monkeypatch, parser):
    path = tmp_path / 'figure.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        page.insert_image(page.rect, pixmap=pix)
        page.insert_text((72, 72), 'Results and figure caption')
        doc.save(path)
    response = frames('Results and figure caption', [(0, 26, 1)], page_count='1')
    mock_reader(monkeypatch, response)
    result = parse_pdf(path, parser, docreader_address='test:50051', timeout=12)
    assert 'Results' in result.pages[0][1]
    assert any('not interpreted' in warning for warning in result.warnings)


def comparison_script():
    import runpy
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/compare_parsers.py'))


def test_comparison_fixtures_reproducible(tmp_path):
    script = comparison_script()
    first = script['generate_fixtures'](tmp_path / 'first')
    second = script['generate_fixtures'](tmp_path / 'second')
    assert [case['name'] for case in first] == [
        'plain_text', 'two_column', 'table_dense', 'formula_dense', 'scanned']
    for left, right in zip(first, second):
        assert left['path'].read_bytes() == right['path'].read_bytes()
        with fitz.open(left['path']) as doc:
            assert doc.page_count == 2


def test_comparison_measures_and_does_not_claim_remote_success(tmp_path):
    script = comparison_script()
    cases = script['generate_fixtures'](tmp_path)
    result = script['evaluate'](cases, repeats=1, weknora=False,
                                address='unused', timeout=1)
    for case in result['cases']:
        assert case['parsers']['weknora']['status'] == 'not_tested'
        assert case['manual_review']
        local = case['parsers']['pymupdf']
        assert local['elapsed_ms'][0] >= 0
        if case['name'] == 'scanned':
            assert local['status'] == 'rejected'
            assert local['expected_outcome_met']
        else:
            assert local['status'] == 'parsed'
            assert local['page_numbers'] == [1, 2]
            assert local['total_characters'] > 0
            assert local['missing_markers'] == []
