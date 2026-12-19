import io
import json
import urllib.error
from unittest.mock import patch

import pytest
from sc_rag.chat_client import OpenAICompatibleChatClient, ChatStreamError


def event(content=None, finish=None):
    return 'data: ' + json.dumps({'choices': [{'index': 0, 'delta': {'content': content},
                                             'finish_reason': finish}]}, ensure_ascii=False) + '\r\n\r\n'


def response(text):
    return io.BytesIO(text.encode())


def client(retries=2):
    return OpenAICompatibleChatClient('https://example.test/v1', 'secret-key', 'model', retries=retries, backoff=0)


def test_raw_json_and_usage():
    chunks = ['{"answer":"', '中文', '"}']
    body = ': ping\r\n\r\n' + ''.join(map(event, chunks)) + event(finish='stop')
    body += 'data: {"choices": [],\r\ndata: "usage": {"total_tokens": 9}}\r\n\r\ndata: [DONE]\r\n\r\n'
    seen = []
    with patch('sc_rag.chat_client.urllib.request.urlopen', return_value=response(body)) as opened, patch('sc_rag.chat_client.record_usage') as usage, patch('sc_rag.chat_client.update_current') as update:
        assert client().complete_stream('s', 'u', seen.append) == ''.join(chunks)
    assert seen == chunks
    usage.assert_called_once_with({'total_tokens': 9})
    update.assert_called_with(metadata={'finish_reason': 'stop'})
    payload = json.loads(opened.call_args.args[0].data)
    assert payload['stream'] and payload['stream_options']['include_usage']
    assert payload['response_format'] == {'type': 'json_object'}


@pytest.mark.parametrize('tail,reason', [('', 'truncated'), ('data: [DONE]\n\n', 'truncated'),
    (event(finish='length') + 'data: [DONE]\n\n', 'length'),
    ('data: {"error":{"message":"secret-key"}}\n\n', 'server_error'),
    ('data: broken\n\n', 'invalid_event')])
def test_no_replay_after_delta(tail, reason):
    seen = []
    with patch('sc_rag.chat_client.urllib.request.urlopen', return_value=response(event('visible') + tail)) as opened:
        with pytest.raises(ChatStreamError) as caught:
            client().complete_stream('s', 'u', seen.append)
    assert opened.call_count == 1
    assert caught.value.partial_content == 'visible'
    assert caught.value.reason == reason
    assert 'secret-key' not in str(caught.value)
    assert seen == ['visible']


def test_retry_before_delta_and_bounded_failure():
    success = event('ok') + event(finish='stop') + 'data: [DONE]\n\n'
    with patch('sc_rag.chat_client.urllib.request.urlopen', side_effect=[urllib.error.URLError('secret-key'), response(success)]) as opened:
        assert client().complete_stream('s', 'u', lambda _: None) == 'ok'
        assert opened.call_count == 2
    with patch('sc_rag.chat_client.urllib.request.urlopen', side_effect=urllib.error.URLError('secret-key')) as opened:
        with pytest.raises(ChatStreamError, match='transport_error'):
            client().complete_stream('s', 'u', lambda _: None)
        assert opened.call_count == 3


def test_callback_exception_propagates():
    error = ValueError('callback')
    def callback(_):
        raise error
    with patch('sc_rag.chat_client.urllib.request.urlopen', return_value=response(event('x'))) as opened:
        with pytest.raises(ValueError) as caught:
            client().complete_stream('s', 'u', callback)
    assert caught.value is error
    assert opened.call_count == 1


def test_finish_without_done_is_truncated():
    with patch('sc_rag.chat_client.urllib.request.urlopen', return_value=response(event('x') + event(finish='stop'))):
        with pytest.raises(ChatStreamError, match='truncated'):
            client().complete_stream('s', 'u', lambda _: None)


def test_http_fallback_uses_same_retry_budget():
    body = event('ok') + event(finish='stop') + 'data: [DONE]\n\n'
    error = urllib.error.HTTPError('https://example.test', 400, 'secret-key', {}, io.BytesIO(b'secret-key'))
    with patch('sc_rag.chat_client.urllib.request.urlopen', side_effect=[error, response(body)]) as opened:
        assert client(1).complete_stream('s', 'u', lambda _: None) == 'ok'
    assert 'response_format' not in json.loads(opened.call_args.args[0].data)


def test_generation_observation_owns_usage():
    from contextlib import contextmanager
    from unittest.mock import Mock
    from sc_rag import observability
    span = Mock()
    @contextmanager
    def observation(*args, **kwargs):
        assert kwargs == {'kind': 'generation', 'input': {'system_prompt': 's', 'user_prompt': 'u'}, 'model': 'model'}
        token = observability._active.set(span)
        try:
            yield span
        finally:
            observability._active.reset(token)
    body = event('x') + event(finish='stop') + 'data: {"choices":[],"usage":{"total_tokens":3}}\n\ndata: [DONE]\n\n'
    with patch.object(observability, 'enabled', return_value=True), patch.object(observability, 'observation', observation), patch('sc_rag.chat_client.urllib.request.urlopen', return_value=response(body)):
        assert client().complete_stream('s', 'u', lambda _: None) == 'x'
    span.update.assert_any_call(usage_details={'total': 3})
    span.update.assert_any_call(metadata={'finish_reason': 'stop'})
