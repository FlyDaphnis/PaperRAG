import asyncio
import unittest
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from sc_rag.durable_events import event_stream, parse_frames, stream_run


class DurableEventsTests(unittest.TestCase):
    def test_transport_reconnect_sends_cursor_and_deduplicates(self):
        responses = [io.BytesIO(b'id: 1\nevent: step\ndata: {"action":"classify"}\n\n'),
                     io.BytesIO(b'id: 1\nevent: step\ndata: {"action":"classify"}\n\nid: 2\nevent: result\ndata: {"answer":"ok"}\n\n')]
        with patch('urllib.request.urlopen', side_effect=responses) as opened, patch('time.sleep'):
            frames = list(stream_run('http://localhost', 'run'))
        self.assertEqual([frame[0] for frame in frames], [1,2])
        self.assertEqual(opened.call_args_list[1].args[0].get_header('Last-event-id'), '1')

    def test_database_reopen_replays_without_regeneration(self):
        from sc_rag.persistence import Database
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.sqlite'
            first = Database(path)
            first.initialize()
            run = first.create_run(first.create_session()['id'], 'question', 'auto')
            first.append_event(run['id'], 'step', {'action':'retrieve'})
            first.engine.dispose()
            second = Database(path)
            second.finish_run(run['id'], {'answer':'persisted'})
            second.finish_run(run['id'], {'answer':'duplicate'})
            async def collect():
                return [frame async for frame in event_stream(second, run['id'], after=1)]
            frames = asyncio.run(collect())
            self.assertEqual(len(frames), 1)
            self.assertIn('persisted', frames[0])
            self.assertEqual(len(second.list_messages(run['session_id'])), 2)
            second.engine.dispose()

    def test_frames_preserve_ids_and_comments(self):
        frames = list(parse_frames([b': heartbeat\n',b'\n',b'id: 2\n',b'event: step\n',b'data: {"action":"classify"}\n',b'\n']))
        self.assertEqual(frames, [('2','step',{'action':'classify'})])

    def test_reconnect_skips_received_events(self):
        class Database:
            def list_events(self, run_id, after=0):
                return [event for event in [dict(seq=1,kind='step',data={}),dict(seq=2,kind='result',data={'answer':'ok'})] if event['seq'] > after]

            def get_run(self, run_id):
                return {'status':'succeeded'}

        async def collect():
            return [frame async for frame in event_stream(Database(),'run',after=1)]
        frames = asyncio.run(collect())
        self.assertEqual(len(frames),1)
        self.assertIn('id: 2',frames[0])
        self.assertIn('event: result',frames[0])
