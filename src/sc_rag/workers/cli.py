"""Separate answer, ingest and durable dispatch processes."""

import argparse
import os
import sys
import time
from pathlib import Path
from redis import Redis
from rq import Worker, SpawnWorker
from ..repositories.database import Database
from ..settings import Settings
from .dispatch import dispatch_pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", choices=("answer", "ingest", "dispatch"), required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--once", action="store_true", help="One dispatch pass or drain a worker queue")
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.env_file:
        os.environ["SC_RAG_ENV_FILE"] = str(args.env_file.resolve())
    settings = Settings.load(args.env_file)
    settings.install_environment_defaults()
    db = Database(settings.database_path)
    db.initialize()
    if args.queue != "dispatch":
        db.engine.dispose()
        worker_class = SpawnWorker if sys.platform == "darwin" else Worker
        worker_class([args.queue], connection=Redis.from_url(settings.redis_url)).work(burst=args.once)
        return
    try:
        while True:
            try:
                dispatch_pending(db, settings)
            except Exception:
                if args.once:
                    raise
                # Retry durable outbox on the next tick; never print credentials.
                print("Dispatch unavailable; retrying", flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        db.engine.dispose()
