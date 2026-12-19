"""Stage a complete PDF directory and atomically replace the active corpus."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from sqlalchemy import select
from sc_rag.settings import Settings
from sc_rag.persistence import Database, documents, document_versions, jobs, uid, now
from sc_rag.ingestion.publication import CorpusService
from sc_rag.ingestion.parsers import parse_pdf
from sc_rag.ingestion.parent_child import build_document_chunks
from sc_rag.durable_files import sync_file
from sc_rag.operations import backup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    settings = Settings.load(Path('.env'))
    database = Database(settings.database_path)
    database.initialize()
    backup(settings)
    staging = settings.data_dir / 'replacements' / uid()
    staging.mkdir(parents=True)
    chunks, parents, records, seen = [], [], [], set()
    for source in sorted(args.source.rglob('*')):
        if source.suffix.lower() != '.pdf':
            continue
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        parsed = parse_pdf(source)
        paper_id = 'paper-' + digest[:16]
        ps, cs = build_document_chunks(parsed.pages, paper_id, source.stem, source.stem)
        if not cs:
            raise ValueError('No searchable text: ' + source.name)
        target = settings.data_dir / 'originals' / (digest + '.pdf')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
            sync_file(target)
        parsed_path = staging / (digest + '.json')
        parsed_path.write_text(json.dumps({'pages':parsed.pages,'warnings':parsed.warnings},ensure_ascii=False))
        sync_file(parsed_path)
        records.append(dict(paper_id=paper_id, filename=source.name, digest=digest,
            payload=dict(original_path=str(target), source_path=str(source.resolve()),content_hash=digest,
                         alias=source.stem,title=source.stem,parsed_path=str(parsed_path),warnings=parsed.warnings)))
        chunks.extend(cs); parents.extend(ps)
    if not records:
        raise ValueError('No PDFs found')
    print(json.dumps({'documents':len(records),'parents':len(parents),'chunks':len(chunks)}),flush=True)
    corpus = CorpusService(database, settings)
    corpus.dependencies()
    original = corpus.embedder
    if hasattr(original, 'batch_size'):
        original.batch_size = min(original.batch_size, 10)
    cache = settings.data_dir / 'embedding-cache' / hashlib.sha256(
        (original.model_name + settings.values.get('EMBED_BASE_URL','')).encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True)
    class CachedEmbedder:
        model_name = original.model_name
        def encode(self, texts):
            paths = [cache / (hashlib.sha256(text.encode()).hexdigest()+'.npy') for text in texts]
            missing = [i for i,path in enumerate(paths) if not path.exists()]
            if missing:
                values = original.encode([texts[i] for i in missing])
                for index,vector in zip(missing,values,strict=True):
                    np.save(paths[index],vector)
                print(f'Embedded {len(missing)} new passages',flush=True)
            return np.asarray([np.load(path,allow_pickle=False) for path in paths])
    corpus.embedder = CachedEmbedder()
    with corpus.publication_lock():
        with database.transaction() as connection:
            if connection.execute(select(jobs.c.id).where(jobs.c.queue=='ingest',jobs.c.status.in_(['pending','running']))).first():
                raise RuntimeError('Ingest jobs are active')
            previous = corpus.snapshot(connection)
        prepared = corpus.prepare(chunks,parents,previous)
        with database.transaction() as connection:
            corpus.commit(connection,prepared,previous)
            connection.execute(documents.update().where(documents.c.deleted_at.is_(None)).values(status='deleted',deleted_at=now(),updated_at=now()))
            for record in records:
                existing = connection.execute(select(documents.c.id).where(documents.c.paper_id==record['paper_id'])).scalar()
                ident = existing or uid()
                values = dict(filename=record['filename'],status='ready',deleted_at=None,payload=record['payload'],updated_at=now())
                if existing:
                    connection.execute(documents.update().where(documents.c.id==ident).values(**values))
                else:
                    connection.execute(documents.insert().values(id=ident,paper_id=record['paper_id'],**values))
                connection.execute(document_versions.insert().values(document_id=ident,status='ready',content_hash=record['digest'],parser='pymupdf',payload={**record['payload'],'index_version_id':prepared['id']}))
    report = dict(documents=len(records),parents=len(parents),chunks=len(chunks),index_version=prepared['id'],previous_index=(previous or {}).get('id'),source=str(args.source.resolve()))
    (staging/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    corpus.client.close(); database.engine.dispose()


if __name__ == '__main__':
    main()
