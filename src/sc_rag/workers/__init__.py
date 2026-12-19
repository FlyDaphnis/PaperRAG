"""Background workers for document ingestion, answers and durable dispatch."""


def main(argv=None):
    from .cli import main as run

    return run(argv)
