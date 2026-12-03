from pathlib import Path

from nomad.client import normalize_all, parse


def test_schema_package():
    test_file = Path(__file__).resolve().parents[1] / 'data' / 'test.archive.yaml'
    entry_archive = parse(str(test_file))[0]
    normalize_all(entry_archive)

    assert entry_archive.data.message == 'Hello Markus!'
