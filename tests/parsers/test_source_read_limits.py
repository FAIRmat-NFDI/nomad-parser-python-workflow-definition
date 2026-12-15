"""Read budgets apply before AST parsing, including rejected source candidates."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nomad_parser_pwd.parsers import specification

FILE_BYTES = 64
TOTAL_BYTES = 150
FILE_ATTEMPTS = 3
CANDIDATE_COUNT = 10
VALID_SOURCE = b'def target():\n    return 1\n'


@pytest.fixture
def reads(monkeypatch):
    """Observe actual input reads and attempted opens without replacing parsing."""
    opened = []
    consumed = []
    original_open = Path.open

    class Reader:
        def __init__(self, path, stream):
            self.path = path
            self.stream = stream

        def read(self, size):
            data = self.stream.read(size)
            consumed.append((self.path, len(data)))
            return data

    @contextmanager
    def track_open(path, mode='r', *args, **kwargs):
        if mode == 'rb':
            opened.append(path)
        with original_open(path, mode, *args, **kwargs) as stream:
            yield Reader(path, stream) if mode == 'rb' else stream

    monkeypatch.setattr(Path, 'open', track_open)
    monkeypatch.setattr(specification, 'MAX_SOURCE_BYTES', FILE_BYTES)
    monkeypatch.setattr(specification, 'MAX_TOTAL_SOURCE_BYTES', TOTAL_BYTES)
    monkeypatch.setattr(specification, 'MAX_SOURCE_FILES', FILE_ATTEMPTS)
    return opened, consumed


def sources(tmp_path, contents):
    paths = []
    for index, content in enumerate(contents):
        path = tmp_path / f'source_{index:02}.py'
        path.write_bytes(content)
        paths.append(path)
    return paths


def test_rejected_oversized_files_consume_total_read_budget(tmp_path, reads):
    paths = sources(tmp_path, [b'x' * (2 * FILE_BYTES)] * CANDIDATE_COUNT)
    opened, consumed = reads
    assert specification.inspect_sources(set(paths), MagicMock()) == {}
    assert opened == paths[:FILE_ATTEMPTS]
    assert sum(count for _, count in consumed) == TOTAL_BYTES


@pytest.mark.parametrize('content', [b'', b'x' * (2 * FILE_BYTES), None])
def test_file_attempt_budget_counts_skipped_and_unreadable_files(
    tmp_path, monkeypatch, reads, content
):
    paths = sources(tmp_path, [content or b''] * CANDIDATE_COUNT)
    if content is None:
        for path in paths:
            path.unlink()  # Each attempted open raises OSError.
    monkeypatch.setattr(specification, 'MAX_TOTAL_SOURCE_BYTES', 10 * TOTAL_BYTES)
    opened, _ = reads
    assert specification.inspect_sources(set(paths), MagicMock()) == {}
    assert opened == paths[:FILE_ATTEMPTS]


@pytest.mark.parametrize('limit', ['MAX_SOURCE_FILES', 'MAX_TOTAL_SOURCE_BYTES'])
def test_zero_budget_opens_no_source_files(tmp_path, monkeypatch, reads, limit):
    paths = sources(tmp_path, [VALID_SOURCE])
    monkeypatch.setattr(specification, limit, 0)
    opened, consumed = reads
    assert specification.inspect_sources(set(paths), MagicMock()) == {}
    assert not opened
    assert not consumed


def test_valid_sources_survive_when_later_reads_exhaust_the_budget(tmp_path, reads):
    paths = sources(
        tmp_path, [VALID_SOURCE, b'x' * (2 * FILE_BYTES), b'x' * (2 * FILE_BYTES)]
    )
    opened, consumed = reads
    result = specification.inspect_sources(set(paths), MagicMock())
    assert set(result) == {str(paths[0])}
    assert result[str(paths[0])]['target']['line_start'] == 1
    assert opened == paths
    assert sum(count for _, count in consumed) == TOTAL_BYTES


def test_oversize_detection_byte_is_counted_before_a_valid_file(
    tmp_path, monkeypatch, reads
):
    paths = sources(tmp_path, [b'x' * (FILE_BYTES + 1), VALID_SOURCE])
    monkeypatch.setattr(
        specification, 'MAX_TOTAL_SOURCE_BYTES', FILE_BYTES + 1 + len(VALID_SOURCE) + 1
    )
    opened, consumed = reads
    result = specification.inspect_sources(set(paths), MagicMock())
    assert set(result) == {str(paths[1])}
    assert opened == paths
    assert sum(count for _, count in consumed) == FILE_BYTES + 1 + len(VALID_SOURCE)


def test_partial_file_at_budget_boundary_is_never_inspected(
    tmp_path, monkeypatch, reads
):
    # The prefix is valid Python by itself; AST success must not accept truncation.
    paths = sources(
        tmp_path,
        [VALID_SOURCE + b'\nraise RuntimeError("unread suffix")\n', VALID_SOURCE],
    )
    monkeypatch.setattr(specification, 'MAX_TOTAL_SOURCE_BYTES', len(VALID_SOURCE))
    opened, consumed = reads
    assert specification.inspect_sources(set(paths), MagicMock()) == {}
    assert opened == paths[:1]
    assert sum(count for _, count in consumed) == len(VALID_SOURCE)


def test_complete_file_at_exact_total_boundary_is_conservatively_skipped(
    tmp_path, monkeypatch, reads
):
    paths = sources(tmp_path, [VALID_SOURCE])
    monkeypatch.setattr(specification, 'MAX_TOTAL_SOURCE_BYTES', len(VALID_SOURCE))
    assert specification.inspect_sources(set(paths), MagicMock()) == {}


def test_complete_file_at_per_file_limit_is_inspected(tmp_path, reads):
    content = VALID_SOURCE.ljust(FILE_BYTES, b' ')
    paths = sources(tmp_path, [content])
    _, consumed = reads
    result = specification.inspect_sources(set(paths), MagicMock())
    assert result[str(paths[0])]['target']['line_end'] == len(VALID_SOURCE.splitlines())
    assert sum(count for _, count in consumed) == FILE_BYTES


def test_partial_read_error_still_consumes_reserved_budget(
    tmp_path, monkeypatch, reads
):
    paths = sources(tmp_path, [b'x' * (2 * FILE_BYTES), VALID_SOURCE])
    monkeypatch.setattr(specification, 'MAX_TOTAL_SOURCE_BYTES', FILE_BYTES + 1)
    original_open = Path.open

    class FailingReader:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size):
            self.stream.read(size)
            raise OSError('Partial read failed')

    @contextmanager
    def fail_first_read(path, mode='r', *args, **kwargs):
        with original_open(path, mode, *args, **kwargs) as stream:
            yield FailingReader(stream) if path == paths[0] else stream

    monkeypatch.setattr(Path, 'open', fail_first_read)
    opened, consumed = reads
    assert specification.inspect_sources(set(paths), MagicMock()) == {}
    assert opened == paths[:1]
    assert sum(count for _, count in consumed) == FILE_BYTES + 1
