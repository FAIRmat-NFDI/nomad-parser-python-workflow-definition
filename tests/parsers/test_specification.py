"""Uploaded specification files are provenance, never executable parser inputs."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from nomad.datamodel import EntryArchive, EntryMetadata

from nomad_parser_pwd.parsers import specification
from nomad_parser_pwd.parsers.parser import PythonWorkflowDefinitionParser
from nomad_parser_pwd.schema_packages.pwd import PWDSpecificationFile

DATA = Path(__file__).parents[1] / 'data'
ARITHMETIC_TASKS = 3
DEFAULT_SOURCE = """raise RuntimeError('Uploaded code must never execute')

def get_prod_and_div(x, y):
    return x * y, x / y

def get_sum(x, y):
    return x + y

def get_square(x):
    return x * x
"""


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / 'workflow'
    root.mkdir()
    graph = json.loads((DATA / 'arithmetic/workflow.json').read_text())
    (root / 'workflow.json').write_text(json.dumps(graph))
    (root / 'workflow.py').write_text(DEFAULT_SOURCE)
    (root / 'environment.yaml').write_text('dependencies:\n- python=3.12\n')
    return root


def parse_bundle(root, metadata_mainfile='bundle/workflow.json'):
    archive = EntryArchive(metadata=EntryMetadata(mainfile=metadata_mainfile))
    PythonWorkflowDefinitionParser().parse(str(root / 'workflow.json'), archive, None)
    return archive


def function_source(archive, function='get_sum'):
    return next(
        node.function_source
        for node in archive.workflow2.pwd_nodes
        if node.function_source and node.function_source.function_name == function
    )


def set_function_module(root, module):
    path = root / 'workflow.json'
    graph = json.loads(path.read_text())
    for node in graph['nodes']:
        if node.get('value') == 'workflow.get_sum':
            node['value'] = f'{module}.get_sum'
    path.write_text(json.dumps(graph))


@pytest.mark.parametrize(
    'metadata', ['workflow.json', 'nested folder/bundle/workflow.json']
)
def test_triad_file_links_and_original_graph(bundle, metadata):
    archive = parse_bundle(bundle, metadata)
    workflow = archive.workflow2
    prefix = Path(metadata).parent
    files = workflow.method.specification_files
    assert {file.role: file.file for file in files} == {
        'graph': (prefix / 'workflow.json').as_posix(),
        'python_source': (prefix / 'workflow.py').as_posix(),
        'environment': (prefix / 'environment.yaml').as_posix(),
    }
    assert {
        link.section
        for link in workflow.inputs
        if isinstance(link.section, PWDSpecificationFile)
    } == set(files)
    assert all(file.description for file in files)
    baseline = parse_bundle(bundle, None).workflow2
    assert [(node.node_id, node.node_type) for node in workflow.pwd_nodes] == [
        (node.node_id, node.node_type) for node in baseline.pwd_nodes
    ]
    assert workflow.method.original_node_count == baseline.method.original_node_count
    assert (
        len(workflow.tasks),
        workflow.results.n_nodes,
        workflow.results.n_edges,
    ) == (3, 6, 6)
    source = function_source(archive)
    assert source.source_path == 'workflow.py'
    assert source.file == (prefix / 'workflow.py').as_posix()
    assert (source.line_start, source.line_end) == (6, 7)
    assert source.description == 'Python implementation of workflow.get_sum'


def test_source_docstring_decorators_async_and_encoding(bundle):
    source = (
        '# coding: latin-1\n'
        'def decorator(function):\n    return function\n'
        '@decorator\n'
        'async def get_sum(x, y):\n'
        '    """Somme café."""\n'
        '    return x + y\n'
    )
    (bundle / 'workflow.py').write_bytes(source.encode('latin-1'))
    result = function_source(parse_bundle(bundle))
    assert result.description == 'Somme café.'
    assert (result.line_start, result.line_end) == (4, 7)


@pytest.mark.parametrize(
    'source',
    [
        b'',
        b'not valid python !',
        b'\xff',
        b'def get_sum(x, y): return x + y\ndef get_sum(x, y): return x - y',
        b'def get_sum(x, y): return x + y\nif True:\n def get_sum(x, y): return 0',
        b'def get_sum(x, y): return x + y\nget_sum = lambda x, y: 0',
        b'from another_module import get_sum',
    ],
)
def test_unresolved_function_keeps_file_without_guessed_lines(bundle, source):
    (bundle / 'workflow.py').write_bytes(source)
    archive = parse_bundle(bundle)
    result = function_source(archive)
    assert result.file == 'bundle/workflow.py'
    assert result.line_start is None and result.line_end is None
    assert len(archive.workflow2.tasks) == ARITHMETIC_TASKS


@pytest.mark.parametrize('layout', ['helpers/math.py', 'helpers/math/__init__.py'])
def test_module_source_layouts(bundle, layout):
    set_function_module(bundle, 'helpers.math')
    path = bundle / layout
    path.parent.mkdir(parents=True)
    path.write_text('def get_sum(x, y):\n    return x + y\n')
    source = function_source(parse_bundle(bundle))
    assert source.file == f'bundle/{layout}'
    assert (source.line_start, source.line_end) == (1, 2)


def test_ambiguous_module_layout_stays_inferred(bundle):
    set_function_module(bundle, 'helpers')
    (bundle / 'helpers.py').write_text('def get_sum(x, y): return x + y')
    (bundle / 'helpers').mkdir()
    (bundle / 'helpers/__init__.py').write_text('def get_sum(x, y): return x + y')
    source = function_source(parse_bundle(bundle))
    assert source.source_path == 'helpers.py'
    assert source.file is None and source.line_start is None


@pytest.mark.parametrize('module', ['pathlib', '../outside', '/outside', 'C:outside'])
def test_module_resolution_never_uses_server_modules_or_paths(bundle, module):
    set_function_module(bundle, module)
    if module == '../outside':
        with pytest.raises(ValueError):
            parse_bundle(bundle)
        return
    source = function_source(parse_bundle(bundle))
    assert source.file is None and source.line_start is None


def test_source_symlink_outside_workflow_is_not_read(bundle, tmp_path):
    set_function_module(bundle, 'outside')
    outside = tmp_path / 'outside.py'
    outside.write_text('def get_sum(x, y): return x + y')
    (bundle / 'outside.py').symlink_to(outside)
    source = function_source(parse_bundle(bundle))
    assert source.file is None and source.line_start is None


@pytest.mark.parametrize('filename', ['workflow.py', 'environment.yaml'])
def test_required_companion_symlink_outside_workflow_is_rejected(
    bundle, tmp_path, filename
):
    target = tmp_path / filename
    original = bundle / filename
    original.rename(target)
    original.symlink_to(target)
    with pytest.raises(FileNotFoundError, match='Missing required companion files'):
        parse_bundle(bundle)


@pytest.mark.parametrize('alias', ['only_yml', 'identical', 'conflicting'])
def test_environment_aliases(bundle, alias):
    yaml = bundle / 'environment.yaml'
    yml = bundle / 'environment.yml'
    yml.write_bytes(yaml.read_bytes())
    if alias == 'only_yml':
        yaml.unlink()
    elif alias == 'conflicting':
        yml.write_text('dependencies:\n- python=3.11\n')
    parser = PythonWorkflowDefinitionParser()
    assert parser._has_companion_files(str(bundle / 'workflow.json'))
    workflow = parse_bundle(bundle).workflow2
    environments = [
        file
        for file in workflow.method.specification_files
        if file.role == 'environment'
    ]
    if alias == 'conflicting':
        assert {file.file for file in environments} == {
            'bundle/environment.yaml',
            'bundle/environment.yml',
        }
        assert all('Conflicts' in file.description for file in environments)
        assert workflow.method.execution_environment is None
    else:
        suffix = 'yml' if alias == 'only_yml' else 'yaml'
        assert [file.file for file in environments] == [f'bundle/environment.{suffix}']


@pytest.mark.parametrize(
    'metadata',
    [
        None,
        '',
        '../workflow.json',
        '/server/workflow.json',
        'C:\\server\\workflow.json',
        'other.json',
    ],
)
def test_missing_or_invalid_upload_metadata_never_fabricates_file_links(
    bundle, metadata
):
    archive = parse_bundle(bundle, metadata)
    assert not archive.workflow2.method.specification_files
    assert all(
        not node.function_source.file
        for node in archive.workflow2.pwd_nodes
        if node.function_source
    )


def test_enrichment_round_trip_and_normalization_are_idempotent(bundle):
    archive = parse_bundle(bundle)
    workflow = archive.workflow2
    expected = workflow.m_to_dict()
    original_files = list(workflow.method.specification_files)
    mainfile = str(bundle / 'workflow.json')
    for _ in range(2):
        workflow.normalize(archive, MagicMock())
        specification.enrich_specification(
            workflow,
            mainfile,
            archive,
            companions=specification.find_companions(mainfile),
            logger=MagicMock(),
        )
    assert workflow.m_to_dict() == expected
    assert all(
        before is after
        for before, after in zip(original_files, workflow.method.specification_files)
    )
    restored = EntryArchive.m_from_dict(archive.m_to_dict())
    assert function_source(restored).file == 'bundle/workflow.py'
    assert (
        restored.workflow2.inputs[-1].section.file
        == restored.workflow2.method.specification_files[-1].file
    )


@pytest.mark.parametrize(
    'budget', ['MAX_SOURCE_BYTES', 'MAX_TOTAL_SOURCE_BYTES', 'MAX_SOURCE_FILES']
)
def test_source_resource_budgets_keep_graph_and_file_links(bundle, monkeypatch, budget):
    monkeypatch.setattr(specification, budget, 0)
    archive = parse_bundle(bundle)
    assert function_source(archive).file == 'bundle/workflow.py'
    assert function_source(archive).line_start is None
    assert archive.workflow2.tasks


def test_source_worker_timeout_keeps_graph_and_file_links(bundle, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('source inspection', 5)

    monkeypatch.setattr(specification.subprocess, 'run', timeout)
    archive = parse_bundle(bundle)
    assert function_source(archive).file == 'bundle/workflow.py'
    assert function_source(archive).line_start is None
    assert archive.workflow2.tasks


def test_graph_edges_are_unchanged_by_context_inputs(bundle):
    baseline = parse_bundle(bundle, None).workflow2
    enriched = parse_bundle(bundle).workflow2
    for before, after in zip(baseline.tasks, enriched.tasks):
        for direction in ['inputs', 'outputs']:
            assert [
                (link.name, link.section.m_path())
                for link in getattr(before, direction)
            ] == [
                (link.name, link.section.m_path()) for link in getattr(after, direction)
            ]
    assert (baseline.n_nodes, baseline.n_edges) == (enriched.n_nodes, enriched.n_edges)


def test_round_trip_enrichment_does_not_duplicate_context_inputs(bundle):
    original = parse_bundle(bundle)
    archive = EntryArchive.m_from_dict(original.m_to_dict())
    mainfile = str(bundle / 'workflow.json')
    specification.enrich_specification(
        archive.workflow2,
        mainfile,
        archive,
        companions=specification.find_companions(mainfile),
        logger=MagicMock(),
    )
    assert archive.workflow2.m_to_dict() == original.workflow2.m_to_dict()
    assert archive.workflow2.n_nodes == original.workflow2.n_nodes


def test_old_source_metadata_still_loads():
    from nomad_parser_pwd.schema_packages.pwd import PythonFunctionSource

    source = PythonFunctionSource.m_from_dict(
        {
            'module': 'workflow',
            'function_name': 'get_sum',
            'source_path': 'workflow.py',
        }
    )
    assert source.source_path == 'workflow.py'
    assert source.file is None and source.line_start is None


@pytest.mark.parametrize('filename', ['workflow.py', 'environment.yaml'])
def test_empty_specification_files_are_explicit(bundle, filename):
    (bundle / filename).write_bytes(b'')
    workflow = parse_bundle(bundle).workflow2
    section = next(
        file
        for file in workflow.method.specification_files
        if file.file.endswith(filename)
    )
    assert 'empty' in section.description


@pytest.mark.parametrize(
    'source',
    [
        b'def get_sum(x, y): return x + y\nfrom helpers import *',
        b'x = ' + b'(' * 2000 + b'1' + b')' * 2000,
    ],
)
def test_dynamic_or_pathological_source_has_no_guessed_location(bundle, source):
    (bundle / 'workflow.py').write_bytes(source)
    archive = parse_bundle(bundle)
    assert function_source(archive).file
    assert function_source(archive).line_start is None


def test_worker_failure_is_optional_enrichment(bundle, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, 'source inspection')

    monkeypatch.setattr(specification.subprocess, 'run', fail)
    archive = parse_bundle(bundle)
    assert function_source(archive).file
    assert function_source(archive).line_start is None


def test_restored_fixture_archives_and_provenance():
    import hashlib
    import zipfile

    root = DATA / 'data_export'
    hashes = {
        'workflow.py': hashlib.sha256(
            (DATA / 'quantum_espresso/workflow.py').read_bytes()
        ).hexdigest(),
        'environment.yaml': (
            'e056d67994cad21c6e9eb77f6900d9a5c4845f8948369e6d3bab081e399e1205'
        ),
    }
    readme = (root / 'README_PWD_FIXTURE.md').read_text()
    with zipfile.ZipFile(root / 'test_upload.zip') as archive:
        for name, digest in hashes.items():
            content = (root / name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == digest
            assert digest in readme
            assert archive.read(name) == content
        assert archive.read('workflow.json') == (root / 'workflow.json').read_bytes()
        assert archive.read('LICENSE_PWD') == (root / 'LICENSE_PWD').read_bytes()


def test_enrichment_preserves_parallel_grouping_and_calculation_targets(
    tmp_path, monkeypatch
):
    import shutil

    from nomad.datamodel.metainfo.workflow import TaskReference
    from nomad.parsing import parsers

    root = tmp_path / 'bundle'
    root.mkdir()
    original = DATA / 'data_export'
    for name in ['workflow.json', 'workflow.py', 'environment.yaml']:
        shutil.copyfile(original / name, root / name)
    graph = json.loads((root / 'workflow.json').read_text())
    expected_paths = set()
    for node in graph['nodes']:
        if node.get('value') == 'workflow.calculate_qe':
            folder = root / Path(node['working_directory']).name
            folder.mkdir()
            (folder / 'calculation.result').write_text('fixture')
            expected_paths.add(f'bundle/{folder.name}/calculation.result')
    monkeypatch.setattr(
        parsers,
        'match_parser',
        lambda path: (MagicMock(), None) if path.endswith('.result') else (None, None),
    )
    workflow = parse_bundle(root).workflow2
    tasks = workflow.tasks
    references = [task for task in tasks if isinstance(task, TaskReference)]
    groups = [task for task in tasks if task.name.startswith('Utility Functions')]
    assert {
        str(task.task).split('/archive/mainfile/')[1].split('#')[0]
        for task in references
    } == expected_paths
    assert [len(group.tasks) for group in groups] == [2, 6, 3]
    assert all(group.inputs and group.outputs for group in groups)
    assert len(workflow.method.specification_files) == ARITHMETIC_TASKS


def test_graph_count_accepts_an_unresolved_input():
    from nomad.datamodel.metainfo.workflow import Link

    from nomad_parser_pwd.schema_packages.pwd import PythonWorkflowDefinition

    workflow = PythonWorkflowDefinition(inputs=[Link(name='unresolved')])
    assert workflow.n_nodes == 1
