"""Regression coverage for directory resolution and upload-relative task links."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from nomad.datamodel import EntryArchive, EntryMetadata
from nomad.datamodel.metainfo.workflow import Link, TaskReference

from nomad_parser_pwd.parsers.parser import PythonWorkflowDefinitionParser
from nomad_parser_pwd.schema_packages.pwd import (
    PythonWorkflowDefinition,
    PythonWorkflowDefinitionNode,
    PythonWorkflowDefinitionTask,
)


@pytest.fixture
def task_bundle(tmp_path, monkeypatch):
    from nomad.parsing import parsers

    mainfile = tmp_path / 'workflow.json'
    mainfile.write_text('{}')
    match = MagicMock(
        side_effect=lambda path: (
            (MagicMock(), None) if Path(path).suffix == '.result' else (None, None)
        )
    )
    monkeypatch.setattr(parsers, 'match_parser', match)
    directory = PythonWorkflowDefinitionNode(value={'data': 'calculation'})
    result = PythonWorkflowDefinitionNode(name='result')
    source = PythonWorkflowDefinitionNode(name='source')
    task = PythonWorkflowDefinitionTask(
        name='calculation',
        inputs=[Link(name='working_directory', section=directory)],
        outputs=[Link(name='result', section=result)],
        section=source,
    )
    workflow = PythonWorkflowDefinition(tasks=[task])
    archive = EntryArchive(metadata=EntryMetadata(mainfile='bundle/workflow.json'))
    return workflow, archive, mainfile, match


@pytest.mark.parametrize('directory_source', ['input', 'metadata'])
@pytest.mark.parametrize(
    ('work_dir', 'relative_dir'),
    [
        ('calculations/run_1', 'calculations/run_1'),
        ('calculations\\run_1', 'calculations/run_1'),
        ('calculations/./branch/../run_1/', 'calculations/run_1'),
        ('./mock_calc', 'mock_calc'),
        ('mock_calc', 'mock_calc'),
        ('/home/user/mock_calc', 'mock_calc'),
        ('C:\\work\\mock_calc', 'mock_calc'),
        ('//server/share/mock_calc', 'mock_calc'),
        ('.', '.'),
    ],
)
def test_directory_paths(task_bundle, directory_source, work_dir, relative_dir):
    workflow, archive, mainfile, _ = task_bundle
    task = workflow.tasks[0]
    directory = task.inputs[0].section
    if directory_source == 'input':
        directory.value = {'data': work_dir}
    else:
        task.working_directory = work_dir
        directory.value = {'data': 'recipe_dir'}
    target = mainfile.parent / relative_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / 'calculation.result').write_text('fixture')
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )

    linked = workflow.tasks[0]
    assert isinstance(linked, TaskReference)
    path = (Path('bundle') / relative_dir / 'calculation.result').as_posix()
    assert f'../upload/archive/mainfile/{path}#/workflow2' in str(linked.task)
    assert linked.name == task.name
    assert linked.inputs[0].section is directory
    assert linked.outputs[0].section is task.outputs[0].section
    assert linked.section is task.section


@pytest.mark.parametrize('condition', ['missing', 'ambiguous', 'unmatched'])
def test_nested_directory_has_no_leaf_fallback(task_bundle, condition):
    workflow, archive, mainfile, _ = task_bundle
    task = workflow.tasks[0]
    task.inputs[0].section.value = {'data': 'calculations/run_1'}
    decoy = mainfile.parent / 'run_1'
    decoy.mkdir()
    (decoy / 'calculation.result').write_text('wrong calculation')
    if condition != 'missing':
        nested = mainfile.parent / 'calculations/run_1'
        nested.mkdir(parents=True)
        filenames = (
            ('first.result', 'second.result')
            if condition == 'ambiguous'
            else ('ignored.out',)
        )
        for filename in filenames:
            (nested / filename).write_text('fixture')
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )
    assert workflow.tasks[0] is task


def test_missing_metadata_directory_does_not_use_recipe_directory(task_bundle):
    workflow, archive, mainfile, _ = task_bundle
    task = workflow.tasks[0]
    task.working_directory = 'missing/run_1'
    recipe = mainfile.parent / 'calculation'
    recipe.mkdir()
    (recipe / 'calculation.result').write_text('recipe calculation')
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )
    assert workflow.tasks[0] is task


def test_workflow_file_is_excluded_from_root_directory_matching(task_bundle):
    workflow, archive, mainfile, match = task_bundle
    task = workflow.tasks[0]
    task.inputs[0].section.value = {'data': '.'}
    (mainfile.parent / 'calculation.result').write_text('fixture')
    match.side_effect = lambda path: (MagicMock(), None)
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )
    assert isinstance(workflow.tasks[0], TaskReference)
    assert 'bundle/calculation.result#/workflow2' in str(workflow.tasks[0].task)
    assert all(Path(call.args[0]) != mainfile for call in match.call_args_list)


@pytest.mark.parametrize('work_dir', ['../run_1', 'a/../../run_1', 'C:run_1', '\x00'])
def test_invalid_directory_stays_local(task_bundle, work_dir):
    workflow, archive, mainfile, match = task_bundle
    task = workflow.tasks[0]
    task.inputs[0].section.value = {'data': work_dir}
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )
    assert workflow.tasks[0] is task
    match.assert_not_called()


@pytest.mark.parametrize('link_kind', ['directory', 'file'])
def test_external_symlinks_are_excluded(task_bundle, tmp_path, link_kind):
    workflow, archive, _, match = task_bundle
    task = workflow.tasks[0]
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    output = outside / 'calculation.result'
    output.write_text('fixture')
    calculation = bundle / 'calculation'
    if link_kind == 'directory':
        calculation.symlink_to(outside, target_is_directory=True)
    else:
        calculation.mkdir()
        (calculation / output.name).symlink_to(output)
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(bundle / 'workflow.json'), archive, MagicMock()
    )
    assert workflow.tasks[0] is task
    match.assert_not_called()


@pytest.mark.parametrize(
    'metadata_mainfile',
    [
        None,
        '',
        '../server/workflow.json',
        '/server/workflow.json',
        'C:\\server\\workflow.json',
    ],
)
def test_upload_relative_metadata_is_required(task_bundle, metadata_mainfile):
    workflow, archive, mainfile, match = task_bundle
    task = workflow.tasks[0]
    archive.metadata.mainfile = metadata_mainfile
    PythonWorkflowDefinitionParser()._resolve_task_references(
        workflow, str(mainfile), archive, MagicMock()
    )
    assert workflow.tasks[0] is task
    match.assert_not_called()


@pytest.mark.parametrize('directory_source', ['input', 'metadata'])
def test_parse_distinguishes_nested_branches(tmp_path, monkeypatch, directory_source):
    """The parse entry point preserves branch identity, links, and provenance."""
    from nomad.parsing import parsers

    source_dir = Path(__file__).parents[1] / 'data/data_export'
    data = json.loads((source_dir / 'workflow.json').read_text())
    nodes = {node['id']: node for node in data['nodes']}
    nested_directories = {2: 'branch_a/run_1', 8: 'branch_b/run_1'}
    expected_directories = {}
    for node in data['nodes']:
        if node.get('value') != 'workflow.calculate_qe':
            continue
        relative_dir = nested_directories.get(
            node['id'], Path(node['working_directory']).name
        )
        expected_directories[node['id']] = relative_dir
        if node['id'] in nested_directories:
            if directory_source == 'metadata':
                node['working_directory'] = relative_dir
            else:
                node.pop('working_directory')
                edge = next(
                    edge
                    for edge in data['edges']
                    if edge['target'] == node['id']
                    and edge.get('targetPort') == 'working_directory'
                )
                nodes[edge['source']]['value'] = relative_dir
        directory = tmp_path / relative_dir
        directory.mkdir(parents=True)
        (directory / 'calculation.result').write_text('fixture')
    decoy = tmp_path / 'run_1'
    decoy.mkdir()
    (decoy / 'calculation.result').write_text('wrong calculation')
    for filename in ('workflow.py', 'environment.yaml'):
        (tmp_path / filename).write_bytes((source_dir / filename).read_bytes())
    mainfile = tmp_path / 'workflow.json'
    mainfile.write_text(json.dumps(data))
    monkeypatch.setattr(
        parsers,
        'match_parser',
        lambda path: (
            (MagicMock(), None) if Path(path).suffix == '.result' else (None, None)
        ),
    )
    parser = PythonWorkflowDefinitionParser()
    original = EntryArchive()
    parser.parse(str(mainfile), original, None)
    archive = EntryArchive(metadata=EntryMetadata(mainfile='bundle/workflow.json'))
    parser.parse(str(mainfile), archive, None)
    assert len(archive.workflow2.tasks) == len(original.workflow2.tasks)
    for before, after in zip(original.workflow2.tasks, archive.workflow2.tasks):
        if isinstance(before, PythonWorkflowDefinitionTask):
            assert isinstance(after, TaskReference)
            directory = expected_directories[before.node_id]
            target = f'bundle/{directory}/calculation.result'
            assert f'../upload/archive/mainfile/{target}#/workflow2' in str(after.task)
        else:
            assert len(after.tasks) == len(before.tasks)
        for attribute in ('inputs', 'outputs'):
            expected = [
                (link.name, link.section.m_path())
                for link in getattr(before, attribute)
            ]
            actual = [
                (link.name, link.section.m_path()) for link in getattr(after, attribute)
            ]
            assert actual == expected
        if before.section is not None:
            assert after.section.m_path() == before.section.m_path()
