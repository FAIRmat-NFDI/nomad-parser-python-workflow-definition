"""Link the uploaded PWD specification and enrich function provenance."""

import base64
import filecmp
import json
import posixpath
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from nomad.datamodel.metainfo.workflow import Link

from ..schema_packages.pwd import PWDSpecificationFile

# Largest complete file eligible for AST inspection.
MAX_SOURCE_BYTES = 1024 * 1024
# Total bytes read, including rejected files and oversize-detection bytes.
MAX_TOTAL_SOURCE_BYTES = 4 * MAX_SOURCE_BYTES
# Attempted files, including empty, oversized, and unreadable files.
MAX_SOURCE_FILES = 64
SOURCE_INSPECTION_TIMEOUT = 5
FILE_LABELS = {
    'graph': 'PWD graph specification',
    'python_source': 'PWD Python implementation',
    'environment': 'PWD software environment',
}
FILE_DESCRIPTIONS = {
    'graph': 'JSON specification of the PWD workflow graph.',
    'python_source': 'Python implementation supplied with the PWD workflow.',
    'environment': (
        'Declared conda software requirements; not a record of the installed '
        'execution environment.'
    ),
}


def contained_file(root: Path, relative: str) -> Path | None:
    """Find a file without following a path outside the workflow folder."""
    if '\x00' in relative or PureWindowsPath(relative).drive:
        return None
    path = root / relative
    try:
        if path.is_file() and path.resolve().is_relative_to(root):
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    return None


@dataclass(frozen=True)
class CompanionFiles:
    root: Path
    python_source: Path | None
    environments: tuple[Path, ...]


def find_companions(mainfile: str) -> CompanionFiles:
    root = Path(mainfile).resolve().parent
    environments = tuple(
        path
        for name in ('environment.yaml', 'environment.yml')
        if (path := contained_file(root, name)) is not None
    )
    if len(environments) > 1:
        try:
            if filecmp.cmp(*environments, shallow=False):
                environments = environments[:1]
        except OSError:
            pass
    return CompanionFiles(root, contained_file(root, 'workflow.py'), environments)


def upload_path(mainfile: str, archive, path: Path) -> str | None:
    """Translate a contained file into an upload-relative raw-file reference."""
    metadata_path = getattr(getattr(archive, 'metadata', None), 'mainfile', None)
    if (
        not isinstance(metadata_path, str)
        or not metadata_path
        or '\x00' in metadata_path
    ):
        return None
    metadata_path = metadata_path.replace('\\', '/')
    if metadata_path.startswith('/') or PureWindowsPath(metadata_path).drive:
        return None
    metadata_path = posixpath.normpath(metadata_path)
    if (
        metadata_path == '..'
        or metadata_path.startswith('../')
        or posixpath.basename(metadata_path) != Path(mainfile).name
    ):
        return None
    root = Path(mainfile).resolve().parent
    try:
        if not path.resolve().is_relative_to(root):
            return None
        relative = path.relative_to(root).as_posix()
    except (OSError, ValueError, RuntimeError):
        return None
    return posixpath.join(posixpath.dirname(metadata_path), relative)


def module_source(root: Path, module: str) -> Path | None:
    parts = module.split('.')
    if not all(part.isidentifier() for part in parts):
        return None
    relative = '/'.join(parts)
    candidates = [
        path
        for name in (f'{relative}.py', f'{relative}/__init__.py')
        if (path := contained_file(root, name)) is not None
    ]
    return candidates[0] if len(candidates) == 1 else None


def inspect_sources(paths: set[Path], logger) -> dict:
    """Bound file attempts and actual reads before optional AST inspection.

    A full read at the remaining byte limit cannot establish EOF. Skip that
    last file rather than inspect potentially truncated source. Previously
    collected files can still be inspected when the read budget is exhausted.
    The subprocess timeout applies to the AST helper, not to filesystem reads.
    """
    sources = {}
    total_read_bytes = 0
    for attempted_files, path in enumerate(sorted(paths)):
        remaining_bytes = MAX_TOTAL_SOURCE_BYTES - total_read_bytes
        if attempted_files >= MAX_SOURCE_FILES or remaining_bytes <= 0:
            logger.warning('PWD source read budget exceeded')
            break
        read_limit = min(MAX_SOURCE_BYTES + 1, remaining_bytes)
        try:
            with path.open('rb') as stream:
                # Reserve the request so a partial read followed by an I/O error
                # cannot bypass the budget. Refund unused bytes on success.
                total_read_bytes += read_limit
                source = stream.read(read_limit)
                total_read_bytes -= read_limit - len(source)
        except OSError:
            continue
        if not source or len(source) > MAX_SOURCE_BYTES:
            logger.warning(f'Skipping empty or oversized Python source: {path.name}')
            continue
        if len(source) == read_limit:
            logger.warning(
                f'Skipping Python source at the read-budget boundary: {path.name}'
            )
            break
        sources[str(path)] = base64.b64encode(source).decode('ascii')
    if not sources:
        return {}
    helper = Path(__file__).with_name('_source_inspection.py')
    try:
        result = subprocess.run(
            [sys.executable, '-I', '-S', str(helper)],
            input=json.dumps(sources),
            text=True,
            capture_output=True,
            check=True,
            timeout=SOURCE_INSPECTION_TIMEOUT,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        logger.warning(
            f'Cannot inspect uploaded Python sources: {type(error).__name__}'
        )
        return {}


def enrich_function_sources(workflow, mainfile, archive, *, root, logger):
    resolved = {}
    for node in workflow.pwd_nodes:
        source = node.function_source
        if source is None:
            continue
        source.file = None
        source.line_start = None
        source.line_end = None
        source.description = (
            f'Python implementation of {source.module}.{source.function_name}'
        )
        path = module_source(root, source.module)
        if path is not None:
            resolved[node.node_id] = path
            source.file = upload_path(mainfile, archive, path)
    inspected = inspect_sources(set(resolved.values()), logger)
    for node in workflow.pwd_nodes:
        path = resolved.get(node.node_id)
        if path is None:
            continue
        source = node.function_source
        function = inspected.get(str(path), {}).get(source.function_name)
        if function:
            source.line_start = function['line_start']
            source.line_end = function['line_end']
            if function['description']:
                source.description = function['description']


def attach_specification_files(workflow, mainfile, archive, *, companions, logger):
    """Add context inputs after graph grouping, preserving function data flow."""
    candidates = [('graph', Path(mainfile).resolve())]
    if companions.python_source is not None:
        candidates.append(('python_source', companions.python_source))
    candidates.extend(('environment', path) for path in companions.environments)
    ambiguous_environment = len(companions.environments) > 1
    if ambiguous_environment:
        logger.warning('Conflicting environment.yaml and environment.yml; linking both')
    existing = {
        (section.role, section.file): section
        for section in workflow.method.specification_files
    }
    sections = []
    links = []
    for role, path in candidates:
        relative = upload_path(mainfile, archive, path)
        if relative is None:
            continue
        section = existing.get((role, relative))
        if section is None:
            section = PWDSpecificationFile(role=role, file=relative)
        section.description = FILE_DESCRIPTIONS[role]
        label = FILE_LABELS[role]
        if role == 'environment' and ambiguous_environment:
            label += f' ({path.name})'
            section.description += (
                ' Conflicts with the other supplied environment file.'
            )
        try:
            if path.stat().st_size == 0:
                section.description += ' The uploaded file is empty.'
                logger.warning(f'Empty PWD specification file: {path.name}')
        except OSError:
            continue
        sections.append(section)
        links.append(Link(name=label, section=section))
    workflow.inputs = [
        link
        for link in workflow.inputs
        if link.section is None
        or not isinstance(link.section.m_resolved(), PWDSpecificationFile)
    ]
    workflow.method.specification_files = sections
    workflow.inputs.extend(links)


def enrich_specification(workflow, mainfile, archive, *, companions, logger):
    enrich_function_sources(
        workflow, mainfile, archive, root=companions.root, logger=logger
    )
    attach_specification_files(
        workflow, mainfile, archive, companions=companions, logger=logger
    )
