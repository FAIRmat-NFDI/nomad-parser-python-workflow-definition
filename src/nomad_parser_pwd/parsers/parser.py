#
# Copyright The NOMAD Authors.
#
# This file is part of NOMAD. See https://nomad-lab.eu for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
import os
import posixpath
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nomad.datamodel.datamodel import EntryArchive
    from structlog.stdlib import BoundLogger

from nomad.config import config
from nomad.datamodel.metainfo.workflow import TaskReference
from nomad.parsing.parser import MatchingParser
from python_workflow_definition.models import PythonWorkflowDefinitionWorkflow

from ..schema_packages.pwd import (
    PythonWorkflowDefinition,
)

configuration = config.get_plugin_entry_point(
    'nomad_parser_pwd.parsers:parser_entry_point'
)


class PythonWorkflowDefinitionParser(MatchingParser):
    """
    Parser for Python Workflow Definition JSON files.

    This parser identifies and processes JSON files containing Python workflow
    definitions as defined by the python-workflow-definition package. The parser
    validates the JSON structure against the expected schema and creates NOMAD
    workflow archives.
    """

    def __init__(self):
        super().__init__(
            name='parsers/python_workflow_definition',
            code_name='Python Workflow Definition',
            code_homepage='https://github.com/nomad-coe/python-workflow-definition',
            mainfile_name_re=r'(^|.*/)workflow\.json$',
            mainfile_mime_re=r'application/json',
        )

    def find_mainfile_in_directory(
        self, directory_path: str, logger=None, *, mainfile: str | None = None
    ) -> str | None:
        """
        Find the unique file in a task directory that NOMAD recognizes.

        The PWD graph determines the execution task and its directory. NOMAD's
        parser registry determines whether files in that directory become entries;
        filenames and extensions are deliberately not interpreted here. Multiple
        matched files are ambiguous and therefore do not produce a reference.
        """
        directory = Path(directory_path)
        try:
            source = Path(mainfile).resolve() if mainfile else None
            root = source.parent if source else directory.resolve()
            if not directory.resolve().is_relative_to(root):
                return None
            files = sorted(directory.iterdir())
        except (OSError, ValueError, RuntimeError):
            return None

        from nomad.parsing.parsers import match_parser

        matched_files = []
        try:
            for candidate in files:
                resolved = candidate.resolve()
                if (
                    not candidate.is_file()
                    or not resolved.is_relative_to(root)
                    or resolved == source
                ):
                    continue
                parser, _ = match_parser(str(candidate))
                if parser is not None:
                    matched_files.append(candidate.name)
        except (OSError, ValueError, RuntimeError) as error:
            if logger is not None:
                logger.warning(f'Cannot inspect {directory_path}: {error}')
            return None

        if len(matched_files) == 1:
            return matched_files[0]

        if len(matched_files) > 1 and logger is not None:
            logger.warning(
                f'Cannot infer a unique referenced entry for {directory_path}: '
                f'NOMAD matched {matched_files}.'
            )
        return None

    @staticmethod
    def _normalize_working_directory(work_dir: str) -> str | None:
        """Keep relative hierarchy and rebase legacy absolute export paths."""
        if not isinstance(work_dir, str) or not work_dir or '\x00' in work_dir:
            return None
        work_dir = work_dir.replace('\\', '/')
        windows_path = PureWindowsPath(work_dir)
        if windows_path.is_absolute() or work_dir.startswith('/'):
            # Absolute exporter paths identify a folder bundled beside workflow.json.
            return PureWindowsPath(posixpath.normpath(work_dir)).name or None
        if windows_path.drive:
            return None

        parts = []
        for part in work_dir.split('/'):
            if part in ('', '.'):
                continue
            if part == '..':
                if not parts:
                    return None
                parts.pop()
            else:
                parts.append(part)
        return '/'.join(parts) or '.'

    @staticmethod
    def _get_task_working_directory(task) -> str | None:
        """Read execution-directory information represented by the PWD task graph."""
        working_directory_input = next(
            (
                input_link
                for input_link in task.inputs
                if getattr(input_link, 'name', None) == 'working_directory'
            ),
            None,
        )
        if working_directory_input is None:
            return None

        # Exported workflows may record the resolved execution directory directly
        # on the function node.
        working_directory = getattr(task, 'working_directory', None)
        if working_directory:
            return working_directory

        # Recipe-only workflows carry the directory as the value of the node linked
        # to the function's working_directory input port.
        section = working_directory_input.section
        value = getattr(section, 'value', None) if section is not None else None
        if isinstance(value, dict):
            value = value.get('data')
        return value if isinstance(value, str) and value else None

    def is_mainfile(
        self,
        filename: str,
        mime: str,
        buffer: bytes,
        decoded_buffer: str,
        compression: str = None,
    ) -> bool:
        """
        Determine if the file is a Python workflow definition JSON file.

        Requirements for detection:
        1. File must be named exactly "workflow.json"
        2. The JSON content must match PWD structure

        Note: Companion files (workflow.py, environment.yaml) are checked during
        parsing and will cause parsing errors if missing, but don't prevent
        initial file detection for partial parsing scenarios.

        Args:
            filename: Name of the file being tested
            mime: MIME type of the file
            buffer: Raw file content as bytes
            decoded_buffer: File content as decoded string
            compression: Compression type (if any)

        Returns:
            True if this is a Python workflow definition file, False otherwise
        """
        # Check if filename is exactly "workflow.json"
        if not filename.endswith('/workflow.json') and filename != 'workflow.json':
            return False

        # We search for unique PWD keywords like "nodes" or "edges"
        # We do this because the buffer might be incomplete due to chunking
        if '"nodes"' in decoded_buffer or "'nodes'" in decoded_buffer:
            return True

        # Only validate JSON structure for initial detection
        # Companion files will be checked during parsing
        return self._validate_pwd_structure(decoded_buffer)

    def _check_required_companion_files(self, json_filename: str, logger) -> None:
        """
        Check for required companion files and raise errors if missing.

        This allows partial parsing but marks parsing as unsuccessful if
        companion files are missing.
        """
        import os

        directory = os.path.dirname(json_filename)
        if not directory:
            directory = '.'

        missing_files = []

        # Check for required workflow.py file
        workflow_py_path = os.path.join(directory, 'workflow.py')
        if not os.path.isfile(workflow_py_path):
            missing_files.append('workflow.py')

        # Check for required environment.yaml file
        environment_yaml_path = os.path.join(directory, 'environment.yaml')
        if not os.path.isfile(environment_yaml_path):
            missing_files.append('environment.yaml')

        # Log status of companion files
        self._log_companion_files(json_filename, logger)

        # Raise error if any required files are missing
        if missing_files:
            error_msg = (
                f'Missing required companion files: {", ".join(missing_files)}. '
                'Python Workflow Definition projects require workflow.json, '
                'workflow.py, and environment.yaml files.'
            )
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        logger.info('All required companion files found')

    def _has_companion_files(self, json_filename: str) -> bool:
        """
        Check for required companion files.

        Required: workflow.py, environment.yaml
        """
        import os

        # Get the directory containing the workflow.json file
        directory = os.path.dirname(json_filename)
        if not directory:
            directory = '.'

        # Check for required workflow.py file
        workflow_py_path = os.path.join(directory, 'workflow.py')
        if not os.path.isfile(workflow_py_path):
            return False

        # Check for required environment.yaml file
        environment_yaml_path = os.path.join(directory, 'environment.yaml')
        if not os.path.isfile(environment_yaml_path):
            return False

        return True  # Both required files are present

    def _validate_pwd_structure(self, content: str) -> bool:
        """Validate if content matches Python workflow definition structure."""
        try:
            data = json.loads(content)

            # Check basic structure
            if not self._has_required_fields(data):
                return False

            # Check for PWD-specific patterns
            if not self._has_pwd_patterns(data):
                return False

            # Validate nodes and edges structure
            if not self._validate_nodes_and_edges(data):
                return False

            # Final validation with Pydantic model
            try:
                PythonWorkflowDefinitionWorkflow.load_json_str(content)
                return True
            except Exception:
                return False

        except (json.JSONDecodeError, KeyError, TypeError):
            return False

    def _has_pwd_patterns(self, data: dict) -> bool:
        """Check for Python workflow definition specific patterns."""
        # Check version format (semantic versioning)
        version = data.get('version', '')
        if not isinstance(version, str) or not version:
            return False

        # Look for function nodes with module.function pattern
        nodes = data.get('nodes', [])
        function_nodes = [n for n in nodes if n.get('type') == 'function']

        if function_nodes:
            # Check if at least one function node has module.function format
            has_module_function = any(
                isinstance(node.get('value'), str) and '.' in node.get('value', '')
                for node in function_nodes
            )
            if not has_module_function:
                return False

        # Check edge structure with sourcePort/targetPort
        edges = data.get('edges', [])
        if edges:
            # Check if edges have the expected PWD structure
            has_port_structure = any(
                'sourcePort' in edge and 'targetPort' in edge for edge in edges
            )
            if not has_port_structure:
                return False

        return True

    def _has_required_fields(self, data: dict) -> bool:
        """Check if data has required top-level fields."""
        if not isinstance(data, dict):
            return False
        required_fields = ['version', 'nodes', 'edges']
        return all(field in data for field in required_fields)

    def _validate_nodes_and_edges(self, data: dict) -> bool:
        """Validate nodes and edges structure."""
        nodes = data.get('nodes', [])
        edges = data.get('edges', [])

        if not isinstance(nodes, list) or not isinstance(edges, list):
            return False

        # Validate node structure
        for node in nodes:
            if not self._validate_node(node):
                return False

        # Validate edge structure
        for edge in edges:
            if not self._validate_edge(edge):
                return False

        return True

    def _validate_node(self, node: dict) -> bool:
        """Validate individual node structure."""
        if not isinstance(node, dict):
            return False
        if not all(field in node for field in ['id', 'type']):
            return False
        if node.get('type') not in ['input', 'output', 'function']:
            return False
        return True

    def _validate_edge(self, edge: dict) -> bool:
        """Validate individual edge structure."""
        if not isinstance(edge, dict):
            return False
        if not all(field in edge for field in ['source', 'target']):
            return False
        return True

    def _log_companion_files(self, json_filename: str, logger) -> None:
        """Log information about companion files in the directory."""
        import os

        directory = os.path.dirname(json_filename)
        if not directory:
            directory = '.'

        # Check for workflow.py (required)
        workflow_py_path = os.path.join(directory, 'workflow.py')
        has_workflow_py = os.path.isfile(workflow_py_path)

        # Check for environment.yaml (required)
        environment_yaml_path = os.path.join(directory, 'environment.yaml')
        has_environment_yaml = os.path.isfile(environment_yaml_path)

        logger.info(
            f'Required files - workflow.py: {has_workflow_py}, '
            f'environment.yaml: {has_environment_yaml}'
        )

        if has_workflow_py and has_environment_yaml:
            logger.info('All required companion files found')
        else:
            missing_files = []
            if not has_workflow_py:
                missing_files.append('workflow.py')
            if not has_environment_yaml:
                missing_files.append('environment.yaml')
            logger.warning(f'Missing required files: {", ".join(missing_files)}')

    def _resolve_task_references(
        self,
        workflow: PythonWorkflowDefinition,
        mainfile: str,
        archive: 'EntryArchive',
        logger: 'BoundLogger',
    ) -> None:
        """
        Scan tasks for working directories and convert valid ones to TaskReferences.

        This iterates over the workflow tasks. If a task has a 'working_directory'
        and a recognized mainfile is found in that directory, the task is replaced
        with a NOMAD TaskReference linking to that entry.
        """
        final_tasks = []
        upload_mainfile = getattr(getattr(archive, 'metadata', None), 'mainfile', None)
        if not isinstance(upload_mainfile, str) or not upload_mainfile:
            return
        upload_mainfile = upload_mainfile.replace('\\', '/')
        if upload_mainfile.startswith('/') or PureWindowsPath(upload_mainfile).drive:
            return
        upload_mainfile = posixpath.normpath(upload_mainfile)
        if upload_mainfile == '..' or upload_mainfile.startswith('../'):
            return
        workflow_rel_dir = posixpath.dirname(upload_mainfile)
        workflow_dir = Path(mainfile).resolve().parent

        for task in workflow.tasks:
            # The graph input identifies execution tasks and provides their directory.
            work_dir = self._get_task_working_directory(task)
            found_reference = False

            if work_dir:
                relative_dir = self._normalize_working_directory(work_dir)
                if relative_dir is None:
                    logger.warning(f'Cannot resolve working directory: {work_dir!r}')
                    final_tasks.append(task)
                    continue
                target_sys_dir = workflow_dir / relative_dir

                # Scan for file
                found_filename = self.find_mainfile_in_directory(
                    str(target_sys_dir), logger, mainfile=mainfile
                )

                if found_filename:
                    final_path_in_upload = posixpath.normpath(
                        posixpath.join(workflow_rel_dir, relative_dir, found_filename)
                    )

                    # Construct Reference String
                    # ../upload/archive/mainfile/{path}#/workflow2
                    ref_string = (
                        f'../upload/archive/mainfile/{final_path_in_upload}#/workflow2'
                    )

                    logger.info(f"Linking task '{task.name}' to {ref_string}")

                    # Create TaskReference
                    task_ref = TaskReference()
                    task_ref.name = task.name
                    task_ref.task = ref_string

                    # KEEP CONNECTIONS: Copy inputs/outputs from the original task
                    task_ref.inputs = task.inputs
                    task_ref.outputs = task.outputs
                    task_ref.section = task.section

                    final_tasks.append(task_ref)
                    found_reference = True

            if not found_reference:
                # If no file found, keep the original PWD Task
                final_tasks.append(task)

        # Replace the tasks list with our new list containing references
        workflow.tasks = final_tasks

    def parse(
        self,
        mainfile: str,
        archive: 'EntryArchive',
        logger: 'BoundLogger',
        child_archives: dict[str, 'EntryArchive'] = None,
    ) -> None:
        """
        Parse a Python workflow definition JSON file and populate the archive.

        Args:
            mainfile: Path to the main file to be parsed
            archive: The archive object to populate with parsed data
            logger: Logger instance for reporting parsing progress/issues
            child_archives: Dict of child archives (not used for PWD files)
        """
        # Handle case where logger is None (e.g., in tests)
        if logger is None:
            from nomad.utils import get_logger

            logger = get_logger(__name__)

        logger.info('Starting Python Workflow Definition parser')

        try:
            # Check for required companion files first
            self._check_required_companion_files(mainfile, logger)

            # Read and validate the JSON file
            with open(mainfile, encoding='utf-8') as f:
                file_content = f.read()

            logger.info(f'Read workflow definition file: {mainfile}')

            # Check for companion files and log their presence
            self._log_companion_files(mainfile, logger)

            # Parse using Pydantic model for validation
            try:
                # We retain this to ensure the file is valid PWD format
                data = PythonWorkflowDefinitionWorkflow.load_json_str(file_content)
                logger.info('Successfully validated workflow definition structure')

                # Create the NOMAD workflow
                workflow = PythonWorkflowDefinition()

                # Set workflow name from filename if not provided
                if not workflow.name:
                    base_name = os.path.splitext(os.path.basename(mainfile))[0]
                    workflow.name = f'Python Workflow Definition: {base_name}'

                # Load into the NOMAD section
                workflow.load_from_pydantic_model(data)

                # Set the workflow in the archive
                archive.workflow2 = workflow

                # Group utility calls while all PWD task metadata is still present.
                workflow.normalize(archive, logger)

                # Resolve top-level execution tasks only after grouping. Replacing
                # tasks first would discard the PWD fields used for classification.
                self._resolve_task_references(workflow, mainfile, archive, logger)

                logger.info('Successfully created Python Workflow Definition from JSON')

                # Log workflow statistics from the NOMAD structures
                logger.info(f'Created workflow with {len(workflow.tasks)} tasks')
                logger.info(f'Workflow inputs: {len(workflow.inputs)}')
                logger.info(f'Workflow outputs: {len(workflow.outputs)}')

                # Log task details
                for i, task in enumerate(workflow.tasks):
                    # SAFETY CHECK: TaskReference objects don't have node_id/node_type.
                    # We use getattr(obj, name, default) to avoid crashing.
                    node_id = getattr(task, 'node_id', 'N/A')
                    node_type = getattr(task, 'node_type', 'Linked Reference')
                    logger.info(
                        f'Task {i}: {task.name} (node_id={node_id}, type={node_type})'
                    )

            except Exception as e:
                logger.error(f'Failed to validate workflow definition: {e}')
                raise

        except FileNotFoundError:
            logger.error(f'Could not find file: {mainfile}')
            raise
        except json.JSONDecodeError as e:
            logger.error(f'Invalid JSON in file {mainfile}: {e}')
            raise
        except Exception as e:
            logger.error(f'Error parsing file {mainfile}: {e}')
            raise


# Create an alias for backwards compatibility and consistency with other parsers
NewParser = PythonWorkflowDefinitionParser
