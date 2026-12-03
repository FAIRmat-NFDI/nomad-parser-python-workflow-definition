# NOMAD Parser for Python Workflow Definition (PWD)

## 1. Introduction & Scope
The **nomad-parser-python-workflow-definition** is a NOMAD plugin designed to bridge the gap between **NOMAD** and the [**Python Workflow Definition (PWD)**](https://github.com/pythonworkflow/python-workflow-definition) standard.

**Scope:** The plugin enables NOMAD to ingest, parse, and visualize scientific workflows defined in the PWD JSON format. This allows workflows orchestrated by external tools (such as [`pyiron`](https://github.com/pyiron/pyiron), [`AiiDA`](https://github.com/aiidateam/aiida-core), or [`jobflow`](https://github.com/materialsproject/jobflow)) to be archived and explored within the NOMAD interface.

## 2. Connecting to PWD
The plugin connects to PWD by interpreting the standardized JSON graph structure:
* **Input:** It accepts `workflow.json` files defined by the PWD standard. This standard structure has been slightly adjusted to add new fields (`output` and `working_directory`) to the nodes in the [forked PWD repo](https://github.com/FAIRmat-NFDI/python-workflow-definition) that is used here.
* **Mapping:** It maps PWD nodes and edges to NOMAD's internal `Workflow` and `Task` schema.
* **Validation:** It uses a commit-pinned [FAIRmat fork of `python-workflow-definition`](https://github.com/FAIRmat-NFDI/python-workflow-definition) to validate the input. The fork adds optional `working_directory` and `output` fields to function nodes. These fields are not yet part of [upstream PWD](https://github.com/pythonworkflow/python-workflow-definition).

## 3. Key Features & Functionality

### A. Smart Graph Simplification
Raw PWD graphs often contain many helper functions. The parser identifies execution tasks by their `working_directory` input in the graph and keeps these tasks at the top level.
* **Connected utility stages:** Each connected component of the remaining function graph becomes its own `Utility Functions #N` subworkflow. Links across group boundaries are preserved, including parallel branches.
* **Pure Python workflows:** When there are no execution tasks, all functions stay at the top level.

### B. Data Linking & Path Resolution
The plugin extends the schema to make the graph interactive:
* **Schema Extension:** Adds `working_directory` and `output` fields to capture execution context.
* **Active Linking:** Execution tasks and their directories are inferred from the PWD graph. A graph node becomes a clickable **TaskReference** only when NOMAD's configured parser registry identifies exactly one entry-producing file in that directory; the PWD parser does not interpret filename extensions.

### C. Robust Parsing
The parser uses a robust detection mechanism (scanning for `"nodes": [...]`) to identify PWD files. This ensures reliable ingestion even during streaming uploads where standard JSON parsing might fail on partial buffers.

### D. Python Function Provenance
Function tasks link to a `PythonFunctionSource` section containing the inferred module, function name, and source-file path. The path is metadata inferred from the `module.function` identifier; it does not verify or attach the source file. Importing a workflow into NOMAD does not execute its Python functions.

## 4. Development & Installation

If you want to develop this plugin locally, you can set up a standalone environment or use the NOMAD development distribution.

### Standalone Setup
Clone the project and create a virtual environment (Python 3.10, 3.11, or 3.12):
```sh
git clone https://github.com/FAIRmat-NFDI/nomad-parser-python-workflow-definition.git
cd nomad-parser-python-workflow-definition
python3.11 -m venv .pyenv
. .pyenv/bin/activate
```
Upgrade `pip` and install `uv` for faster installation:
```sh
pip install --upgrade pip
pip install uv
```
Install the package in editable mode with development dependencies:
```sh
uv pip install -e '.[dev]'
```
### Development within NOMAD Distribution
For full integration testing with the NOMAD infrastructure (GUI, North, etc.), we recommend using the dedicated [nomad-distro-dev](https://github.com/FAIRmat-NFDI/nomad-distro-dev) repository. Please refer to that repository for detailed setup instructions.

The [PWD demo branch and launch guide](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo) includes pinned package revisions, upload archives, and presentation slides.

### Run Tests and Linting
You can run the tests locally:
```sh
python -m pytest -sv tests
```
To run linting and auto-formatting (Ruff):
```sh
ruff format .
ruff check . --fix
```

## 5. Demo & Usage

To demonstrate the plugin functionality:

### Prerequisites
A valid upload must contain the following "Companion Files":
* `workflow.json` (The graph structure)
* `workflow.py` (The Python script definition)
* `environment.yaml` (Dependency definition)

### Verification Steps
1.  **Start the GUI:** Run your local NOMAD instance and navigate to the UI.
2.  **Upload:** Create a new upload and drop the example files (e.g., files in `tests/data/data_export/`).
3.  **Visual Verification:**
    * **Graph View:** Open the Workflow entry. The QE examples have six execution tasks and three expandable utility stages. If the viewer initially samples the tasks, enter `0:9` in its task filter to show all nine top-level tasks.
    * **Data Links:** A calculation directory must contain exactly one NOMAD-recognized mainfile. Click its task rectangle to inspect the referenced workflow, then the workflow title to open the calculation entry. Unmatched or ambiguous directories remain local PWD tasks.

`tests/data/data_export/test_upload.zip` is a GUI integration fixture containing mock calculation directories and example QE outputs. Its calculation data do not reproduce the publication's energy-volume dataset. Use it to test navigation and grouping, not to draw scientific conclusions.
