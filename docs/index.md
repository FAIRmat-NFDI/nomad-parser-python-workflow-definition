# NOMAD Parser for Python Workflow Definition (PWD)

## Introduction & Scope
The **nomad-parser-python-workflow-definition** is a NOMAD plugin designed to bridge the gap between **NOMAD** and the [**Python Workflow Definition (PWD)**](https://github.com/pythonworkflow/python-workflow-definition){:target="_blank" rel="noopener"} standard.

**Scope:** The plugin enables NOMAD to ingest, parse, and visualize scientific workflows defined in the PWD JSON format. This allows workflows orchestrated by external tools (such as [`pyiron`](https://github.com/pyiron/pyiron){:target="_blank" rel="noopener"}, [`AiiDA`](https://github.com/aiidateam/aiida-core){:target="_blank" rel="noopener"}, or [`jobflow`](https://github.com/materialsproject/jobflow){:target="_blank" rel="noopener"}) to be archived and explored within the NOMAD interface.

## Connecting to PWD
The plugin connects to PWD by interpreting the standardized JSON graph structure:

* **Input:** It accepts PWD `workflow.json` files, including optional `working_directory` and `output` execution metadata supported by the FAIRmat fork.

* **Mapping:** It maps PWD nodes and edges to NOMAD's internal `Workflow` and `Task` schema.

* **Validation:** It uses a commit-pinned [FAIRmat PWD fork](https://github.com/FAIRmat-NFDI/python-workflow-definition). The optional execution fields are not yet part of upstream PWD.

## Key Features & Functionality

### A. Smart Graph Simplification
The parser keeps execution tasks with a `working_directory` input at the top level.

* **Connected utility stages:** Each connected component of the remaining function graph becomes a separate `Utility Functions #N` subworkflow. Links across group boundaries and parallel branches are preserved.

* **Pure Python workflows:** When there are no execution tasks, functions remain at the top level.

### B. Data Linking & Path Resolution
The plugin extends the schema to make the graph interactive:

* **Schema Extension:** Adds `working_directory` and `output` fields to capture execution context.

* **Active Linking:** Execution tasks and their directories are inferred from the PWD graph. A graph node becomes a clickable **TaskReference** only when NOMAD's configured parser registry identifies exactly one entry-producing file in that directory; the PWD parser does not interpret filename extensions.

### C. Robust Parsing
The parser uses a robust detection mechanism (scanning for `"nodes": [...]`) to identify PWD files. This ensures reliable ingestion even during streaming uploads where standard JSON parsing might fail on partial buffers.

### D. Python Function Provenance
Function tasks link to metadata containing an inferred module, function name, and source-file path. This path does not verify or attach a source file. Importing a workflow does not execute it.

## Demo & Usage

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
    * **Graph View:** The QE examples contain six execution tasks and three utility stages. Enter `0:9` in the task filter to show all nine top-level tasks, then click a utility rectangle to expand it.
    * **Data Links:** When an execution directory contains exactly one NOMAD-recognized mainfile, its task references that entry. Click the rectangle, then the workflow title, to navigate to the calculation. Unmatched or ambiguous directories remain local PWD tasks.

The data-export ZIP is a GUI integration fixture with mock calculation directories and example QE outputs. It does not reproduce the publication's energy-volume dataset.

For pinned package revisions, upload archives, presentation slides, and launch instructions, see the [PWD demo distro guide](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo).
