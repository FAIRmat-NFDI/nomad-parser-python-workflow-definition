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
Function tasks link to a `PythonFunctionSource` section containing module,
function name, and inferred source path. When the source is uploaded beside the
workflow, the section also provides an annotated file link, a docstring when
available, and verified source line numbers. Source is inspected without importing
or executing it. Missing library sources retain their inferred metadata.

### E. The PWD Specification Files
The JSON graph, Python implementation, and declared conda environment are exposed
as annotated files and workflow-level specification inputs. These context inputs
preserve the original function arguments, data-flow edges, and utility groups.
Both `environment.yaml` and `environment.yml` are accepted. The environment file
describes requirements; the parser does not install it or report it as an
observed runtime environment.

## 4. Development & Installation

See [Install This Plugin](docs/how_to/install_this_plugin.md) for current requirements and
commands for standalone development, tests, documentation, and installation in
an existing NOMAD deployment. It also covers the optional prepared distro-dev
environment for GUI testing with pinned dependencies.

## 5. Demo & Usage

Follow the [PWD demo tutorial](docs/tutorial/demo.md) for a complete walkthrough
of a Quantum ESPRESSO energy–volume workflow in NOMAD. It introduces the example,
explains the recipe-only and mock-data bundles, and walks through utility stages,
calculation links, and function source metadata.

The tutorial links to a prepared NOMAD distribution with pinned dependencies,
ready-to-upload ZIPs, and presentation slides. Importing the example archives its
description and available calculation data; it does not run the simulations.
