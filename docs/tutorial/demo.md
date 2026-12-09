# Explore a PWD workflow in NOMAD

This tutorial shows how a Python Workflow Definition (PWD) becomes an
interactive workflow in NOMAD. You will import an example, expand connected
helper stages, follow calculation tasks to their records, and inspect function
source metadata. You do not need to install or run the simulation software.

## Understand the example

The example comes from the energy–volume workflow in the
[PWD publication by Janssen et al.](https://arxiv.org/abs/2505.20366).
It uses **Quantum ESPRESSO (QE)**, an electronic-structure simulation package,
to calculate energies for structures with different volumes. The workflow:

1. Creates a bulk structure and prepares its calculation parameters.
2. Relaxes the structure with one `workflow.calculate_qe` task.
3. Generates five strained structures and prepares their parameters.
4. Evaluates those structures with five parallel `workflow.calculate_qe` tasks.
5. Collects the energies and volumes and plots an energy–volume curve.

PWD records these steps as function nodes and their input/output connections.
The NOMAD parser imports that graph and, when calculation files are supplied,
connects its tasks to parsed calculation records. NOMAD does not execute the
Python functions during import.

Two bundles illustrate the difference between a recipe and an export with data:

| Bundle | Contents | What to explore |
| --- | --- | --- |
| `quantum_espresso.zip` | The workflow recipe, Python functions, and software requirements. | The graph and helper stages without linked calculation data. |
| `data_export.zip` | An exported version of the workflow plus mock calculation directories and sample QE outputs. | The graph, helper stages, and links to parsed calculation records. |

!!! note "Demonstration data"
    The exported bundle is a GUI integration fixture. Its mock calculation data
    do not reproduce the publication's energy–volume results. Use it to explore
    workflow representation and navigation.

## 1. Start the prepared NOMAD demo

Use the
[PWD demo distribution](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo)
for a tested combination of NOMAD, the GUI, this parser, the electronic and
atomistic parsers, and the run schema. The electronic parsers recognize the QE
outputs; installing the PWD parser alone does not provide that capability.

You need Git, [uv](https://docs.astral.sh/uv/) 0.11.28 or newer, and a running
Docker engine with Compose support for `--wait`. Allow at least 8 GB RAM for
Docker. The distribution selects Python 3.12 and supplies a dependency lockfile.

```bash
git clone --branch demo/python-workflow-definition --recurse-submodules \
  https://github.com/JFRudzinski/nomad-distro-dev.git nomad-distro-dev-pwd-demo
cd nomad-distro-dev-pwd-demo
uv sync --frozen
uv run --frozen poe setup
uv run --frozen poe start
```

Keep the last command running. Open
<http://localhost:18000/nomad-oasis/gui/v2/> and log in with username **`test`**
and password **`password`**. These are public credentials for the local demo.
Initial startup can take a few minutes.

The distribution's [launch guide](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo)
is the reference for its pinned versions, ports, troubleshooting, and platform
limitations. Use `git submodule update --init --recursive` to restore the pins;
`git submodule update --remote` would move away from the tested versions.

If you already have a compatible NOMAD installation, you can use the bundles
below there instead. Ensure that the PWD parser, electronic parsers, and their
schema dependencies are enabled.

## 2. Upload the exported workflow

In the distro checkout, the bundles are under
`dev_notes/python_workflow_definition_demo/data/`. They are also available from
the [demo data directory](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo/data).

1. In the demo GUI, open **Projects**, choose **New Project**, add a project
   name, attach `data_export.zip` with **Add Files**, and choose **Create**.
   Other NOMAD deployments may call this area **Uploads**.
2. Wait until processing finishes.
3. Open the project's **Entries** tab and the entry whose mainfile is
   `data_export/workflow.json`.
4. Find its **Workflow** card.

Upload the ZIP directly. It includes a named `data_export/` directory, keeping
`workflow.json`, `workflow.py`, `environment.yaml`, and the calculation
directories together. The parser repository also contains this integration
fixture at `tests/data/data_export/test_upload.zip`.

## 3. Explore the calculations and helper stages

If the viewer initially displays only a selection of tasks, enter **`0:9`** in
its task range/filter to display the nine top-level tasks: six calculations and
three `Utility Functions #N` stages. The five strained-structure calculations
should appear as parallel branches.

The helper stages reflect connected groups in the PWD graph:

| Stage | Functions in this example | Purpose |
| --- | --- | --- |
| `Utility Functions #1` | `get_bulk_structure` and `get_dict` | Prepare the initial structure and calculation parameters. |
| `Utility Functions #2` | `generate_structures` and five `get_dict` calls | Prepare the strained structures for the parallel calculations. |
| `Utility Functions #3` | Two `get_list` calls and `plot_energy_volume_curve` | Collect calculation results and produce the plot. |

Click a utility stage's rectangle to expand it. Its function nodes should remain
connected to the surrounding calculation tasks through the stage's inputs and
outputs.

This grouping is not a QE-specific rule. The parser keeps tasks with a
`working_directory` input at the top level, then forms a utility stage for each
connected component of the remaining function graph. Parallel forks and joins
stay in the same component when connected through helper functions; calculations
separate helper stages. The stage numbers reflect graph order, not function
names or a fixed scientific meaning.

## 4. Open a calculation record

Click a calculation task's rectangle to inspect its referenced workflow, then
click the workflow title to open the corresponding QE calculation entry. Inspect
its parsed structure and calculation metadata, then return to the PWD workflow.

The example supplies `working_directory` inputs in the graph. The exported
version also records resolved directories on function nodes. These values come
from the input bundle. The parser uses that execution context to locate the
uploaded calculation files, then asks NOMAD's configured parser registry which
files produce entries.

Relative directories such as `calculations/run_1` are resolved in full from the
folder containing `workflow.json`. Paths use forward slashes or Windows
separators. The parser normalizes `.` and internal `..` components within that
folder. Calculation directories and files must resolve inside the workflow
folder, including when a path contains symlinks.

Absolute directories recorded by an exporter use the existing bundle convention.
For example, `/home/nomad/mock_calculation_2` maps to the sibling folder
`mock_calculation_2` beside `workflow.json`. Recorded function-node metadata takes
precedence over the recipe input. New portable exports should use relative paths
that preserve their complete directory hierarchy. If a relative directory is
missing, its task remains local.

A task becomes a calculation reference only when exactly one file in its
directory matches a NOMAD parser. A missing, unmatched, or ambiguous directory
leaves the task as a local PWD task. There is no rule that treats every `.out`
file as a calculation record.

## 5. Inspect specification files and Python function sources

The workflow has three additional specification inputs: **PWD graph specification**,
**PWD Python implementation**, and **PWD software environment**. Click an input's
circle, then its label to inspect the annotated file section. Follow its **File**
link to preview the uploaded file. The sections are
also available under `workflow2.method.specification_files` in the archive.

These are workflow-level context inputs added by NOMAD. They do not add arguments
to the Python functions or change the original PWD data-flow graph. The conda
file is a declaration of software requirements, not proof of an installed or
executed environment. The parser never installs those requirements.

Both `environment.yaml` and `environment.yml` are accepted beside `workflow.json`.
Identical copies produce one environment input, preferring `.yaml`. Conflicting
copies remain separately linked, with an ambiguity warning and no claim that a
single environment was selected.

Expand a Python function rectangle and click its title to open its
`PythonFunctionSource` section. For example, `workflow.calculate_qe` provides:

| Quantity | Meaning |
| --- | --- |
| `module`, `function_name` | Function identity from the PWD graph. |
| `source_path` | Module-relative path inferred from that identity. |
| `file` | Concrete upload-relative link, when a corresponding source file exists. |
| `description` | The function docstring, or a factual function label. |
| `line_start`, `line_end` | Identified function range, including decorators; lines are 1-based and inclusive. |

The demo file viewer opens the whole file. Line numbers are metadata for locating
the function; the viewer does not yet jump to a line or highlight a range.

Source inspection is static. Uploaded Python is never imported or executed. Only
files inside the workflow folder are eligible for links. Module files and package
`__init__.py` layouts are supported when unambiguous. Missing or malformed source,
ambiguous definitions, and unsupported dynamic functions retain available file
links and identity metadata without guessed line ranges.

Source inspection attempts at most 64 files and reads at most 4 MiB in total,
including empty, unreadable, and oversized candidates in the attempt count and
bytes from rejected files in the read budget. A complete source file must be at
most 1 MiB to be inspected. One extra byte may be read to detect an oversized
file, and it counts against the total. If the total budget cannot establish that
the last file was read completely, that file is skipped; earlier complete files
can still be inspected.

The AST helper runs in a separate Python process with a five-second timeout and
CPU/memory limits where the operating system supports them. The timeout covers
the helper, not the preceding filesystem reads. Python isolated mode prevents
uploaded modules from shadowing the helper's imports; it is not an operating-system
security sandbox.

Library functions such as `python_workflow_definition.shared.get_dict` usually
retain only inferred metadata because their source is not uploaded. The parser
does not substitute source from its installed packages or fetch it online.

The data-export bundle's original empty Python and environment placeholders have
been restored from the historical upstream QE example. Its fixture README records
the upstream revision, content hashes, formatting adaptation, and license. These
files accompany mock calculation records; they do not prove that the records
were produced by executing this source.

## 6. Compare the recipe and a pure Python workflow

Create separate uploads for the other bundles:

- **`quantum_espresso.zip`:** Open `quantum_espresso/workflow.json`. The six
  calculation tasks and three utility stages remain visible, even though no
  calculation files are available to turn those tasks into references.
- **`arithmetic.zip`:** Open `arithmetic/workflow.json`. Its three Python
  functions stay at the top level. With no execution tasks, there is no utility
  subworkflow to expand.

These comparisons distinguish importing a graph from attaching the records of
its calculations.

## Finish and share

Stop the foreground NOMAD process with **Ctrl-C**, then run `docker compose down`
from the distro root. This retains the demo's stored uploads. Let processing
finish before stopping: the development Temporal server resets its execution
history on restart.

The [demo guide](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo)
also includes an API verification command and
[two overview slides with image previews](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo/slides)
for showing the integration without launching NOMAD.
