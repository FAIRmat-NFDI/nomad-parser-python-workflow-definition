# Install This Plugin

Use a standalone Python environment to develop the parser, run its tests, or
parse workflow descriptions locally. To explore workflows in the GUI with
calculation records, use the optional [NOMAD development distribution](#optional-distro-dev-setup).
The prepared demo includes the backend, GUI, infrastructure configuration, and
additional calculation parsers.

## Requirements

| Requirement | When it is needed |
| --- | --- |
| **Python 3.12** | Recommended for standalone development; used by CI and required by the prepared demo. The plugin declares Python `>=3.10`, but the chosen NOMAD release and its dependencies also constrain the Python version. |
| **Git** | Required to clone this repository and install its Git-pinned PWD dependency. |
| **[uv](https://docs.astral.sh/uv/)** | Used by the commands below to manage Python and dependencies. The prepared demo requires uv **0.11.28 or newer**. |
| **NOMAD Python package** | `nomad-lab>=2.0.0` is a declared dependency and is installed automatically. Standalone installation is checked with Python 3.12 and NOMAD 2.0.0; the demo pins its own tested NOMAD revision. |
| **PWD library** | Installed automatically from the commit-pinned FAIRmat fork described below. |
| **Docker and Docker Compose** | Needed for the optional local GUI demo, not for the standalone parser tests or documentation build. |

See the [OS-specific notes](#os-specific-notes) for macOS and Windows details.

Importing a PWD workflow archives its description; it does not execute its
Python functions. You do not need Quantum ESPRESSO, AiiDA, pyiron, or the packages
listed in an uploaded `environment.yaml` or `environment.yml` merely to import and view that workflow.

### PWD dependency and optional tools

The parser depends on the
[FAIRmat PWD fork](https://github.com/FAIRmat-NFDI/python-workflow-definition),
pinned in `pyproject.toml` to
`ec58aedf5f28f883c5c802ade3be86fa6f11ad0a`. This version retains optional
function-node `output` and `working_directory` execution metadata. Install the
parser normally to obtain this dependency; a separate installation from upstream
PyPI is not required.

The plugin's `dev` extra adds **pytest**, **Ruff**, and **structlog**. The `tests`
extra supplies pytest and structlog without Ruff. Documentation dependencies are
listed separately in `requirements_docs.txt`; they are not included in `dev`.

## Standalone setup

Run the following from the directory in which you want to keep the repository:

```bash
git clone https://github.com/FAIRmat-NFDI/nomad-parser-python-workflow-definition.git
cd nomad-parser-python-workflow-definition
uv sync --python 3.12 --extra dev
```

`uv sync` creates `.venv`, installs the parser in editable mode, and resolves its
Python dependencies. Source changes are available immediately in that
environment. uv can download Python 3.12 if it is not already installed.

Confirm that the required packages import:

```bash
uv run python -c "import nomad, nomad_parser_pwd, python_workflow_definition; print('Parser imports OK')"
```

For an existing Python environment, use its interpreter explicitly instead:

```bash
uv pip install --python /path/to/environment/bin/python -e '.[dev]'
```

### Tests and linting

From the parser repository root:

```bash
uv run pytest -q
uv run ruff check .
```

These commands use the development environment created above. Local parser
tests do not require a running database, identity provider, or Docker engine.
They exercise the bundled workflow fixtures; full GUI linking is covered by the
[demo tutorial](../tutorial/demo.md).

CI currently runs Ruff linting. To format a Python file you are editing, use
`uv run ruff format path/to/changed_file.py`.

### Build or serve the documentation

From the parser repository root, run MkDocs with its own dependencies:

```bash
uv run --no-project --python 3.12 --with-requirements requirements_docs.txt mkdocs serve
```

Open the address printed by MkDocs, normally <http://127.0.0.1:8000/>. Choose
another port if needed by appending `--dev-addr 127.0.0.1:8001`. A strict build is:

```bash
uv run --no-project --python 3.12 --with-requirements requirements_docs.txt mkdocs build --strict
```

If `uv run mkdocs serve` reports `Failed to spawn: mkdocs`, the documentation
dependencies have not been installed in that environment. The commands above
supply them explicitly without changing the parser's runtime dependencies.

## Optional distro-dev setup

Use the prepared
[PWD demo branch of nomad-distro-dev](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition)
to test the parser with a complete local NOMAD GUI. It supplies Git-pinned
submodules and a committed `uv.lock`, so you can reproduce the tested setup
instead of resolving every component independently.

In addition to Git and uv 0.11.28 or newer, start your Docker engine with at least
**8 GB RAM** available to Docker. Docker Compose must support `up --wait`. Use
**Python 3.12**, selected automatically by the distribution's `.python-version`.

```bash
git clone --branch demo/python-workflow-definition --recurse-submodules \
  https://github.com/JFRudzinski/nomad-distro-dev.git nomad-distro-dev-pwd-demo
cd nomad-distro-dev-pwd-demo
uv sync --frozen
uv run --frozen poe setup
uv run --frozen poe start
```

`poe setup` prepares local authentication data and starts Elasticsearch,
MongoDB, Temporal, and Keycloak. `poe start` runs the NOMAD backend and worker
with the demo configuration. Keep it running and open
<http://localhost:18000/nomad-oasis/gui/v2/>. Log in with username **`test`** and
password **`password`**, the public credentials for this local demo.

The distribution includes the PWD parser, electronic and atomistic parsers, run
schema, and normalizers. The electronic parsers recognize the Quantum ESPRESSO
calculation outputs used in the demo; that capability is not supplied by the PWD
parser alone. Installing these packages in an existing NOMAD deployment should
use versions compatible with that deployment's schemas and NOMAD release.

Follow the [demo tutorial](../tutorial/demo.md) for uploads and GUI navigation. The
[distribution's launch guide](https://github.com/JFRudzinski/nomad-distro-dev/tree/demo/python-workflow-definition/dev_notes/python_workflow_definition_demo)
contains its exact revisions, port assignments, troubleshooting instructions,
and presentation slides.

### Work on the parser inside the distribution

The editable source is under
`packages/nomad-parser-python-workflow-definition`. Run its tests from the
**distro root** with:

```bash
uv run --frozen pytest -q packages/nomad-parser-python-workflow-definition/tests
```

Use the distro environment for this checkout; a second standalone environment is
not needed. Restart the backend after changes, then reprocess or re-upload the
workflow to rebuild stored archives.

For an existing clean demo clone, restore the pinned submodules and environment:

```bash
git submodule sync --recursive
git submodule update --init --recursive
uv sync --frozen
```

Avoid `git submodule update --remote` for a reproducibility check; it moves
submodules away from the distro's tested revisions. Stop the foreground backend
with **Ctrl-C**, then run `docker compose down` from the distro root. Stored
upload data are retained; let processing finish before stopping because the
development Temporal server resets its execution history on restart.

For a custom development distribution, use the
[general nomad-distro-dev repository](https://github.com/FAIRmat-NFDI/nomad-distro-dev)
and its README to add this plugin as a workspace member. The prepared PWD branch
is optional; its startup tasks and port assignments are specific to that demo.

## Add the plugin to an existing NOMAD deployment

Add this repository to the Python dependencies used to build the deployment's
backend and worker environment. For example, an environment managed with uv can
install the package from Git:

```bash
uv pip install --python /path/to/environment/bin/python \
  'nomad-parser-pwd @ git+https://github.com/FAIRmat-NFDI/nomad-parser-python-workflow-definition.git'
```

For reproducible deployments, append `@<commit>` to the Git URL to select a
reviewed parser revision. The parser's own PWD dependency is already pinned.

NOMAD discovers the installed parser and schema through the package's
`nomad.plugin` entry points. If your deployment filters enabled plugins, include
both `nomad_parser_pwd.parsers:parser_entry_point` and
`nomad_parser_pwd.schema_packages:schema_package_entry_point`. Rebuild/restart
the backend and workers after updating the environment. The GUI uses the
backend's parsed workflow archives; it does not install this Python package.

Upload `workflow.json`, `workflow.py`, and `environment.yaml` (or `environment.yml`)
together in the same
directory. Include the relevant calculation files and their configured NOMAD
parsers when you want tasks to link to calculation entries. See the
[demo tutorial](../tutorial/demo.md) for the expected bundle layout and reference
matching behavior.

## OS-specific notes

Linux uses the common setup above without an additional OS-specific installation
step. The following notes apply to macOS and Windows.

### macOS

NOMAD uses libmagic for file-type detection. If it is not already available,
install it with Homebrew:

```bash
brew install libmagic
```

The prepared GUI demo has been verified on macOS with Colima. Start Colima or
Docker Desktop before running `poe setup`. The local Keycloak test image uses
amd64, so startup can take longer on Apple Silicon.

### Windows

When targeting an existing Python environment, use its `Scripts/python.exe` path
instead of the `bin/python` path shown in the examples. The package dependencies
install `python-magic-bin` automatically for file-type detection.

The prepared demo's full GUI stack has not been verified on Windows.
