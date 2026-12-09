# NOMAD Parser for Python Workflow Definition (PWD)

[Python Workflow Definition (PWD)](https://github.com/pythonworkflow/python-workflow-definition)
describes computational workflows as Python functions connected by a graph,
together with their software requirements. It allows workflow descriptions to be
exchanged between tools such as pyiron, AiiDA, and jobflow.

[NOMAD](https://nomad-lab.eu) stores research data and metadata. This plugin
imports a PWD description into NOMAD's workflow model so you can explore its
steps, connections, and associated calculation records. Importing a workflow
does not execute its Python functions.

## What the parser provides

- **An interactive workflow graph.** PWD functions become tasks, and graph edges
  retain their input/output connections.
- **Expandable helper stages.** Tasks with a `working_directory` input remain
  visible at the top level; connected helper functions form utility subworkflows.
  In a pure Python workflow without these execution tasks, all functions stay at
  the top level.
- **Links to calculation records.** When the uploaded calculation files are
  recognized by NOMAD, execution tasks can link to the corresponding entries.
- **Function source metadata.** Tasks retain the module, function name, and source
  path inferred from the PWD function identifier. An inferred path does not
  establish that the source file exists or attach it to the archive.

## Try the demo

Follow the [PWD demo tutorial](tutorial/demo.md) to import an energy–volume
workflow using Quantum ESPRESSO, expand its helper stages, and open calculation
records. The tutorial introduces the example before walking through the GUI,
and links to a prepared distribution, upload archives, and presentation slides.

## Installation and input format

See [Install This Plugin](how_to/install_this_plugin.md) for requirements, standalone
development, installation in an existing NOMAD deployment, and optional
distro-dev usage.
A PWD bundle contains `workflow.json` (the graph), `workflow.py` (the function
definitions), and `environment.yaml` or `environment.yml` (the declared software
requirements). NOMAD links all three files as workflow-level specification inputs
and links function nodes to uploaded source files when available.

The parser uses a commit-pinned
[FAIRmat PWD fork](https://github.com/FAIRmat-NFDI/python-workflow-definition)
for validation. This fork preserves optional function-node `working_directory`
and `output` execution metadata. The tutorial explains how these fields relate
to the workflow inputs and calculation files.
