# QE data-export demonstration fixture

This bundle combines a PWD energy–volume graph with **mock calculation data** for
testing NOMAD parsing, workflow visualization, and calculation links. It does not
establish that these calculations were produced by the accompanying source or
reproduce the scientific results of the PWD publication.

The original export had empty `workflow.py` and `environment.yaml` placeholders.
They have been restored from the published QE example at upstream PWD revision
`9c60a2f6089b553072a31489a205830c4bcf4209`:

- [Python source](https://github.com/pythonworkflow/python-workflow-definition/blob/9c60a2f6089b553072a31489a205830c4bcf4209/example_workflows/quantum_espresso/workflow.py)
- [Conda declaration](https://github.com/pythonworkflow/python-workflow-definition/blob/9c60a2f6089b553072a31489a205830c4bcf4209/example_workflows/quantum_espresso/environment.yml)

The Python file uses the formatting and import ordering already maintained in
`tests/data/quantum_espresso/workflow.py`. Its eight function definitions match
the upstream source as Python ASTs, without location attributes. The environment
content is unchanged; only its suffix is adapted from `.yml` to `.yaml`. It
declares QE 7.2, matching this historical example rather than current upstream
requirements. Library-source files are not copied from the server environment.
The recipe-only bundle includes the local `qe_xml_parser` helper package; this
export bundle is intended for archive/viewer testing, not workflow execution.

SHA-256 of the bundled files:

- `workflow.py`: `31d6d507bee3594ab2023e35ce74ae3062577a62c496f5e2a23e05772026783c`
- `environment.yaml`: `e056d67994cad21c6e9eb77f6900d9a5c4845f8948369e6d3bab081e399e1205`

The upstream Python source has SHA-256
`8f1e9f69001ef067d035ab80e4c75ba9db8d53aeb9d3108d1ffc0f0a14019035` before
formatting/import reordering. Upstream code is BSD-3-Clause, copyright Jan Janssen;
see `LICENSE_PWD`. The graph and mock calculation files have not been changed.
