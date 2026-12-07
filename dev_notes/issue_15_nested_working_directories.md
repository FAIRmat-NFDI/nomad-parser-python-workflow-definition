# Issue #15 implementation plan

Preserve nested calculation directories when importing a PWD workflow. The
current basename conversion maps `calculations/run_1` to `run_1`, which can
miss a valid calculation or link a different same-named directory.

Issue: https://github.com/FAIRmat-NFDI/nomad-parser-python-workflow-definition/issues/15

## Agreed behavior

- Resolve calculation paths within the folder containing `workflow.json`.
- Keep directory selection precedence. A `working_directory` input identifies
  an execution task. Nonempty function-node execution metadata supplies the
  directory when present, with the linked graph input as its fallback.
- Preserve the full relative directory, accept forward slashes and Windows
  separators, and normalize `.` and internal `..` components. Reject paths
  that climb above the workflow directory.
- Preserve existing absolute-export compatibility by rebasing the final folder
  name beside the workflow. Missing relative directories have no basename fallback.
- Check resolved directories and candidate files for containment, including
  symlink destinations. Exclude the source workflow from mainfile matching.
- Use NOMAD's parser registry and require exactly one matched file. Preserve
  local tasks for missing, invalid, unmatched, or ambiguous directories.
- Use the same normalized directory for scanning and upload-relative archive
  references. Keep the existing mainfile-reference format and task name,
  input/output links, and function provenance. Missing upload-relative mainfile
  metadata leaves tasks local.

## Implementation

1. Normalize and validate working directories in the PWD parser. Apply directory
   and candidate containment checks before invoking parser matching.
2. Construct references with forward-slash upload paths using the validated
   relative directory. Keep metadata/input precedence and absolute rebasing.
3. Document path conventions in the demo tutorial.
4. Add regressions through `parse()` for two nested directories with identical
   final names, a flat decoy, both directory sources, and preserved graph links.
   Cover normalization, absolute exports, missing paths, ambiguity, containment,
   symlinks, root directories, and unavailable archive metadata.

## Verification

- Run focused regressions, the complete parser suite, Ruff, and a strict docs build.
- Run the original QE demo ZIP against the candidate parser.
- Create a temporary QE ZIP with two calculation folders moved into distinct
  nested directories. Verify six linked calculations, three connected utility
  stages, exact nested archive paths, and successful record access.
- Open the nested calculation records in the GUI when browser access is available.

## Progress

- [x] Investigate parser, PWD metadata, archive references, and existing tests.
- [x] Confirm workflow-folder scope with the user.
- [x] Implement parser and documentation changes.
- [x] Validate regressions and full parser suite.
- [x] Validate original and nested QE uploads.
- [ ] Validate GUI navigation.

## Validation record

Verified on 7 December 2026 in the pinned macOS/Colima demo distribution.

- Complete parser and schema suite: 72 passed. This includes 36 new path cases.
- Ruff lint passes. Formatting passes for the three changed Python files.
- Strict MkDocs build passes with the tutorial's path-convention update.
- Original QE upload `ZNtF46eyQK2qQr92XHqrSw` processed with six valid calculation
  references and three connected utility groups.
- Temporary nested upload `baF6WR7oQg6FWJDV_3qUvA` processed with six valid
  calculation references and three connected utility groups. Both
  `data_export/branch_a/run_1/scf.out` and
  `data_export/branch_b/run_1/scf.out` occur in the workflow references, and their
  parsed calculation archives were retrieved successfully.
- GUI login and the processed upload list were observed in native Chrome.
  Calculation navigation remains pending because Chrome changed to the user's
  active work during interaction. The browser automation host was unavailable.

The temporary nested ZIP and verification script are under `/private/tmp`.
The uploads are local verification data and their IDs are specific to this run.
The implementation adds an optional keyword-only `mainfile` argument to the
directory matcher to identify the workflow root and exclude the workflow source.
