# lab_UW — Development instructions

## 1. Project authority

Read Current status and only the relevant numbered card in section 6 of
[development_plan.md](development_plan.md). The card mirrors the Development
view. After map approval check the same ID in docs/architecture.html.
Use the named example in [procedures](docs/procedures.md) and refer only
as needed to [configuration](docs/configuration.md) and [questions](docs/open_questions.md).
Use inspect_waveforms.py as the style reference. Preserve visible scientific
decisions, object ownership, data lifetime and the card's acceptance checks.
Illustrative pseudocode does not authorize new wrappers or abstractions.
The author-approved map is the reference. If a card and map differ, report
the exact difference before implementing the disputed behavior. Map changes
including status, examples or layout require explicit prior author approval.
Never edit the reference to match code. Show the proposed change and impact.
Report conflicts with approved scientific or architectural decisions before
implementing a departure, even when a supervisory prompt introduces it.
Reuse prior approvals. Reopen decisions only with new evidence.
Do not maintain parallel plans or treat target interfaces as existing code.

## 2. Scientific software architecture

Design from physical entities, mathematical operations and intended public usage.
Keep scientific procedures readable in external scripts with main(argv=None).
Scripts never import one another. Keep the sequence visible to a scientist.
The library supplies reusable objects, kernels, configuration, I/O and graphics.
Assign operations and derived quantities to their responsible objects.
Make state ownership, units, validity, invalidation and mutations explicit.
Keep numerical kernels independent of files, CLI, persistence and graphics.
Avoid generic managers, coordinators and workflow containers.
New classes, public interfaces, application scripts and packages require
an approved responsibility. Present usage first for any unapproved interface.
Retire lab_uw.execution, lab_uw.workflows and lab_uw.validation progressively.
Introduce no new dependencies on them. Keep experiments outside the library.

## 3. Implementation and replacement

Choose the simplest implementation satisfying the approved procedure.
Consider complete replacement when incremental edits complicate that goal.
Preserve verified kernels where applicable. Migrate required callers and
remove displaced code, obsolete configuration, allowances and tests covering
abandoned behavior in the same change. Preserve unique scientific coverage.
Do not add compatibility layers without explicit approval.
An existing test alone does not justify retaining discarded behavior.
Keep one implementation per operation. Avoid artificial fragmentation.

## 4. Scientific correctness

Check equations, assumptions, units, coordinates, timing and objectives.
Use independent solutions, limiting cases and deterministic counterexamples.
Equivalence with previous code alone cannot establish scientific correctness.
Protect accepted state on rejected updates, failure and interruption.
Make scale, timing, polarity and normalization changes explicit and testable.
Document equations, assumptions and public interfaces in English.
Record unresolved scientific questions separately from operational defaults.

## 5. Code quality

Follow PEP 8, PEP 257, repository Ruff settings and public type annotations.
Respect tools/check.py and the limits in the plan. No nested definitions,
artificial exemptions or increases in allowances. Compare each metric
separately by path, qualified name and rule. AST fingerprints are diagnostic.
Declare deliberate rewrites in tool.lab-uw.quality.rewritten-functions
in pyproject.toml. Apply ordinary limits to new, moved, renamed and
rewritten functions. Review oversized classes and public surfaces explicitly.
Prevent new cycles and import direction violations.

## 6. Verification and resource economy

Use targeted searches and bounded outputs. Summarize large files, diffs,
logs and metrics locally. Avoid rereading unchanged material.
Run targeted tests during development. For application changes normally
run the complete ordinary suite once on the final integrated candidate.
Use poetry run python tools/check.py quality --against BASE with the
agreed Git revision and git diff --check. Distinguish existing findings.
Retain tests for supported behavior, invariants and demonstrated defects.
Do not repeat unchanged campaigns without justification. Obtain approval
before expensive exploratory scientific computations.
Use static checks for documentation status edits. Reserve browser tests
for interactive changes. Do not build Sphinx solely for a map status edit.

## 7. Repository and delivery

Check branch, HEAD, index and working tree. Preserve user edits and stashes.
Never create worktrees, rename repositories or perform destructive Git
operations without explicit authorization.
Deliver a verified patch against the agreed base including new and deleted
files, excluding unrelated changes. Confirm the resulting tree independently.
Summarize responsibilities, evidence executed or reused and remaining limits.
For code candidates report counts above function length, C901 and nesting
limits and the distinct union, compared with the base.
Report evidence by card ID. Update operational status separately from map design.
Propose any required card or map change for approval before applying it.
Never invent a pending hash. Record it at the next relevant update.
Commit only the authorized changes after checking staged identity and
git diff --cached --check. Commit and push each require authorization.
