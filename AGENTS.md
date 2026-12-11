# AGENTS.md — pirlygenes

Guide for coding agents working in `pirlygenes`. Read this before touching code.
---

## Golden Rules

1. **Never commit to `main`.** Always `git checkout -b <feature-branch>` before editing and land via PR.
2. **Every PR bumps the version.** Even doc-only or tooling PRs get at minimum a patch bump in `pirlygenes/version.py`, committed in the PR itself.
3. **"Done" means merged AND deployed to PyPI.** Never stop at merge. After CI is green and the PR merges, pull a clean `main` and run `./deploy.sh` (delegates to `scripts/release.py --execute`). Verify the new version is live on PyPI (`pip index versions pirlygenes`). Skipping deploy = task not done.
4. **File problems as issues — don't silently work around them.** If you hit a bug here or in a sibling OpenVax / PIRL-UNC repo, open a GitHub issue on the owning repo and link it from the PR.
5. **After a PR ships, triage and look for the next block of work.** Close superseded issues as you notice them, then read open issues across the relevant OpenVax repos and prioritize foundational changes that unblock downstream libraries.
---

## OpenVax Ecosystem Standards

- **Universal dependency floors**: Python **3.11+**, **NumPy 2+ (`numpy>=2,<3`)**, and **Pandas 3+ (`pandas>=3,<4`)** (for packages that use NumPy/Pandas). Do not add or preserve Python <3.11, NumPy 1.x, or Pandas 2.x compatibility shims.
- **Reuse shared OpenVax libraries**:
  - Use **`datacache`** for downloading, caching, and managing external files or datasets — do not reimplement ad-hoc download/cache logic.
  - Use **`mhcgnomes`** for parsing, normalizing, and classifying MHC allele, gene, and species names — never use `startswith("HLA-")` or string/regex hacks (alleles are not always human).
  - Reuse sibling OpenVax libraries (`pyensembl`, `varcode`, `isovar`, `mhctools`, `topiary`, `mhcseqs`, `gtfparse`, `serializable`, `orfdata`, `oncoref`, etc.) rather than duplicating their logic downstream.
- **Simple Python API + thin CLI**: Design a clean, composable Python API first, and expose user workflows through the cohort-level `pirlygenes` CLI (`pirlygenes/cli.py`) calling that API. Avoid proliferating one-off scripts in `scripts/` or the repo root — promote reusable workflows into the library API and CLI, and delete superseded one-offs.
- **Living Technical Report & Preprints**:
  - Maintain a **living Technical Report** (e.g., `docs/technical-report.md` or `docs/technical-report/`) covering architecture, scientific methods, data sources, benchmarks/validation, and design decisions. Stamp it with the **package version and date** whenever updated so it stays synchronized with the code.
  - Keep **preprints** (e.g., `preprints/<YYYY-MM-DD>-<slug>/` or `paper/`) as frozen, dated point-in-time snapshots for bioRxiv/JOSS/journal submissions. Do not retroactively mutate a published preprint snapshot to track later code changes — evolve the living Technical Report instead and cut a new dated snapshot when preparing a new submission or revision.
---

## Code Style & Testing (OpenVax Conventions)

- **Design**: Prefer small, focused modules organized around domain concepts, clean pure functions, and lightweight immutable/slotted value objects (`dataclass(frozen=True)`, `__slots__`, or `Serializable`) over deep inheritance or speculative abstractions. Keep diffs small and blast radius minimal; find root causes and remove legacy workarounds decisively.
- **Public API**: Export reusable domain logic explicitly from `pirlygenes/__init__.py` (`__all__`) with **NumPy-style docstrings** (`Parameters` / `Returns`). Use `logging.getLogger(__name__)` rather than `print()` in library code.
- **Testing** (pre-LLM OpenVax style):
  - Write plain top-level `def test_*():` pytest functions with plain `assert` statements — avoid `unittest.TestCase` and unnecessary `class Test*` wrappers.
  - Prefer testing against real domain objects and small, realistic biological fixtures (under `tests/data/` or `tests/fixtures/`) over heavy `unittest.mock.patch` mocking of internals.
  - Include a regression test for every bugfix where feasible.
  - Avoid tautological tests (e.g., reasserting `pyproject.toml` dependency lists or checking only that a symbol is exported without exercising its behavior).
- **Scientific domain knowledge**: Before changing code or curated data that expresses immunology or genomics semantics, check primary sources (papers, IPD-MHC, IMGT/HLA, UniProt, GenBank, Ensembl/GTF specs). If existing code contradicts primary literature, flag the inconsistency rather than guessing.
---

## Design Preferences & Anti-Slop Rules

- **No private-helper sprawl or weird sidecars**: I hate private helpers: give real logic properly structured, non-private functions with clear responsibility and public APIs. Don't hide useful behavior in `_private` helpers, weird edge-case fields (like `_bind`), or random sidecar/top-level modules (put test/fixture builders under `tests/` or `data/`, not package root).
- **Kill dead shims, empty extras, and weird knobs**: Don't keep empty `pyproject.toml` extras, legacy aliases, or bizarre flags (`allow_ambiguous`, `--help-all` when `--help` should already show it) "just in case." Don't be lazy and hide behind frozen-hash/receipt excuses to keep ugly or misleading names; care about clean, uniform scientific semantics over hash ceremony.
- **Real data subsets & biological sanity checks**: Synthetic unit tests miss real bugs. Add compact unit tests on real data subsets and sanity-check rules against canonical positive controls (e.g., any rule system that throws out a clinically validated positive like PRAME is being too cautious). Get rid of wasted, pointless, or brittle wall-clock tests.
- **Fail early and loudly**: Never silently drop, misalign, or fall back when inputs fall outside what's supported; keep machine-parsed identifiers clean (no spaces or parens in FASTA/output names). Self-review every PR diff and check downstream OpenVax impact even when CI is green.
- **Stop generating gigabytes of waste**: Clean up temporary worktrees, scratch clones, duplicate MkDocs builds, and multi-GB `output/` or `.cache/` folders inside repos and `/tmp`. Extract what you need and delete the rest; reuse `datacache` and shared caches instead of re-downloading per task.
- **Version data separately & release bottom-up**: Version curated datasets as separate checksummed data releases (fetched via `datacache`) instead of coupling them to Python library versions. When changes span repos, merge and deploy upstream deps first (`datacache`/`gtfparse`/`serializable`/`mhcgnomes` -> `pyensembl`/`orfdata`/`mhctools` -> `varcode`/`isovar`/`topiary` -> `vaxrank`), and keep any shared dev venv clean and distinct from repo-local release environments.
- **Don't be a slop machine (docs, figures, CLIs)**: De-slop prose: cut promotional hype (*"one-line change"*) and em-dash filler, and link/explain sibling packages and domain jargon on first mention. Keep living Technical Reports and preprints in Markdown -> PDF with independent, readable single-panel figures (not squished multi-panel grids). Keep CLI `--help` complete, naming consistent, and colors/tab-completion subtle and uniform across libraries.
---

## Verification & Scripts

Before considering any task complete:

1. **`./format.sh`** — formats `pirlygenes` and `tests` with Ruff
2. **`./lint.sh`** — runs `ruff check` and `ty check --error-on-warning` (must pass)
3. **`./test.sh`** — runs `./lint.sh` and **serial** `pytest -n 0` (must pass)
4. For a PR: **CI must be green on GitHub**, then merge, then **`./deploy.sh`**.

### Scripts

- `./develop.sh` — editable install (`uv pip install -e .`)
- `./format.sh` — `ruff format pirlygenes` and `ruff format tests`
- `./lint.sh` — `ruff check` + `ty check --error-on-warning`
- `./test.sh` — runs `./lint.sh` then **serial** `pytest -n 0`
- `./deploy.sh` — delegates to `scripts/release.py --execute` (guarded data + package release path)
---

## Repo Specifics (pirlygenes)

- **Always run tests serially (`pytest -n 0` or `./test.sh`). Never use `pytest -n auto`**: each worker can load the multi-million-row delegated reference, and an orphaned xdist run previously exceeded 100 GB RSS and triggered a macOS watchdog restart.
---

## Package Boundary (5.2+)

This package is **curated reference data + the mechanical and cohort-level
operations on it**. Per-sample analysis lives in
[`pirl-trufflepig`](https://github.com/pirl-unc/trufflepig).

Things that belong here:
- Curated gene-set CSVs (therapy targets, CTAs, lineage panels, key-genes,
  cancer-type registry, narrative gene sets, rule tables, …)
- Symbol/ENSG resolvers (`gene_ids.py`, `gene_names.py`)
- Gene-family panels (`gene_families.py` + `data/{numt-pseudogenes,nuclear-retained-lncrnas,…}.csv`)
- Reference-expression compatibility accessors
  (`pirlygenes/expression/accessors.py`) over oncoref-owned empirical data,
  plus pirlygenes' curated/derived pan-cancer and signature matrices
- Mechanical transforms on expression matrices
  (`pirlygenes/expression/normalize.py`: `normalize_expression`,
  `fpkm_to_tpm`, `renormalize_to_million`, `tpm_to_housekeeping_normalized`,
  `normalize_technical_rna_columns`, `normalize_technical_rna_long_table`)
- The QC classifier (`pirlygenes/expression/qc.py`:
  `classify_gene_qc`, `GeneQcClass`, `is_rescue_feature`)
- Transcript→gene rollup (`pirlygenes/expression/aggregate.py`)
- Cohort-baseline constants (`TCGA_MEDIAN_PURITY`)
- **Cohort-level CLI surface** (`pirlygenes/cli.py`, console script
  `pirlygenes`): `downloads` inspects/fetches oncoref source matrices, while
  `build` redirects regeneration work to `oncoref.expression_builders`.
  - `pirlygenes plot <…>` — cohort-level plots: gene-or-set expression across
    cohorts, panel coverage across the cancer-type registry, etc. Per-sample
    plots stay in trufflepig.

Things that **don't** belong here (route to trufflepig):
- Per-sample analysis (`pirlygenes analyze`, `compare-analyze`,
  `plot-expression`, `plot-cancer-cohorts`-from-a-sample-context).
  The `analyze` subcommand name on the pirlygenes CLI exists only as a
  "moved to trufflepig" pointer.
- Per-sample QC narration (`summarize_qc_class_shares`,
  `top_gene_concentration`, `raw_qc_profile`,
  `technical_rna_component_phrase`, etc.)
- Library-prep / scale auto-detection (`apply_expression_qc_rescue`,
  `_expression_scale_qc`, `_detect_and_convert_to_tpm`)
- Anything that does hypothesis testing, statistical inference, or model
  fitting on a sample

The dividing line: "is this acting on a single patient sample, or on the
cohort-level reference data?" Per-sample → trufflepig. Cohort-level curated
data, compatibility transforms, and panel plots → pirlygenes. Expression
ingestion/building → oncoref.

## ENSG ID Convention & Derived Gene-Family Data

- ENSG IDs in the gene-family CSVs (`data/*-genes.csv`,
  `data/*-pseudogenes.csv`, `data/nuclear-retained-lncrnas.csv`,
  `data/immune-receptor-segments.csv`, `data/small-noncoding-rnas.csv`)
  and any other ENSG column are stored **unversioned** (`ENSG00000251562`,
  not `ENSG00000251562.5`). Strip the `.<n>` suffix at the boundary via
  `pirlygenes.gene_families._strip_version`. Symbols are uppercased on read.
- The gene-family CSVs (`numt-pseudogenes.csv`, `nuclear-retained-lncrnas.csv`,
  `rrna-and-pseudogenes.csv`, `ribosomal-protein-genes.csv`,
  `ribosomal-protein-pseudogenes.csv`, `small-noncoding-rnas.csv`,
  `histone-genes.csv`, `hemoglobin-genes.csv`, `immune-receptor-segments.csv`)
  are **derived** via `python scripts/generate_gene_family_sets.py` (walking
  installed GRCh38 Ensembl releases with `classify_gene_qc` regexes). Re-run
  after regex panel changes. `mitochondrial-genes.csv` is **curated** (with a
  semantic `Role` column) and not touched by the script.

## Symbol/Identifier Mapping — One Path Per Task

- Pure primitives — `strip_version` and `gene_for_ensembl_id` — live in core
  `pirlygenes.gene_ids`.
- General source canonicalization and the pinned synonym authority live in
  `oncoref`.
- `gene_names.display_name()` remains pirlygenes' display authority.

## Test Fixtures for the Cancer-Type Registry

`pirlygenes.gene_sets_cancer.CANCER_TYPE_NAMES` caches its forward and reverse
maps on first access. Tests that monkey-patch `load_dataset.get_data` to swap
in a fixture registry must call `pirlygenes.gene_sets_cancer._clear_caches()`
before access and again at teardown (or `clear_cache()` on
`_CancerTypeNamesView`).
