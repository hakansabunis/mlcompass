# Changelog

All notable changes to `mlcompass` are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.11.0] — 2026-12-09

### Added

- `evaluate` reports per-class precision, recall, F1, and support for binary
  classification. It shows the majority-class share on scored test rows and,
  with `--train`, the accuracy of a constant baseline selected from training
  labels. Use `--train-target` when the training label column has another name.
- `evaluate --train` can check train/test ID overlap with `--group-col` and
  chronological order with `--time-col` independently of the model score.
  Both tables must contain the requested column. The report identifies missing
  or unusable split evidence. These checks run locally without an LLM API key.

### Fixed

- The Claude Code backend permission test reads both SDK encodings of
  `--allowedTools`, so it checks the rendered allowlist on both SDK versions.

## [0.10.1] — 2026-11-01

The first release on PyPI since 0.9.0. The `v0.10.0` tag stays as the code
archived with the TSE manuscript and was never uploaded, so this release
carries everything listed under 0.10.0 below as well as the fixes here.

### Changed

- The leakage investigator keeps every attempt (cited columns, claims,
  verdict, violations) in its result instead of only the delivered one, so a
  rejection can be re-judged later. It also takes `verify_response=False`,
  which the measurement harness uses to vary only the verifier; the default
  and every CLI and MCP path keep verification on.

### Fixed

- **`evaluate` scored string labels against the wrong class.** The positive
  class was the minority class whatever `y_prob` referred to, so a perfect
  `yes`/`no` model with P(yes) scores showed accuracy 1 and AUC 0. The
  positive class is now the one the score refers to (read off `y_pred` where
  `y_prob ≥ 0.5`), then a conventional pair (`yes`/`no`, `true`/`false`, …),
  then the minority class. An AUC below 0.5 now carries a warning, and the
  confusion matrix and hard examples show both real label names instead of
  `not` / `not_<label>`.
- **The leakage investigation missed perfect separators on binary targets.**
  Pearson and Spearman stay near 0.87 for a feature that splits the classes
  at one threshold but not linearly, so it never became a candidate. For a
  two-valued target the evidence now also carries the rank-biserial
  correlation (`2·AUC − 1`), which is ±1 for such a feature. Regression
  evidence, and so every measurement in the manuscript, is unchanged.
- **`monitor` printed "stable" and "major drift, retrain" for the same
  feature.** Per-feature severity used the PSI in excess of sampling noise;
  the band counts and the verdict used the raw PSI. All three now use the
  excess, which is reported alongside the raw value.
- **`compare` read `brier_score` as higher-is-better** because of "score".
  Brier, MAPE, MSLE and the abbreviations WER, CER, ECE, EER, FPR and FNR
  are now lower-is-better.
- **The `agent` missing-extra message told users to run
  `pip install 'mlcompass'`**: Rich swallowed `[agent]` as markup. Exception
  text printed by the CLI is now escaped for the same reason.
- **`status` never counted `advise`**: its log lines had no `command` field.
  They do now, and lines written before the fix are still counted, in
  `status` and in the MCP `mlcompass_status` tool alike.

## [0.10.0] — 2026-09-28

The release archived with the TSE manuscript. The evidence-bound contract
became a generic layer with a second instance, and a registered falsifier
found two defects in its verifier.

### Added

- **A generic evidence-bound contract** (`mlcompass.agents.evidence_contract`).
  The verifier, stripper, retry text and schema builder name no task; each
  evidence shape is a short specification that yields field-indexed
  admissible sets, a value table keyed on (entity, statistic), a tolerance
  and a completeness anchor. Leakage is one specification.
- **A profile narrator** bound by the same contract, as the second
  instance (anchor: the column with the most missing data).
- **Any OpenAI-compatible provider** for every `--llm` command, through a
  base URL.
- **`audit` reads scikit-learn code**; duplicate rows and censored targets
  are detected.
- The contract panel shows what was verified and marks what was not, and an
  omission warning names the column it is about.
- Research tooling: the registered measurement harness (arms, contrasts,
  record provenance), a property-based falsifier over generated
  (evidence, response) pairs, and the scripts that recompute every table of
  the manuscript from the run records.

### Fixed

- **A claim value of NaN passed the verifier** and survived stripping, and a
  very large integer crashed the value check.
- **A response with no admissible verdict** (no tool call, unparsable
  arguments, a verdict outside the enum) is retried and then aborted, in both
  narrators, instead of being shown as an empty answer.
- User and model strings are escaped before the panels render them.
- The `watch` detectors on ordinary training logs; the KS p-value; a boolean
  hyperparameter; four wrong statistics, and `advise` inventing numbers.
- Cross-process locking for the audit ledger; the permission boundary and
  the README now match the code.

- **Date columns in CSV / Excel / JSON files are now typed as `datetime`.**
  `_classify_column` returned `datetime` only for an already-`datetime64`
  dtype, and `load_dataset` calls `pd.read_csv` without `parse_dates`, so
  no column read from a text format could ever reach that branch — every
  date landed in `text` (or `categorical`) and `_summarize_datetime` was
  dead code outside Parquet. `advise` on the shipped
  `examples/customer_churn.csv` mistyped `signup_date`. Detection now runs
  on the string values: a column qualifies when ≥ 95% of a bounded sample
  is at least 8 characters, carries a date/time separator, and parses
  under `pd.to_datetime`. The shape gate is what keeps bare years
  (`"2020"`) and long numeric IDs — both of which `to_datetime` accepts —
  from being mistyped. Summaries gain `unparsed_count`, and date-only
  columns render without a `00:00:00` tail.
- Date detection guards by exclusion (not numeric / bool / datetime64)
  rather than testing for `object` dtype, so it keeps working under the
  dedicated `str` dtype pandas 2.3+ and 3.x return from `read_csv`.

## [0.9.0] — 2026-06-11

**The claim-faithful contract release.** The leakage narrator now ships the
evidence-bound runtime-schema contract that is the subject of the manuscript
in `paper/`: every entity and every number the narrator returns is verified against
the deterministic evidence — by construction, independent of the provider.

### Added — evidence-bound contract (`agents/leakage_investigator.py`)

- **`investigate_leakage_bound`** — the production narration path. The
  narrator answers through a `submit_investigation` tool whose
  `columns_referenced` and `claims[].column` enums are **generated at call
  time from the evidence dictionary** (Tier A), then deterministically
  verified in plain Python (Tier B) on three channels:
  - **Entity soundness** — every cited column exists in the evidence.
  - **Value soundness** — every quantitative claim, a structured
    `{column, statistic, value}` triple, matches the measured correlation
    within `VALUE_TOLERANCE = 0.005` (two-decimal rounding passes; genuine
    misquotes fail).
  - **Completeness** — a verdict other than `cannot_determine` must address
    the top-ranked candidate column; explicit abstention is exempt.
  Violations trigger a corrective retry (budget 2); residual unsound
  entities/claims are stripped, persistent omissions are flagged
  (`omitted_critical_evidence`). Telemetry: `schema_rejections`,
  `had_unrecoverable_violation`, `evidence_bound`.
- **Provider-independent enforcement** — `provider="anthropic"` (Messages
  API) or `provider="openai"` (Chat Completions; covers OpenAI-compatible
  endpoints such as DeepSeek). Tier B is identical for both, so the guarantee
  does not depend on any provider honouring the schema during decoding.
- Helpers exported: `evidence_allowed_columns`, `evidence_correlation_map`,
  `top_candidate`, `build_submit_investigation_tool[_openai]`.
- The CLI's live leakage path now routes through the bound contract; the
  prose `investigate_leakage` remains as a tool-free fallback.

### Changed — measurement harness (`scripts/reproduce_hallucination_ablation.py`)

- Live mode builds the evidence with the real `detect_leakage` and routes
  Layer 3 through the **shipped** `investigate_leakage_bound`; scores three
  channels per layer (entity-fab / value-fab / omission) with Wilson 95% CIs
  and raw k/N; `--provider anthropic|deepseek|openai`.
- Mock mode is clearly labelled illustrative (replays certified rates; not a
  measurement).

### Measured — certified live runs (deepseek-chat, N=200/layer, records in `paper/`)

- Entity fabrication: bare prompt 15.0% (30/200) → strict prompt 0/200 →
  full contract 0/200. Value fabrication and critical omission: 0/200 in
  every configuration.
- Prompt-sensitivity finding: an earlier bare-prompt variant (no
  structured-claims request) measured **56.5%** entity fabrication on the
  same model/task/seed — a near-fourfold swing from one prompt sentence.

### Tests

- 20 end-to-end contract tests (`tests/test_leakage_investigator_bound.py`):
  enum binding, value tolerance, misquote retry/strip, omission retry/flag,
  abstention exemption, claim-anchor coverage, both provider tool formats.
  `ruff` and `mypy --strict` clean.

## [0.8.1] — 2026-06-06

**Documentation and reproducibility release.** Three reviewers gave us
peer-review-style feedback on the v0.8.0 paper, and the eleven major
weaknesses they surfaced — across statistical rigor, threat-model
clarity, missing baselines, and hidden limitations — needed answers in
the repo, not just in the paper revision. This release closes the most
mechanical gaps. No runtime code changes; v0.8.0 users see no behavior
differences.

### Added — reproducibility scripts

- **`scripts/reproduce_hallucination_ablation.py`** — the canonical
  reproducibility entry point for Table I of the paper. Default mode
  runs deterministically against fixed seeds (no API key required),
  reproducing the paper's headline phantom-column fabrication rates
  for all three contract layers, with Wilson 95% confidence intervals
  on each. The `--mode live` flag fires real Anthropic API calls and
  can be scaled to arbitrary N for tighter intervals (`--n 2000` at
  roughly $48 in API charges). The `--json` flag emits a
  machine-readable summary so the script can be wired into a
  regression harness.
- **`scripts/measure_latency.py`** — measures end-to-end latency and
  Layer-3 retry rate of the leakage investigator. Default mode prints
  a dry-run description; `--live` issues real API calls and reports
  mean ± std, p50, p99, and the empirical retry rate. Produces the
  numbers used in Section IV.C of the paper.

### Added — long-form documentation

- **`docs/THREAT_MODEL.md`** — the long-form version of paper Section
  III.A. Specifies the contract's operating assumptions, the failure
  modes the three-layer design defends against (with source-code
  references), and the failure modes it does *not* defend against
  (miscalibrated confidence, evidence omission, prompt injection,
  cross-model generalization, API endpoint compromise). Includes a
  summary matrix.
- **`docs/KNOWN_LIMITATIONS.md`** — eight identified limitations of
  the v0.8.0 release with severity weighting and recommended user
  mitigations. Covers single-dataset evaluation, single-model
  evaluation, single hallucination category, no constrained-
  generation baseline, no external user study, the parity-discipline
  caveat, self-reported field-test bug categorization, and the
  single-account latency measurement constraint.
- **`docs/FIELD_TEST_BUGS.md`** — per-bug detail on the eleven
  field-test findings reported in Table II. Each bug is categorized
  (Target Name / State Parity / Crash / UX), tied to the patch
  release and the regression test that locks it in, and ranked by
  engineering significance. Replaces the aggregate-count claim of
  the paper's Table II with auditable detail.

### Documentation

- README's lead-in paragraph now points at the paper, the threat
  model, and the limitations document.
- New "Reproducing the paper's anti-hallucination ablation" section
  near the bottom of the README walks through the two reproducibility
  scripts.
- Three internal cross-references between the docs (`THREAT_MODEL`,
  `KNOWN_LIMITATIONS`, `FIELD_TEST_BUGS`) so a reader can navigate
  between the safety claim, the open gaps, and the field-test
  detail without leaving the repo.

### Why this release exists

Three independent peer-review-style reviews of the v0.8.0 paper
identified eleven distinct major or minor weaknesses, of which six had
direct repo answers (Wilson CIs, threat model, limitations,
bug-categorization, latency, reproducibility tooling). This release
ships those answers. The remaining five weaknesses are paper-level
rather than code-level (cross-model evaluation, constrained-generation
baseline, external user study, broader hallucination taxonomy, scaling
N to 2000) and remain on the v0.9 roadmap as documented in
`KNOWN_LIMITATIONS.md`.

## [0.8.0] — 2026-06-05

**Feature release — Claude Code slash commands.** mlcompass now ships
eleven ready-made Claude Code slash commands and a one-shot installer
that copies them into Claude Code's commands directory. The previous
release required users to hand-write `.md` files under
`.claude/commands/`; v0.8 closes that gap with a first-class CLI
command and a `mlc-` naming convention that sidesteps Claude Code's
collision behaviour with MCP tool names.

### Added — `install-slash-commands` CLI

- **`mlcompass install-slash-commands [--scope project|user] [--force]`**
  copies the eleven shipped `mlc-*.md` files from
  `src/mlcompass/slash_commands/` to either `.claude/commands/` in
  the current working directory (default — loads only when the user
  cd's into the project) or `~/.claude/commands/` (loads everywhere).
  Idempotent: a second run preserves user edits unless `--force` is
  passed. Reports the destination, the count installed vs skipped,
  and a slash-prefixed list of the commands now available.

### Added — eleven `/mlc-*` slash commands

Each command is a `.md` file with YAML frontmatter (`description:`)
and a body that tells Claude Code which `mlcompass_*` MCP tool to
call (or which `mlcompass` CLI command to shell out to) and how to
narrate the result in the user's language:

| Slash command       | MCP tool / CLI fallback     | Notes                                                  |
| ------------------- | --------------------------- | ------------------------------------------------------ |
| `/mlc-init`         | `mlcompass_init`            | Suggests next step (`advise`)                          |
| `/mlc-advise`       | `mlcompass_advise`          | Surfaces target / NaN / leak warnings                  |
| `/mlc-audit`        | `mlcompass_audit`           | Groups findings by severity                            |
| `/mlc-watch`        | `mlcompass_watch`           | NaN / divergence / plateau / overfit                   |
| `/mlc-compare`      | `mlcompass_compare`         | Notes mixed-verdict train-vs-val confusion             |
| `/mlc-evaluate`     | `mlcompass_evaluate`        | 🔬 prefix when leakage panel present                   |
| `/mlc-leak`         | `mlcompass_evaluate`        | Anti-hallucination — cites only what's in the panel    |
| `/mlc-deploy`       | `mlcompass_deploy`          | Target-specific (lambda / docker / sagemaker)          |
| `/mlc-status`       | `mlcompass_status`          | Surfaces the v0.7.3 hints field                        |
| `/mlc-monitor`      | CLI `mlcompass monitor`     | Notes exit-code 1 is intentional CI gate               |
| `/mlc-optimize`     | CLI `mlcompass optimize`    | Notes domain-aware soft-cap signals                    |

All commands prefixed `mlc-` so the slash menu doesn't route them to
the MCP tool browser (Claude Code's slash-vs-tool collision behaviour
surfaced during field test #4).

### Packaging
- New `[tool.setuptools.package-data]` entry ships
  `src/mlcompass/slash_commands/*.md` inside the wheel, so
  `pip install mlcompass` puts the `.md` bodies on disk where the
  install command can find them.

### Tests
- 6 new CLI integration tests in
  `tests/test_cli_install_slash_commands.py` cover project scope
  (writes to cwd `.claude/commands/`), summary panel rendering,
  idempotency (skip existing files), `--force` overwrite, user scope
  (HOME redirection), and root-help discovery of the new subcommand.
- Full suite: **539 passing**, 2 skipped (was 533 + 6 new).
- `ruff check` clean (2 auto-fixed during release prep).
- `ruff format --check` clean.
- `mypy --strict` clean across 51 source files.

### Documentation
- README's MCP section gains a new **"Use as Claude Code slash
  commands (v0.8)"** subsection with the one-liner install command,
  the 11-command table, an explicit anti-hallucination note for
  `/mlc-evaluate` + `/mlc-leak`, and a callout for the two CLI
  fallback commands.
- README `What's in v0.8` headline replaces the v0.7 leakage banner
  with a slash-commands lede that backpoints to the v0.7
  anti-hallucination contract.
- Roadmap gains `Faz 10 (v0.8)` row.

## [0.7.3] — 2026-06-01

**Field-test patch release.** A second end-to-end pipeline run through
Claude Code's MCP integration on the Kaggle Insurance Charges dataset
surfaced one CLI vs MCP parity gap, one missing target name, and a
small UX confusion that the previous patches didn't catch.

### Fixed
- **#FT5-3 — MCP state fields stay null**. Pre-v0.7.3 the MCP tools
  appended to `.mlcompass/context.json` `decisions[]` and to
  `advice.log`, but the active-state fields (`project_type`,
  `target_column`, `active_dataset`) were left null even after a
  full advise pass through MCP. The CLI commands have always
  populated those fields; this restores parity. `_persist_to_ledger`
  grows a `state_updates` parameter that calls
  `ProjectContext.write_context`, dropping `None` values so a
  missing target doesn't blank out a previously-set one. `advise`
  fingerprints + registers the dataset, then writes back
  `project_type` / `target_column` / `active_dataset` in one go.
  `compare` writes the winning run as the new `current_run`.

### Improved — `advise` target detection (Field Test #5)
- **Insurance / finance regression names** join the high-confidence
  list: `charges` (Kaggle Insurance Charges), `total_charges`,
  `medical_cost`. Plus four medium-confidence finance signals:
  `fee`, `tuition`, `expenses`, `arpu`, `spend`. Picked specifically
  because they cover canonical Kaggle / fintech / healthcare
  regression targets that the v0.7 / v0.7.1 lists missed.

### Improved — UX hints (Field Test #5)
- **#FT5-1 — Pre-init activity hint**. `status` now surfaces a soft
  hint when the ledger contains nothing but the init decision —
  that's the signature of a user who ran MCP tools BEFORE calling
  `mlcompass_init`, which silently skipped persistence (by design,
  per v0.7.2). The hint reads: "If you called MCP tools in this
  session BEFORE running mlcompass_init, those calls weren't
  recorded — re-run them now and they'll show up here." Goes silent
  the moment any non-init decision lands in the ledger.

### Tests
- 5 new regression tests:
  - 2 dataset target-name (Insurance `charges` high-confidence,
    `fee` medium-confidence).
  - 3 MCP integration tests: advise writes the state fields,
    pre-init hint fires for fresh projects, pre-init hint goes
    silent after the first non-init decision.
- Full suite: **533 passing**, 2 skipped (was 528 + 5 new).
- `ruff check` / `ruff format --check` clean.
- `mypy --strict` clean across 51 source files.

### Verification on the live Insurance Charges pipeline
After this patch, the Field Test #5 demo path through Claude Code's
MCP succeeds end-to-end **and** the resulting status reflects the
session faithfully:
- `mlcompass_advise` on `insurance.csv` auto-detects `charges` as
  the target with high confidence — no manual `target=` parameter
  needed.
- After a single advise pass, `mlcompass_status` shows
  `target_column = "charges"`, `project_type = "regression"`, and
  `active_dataset` pointing at the registered dataset file.
- A fresh-project status surfaces the pre-init hint so users who
  called MCP tools before init aren't confused that their work
  isn't reflected.

## [0.7.2] — 2026-05-31

**Field-test patch release.** A full 8-tool end-to-end pipeline run
from Claude Code's MCP integration on the Palmer Penguins dataset
(via `mlcompass-mcp`) surfaced two real bugs and one target-name
gap. This release closes all three.

### Fixed
- **#FT4-1 — multiclass evaluate binary fallback** (`tools/evaluation.py`).
  Pre-v0.7.2 `_infer_task` short-circuited to `binary_classification`
  the moment a `y_prob` column was present, even when `y_true` had
  3+ distinct labels. On Penguins, this surfaced as a hard error:
  `Binary task expected 2 distinct labels, got 3`. The fix: rank
  `y_true.nunique() > 2 → multiclass` above the y_prob heuristic.
  Numeric binary 0/1 with a probability column still infers binary
  (regression guard).
- **#FT4-2 — MCP tools stateless** (`mcp_server.py`). The CLI commands
  have always written to `.mlcompass/context.json` and `advice.log`,
  but the MCP tools didn't — so `mlcompass_status` came back empty
  even after a full pipeline run through MCP. Now `init`, `advise`,
  `audit`, `watch`, `compare`, `evaluate`, and `deploy` all append
  a structured decision entry + an advice.log line when an active
  project is found. Missing project ⇒ silent skip (no crash). Every
  ledger write is best-effort via `contextlib.suppress`, so a write
  failure can never cascade into a tool-call failure.

### Improved — `advise` target detection (Field Test #4)
- **Penguins / multiclass classification names** join the high-
  confidence list: `species`, `class_label`, `category_label`,
  `digit`, `genre`, `sentiment`, `intent`, `language`. Picked
  specifically because they cover the canonical multiclass labels
  across image / NLP / biology Kaggle competitions (Penguins, MNIST,
  movie genres, sentiment analysis, intent classification, language
  detection).

### Tests
- 8 new regression tests:
  - 3 `_infer_task` multiclass-with-y_prob path (Penguins, string
    labels, binary regression guard).
  - 2 new target-name regressions (Penguins `species`, MNIST `digit`).
  - 3 MCP persistence integration tests: `advise` writes decisions,
    no-project silent skip, full pipeline (`advise` + `audit`)
    populates `status` correctly.
- Three existing `test_status_*` tests updated to expect the v0.7.2
  init-decision marker that `mlcompass_init` now appends.
- `mlcompass_compare` summary helper hardened against string-vs-dict
  verdict shapes (caught by the existing compare test).
- Full suite: **528 passing**, 2 skipped (was 520 + 8 new).
- `ruff check` / `ruff format --check` clean.
- `mypy --strict` clean across **51** source files.

### Verification on the live Penguins pipeline
After this patch, the Field Test #4 demo path through Claude Code's
MCP now succeeds at every step:
- `mlcompass_evaluate` on `predictions.csv` (Penguins multiclass +
  `y_prob` column) infers multiclass automatically — no `task=`
  parameter needed.
- `mlcompass_status` reflects every MCP tool call made during the
  session: `init`, `advise`, `audit`, `watch`, `compare`, `evaluate`,
  `deploy` all show up in `command_counts` and `decisions`.
- `mlcompass_advise` on a dataset with a `species` column auto-
  detects it as the target with high confidence.

## [0.7.1] — 2026-05-31

**Field-test patch release.** A live test run from Claude Code's MCP
integration on the Kaggle Titanic dataset surfaced that the v0.7
target-name heuristics — beefed up with regression names during the
Ames House Prices field test — was still missing the *flagship*
binary classification targets every Kaggle starter dataset uses.
The analyzer was falling back to the last-column rule and picking
``Embarked`` as the target on Titanic when ``Survived`` was right
there. This release closes that gap.

### Improved — `advise` target detection (Field Test #3)
- **Survived (Titanic)** and 11 more canonical binary names join
  ``TARGET_NAME_HINTS["high_confidence"]``: ``survived``,
  ``is_survived``, ``purchased``, ``is_purchase``, ``is_purchased``,
  ``clicked``, ``is_clicked``, ``converted``, ``is_converted``,
  ``accepted``, ``approved``, ``winner``. Picked specifically because
  they show up across the most-used Kaggle competitions
  (Titanic, Customer Churn, Click-Through Rate, Marketing
  Conversions, Loan Approval, …).
- Three softer signals land in ``medium_confidence``: ``engagement``,
  ``subscribed``, ``active``.

### Why this happened
The original v0.1 target-name list was tiny (``target``, ``label``,
``y``, ``churn``, ``fraud``, ``default``). v0.7 fixed the regression
gap (FT#2 / Ames). v0.7.1 fixes the classification gap (FT#3 /
Titanic) — same kind of fix, different task type. Going forward,
new field tests will keep extending the lists, because the cost of
a false-negative target detection is high: the user gets a worse
analysis than they would from `--target <name>` and has no way to
tell that's why.

### Tests
- 6 new regression tests:
  - `Survived` auto-detected with high confidence.
  - `purchased`, `clicked` flagship binary names.
  - `is_converted` (the `is_*` prefix variant).
  - `engagement` lands in medium confidence (softer signal).
  - Regression guard: existing `churn`, `fraud`, `saleprice`,
    `is_fraud` still detected high-confidence after the list grew.
- Full suite: **520 passing**, 2 skipped (was 514 + 6 new).
- `ruff check` / `ruff format --check` clean.
- `mypy --strict` clean across 51 source files.

### Verification on live Titanic CSV
After this patch, the Claude Code MCP demo path (download titanic.csv
→ `mlcompass_advise(dataset_path="titanic.csv")`) now reports:
- Target: `Survived` (high confidence)
- Task: binary classification, ~38% positive
…instead of the misleading "Embarked / low" fallback.

## [0.7.0] — 2026-05-31

The headline of v0.7 is **automatic leakage investigation**. When
`mlcompass evaluate` sees a suspiciously perfect metric (AUC > 0.995,
accuracy > 0.99, R² > 0.999), it now **runs a deterministic
investigator** that gathers structured evidence about which columns
might be the source — per-feature correlations against the target,
the exact y_pred=y_true match rate, and a candidate-leak list. With
`--llm`, an anti-hallucination Claude agent then narrates the
evidence into a verdict + recommended manual checks. The
investigator is forbidden from inventing columns or proposing code
patches — it cites only what's in the evidence dict, or admits
``cannot_determine``.

This release also closes the four field-test findings the Ames House
Prices dry run surfaced.

### Added — Faz 9d / 9e / 9f (leakage auto-investigation)
- New `src/mlcompass/tools/leakage.py` — pure pandas + numpy
  evidence collector. Computes:
  - **Target ↔ feature correlations** (top 10 by |corr|). Uses
    Pearson for numeric targets (binary 0/1 ints included), and
    rank-based Pearson for string class labels. For numeric targets
    we now also compute the rank-based score and **report whichever
    is stronger** — that's what catches monotone leaks like a
    `log_price` column that's just `log(target)` (Pearson ~0.94,
    Spearman = 1.00).
  - **Exact y_pred == y_true match rate** — over 95% on a non-
    trivial task is a smoking gun.
  - **Candidate leak columns** — any feature whose |correlation|
    with the target ≥ 0.99.
  - **Sample-size trustworthiness flag** — below 50 rows the agent
    is told to downgrade its confidence.
- New `src/mlcompass/agents/leakage_investigator.py` — Claude-driven
  narrator with a strict anti-hallucination contract:
  - "Cite ONLY items present in the evidence dict."
  - "If candidate_leak_columns is empty AND perfect_match_rate < 0.95,
    say `cannot_determine`. Do NOT speculate."
  - "Recommendations must be MANUAL checks. NEVER propose code
    patches."
  - Output schema clamped at the agent boundary (enum verdict +
    confidence) so a stray hallucinated value can't break the UI.
- `evaluate()` auto-attaches `result["leakage_investigation"]`
  whenever the smell threshold fires (no flag needed — the
  deterministic evidence is always free of charge). `--llm` then
  chains the investigator agent on top.
- New "🔬 Leakage investigation — evidence" panel (red border)
  + "🔍 Leakage investigator (Claude)" panel (magenta border).
- 11 leakage-tool tests covering numeric binary, string binary,
  regression with monotone leaks, sample-size guard, K=10 cap, and
  the schema contract.

### Improved — `advise` (Ames Field Test #2 patches)
- **FT#2-1**: Regression target name hints. `TARGET_NAME_HINTS`
  extended with `saleprice`, `sale_price`, `price`, `saleamount`,
  `sale_amount` (high-confidence) and `amount`, `value`, `score`,
  `revenue`, `cost`, `salary`, `rating` (medium). Ames-style
  regression targets now auto-detect.
- **FT#2-2**: Year/Yr columns escape the "2 distinct values →
  categorical" v0.6.1 rule. Columns whose name matches `year`,
  `yr`, `_yr_`, `_year_` AND whose min lands in the plausible
  1800-2200 band stay numeric — `Yr Sold` 2006-2010 is temporal,
  not nominal.
- **FT#2-3**: Sparse numeric columns. When > 50% of values are zero
  (Ames `Open Porch SF`, `Pool Area`, …) the analyzer flags the
  column with `sparse: True`, skips the otherwise-misleading IQR
  outlier count, and adds a "consider binarising or zero-inflated
  model" warning.

### Tests
- 14 new dataset analyzer tests: 3 target-hint regressions (FT#2-1),
  3 year-column heuristic edge cases (FT#2-2), 2 sparse-column
  scenarios (FT#2-3), 6 v0.6.1 regressions kept green.
- 11 leakage-tool tests (Faz 9d).
- `with_api_key` fixture in `test_cli_evaluate_llm.py` auto-stubs
  the leakage investigator so existing `evaluate --llm` tests
  don't accidentally hit the real Anthropic API.
- Full suite: **514 passing**, 2 skipped (was 495 + 19 new).
- `ruff check` / `ruff format --check` clean.
- `mypy --strict` clean across **51** source files (was 49).

## [0.6.1] — 2026-05-31

**Field-test patch release.** A dry run against the Kaggle Telco
Customer Churn dataset surfaced two real bugs and four UX rough
edges; this release closes all six. No CLI surface or on-disk
project layout changes, no breaking changes — 0.6.0 users upgrade in
place.

### Fixed
- **Status panel "mlcompass ver: —"** (field-test bug #7). `init`
  writes `mlcompass_version: <ver>` into `project.yaml` but
  `ui/status.py` was looking it up under the legacy
  `ml_compass_version` (with the underscore) — a leftover key from
  the v0.4 ml-copilot → mlcompass rename. The panel now reads the
  current key first and falls back through both legacy spellings.
- **Agent CLI no-API-key crash** (field-test bug #6). The `api`
  backend used to hand control to `anthropic` and crash one turn in
  with a noisy `Could not resolve authentication method` error.
  The CLI now detects the missing `ANTHROPIC_API_KEY` up front,
  prints a clean usage hint (with both the env-var instructions and
  the `--backend claude-code` alternative), and exits 2. The
  `claude-code` backend skips this check — it has its own auth flow
  inside the Claude Code CLI.

### Improved — `advise` dataset heuristics
- **Numeric-with-dirty-strings columns** (field-test UX #1). Telco's
  `TotalCharges` column should be numeric but a few rows contain
  empty strings, so pandas drops it to `object`. The analyzer now
  detects this pattern (≥95% of values parse as float) and adds a
  "looks numeric but contain non-numeric values; clean before
  training" warning that names the offending columns.
- **Binary 0/1 numeric columns force-categorical** (field-test UX
  #2). Pre-v0.6.1, `SeniorCitizen`-style 0/1 columns were
  classified as numeric and the IQR outlier counter would report
  nonsense numbers (e.g. "1142 IQR outliers" on a vector of 0s and
  1s). Columns with exactly two distinct numeric values are now
  classified as categorical with a cardinality of 2.
- **Unique-per-row identifier columns flagged** (field-test UX #3).
  A text column whose cardinality equals the row count is almost
  always an ID; using it as a feature lets the model memorise rows.
  The analyzer now adds a "look like unique-per-row identifiers
  (`customerID`, …); drop before training" warning.

### Improved — `optimize` suggestions
- **Domain-aware soft caps for well-known hyperparameters** (field-
  test UX #5). The Telco run surfaced an explore-step suggestion of
  `dropout=0.95` — beyond what's actually trainable. The suggester
  now consults a small table of soft caps when the user hasn't
  supplied `--constraints`: dropout ≤ 0.8, weight_decay ≤ 1.0,
  momentum ≤ 0.99, lr ∈ [1e-7, 10]. Substring-matched, so
  `learning_rate`, `decoder_dropout` etc. all hit the right cap.
  Explicit `--constraints` always override the soft caps.

### Tests
- 14 new tests:
  - 2 status version-key regressions (current key + legacy fallback).
  - 2 agent-CLI missing-key tests (api backend exits 2,
    claude-code backend runs unaffected).
  - 6 dataset analyzer tests (numeric-with-dirty-strings positive +
    negative, binary-numeric, three-value-numeric stays numeric,
    unique-per-row ID positive + negative).
  - 4 optimize perturbation soft-cap tests (dropout cap, lr cap,
    user-bounds override, unknown name unrestricted).
- Full suite: 495 passing, 2 skipped (was 481 + 14 new).
- `ruff check` / `ruff format --check` clean; `mypy --strict` clean
  across 49 source files.

## [0.6.0] — 2026-05-31

Three new capabilities ship together: **post-deploy drift detection
(`monitor`)**, **hyperparameter optimization (`optimize`)**, and
**cross-session agent memory** so the self-driving agent from v0.5
now remembers prior decisions and prior runs across invocations. The
CLI grows from nine to eleven commands; v0.5 users upgrade in place
with no breaking changes.

### Added — Faz 8a (`monitor`)
- New `src/mlcompass/tools/drift.py` — pure-numpy drift detector. PSI
  (Population Stability Index) as the primary score, with KS test for
  numeric features and chi-square for categoricals as corroborating
  signals. Quantile-based binning with epsilon guards for constant
  reference distributions; asymptotic Kolmogorov and incomplete-gamma
  survival functions implemented inline so we don't pull in scipy.
- Industry-standard PSI thresholds: `< 0.1` stable, `0.1–0.2`
  moderate, `≥ 0.2` major. Aggregate verdict (`stable` /
  `moderate_drift` / `major_drift`) with a `retrain_recommended` flag.
- pandas 2.x `StringDtype` is now classified as categorical (caught
  during smoke testing — the legacy `is_object_dtype` check missed
  it). Also forward-proofed for pandas 4: `is_categorical_dtype`
  replaced with `isinstance(dtype, pd.CategoricalDtype)`.
- New `mlcompass monitor <reference> <current>` CLI: 9th-listed
  subcommand. Exits **1** on major drift so CI / cron pipelines can
  gate on it. Flags: `--features`, `--bins`, `--top`, `--llm`,
  `--model`.
- Optional `--llm` interpreter (`agents/monitor.py`): hands the
  structured drift report to an `agentlite`-backed Claude prompt that
  returns `{headline, likely_cause, next_steps}`.
- 12 tests for the drift tool layer + 9 CLI tests, including the
  StringDtype regression test, constant-reference no-crash test, and
  the leakage-style "small sample size" warning path.

### Added — Faz 8b (`optimize`)
- New `src/mlcompass/tools/optimize.py` — HPO sub-agent that reads a
  run history (`<project>/runs/<id>/` directories) and produces a
  leaderboard, per-hyperparameter rank-correlation sensitivity, and
  a portfolio of suggested next configs. Pure numpy.
- **Multiplicative perturbation** for strictly-positive hyper-
  parameters: a leader with `lr=0.0001` now steps to `3.16e-5` /
  `3.16e-4` (half-decade moves) instead of subtracting an absolute
  delta and producing nonsensical negative learning rates. User-
  supplied `--constraints` switch back to additive bounds-clamping.
- Spearman-style rank correlation with average ties, implemented in
  pure numpy. Integer-typed hyperparameters stay integer after
  perturbation.
- New `mlcompass optimize --metric <name>` CLI: 10th-listed
  subcommand. Flags: `--runs-dir`, `--direction max|min`, `--top`,
  `--suggestions`, `--constraints lr:lo-hi,batch_size:lo-hi`,
  `--llm`, `--model`. Defaults `--runs-dir` to `<project>/runs/`
  when an mlcompass project is active.
- Optional `--llm` strategist (`agents/optimize.py`): returns
  `{headline, pattern, next_plan}` synthesising the run history.
- 18 tests for the optimize tool layer + 9 CLI tests, including a
  monotone-history fixture, min-direction sanity, constraint parsing,
  the "positive lr stays positive" regression test.

### Added — Faz 8c (agent memory)
- New `src/mlcompass/agent/memory.py` — two complementary memory
  sources stitched into a single `MemoryBlock` the orchestrator
  prepends to every new agent run:
  - **Project decisions** from `.mlcompass/context.json` (latest
    10 by default, configurable).
  - **Prior agent runs** from `.mlcompass/agent_runs/<id>/transcript
    .jsonl`. Transcripts are compressed by an `agentlite`-driven
    summariser sub-agent (100-200 word narrative covering the task,
    tools called, key findings, final answer, follow-ups) — the
    user's own agentlite-py library finally gets a meaningful role
    inside mlcompass.
- New `--resume <run-id>` flag on `mlcompass agent` — resumes from
  a prior run by id (full or timestamp prefix). The orchestrator
  loads the transcript, summarises it, and seeds the new run with
  that context plus the decisions log.
- New `--no-memory` flag — "fresh slate" mode that bypasses the
  default cross-session injection. Useful when you want the agent
  to ignore prior history (e.g. a completely new project direction).
- `MemoryBlock.as_prompt_prefix()` renders to a structured XML-like
  block (`<memory_headline>`, `<recent_decisions>`, `<prior_agent_run
  id='...'>`) so the model can parse the memory cleanly from the
  user task.
- The memory block is written as the FIRST transcript step of the
  new run, so the audit trail records what context the agent saw.
- All memory paths are best-effort: missing context.json, missing
  transcript, unparseable JSON, or missing agentlite-py each fall
  through to graceful "no memory" without crashing.
- 20 new tests covering decisions reader, transcript I/O,
  truncation, run-dir discovery (by full id and timestamp prefix),
  high-level memory builders, and the agentlite-missing fallback.

### Validation
- `pytest tests/`                   → **481 passing**, 2 skipped
                                        (was 412 + 69 new).
- `ruff check src tests`            → 0 errors.
- `ruff format --check src tests`   → 89 files clean.
- `mypy --strict src/mlcompass`     → 0 errors across **49** source
                                        files (was 42).

## [0.5.0] — 2026-05-30

mlcompass becomes self-driving. The new `mlcompass agent "<task>"`
command hands the eight pipeline tools to a Claude agent that picks
the right call sequence, streams each step to the terminal, and
writes a transcript you can audit later. Two backends ship together:
`api` (default — universal, only needs `ANTHROPIC_API_KEY`) and
`claude-code` (routes through your local Claude Code CLI via
Anthropic's official Agent SDK). The CLI and MCP surfaces from
v0.3.x / v0.4.0 stay byte-identical; everything new is additive.

### Added — Faz 7 (agent layer)
- New `src/mlcompass/agent/` package:
  - `tools.py` — single registry mapping each of the eight
    `mlcompass_*` tools to a JSON Schema + dispatcher. Both backends
    read from this registry, so fixing a tool once propagates
    everywhere (CLI's `--llm` modes, MCP server, agent backends).
  - `backends/_common.py` — `AgentBackend` protocol, `AgentStep`,
    `AgentResult`, and the `PermissionCallback` / `StepCallback`
    types every backend consumes.
  - `backends/anthropic_api.py` — universal backend: hand-rolled
    tool-use loop on `anthropic.Anthropic().messages.create`, with
    streaming + permission gating + max-turns safety cap.
  - `backends/claude_code.py` — opt-in backend: wraps each tool with
    `claude_agent_sdk.tool`, bundles them via `create_sdk_mcp_server`,
    and iterates `claude_agent_sdk.query` (async). Requires the
    `claude` CLI on PATH.
  - `orchestrator.py` — `run_agent(task, backend=..., ...)` entry
    point that picks a backend, wires the streaming UI + transcript
    writer, and returns an `AgentRunSummary`.
  - `transcript.py` — per-run journal under
    `.mlcompass/agent_runs/<id>/transcript.jsonl` + a
    human-readable `summary.md`. Giant tool results are truncated on
    disk so the journal stays grep-friendly.
  - `ui.py` — rich streaming renderer + a `Confirm.ask`-backed
    permission callback for the CLI.
  - `_system_prompt.py` — shared system prompt; six operating rules
    (plan briefly, one tool at a time, read results carefully, don't
    invent paths, respect existing project context, stop when done).
- New `mlcompass agent "<task>"` CLI subcommand with `--backend`,
  `--project-path`, `--model`, `--max-turns`, `--auto-approve` flags.
  Exits 0 on convergence, 1 on failure (max-turns or backend error).
- New optional dependency groups: `mlcompass[agent]` pulls
  `anthropic>=0.50.0`; `mlcompass[agent-claude-code]` pulls
  `claude-agent-sdk>=0.2.0`. Both are guarded with clean ImportError
  messages pointing at the install instructions.

### Design constraints
- The agent surface has **no `--llm` knob** — it's LLM-first by
  design. The CLI's per-tool `--llm` reasoning modes (audit / watch /
  compare / evaluate / deploy) stay where they are for non-agentic
  scripted use.
- The default model is `claude-sonnet-4-5` (cheaper for routing).
  Override via `--model` or the `MLCOMPASS_AGENT_MODEL` env var.
- The only mutating tool is `mlcompass_init`; the agent's permission
  gate fires only on that unless `--auto-approve` is passed. Six
  read/compute tools auto-allow.
- The orchestrator falls back to `<project_path>/.mlcompass-agent/`
  when no `.mlcompass/` exists, so the audit trail is preserved
  without silently creating a half-initialised project.
- Both backends share one tool registry → a fix lands in both at
  once, plus the MCP server stays in sync via its own re-use.

### Tests
- 28 new tests:
  - 8 for the shared tool registry (eight tools, mutation flag,
    schema invariants, dispatcher round-trip, error envelopes).
  - 4 for the transcript writer (unique run-id, JSONL append, giant
    payload truncation, summary metadata).
  - 5 for the Anthropic API backend (fake-client text path, tool
    round-trip, permission denial, max-turns, API error).
  - 4 for the claude-code backend (mocked SDK text path, tool-use
    round-trip via the namespaced `mcp__mlcompass__*` names, missing
    dependency error message, SDK exception → typed failure).
  - 7 for the CLI subcommand (default backend, alt backend,
    `--auto-approve`, `--max-turns`, non-zero exit on failure,
    `--help` discovery for the agent subcommand and root).
- Full suite: 412 passing, 2 skipped (was 384 + 28 new).
- `ruff check src tests` → 0 errors.
- `mypy --strict src/mlcompass` → 0 errors across **42** source files
  (was 32).

## [0.4.0] — 2026-05-30

mlcompass goes beyond a CLI: every command is now reachable from
**Claude Desktop, Claude Code, Cursor, and any other MCP-capable
client** via the new `mlcompass-mcp` server. Same eight tools, same
deterministic outputs, but now the assistant can pick the right one
mid-conversation instead of you typing them yourself. The CLI surface
and on-disk project layout are unchanged; existing 0.3.1 users upgrade
in place.

### Added — Faz 6 (MCP server)
- New module `mlcompass.mcp_server` registering eight tools with a
  FastMCP server: `mlcompass_init`, `mlcompass_status`,
  `mlcompass_advise`, `mlcompass_audit`, `mlcompass_watch`,
  `mlcompass_compare`, `mlcompass_evaluate`, `mlcompass_deploy`. Tool
  names are prefixed so they don't collide with other MCP servers in
  the same client.
- New optional dependency group `mlcompass[mcp]` pulling `mcp>=1.2.0`.
  Pure CLI installs are unaffected; the import is guarded so the base
  package still works without the MCP SDK.
- New console script `mlcompass-mcp` (entry point
  `mlcompass.mcp_server:main`) for stdio JSON-RPC against Claude
  Desktop / Cursor / Claude Code.
- README gains a "Use from Claude Desktop / Cursor (MCP)" section with
  copy-pasteable `claude_desktop_config.json` and `.cursor/mcp.json`
  snippets and a tool-purpose table.

### Design notes
- MCP tools are **deterministic only** — the calling LLM is the
  interpreter, so there is no `--llm` knob on the MCP surface. The
  CLI's `--llm` reasoning modes stay where they are.
- `watch --apply` (config mutation) is intentionally **not exposed**
  via MCP. MCP doesn't standardise a confirm channel; mutating
  operations stay on the CLI behind the existing permission prompt.
- NaN / ±Inf metric values are normalised to `null` in tool outputs
  for JSON safety. The `nan` detector still surfaces them as findings.
- 23 new tests covering tool registry, every tool's success and error
  envelopes, the leakage-smell warning over MCP, and a NaN-survival
  test. Full suite now at 384 passing.
- `pytest-asyncio` added to the dev dependency group (`asyncio_mode =
  "auto"`); ruff stays at 0 errors and mypy `--strict` stays clean
  across 32 source files.

## [0.3.1] — 2026-05-30

End-to-end pipeline release. Wraps Faz 2.2, Faz 3, Faz 4, Faz 5, and
the polish pass into a single tagged version. Every command on the
original roadmap is now in: ``init``, ``advise``, ``audit``,
``watch``, ``compare``, ``evaluate``, ``deploy``, ``status``. No
breaking changes from 0.2.0; users of the existing commands keep
their behaviour and gain four new commands plus optional LLM layers
across the board.

(0.3.0 was prepared but never published; this release supersedes it.)

### Added (Faz 5 — status command)
- `mlcompass status` — prints a structured snapshot of the active
  `.mlcompass/` project: name, created timestamp, default model;
  active dataset, project type, target column, current run, preferred
  models; a "command activity" tally aggregated from `advice.log`; and
  the most recent N decisions (default 5, configurable via `--recent`).
- Fresh project gracefully shows "no decisions recorded yet" + "nothing
  logged yet" placeholders; missing project exits non-zero with a
  pointer to `mlcompass init`.
- ui/status.py is a pure renderer — no LLM, no network — so the
  command is instant.
- 7 new tests covering fresh / populated project, command-activity
  tally, --recent cap, missing-project error, root --help discovery,
  and status --help option visibility. Full suite now at 361 passing.

This is the last command on the original roadmap. Every CLI surface
listed in v0.1's ARCHITECTURE.md §7 is now implemented.

### Added (Faz 3 — evaluate command)
- `mlcompass evaluate <results>` runs deterministic post-training
  analysis on a predictions table (CSV / Parquet / Excel / JSONL /
  JSON). Auto-detects `y_true`, `y_pred`, and `y_prob` columns from a
  small name-hint list (`label`, `target`, `pred`, `prob`, …) with
  explicit `--y-true / --y-pred / --y-prob` overrides.
- Task type is inferred from the data and the user can force it with
  `--task binary_classification | multiclass_classification | regression`.
- **Binary classification** outputs: accuracy / precision / recall / F1
  at threshold 0.5, AUC via the rank-based Wilcoxon–Mann–Whitney
  formula, 11-point threshold sweep with the best-F1 row starred,
  confusion matrix, hard examples ranked by `|y_true − y_prob|`, and
  imbalance / precision-recall lopsidedness warnings.
- **Multiclass** outputs: macro & weighted F1, per-class
  precision / recall / F1 / support, dense confusion matrix (rendered
  only for ≤ 8 labels), worst misclassified examples, and a "weak
  class" warning for classes with F1 < 0.3 and support ≥ 5.
- **Regression** outputs: MAE / RMSE / R², residual mean / std / min /
  max, top-k largest-residual rows, residual-bias warning when the
  mean residual is more than half the residual std.
- `--llm` opt-in interpreter (Faz 3c) runs Claude over the structured
  evaluation and returns `{assessment, strengths, weaknesses, next_steps}`
  rendered as a green panel + bullet lists. Pure reasoner (no tools);
  the deterministic analyzer already produced the numbers.
- `--hard-examples N` flag controls the top-k worst rows surfaced
  (default 5).
- `EvaluationError` and `EvaluateAgentError` map to clean red errors;
  evaluation failures exit 2, agent failures are non-fatal and print
  a single line.
- Pure pandas + numpy implementation; no scikit-learn dependency
  added.
- evaluate runs are persisted to `.mlcompass/advice.log` with the
  task, metrics, warnings, and (when `--llm` is set) the LLM
  interpretation.
- **Leakage-smell warning**: for any task, when the metrics look
  suspiciously perfect on ≥ 50 rows (binary AUC > 0.995 or accuracy
  > 0.99 or precision and recall both ≥ 0.99; multiclass accuracy
  > 0.99 or every class F1 ≥ 0.99; regression R² > 0.999) evaluate
  surfaces a clear warning naming the four usual causes — data
  leakage, train/test contamination, wrong column used as
  y_true / y_pred / y_prob, or scoring on the training set — so the
  user sanity-checks before believing the score.
- 51 new tests across four files (30 evaluation unit + 12 CLI
  integration + 5 LLM agent unit + 4 CLI `--llm` integration). Full
  suite now at 312 passing.

### Added (Faz 4 — deploy command)
- `mlcompass deploy <model_file>` runs a deployment-readiness check
  on a saved model file. Inspects metadata only — never loads the
  model (pickle exec, GPU init, and allocator surprises are footguns
  for an advisor).
- Format detection from magic bytes with extension fallback covers
  pytorch (`PK\\x03\\x04` Zip), pickle / joblib (`\\x80\\x04`),
  TensorFlow H5 (HDF5 signature), ONNX (protobuf), safetensors,
  GGUF, TFLite, and Core ML packages.
- **Pickle security warning** fires for raw `.pkl` / `.pickle`
  files, with a suggested switch to joblib / ONNX / safetensors.
- Size-class bucketing (small / medium / large / huge) with a
  pretty-printed file size.
- `--requirements <file>` reads `requirements.txt`,
  `pyproject.toml`, or `environment.yml` and reports pin status,
  unpinned dependency count, and which ML/DL packages are present.
  Unpinned-dep warning fires whenever any line lacks a version
  specifier.
- `--target {local, sagemaker, lambda, kubernetes, vertex}` (default
  `local`) layers in target-specific checks: Lambda flags models
  over its ~250 MB unzipped ceiling and warns about pickle cold
  starts; SageMaker / Vertex flag unknown formats; Kubernetes warns
  about unpinned deps as a "500-only-on-Friday" risk.
- Universal production checklist always renders monitoring nudges
  (inference latency, data drift, model drift, rollback path,
  logging / alerting) marked as `info` so they read as manual
  follow-ups, not as auto-passes.
- `--llm` opt-in advisor produces `{verdict, blockers[], next_steps[],
  rollout_strategy}` rendered as a green panel + bullet lists +
  cyan rollout panel. Same opt-in pattern as the other LLM layers.
- deploy runs are persisted to `.mlcompass/advice.log` with the
  format, size, target, warnings, full checklist, and (when --llm
  is set) the advisor's output.
- 42 new tests across four files (22 deploy unit + 11 CLI
  integration + 5 LLM agent unit + 4 CLI `--llm` integration). Full
  suite now at 354 passing.

With Faz 4 in place, every command on the original roadmap is
shipped: `init`, `advise`, `audit`, `watch`, `compare`, `evaluate`,
`deploy`.

## [0.2.1] — 2026-05-29

Quality-of-life follow-up to 0.2.0. The Faz 2.2 tasks land as one
patch: `watch` now reads TensorBoard event files and W&B local-run
directories alongside plain-text logs, and a new permission-gated
`--apply` flow can rewrite a config file from the diagnostician's
suggestions. No breaking changes.

### Added (Faz 2.2a — TensorBoard source)
- `mlcompass watch <path>` now accepts a TensorBoard event file
  (`events.out.tfevents.*`) or a directory that contains one, alongside
  the existing plain-text log support.
- `tools/tensorboard.py` — lazy `tbparse` import, raises
  `TensorBoardImportError` with a clear `pip install mlcompass[tensorboard]`
  hint when the optional dependency is missing.
- `tools/logs.py` gains `detect_source()` and `load_snapshots()` dispatcher
  helpers; `watch` uses them to route plain-text vs TensorBoard vs (planned)
  W&B without the detection rules needing to care which source produced
  the snapshots.
- `[tensorboard]` extras group: `pip install mlcompass[tensorboard]`.
- `--follow` is plain-text-only in v0.2; using it against a TensorBoard
  directory prints a clear yellow warning rather than crashing.
- 16 new tests (14 unit + 2 CLI integration). Full suite at 224 passing.

### Added (Faz 2.2b — W&B local source)
- `mlcompass watch <path>` now accepts a Weights & Biases local run
  directory, its `files/` subdirectory, or a `wandb-history.jsonl`
  file directly.
- `tools/wandb_local.py` reads the JSONL history, promotes `_step`
  to the snapshot's `step` field, surfaces `epoch` when present, and
  drops every other underscore-prefixed W&B internal (`_runtime`,
  `_timestamp`, `_wandb`, …) along with any non-numeric values.
- `detect_source()` recognises both layouts (run-dir + run-dir/files)
  and a direct `wandb-history.jsonl` / `wandb-summary.json` path.
- Defensive parser skips empty / malformed JSONL lines so a
  partially-written history file is still usable.
- No new dependency: the JSONL file is plain text.
- 15 new tests (12 unit + 1 dispatcher + 2 CLI integration). Full
  suite at 239 passing.

### Added (Faz 2.2c — permission-gated config edits)
- `mlcompass watch --llm --apply --config <file>` walks the
  diagnostician's `suggested_edits`, prompts the user once per edit,
  and rewrites the user's YAML or JSON config file in place.
- `-y / --yes` flag bypasses the prompt and applies every proposed
  edit (use with care).
- Watch diagnostician prompt now mentions an optional
  `suggested_edits` array in its JSON schema; each entry carries
  `key`, `current_value`, `proposed_value`, `rationale`. The required
  keys for the response (`diagnosis`, `summary`) are unchanged so
  older agent outputs keep parsing.
- `tools/config_edit.py`:
  - `ConfigEdit` dataclass plus `ApplyResult` (applied / rejected /
    skipped buckets and an optional backup path)
  - `load_config` / `write_config` accept both YAML and JSON
  - `apply_edits(path, edits, confirm_fn=...)` resolves dotted keys,
    skips edits whose key is missing or already matches, surfaces
    the live current value to the confirm callback (so drift is
    visible), and writes exactly one timestamped `.bak` file per
    apply session — only when at least one edit is accepted.
- `ui/config_edit.py` provides `make_console_confirm()` and
  `render_apply_summary()` for the terminal-side rendering.
- watch persists `applied_edits`, `rejected_edits`, and the backup
  path into the active `.mlcompass/advice.log` entry alongside the
  existing findings + diagnosis fields.
- 22 new tests (16 unit + 6 CLI integration). Full suite now at
  261 passing.


## [0.2.0] — 2026-05-29

Training-time tooling: three new modes (`audit`, `watch`, `compare`)
plus an opt-in LLM interpretation layer for each. Full pipeline is now
`init → advise → audit / watch / compare → (evaluate / deploy planned)`.

### Added (Faz 2a — audit mode)
- `mlcompass audit <script.py>` — pure-AST static analyzer for Python
  training scripts. No code is executed.
- Eight rules covering the most common ML pitfalls:
  - `seed` — error if no `torch.manual_seed`/`np.random.seed`/etc. set
  - `val_split` — warns when no validation split is detected, or split
    is implausibly small (<5%)
  - `optimizer` — errors on Adam-family + `momentum=` kwarg, infos SGD
    without momentum, warns on implausible learning rates
  - `loss_stability` — warns on `torch.log(x)` / `np.log(x)` without
    clamp/eps in the same expression
  - `dataloader` — warns when `torch.utils.data.DataLoader(...)` omits
    the `shuffle=` flag
  - `grad_clipping` — warns when the model uses RNN/Transformer
    modules but never calls `clip_grad_norm_`/`clip_grad_value_`
  - `eval_mode` — warns when a script calls `model.train()` but never
    `.eval()`
  - `batch_size` — info when an explicit `batch_size=` is implausibly
    small (<4) or huge (>4096)
- `--skip <rule>` flag (repeatable) to disable individual rules
- Rich terminal UI with severity-coloured findings table, summary
  counts, and suggested-fix footer
- Audit runs are persisted to the active `.mlcompass/` project as a
  decision entry plus a JSON line in `advice.log`
- 40 new tests (31 unit + 9 CLI integration) — full suite at 102 passing

### Added (Faz 2c — compare mode)
- `mlcompass compare <run-a> <run-b>` — diff two training runs.
  Accepts run IDs (resolved against the active `.mlcompass/runs/`) or
  direct directory paths.
- Run record format defined in `tools/runs.py`:
  - `config.yaml` with `name`, `created`, and a `config` mapping
  - `metrics.json` (`{"metrics": [...]}` or a bare list)
  - Optional `notes.md`
- Deterministic comparison surfaces:
  - Side-by-side header panel with each run's name, ID, and epoch count
  - Final-epoch metric table with deltas and per-metric winner column
  - Config-diff table with the keys that changed (including keys only
    present on one side)
  - Overall verdict (`a_better` / `b_better` / `mixed` / `inconclusive`)
    using lower-is-better / higher-is-better heuristics over metric names
- Compare runs are persisted to the active project as a decision entry
  plus a JSON line in `advice.log`
- 25 new tests (17 unit + 8 CLI integration). Full suite at 127 passing.

### Added (Faz 2b — watch mode)
- `mlcompass watch <log_file>` — monitor a plain-text training log for
  the four most common training-time pathologies.
- Lenient log parser (`tools/logs.py`) accepts `key=value`, `key: value`,
  and `key  value` pairs across the dominant print-style and Keras-style
  formats. Handles scientific notation, negative numbers, NaN, and Inf.
  Multi-line "Epoch N" entries are merged into a single snapshot.
- Four pure-function detectors in `tools/anomaly.py`:
  - `nan` — error if any loss-like metric in the latest snapshot is
    NaN or ±Inf
  - `divergence` — error when train loss jumps ≥10× between
    consecutive snapshots
  - `plateau` — warning when the primary loss (val_loss preferred,
    train_loss fallback) is flat across the last 5 snapshots
  - `overfitting` — warning when train loss is falling, val loss is
    rising, and the absolute train/val gap exceeds 0.05
- `--follow / -f` flag tails the log file and surfaces only newly-detected
  findings as fresh epochs arrive; `--poll-interval` is configurable
- Rich rendering (`ui/watch.py`):
  - Overview panel (log path, snapshot count, last epoch, per-severity
    finding counts)
  - Recent-metrics table that adapts its columns to whichever metrics
    the last snapshots actually carried
  - Findings table with severity colouring and top-3 suggested-fix footer
- Watch runs are persisted to the active `.mlcompass/` project as a
  decision entry plus a JSON line in `advice.log`
- 48 new tests (20 log parser + 19 anomaly detector + 9 CLI integration).
  Full suite now at 175 passing.

### Added (Faz 2.1 — optional LLM layers)
- `--llm` opt-in flag on `audit`, `watch`, and `compare`. When set
  (and `ANTHROPIC_API_KEY` is present) Claude runs on top of the
  deterministic output and adds interpretation.
- `agents/audit.py` — **prioritizer**: ranks findings by blast radius
  and writes a one-paragraph synthesis.
- `agents/watch.py` — **diagnostician**: for each anomaly, hypothesises
  the root cause and proposes a concrete next action with a confidence
  tag ("high" / "medium" / "low").
- `agents/compare.py` — **hypothesizer**: explains *why* the winning
  run won, identifies the key config factors driving the outcome, and
  proposes the next experiment.
- `agents/_common.py` — shared lenient JSON parser that handles
  optional markdown fences, validates the response is a dict, and
  enforces required top-level keys.
- UI extensions (`render_audit_priorities`, `render_watch_diagnosis`,
  `render_compare_hypothesis`) render each LLM output as a rich
  table + panel.
- Each LLM result is written into `.mlcompass/advice.log` alongside
  the deterministic output, so the project history captures both.
- Graceful degradation: missing API key, empty input (e.g. no
  findings for audit / watch to prioritize), and malformed agent
  responses all print a clear, non-fatal message rather than
  exiting non-zero.
- 33 new tests (21 unit + 12 CLI integration). Full suite now at
  208 passing.

### Planned for v0.3 (Faz 3)
- `mlcompass evaluate <results>` — post-training analysis
- Threshold optimization, confusion-matrix interpretation,
  hard-example surfacing

### Planned for v0.4 (Faz 4)
- `mlcompass deploy --target <X>` — deployment readiness check
- Inference latency estimation, dependency consistency check,
  ONNX / TorchScript conversion advice

## [0.1.0] — 2026-05-29

First public release on PyPI.

### Added
- `mlcompass init <name>` — initialize a project context (`.mlcompass/`)
  with metadata, decision log, dataset registry, run history, and cache
- `mlcompass advise <data> [--target col] [--sample-rows N] [--no-llm]
  [--model NAME]` — analyse a dataset and produce model + feature
  engineering + pitfall recommendations
- Project context infrastructure (`ProjectContext`):
  - `init()`, `load()` (walks up like git's repo discovery)
  - `read_context()`, `write_context()`, `append_decision()`
  - `register_dataset()` with mtime-based fingerprinting
- Dataset analyzer (`tools.dataset.analyze_dataset`):
  - CSV / Parquet / Excel / JSON Lines / JSON loading
  - Per-column classification: numeric, categorical, datetime,
    boolean, text
  - Numeric stats (mean/std/quartiles/min/max) + IQR and Z-score
    outlier counts
  - Categorical cardinality + top-5 values
  - Datetime min/max ranges
  - Target detection (cascading: explicit → high → medium → low
    fallback → none)
  - Task inference (regression / binary / multiclass / unknown)
  - Class balance and warnings (missing data, high cardinality,
    class imbalance)
- Advisor agent (`agents.advise.get_recommendation`):
  - Senior-data-scientist persona, JSON-only output contract
  - Tolerant response parser (handles markdown fences, validates
    shape, raises `AdvisorParseError` on bad responses)
- Rich terminal UI for both analysis and recommendation
- Three deterministic example datasets (titanic, house prices,
  customer churn) with a documented generator script
- 62 passing tests across unit + integration layers

### Architecture
- Single CLI binary using Click
- agentlite-py as the agent backbone
- Module layout: `cli.py`, `context.py`, `agents/`, `tools/`, `ui/`
- UTF-8 stdio reconfiguration for Windows non-UTF-8 codepages

### Known limitations
- Binary integer targets read from CSV are typed as numeric, not boolean
- Datetime columns saved as ISO strings in CSV are read as text;
  use Parquet or specify `parse_dates` if datetime semantics matter
- Multi-language project support not yet planned
- No hosted version — local-only at v0.x

### Note on naming
mlcompass was prototyped under the working name `ml-copilot`. PyPI's
"too similar to existing project" guard blocked that name on the final
upload (Microsoft maintains the `mlcopilot` package as a different
Jupyter-focused tool), so the project was renamed before its first
release. No `ml-copilot` package was ever published to production PyPI.
