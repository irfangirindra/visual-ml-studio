## v0.15.0 — Batch scoring and business guidance

- Score up to 10,000 records in bounded chunks. Retain filtered records with explicit status and no score.
- Compare macro precision and recall on training folds. Explain false alerts, misses and feature reliance. Review identifiers and possible leakage before choosing inputs.
- Count categories on fitting rows. Keep holdout-only categories out of model comparison eligibility.
- Add synthetic subscription and shipping walkthroughs and a local benchmark.

## v0.14.0 — Fixed workflow stages

- Move directly between Load, Prepare, Split, Model and Evaluate & Predict. Checklist settings open in place. Dragging is reserved for importing files.
- Preview supervised splits inline. Clustering skips the holdout. The Model stage groups task, target, algorithm, parameters, class weights and Experiment Lab.
- Preserve cleaning drafts across stage changes. Move a rule earlier, preview its effect and apply or cancel. Reset settings without losing the dataset.
- Keep model fitting, training-only preprocessing, project fingerprints and export formats unchanged. Projects from v0.13.9 can reopen with matching data.

## v0.13.9 — Drag workflow steps from the library

- Added grab handles and checkmarks for steps already on the canvas. The library fits the three supervised workflow steps at 1440 × 900.
- Highlight valid gaps, preview the insertion point and scroll near the canvas edge. Reject duplicate and out-of-order drops before changing settings or results.
- Keep keyboard, click and touch alternatives. The Inspector still controls the algorithm.
- Allow v0.13.8 projects with matching CSV bytes.

## v0.13.8 — Edit steps on the canvas

- Keep Run visible while the canvas and Inspector scroll independently. Use a lower Inspector on narrow screens and a searchable Add node dialog.
- Open cleaning rules directly, retain drafts across navigation and require a fresh preview before applying edited rules. Cancel leaves the applied pipeline and its results intact.
- Show actual split counts beside settings. Keep detailed evidence in dedicated views and restore the selected card on return.
- Focus the target for a missing-target error. Escape returns from editing to the selected node. Clear outdated live results on workflow changes.
- Continue validating exact CSV bytes for v0.13.7 projects.

## v0.13.7 — Model recommendation in Experiment Lab

- Choose a ranking metric with a short explanation of the goal. Compare the top two candidates by training CV mean, fold SD, fit time and paired fold results.
- Show exact ties, single candidates and failures explicitly. Offer a linear alternative only within the documented margin of 0.5 percentage points for classification or 1% relative error for regression.
- Include the local, deterministic rationale in the comparison JSON. Exclude detailed exception text from downloads. Apply still changes settings only. Run pipeline separately for the final evaluation.
- Keep exact CSV matching for v0.13.6 projects.

## v0.13.6 — Empty startup and CSV replacement

- Open with no dataset or sample request. Choose a CSV or an example to create the workflow.
- Upload from the welcome screen, header or Dataset inspector. File drops are handled separately from node reordering. Selecting the same file again triggers a fresh import.
- Confirm replacements and Start over. Invalid files leave live results and project history intact. Errors receive focus.
- Use sample metadata to select the Diabetes regression preset. A user file called diabetes.csv now follows the normal CSV path.
- Preserve exact-source checks for uploaded projects from v0.13.2 through v0.13.5.

## v0.13.5 — Consistent measurement validation

Preview, training and scoring share strict numeric rules. Declared nulls are counted separately. Exact-source projects from 0.13.4 reopen subject to validation. Rollback at v0.13.4 (5485d9067bc41369eab91170903d2a33045388df).

## v0.13.4 — Stable numeric text

Use scalar numeric conversion and consistent text formatting in filters, training, replay and notebook. Preserve raw text without numeric consent. Rollback at v0.13.3 ae772558745643d9c30f7995f300c5f710d984e5.

## v0.13.3 — Training coverage and numeric scoring

Stop before fitting when any selected feature is empty in the supervised training partition or a requested training fold. Unify numeric scoring on local prediction, batch and monitoring. Retain exact-byte project compatibility with v0.13.2. Rollback on fix/csv-integrity at 249747f1a981fcf33ab7d9c3dad36bca33a083e9.

# Version history

## v0.13.2 — Explicit input types for ambiguous CSVs

On fix/csv-integrity. Require a type decision before ambiguous inputs reach the estimator. Replay raw-token rules in monitoring and scoring, preserve padded fields and quoted single-column blanks, reject numeric underflow, and pin project and notebook reproduction to the uploaded bytes. See TEST-RESULTS.md for compatibility and test boundaries. Roll back to v0.13.1 at 27c07a25fce9493ee489063262e59dfe24bf2fa3. The v0.14.0 workspace pilot remains separate.

## v0.13.1 — CSV integrity

Branch fix/csv-integrity from v0.13.0. Separate from the v0.14.0 workspace experiment. Preserve literal missing-like codes, distinguish padded IDs and support explicit feature tokens. Account for row exclusions, clarify development CV and distinguish drift flags from relevance.

## v0.13.0 — Export for AI Review

Download a local Markdown summary of the current completed run with aliased fields, evaluation scope, optional stability evidence and review cautions. Stale workflows require a new run.

## v0.12.0 — Contextual guide

Local help for workspace tabs, node inspectors, model families, ranking metrics and stability. No model or scoring changes.

## v0.11.0 — Feature stability

Training drift and optional frozen-model performance and permutation comparisons for recent CSVs.

## v0.10.5 — Portrait workflow spacing

At 540 CSS pixels and below, cards stack with dedicated downward arrow gaps, more section padding and wrapping descriptions. Desktop layout and workflow behavior are unchanged.

## v0.10.4 — System typography

Matched AB Test Calculator text and display stacks, with regular and semibold weights across the editor, controls and business report. No font downloads.

## v0.10.3 — Workflow arrows

Higher-contrast two-pixel stems and solid arrowheads. Row-end arrows bend back toward the next line. White arrows on active drop targets. No changes to workflow logic.

## v0.10.2 — Keyboard and narrow-screen fixes

Linked inspector labels, retained focus through edits, exposed current navigation and focused run errors and results. Narrow report cells preserve numbers. No model changes.

## v0.10.1 — CSV integrity and Windows startup

Shared validated import for Studio and notebooks. Launch the browser after server readiness on the configured port. Added three regression tests.

## v0.10.0 — Business report

Preview and download a printable local HTML summary for the latest matching run, with settings, metrics, warnings and dataset fingerprint.

## v0.9.0 — Balance classes

Added a classification node, per-fit class weights, training distribution preview, binary average precision and weighted run history. Lab, thresholds, predictions, projects and notebooks share the applied training configuration. v0.8 projects remain readable.

## v0.8.0 — Portable projects and run history

Save the ordered pipeline, applied decision policy and Lab preferences. Restore against matching parsed data with explicit confirmation and a fresh prediction session after retraining. Review or clear up to 20 aggregate entries, with separate CV, holdout and in-sample labels.

## v0.7.0 — Structured validation

- Added chronological and grouped holdouts, whole-day expanding folds, group-disjoint validation, split previews and explicit key exclusion.
- Aligned feature review, comparison, evaluation, threshold coverage, notebook and scoring inputs. Preserved seeded random defaults.
- Rollback package: Visual-ML-Studio-v0.6.0.zip.

## v0.6.0 — Predict and What-if

- Added a supervised prediction workspace with source-row editing, scenario reset, per-class probabilities, numeric differences and training-domain one-input comparisons.
- Reuses one in-memory fitted pipeline, respecting raw cleaning rules, selected features, training-only preprocessing and applied thresholds. Added separate CSV scoring with a bounded preview and download.
- Preserved evaluation responses and notebook results. Rollback package is Visual-ML-Studio-v0.5.0.zip.

## v0.5.0 — Business Decision Threshold Lab

- Evaluate now offers binary validation-only probability thresholds, positive class selection, precision–recall curves, candidate comparisons and relative error weights.
- Explicit Apply with workflow invalidation. Held-out predictions, confusion counts, reports, ROC polarity, accuracy importance, optional CV and notebook evaluation respect the policy. Defaults and model comparison remain independent.
- Rollback package: Visual-ML-Studio-v0.4.0.zip.

## v0.4.0 — Data Cleaning Studio

- One draggable pre-split node for typed filters, conversion, text normalization and explicit calendar extraction. Ordered draft, preview and confirmed application.
- Shared cleaning function for Workflow, Feature Review, Experiment Lab and standalone notebook. Select Features supports derived fields. Optional VML_PORT for local coexistence.
- Rollback: use Visual-ML-Studio-v0.3.0.zip.

## v0.3.0 — Visual workflow and business review

- Light workspace with global navigation, dataset actions and accessible focus. CSV uploads clear the sample selector.
- Added training-only Feature Review, confirmed subset selection, class-aware ranking and business Results with signed permutation importance.
- Roll back with Visual-ML-Studio-v0.2.0.zip.

## v0.2.0 — Experiment Lab

- Added supervised comparisons with shared training folds, preset search, fit timing, ranked metrics, JSON export and explicit Apply.
- Reused the existing seeded holdout path and training lock. Workflow retains clustering, drag and drop, EDA and notebook export.
- Rollback is the original Visual-ML-Studio-v0.1.0.zip.

## v0.1.0 — initial local MVP

- Original dark workflow-editor UI: node library, interactive ordered chain, inspector, Data explorer, Results workspace. Drag/drop and click/reorder controls implemented.
- Real Python CSV profile including missingness, duplicates, distributions, correlations, outliers, and live preview.
- 17 scikit-learn estimators; configurable feature selection, deduplication, imputation, encoding, scaling, split, training, metrics, optional CV and permutation importance.
- Notebook export embeds the same executable profiling/training code and selected settings, without private source data. CSV export separate.
- Verified: Python core, API operations, all estimator paths, mixed-column null handling, notebook re-execution, server assets and syntax (see TEST-RESULTS.md).
- Pending: actual browser layout/drag/drop and physical Windows test. Cloud browser launch unavailable (missing binary, denied download/localhost unreachable).
- No LLM, paid API, public deployment, or live editing of user datasets. Input data is local session memory only.
