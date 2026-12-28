# Visual ML Studio v0.15.0

Built from private main 9383d3e. The v0.14.0 Git bundle remains available for rollback.

75 unittest cases passed, including exactly 10,000 rows, 250,000 cells and 4 MiB together. Changing only holdout categories and missing values left the tested training fold scores unchanged.

All five Chromium scripts passed through run.py on Linux. Synthetic subscription data included 103 churn events in 1,200 rows. At 1440, 820 and 390 px the exported CSV retained 9,565 predictions and 435 excluded rows in order. Checked schema failures, ID review, drift, unseen categories, recommendation, missing values, project restore, thresholds, delivery regression and clustering.

Three loopback runs of tests/measure_batch.py with logistic regression gave these median HTTP times. Install psutil and httpx for this optional test and set VML_PID and VML_PORT to the local server process and port.

| Records | Columns | CSV bytes | Median seconds |
|---:|---:|---:|---:|
|500|6|12525|0.062|
|10000|6|250796|0.958|
|10000|25|3906171|1.912|

Highest sampled server RSS was 193.6 MiB. Largest within-request increase was 26.2 MiB. Sampling every 5 ms can miss peaks. Browser memory was excluded. These are local measurements for one model. Physical devices, native Safari, Firefox and Windows were not tested for this release.

# v0.14.0 — Fixed stages

Tested tracked source in a clean directory, served on loopback by `python run.py`. Used generated CSVs and the bundled examples. No private datasets, external model calls or deployment.

## Regression checks

- **Pass** — 71 Python unittest cases. Coverage includes chronological boundaries, group separation, identical training folds, training-only transformations, holdout independence, matching upload bytes, notebook replay and recommendation edge cases. All static JavaScript files passed Node syntax checks.
- **Pass** — Chromium 156.0.8078.79 on Linux. Import and recommendation walkthroughs at 1440 and 390 px covered empty startup, explicit examples, replacement, cancellation, bad and repeated CSVs, project verification, training, recommendation export and Apply followed by a separate run.
- **Pass** — Stage walkthrough at 1440 × 900, 820 × 900 and 390 × 844. Checked missing-target recovery, data review, keyboard and touch controls, optional steps, settings retention, rule order, preview, draft protection, Apply and Cancel, split counts, class weights, training, batch scoring, report, notebook and Markdown downloads, Help and resetting settings.
- **Pass** — Regression with Ridge and a grouped holdout, chronological preview, recent-cohort stability, K-means with Split skipped, and switching back to the saved group split. A project exported with the v0.13.9 Project test fixture at d475a4c restored with the original synthetic CSV. Verified its logistic model and target, applied a threshold and ran classification.

## Interface review

Applied the relevant layout, accessibility and mobile checks from the [anti-slop reference](https://github.com/miqdadbadjuber/anti-slop). The source was read as Markdown only. The product direction is in DESIGN.md.

- **Fail, then pass** — The phone example selector clipped its label. Shortened it to “Examples” and checked the rendered control. Repeated cleaning headings were removed. Controls now show the count once and explain rule order below.
- **Fail, then pass** — Preparation checkbox hit areas were 19 px. The associated labels measured 44 × 44 CSS px on the phone. Wide tables initially lacked a scroll cue. They now show one only on overflow and can receive keyboard focus.
- **Pass** — Chromium and Playwright WebKit 26.5 visited all stages with keyboard input at widths 1440, 820, 390 and 320. No horizontal page, stage navigation or main pane overflow in these checks. At 390 px both engines identified three horizontally scrollable tables on Iris. Both completed an Iris run.
- **Pass** — Reviewed actual desktop, tablet and phone captures. The existing root palette and font declarations match v0.13.9. No new CSS hex colors. Selected contrast checks on white measured 16.83:1 for main text, 5.57:1 for active blue, 4.70:1 for the focus ring and 3.79:1 for the field border. These are spot checks.

Physical phones, macOS Safari, hardware keyboards and screen readers were not tested. Browser emulation cannot confirm native keyboard behavior. Firefox and the Windows launcher were not exercised for this release. No claim of full accessibility conformance.

# v0.13.9 — Dragging workflow tiles

Linux Chromium against the FastAPI entry point (`python run.py`). The new walkthrough uses 120 synthetic CSV rows. In 0.13.8 at 1440 × 900 the split, model and evaluation tiles started at y=883, 1038 and 943. Dropping another split on the starter pipeline selected the existing card. Moving Evaluate before ML model succeeded until Run rejected the order.

In 0.13.9 all three library tiles were fully in view at 1440 × 900. Playwright moved the mouse, held the button down, crossed the canvas and released it. No synthetic drop event or application handler call was used for step dragging.

- Added Split to the cleared canvas, Model to the final connector and Evaluate to the right half of Model. The resulting pipeline trained successfully.
- Rejected a drop before Dataset, invalid positions for each of the three steps, duplicate steps and a move across Cleaning. A rejected drop kept live results. A valid edit cleared them.
- Reordered Scale and Encode, reversed the move with the keyboard, kept a cleaning draft across a reorder and canceled with Escape. Checked edge scrolling at 960 × 520.
- Built the three-step chain using Enter and the 390 × 844 touch picker. Screenshots show the insertion indicator and application feedback. Native pointer artwork may be omitted by screenshot capture.

71 backend tests passed. Existing import and Lab scripts passed at 1440 and 390 px. The node script passed at 1440, 820 and 390 px. Prior regression fixtures include bundled samples. No physical mobile device, native touch dragging, macOS, Safari, Windows or screen reader testing.

# v0.13.8 — Node editing walkthrough

71 backend tests passed on Linux with Python 3.12. Chromium ran against the FastAPI entry point (`python run.py`). Inputs were synthetic or bundled samples. The import and Lab checks passed at 1440 × 900 and 390 × 844. The node walkthrough passed at those sizes and 820 × 900, with touch emulation for tablet and phone. No physical touch device, native macOS, Windows, Safari or screen reader testing.

## Repeat the v0.13.7 review

Run the three browser scripts described in README. Use a separate server per concurrent script or run them sequentially. An overlapping run on a shared server hit the expected training lock (HTTP 409). The isolated scoring test passed.

Use the 120-row visits fixture in tests/browser_nodes.py. Count one action per click, tap or completed selection. Exclude file import, the deliberate missing-target error, scrolling, downloads and follow-up checks. This is a scripted comparison, not a timing study.

| Task | 0.13.7 desktop / phone | 0.13.8 desktop / phone |
|---|---|---|
| Dataset → renewed → View dataset → Workflow | 4 / 4 | 4 / 4 |
| Add Select features → exclude noise → Feature Review → Back | 4 / 4 | 4 / 5 |
| Add Data Cleaning → preview default trim → apply | 4 / 4 | 3 / 4 |
| Choose ML model → Logistic Regression | 2 / 2 | 2 / 2 |
| Train / test split → Preview split → Back | 3 / 3 | 3 / 3 |
| Dataset → ML model → Run pipeline | 3 / 3 | 3 / 3 |
| Total with all detailed views | 20 / 20 | 19 / 21 |

The phone picker adds one tap per new node and frees space for the canvas. If only the split counts are needed, the Inspector now shows 96 training and 24 held-out rows directly. Skipping the optional preview and return gives 17 desktop or 19 phone actions. The full walkthrough still exercises that preview.

In 0.13.7, Dataset at 820 px left settings below the screen. At 390 px, selecting Dataset moved the page 1,818 px and Run ended up 1,834 px above the viewport after switching to ML model. In 0.13.8 the target and algorithm were visible after selection. The page stayed at scrollY 0 with Run visible at the workflow checkpoints. Individual panes still scroll. Feature Review returned to the selected card and preserved the canvas offset.

Additional checks cover 540, 550, 760, 761, 850 and 851 px, keyboard focus, drag insertion, picker search, cleaning drafts across navigation, preview invalidation, Cancel, Apply, stale result removal, Feature Review confirmation, source replacement, project restore, Lab recommendation and JSON, batch CSV scoring, notebook, Markdown and HTML report downloads.

# v0.13.7 — Experiment Lab recommendation

71 unit and integration tests passed on Linux with Python 3.12. Synthetic checks covered six ranking metrics, all 14 supervised algorithms, missing inputs, tied and single candidates, partial and complete failure, unavailable metadata and both sides of the alternative thresholds. Changing only held-out feature values left fold scores and selection unchanged in the test fixture.

Both browser scripts passed against run.py in Chromium at 1440 × 900 and 390 × 844. Checked metric guidance, keyboard focus, classification and regression, JSON rationale, clearing stale results, Apply with no automatic run, explicit holdout evaluation and the v0.13.6 import flow. Used synthetic CSVs and built-in samples. No physical phone, Windows or screen reader testing.

# v0.13.6 — CSV import and replacement

65 tests passed on Linux, Python 3.12, synthetic CSVs and built-in samples. The browser check runs against the FastAPI server started with run.py. Chromium at 1440 × 900 and 390 × 844 covered blank startup and reload, keyboard focus, file selection, simulated file drops, canceled replacement, malformed CSVs before and after training, report access, explicit project restore, repeat selection, Start over and all three samples. No physical phone or Windows tests.

# v0.13.5 — Synthetic QA

Run python -m unittest discover -s tests. test_measurements exercises 200-row time splits, 20 spaced, padded, missing-token or clean zeros per fixture, preview/fit gates, explicit correction, removal counts, exclusions, row vs batch probabilities and self-monitoring. Legacy cleaner test now declares bad as a missing token. Regression notebook and project checks include trim before conversion. A project saved by 0.13.4 reopened on matching CSV and reran. Chromium run.py 1440/390 verified 15 spaced measurements flagged, Apply disabled, then trim, convert, train and export. Self-replay checks consistency only. No Windows, production data or physical phone validation.

# v0.13.4 — Synthetic regression checks

Run python -m unittest discover -s tests. test_scalar pairs four spellings of the final value with four rule sequences and compares row IDs, temporal folds, features, fitted inputs, metrics and probabilities. With the exclusion both 9 and 9.0 retain 90 rows (72/18). The 200-row self-replay has zero unseen x and 1.0 accuracy on both scopes, a consistency test only. Regression notebook execution and project rerun cover the filtered chain. Chromium run.py at 1440 and 390 tested upload, ambiguity error, number then text preview, apply, fit and three exports. Windows and production data untested.

# v0.13.3 — Targeted checks

Synthetic only. Run python -B -m unittest discover -s tests from the extracted package (httpx for TestClient). 57 tests, including tests/test_isolation.py. Before patch, temporal SVR with cold populated only on day 100 returned CV MAE 0.171223 vs 0.194663 for 1 vs A. Both now stop before fitting. Explicit exclusion yielded 0.171223 for both. Fold probes cover time and group evaluation and comparison plus expanding threshold folds. The rejection tests trap unexpected fit calls. Positive controls use real estimators.

Three paths × eight inputs × three source configurations check HTTP acceptance with a real linear model. Decimal and exponent values and blank cells accepted. Underscores, padding, space variants and underflow rejected. Existing tests cover exact tokens, project reload, notebook execution and aggregate exports. Chromium loopback smoke at 1440 and 390 covers CSV, type confirmation, training and downloads. Windows execution, physical mobile, real business datasets and a full legacy migration matrix remain unverified.

# v0.13.2 — CSV contract and evaluation isolation

Synthetic Linux checks with Python 3.12, pandas 2.2.3 and scikit-learn 1.8.0. Run python -B -m unittest discover -s tests with httpx installed for FastAPI TestClient. 54 tests (48 prior and 6 in test_schema_contract.py). No external service required.

- Replayed the audit on v0.13.1 and this candidate. 100 daily rows starting 2024-01-01, x and y both i modulo 10, chronological 80/20 split, Encode + linear regression. Changing only final x from 9 to 9.0 previously changed 1 numeric input to 10 encoded columns and MAE from 3.77e-16 to 0.225. The candidate blocks the ambiguous file before fit. With explicit number, both fits use one numeric feature and MAE 3.77e-16. Explicit text keeps the same ten training categories across files. Then 9.0 really is unseen so the second score can differ. Tests also compare training frames and development CV with scaling.
- Paired binary classification with time and group splits. Unconfirmed mixed formats stop threshold and comparison. After confirmation the two files give identical OOF threshold outputs, with matching Lab and evaluation split summaries. Prior tests check fold-specific preprocessing, date order, disjoint groups, stale sessions and protected targets.
- For each NA and NULL, 200 reference rows with one token every tenth row. Labeled monitoring works both with and without tokens (180 vs 200 nonmissing). Batch scoring agrees with single prediction. Numeric-looking exact token 9.0 is distinct from 9. Verified whitespace codes, a quoted single-column empty field, literal space, 1e-400 rejection and decimal rounding protection.
- Project reopen on matching bytes, mismatch refusal, HTML and aliased Markdown types, executed notebook matching the regression results and refusing altered input. Existing project and threshold notebook tests also run. Original upload bytes remain out of the training frame and report.
- Chromium via run.py on loopback, desktop 1440 and narrow 390 CSS pixels. Upload a 150-row synthetic classifier fixture, inspect EDA, verify byte-identical CSV download, trigger type guard, click Data Cleaning, preview and apply To number, train with NA as a class, download HTML, Markdown and notebook. No document-width overflow at the checked sizes.
- This is a conservative validation gate. Full-file inspection still informs whether to request clarification, raw data profiling and eligibility checks. No automatic semantic inference guarantee. Older CSV project manifests require explicit reconstruction. No production data, Windows launcher execution, physical device test or fresh online dependency installation.

# v0.13.1 audit follow-up

48 tests passed on Linux. Reproduced 100 of 150 rows on v0.13.0, then 150 of 150 (120 training, 30 holdout) with East, NA and West. Tests include padded codes, four delimiters, multiline quoting, invalid records, explicit missing tokens, target guard, unlabeled monitoring, notebook and split regressions. Chromium through run.py at 1440 and 390 CSS pixels uploaded the synthetic CSV, checked Data explorer, downloaded byte-identical source, ran the classifier and downloaded HTML, Markdown and notebook. No real business data, Windows or physical touch verification. Numeric inference remains column-based. Review schema before comparing cohorts.

# v0.13.0

45 tests passed including aggregate export privacy and stale checks. Chromium at 1440 and 390 CSS pixels downloaded the review for a synthetic 500-row binary CSV with recent stability data. Physical devices and Windows were not tested.

# v0.12.0

43 backend tests passed. Chromium at 1440 and 390 CSS px opened all six main tab guides, algorithm and ranking help by keyboard and stability help by click. Checked Escape, topic selection and page width. No physical device, screen reader or exhaustive per-topic review.

# v0.11.0

43 tests passed. Chromium compared synthetic shifted CSVs with and without labels. API tests cover KS parity, schema, unknown labels, small samples, reversed signal, regression, threshold and no fit. No real production data or physical devices tested.

# Visual ML Studio v0.10.2 · Usability checkpoint

Fresh extraction of v0.10.1. Chromium showed missing inspector label associations, focus moving to BODY on a setting change and no current-page indicator for assistive technology. At 390 × 844 the inspector began 1,593 pixels below the viewport origin. Report headings and percentages broke across lines.

Retested the corrected local run.py app with the Iris sample. At 1440 and 1024 × 844 used Tab, Enter, arrows and Escape without pointer interaction. At 390 × 844 used click and select fallback. Added Select Features, moved it before EDA, triggered the expected order error, checked focus on the message, corrected placement, added Balance Classes, selected Balanced, ran the pipeline, opened the report, downloaded HTML and closed the dialog. Verified canvas Enter on desktop. No page-width overflow in these results. Wide report tables scroll internally. Core contrast spot checks include white on #0066cc (5.6:1) and white active navigation on black with underline. No certification or comprehensive accessibility audit.

39/39 backend regression tests passed and static/app.js passed node --check. Physical touch, screen readers, Windows and other browsers remain untested. Next step is a real device check using README. Keep v0.10.1 and its project files for rollback. No changes to training behavior.

# Visual ML Studio v0.10.1 · Integrated release candidate review

Package **Visual-ML-Studio-v0.10.1.zip**. Local evaluation candidate for Windows. No publishing, cloud inference or repository changes. The earlier Visual-ML-Studio-v0.10.0.zip remains separate. Extract into a new directory. For rollback, use the previous folder and its original project files. v0.10.1 accepts v0.8.0, v0.9.0 and v0.10.0 projects subject to the dataset match. Older builds reject newer projects.

## Findings and fixes

- v0.10.0 parsed a one-column file headed visits as three columns and four missing cells. For a two-column header followed by three values, pandas silently treated the first value as an index. Duplicate headers were silently renamed. The app and generated notebook now share one UTF-8 reader that restricts delimiter detection to comma, tab, semicolon and pipe, checks header uniqueness and record width, and preserves quoted line breaks and empty fields. Use ordinary CSV headers on one line. Verify inferred types and identifier formatting in Data Explorer. Ambiguous separators and automatic type inference still merit manual review.
- Windows script inspection showed it opened port 8765 before launching the backend, regardless of VML_PORT. The launcher now requests browser opening only after Uvicorn starts on the configured port. Windows execution remains pending.
- No model, scoring rule or UI redesign changes. The training comparison, threshold, feature review and prediction tests passed without changes to their algorithms.

## Evidence

Linux cloud. Clean extraction of the prior ZIP, 36/36 baseline. Updated build passed **39/39** with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -v. New cases cover CSV shape and rejection, occupied training lock and expiry of both prior model and report handles. All frontend scripts passed node --check. FastAPI TestClient emitted a Starlette dependency deprecation warning. Tests need httpx in addition to runtime requirements.

- Chromium via python run.py on loopback. Uploaded 600 synthetic customer observations with 6 columns, 47 missing values, categories, numeric fields, repeated IDs and dates. Added cleaning via Enter, previewed and applied trim, reviewed training features and confirmed three inputs with ID and date excluded. Previewed random, grouped (zero shared IDs) and chronological splits. Final split chronological, 480 train and 120 holdout. Dragged Balance Classes, selected Balanced and compared logistic, forest and tree by 3-fold training macro recall. Applied the forest, selected Left at 0.50 in Threshold Lab and ran evaluation. One observed click-to-result time was 0.35 s for comparison and 0.83 s for evaluation. These are individual local measurements, not performance commitments.
- Synthetic holdout accuracy 81.67% versus 87.5% majority baseline. The deliberately synthetic inputs do not establish business value. Validation and holdout are separate. Do not tune on these holdout scores.
- Changed a scenario field, scored four batch rows and downloaded CSV. Saved project, reloaded app and CSV, restored and reproduced all metrics. Exported report and notebook. Executed notebook cells against the source with only the path changed and matched accuracy. Editing CV disabled old report and invalidated prediction access. Tests cover HTML-like headers, raw value exclusion, bad imports, split boundaries and preprocessing per fold. Manual probes rejected 5 rows, 600 categorical levels and one minority observation.
- Browser smoke runs for Diabetes Ridge (RMSE 53.78) and Iris K-means (3 clusters). Two immediate Run clicks issued one training request per smoke case. No external HTTP(S) requests or page errors in the scripted flow. Checked workflow widths 1440, 1024 and 390 CSS pixels with no page-width overflow. Phone layout stacks panels and uses internal scrolling. Full narrow-screen task and screen reader testing remain pending.
- Observed Python 3.12.14, FastAPI 0.141.1, Uvicorn 0.52.1, python-multipart 0.0.32, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and threadpoolctl 3.6.0. Existing Linux dependencies, no clean Windows installation. Versions in requirements.txt are ranges.

## Windows handoff

1. Install Python 3.12 with the Windows launcher and extract the ZIP. In visual-ml-studio run start-windows.bat. Dependency installation needs internet. Keep the console open. If automatic opening fails, use the localhost URL in the console. Follow README for manual setup. Stop with Ctrl+C.
2. Run Iris. Verify confusion matrix, per-class support and report download. Open the HTML and print to PDF. Save a project and reopen it against the same sample, then rerun.
3. Try a de-identified CSV. Check parsed headers, missing cells, target and time or customer boundaries. Inspect false alerts, recall and precision before relying on a threshold. Test keyboard navigation and batch output. Review labels and aggregates before sharing.
4. Prioritize a real Windows install and offline restart, then a small representative business dataset and keyboard-only workflow. No physical PC, printer or phone was accessed.

Limits include 25 MiB uploads, 100,000 source rows, 200 columns, 500 categorical levels and four in-memory datasets. Comparison and threshold labs cap at 5,000 rows and 250,000 cells. Batch prediction caps at 500 rows and 500 KiB. Only the latest successful run on the server retains report and scoring access. Avoid multiple active tabs. Keep source data and project files separately. No combined group-and-time validation, calibration guarantee or model persistence.

# Validation — v0.10.0

36/36 passed on Linux with python -B -m unittest discover -s tests. New API test covers logistic, ridge and K-means reports, escaped HTML-like CSV header, private values and filter omission, CV separation, stale rejection and export with training disabled. Node syntax check passed.

Chromium 1440×900 through run.py. Synthetic retention CSV, balanced logistic, positive Left, 0.50 threshold. Verified preview, download and disabled export after CV edit. Direct file navigation blocked by browser policy. Rendered downloaded HTML verbatim in a blank Chromium page and printed two A4 pages via browser automation. No native print dialog, physical device, Windows or Windows verification.

# Validation — v0.9.0

Linux cloud, 35/35 passed with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -v. All JS passed node --check. New tests traced logistic fit labels and indices for random, time and grouped validation, threshold folds and final fitting. Checked equal weighted totals, None parity, unsupported estimators, candidate restrictions, average precision, API predictions and stale guard, saved threshold and notebook replay. Other supported classifiers had constructor checks, not an exhaustive device or estimator matrix.

Chromium through run.py at 1440×900. Uploaded a synthetic 500-row retention CSV, dragged the node, selected Balanced, ran macro recall comparison, applied Left as positive at 0.50, ran logistic regression, saved, reloaded the CSV, restored and reproduced metrics. Training had 39 Left and 361 Stayed. Same split fixed-cutoff illustration on 100 holdout rows with 10 positives:

| Method | TP | FP | Recall | Precision | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 4 | 3 | 40% | 57.1% | 68.3% |
| Balanced | 9 | 21 | 90% | 30% | 83.3% |

This illustrates a tradeoff, not evidence to tune on holdout. No real business dataset, human acceptance, Windows or physical mobile testing.

# Validation — v0.8.0

Linux cloud, Python 3.12. All 32 tests passed with python -B -m unittest discover -s tests -v and single-threaded BLAS/OpenMP. All static JS files passed node --check. Three new tests cover API round-trip with cleaning, selection, threshold and fresh dataset handle, stale model and policy rejection, exact exported notebook reproduction, changed values/schema/order, malformed, oversized and unsupported files.

Chromium through run.py at localhost. Compared Iris models by macro recall, applied winner, ran, downloaded a .vml file and closed the page. In a new browser context restored it against fresh Iris. Archived history was visible without a live model. Ranking option persisted and rerun metrics matched exactly. Cleared history and verified Wine mismatch rejection. Captured desktop at 1440×900 and inspected sizing at 1024 and 390 CSS pixels. Narrow screens use horizontal scrolling within the table and navigation. No physical phone, Windows, other browsers, or cross-version environment testing.

# Validation — v0.7.0

Linux cloud, 29/29 unittest cases passed (python -m unittest discover -s tests). Five added tests check disjoint boundaries, fitted preprocessing indices for each candidate, train-only review and threshold sensitivity to held-out feature changes, calendar opt-in, invalid keys and class coverage, regression preview parity, prediction schema and exact API vs exported notebook results for both strategies. Executed notebook code cells with local CSV path redirected. All frontend scripts passed node --check.

Chromium via VML_PORT=8789 python run.py. Used 600 shuffled synthetic transactions over 100 UTC days with 40 customers. Selected amount only, then previewed both strategies, compared models, applied a binary threshold, ran evaluation and loaded Predict. Temporal holdout: train through March 21, test March 22–April 10, 2025. With three expanding folds 360/480 rows validated. Threshold Lab used five folds with 396/480 covered and 84 warm-up rows. Grouped holdout: 32 training customers, 8 test customers, zero overlap. All 480 training rows covered by grouped validation.

Screenshots at 1440×900. Checked body width at 1024 and 390 pixels. No Windows, physical touch, production dataset, maximum-load or Jupyter UI test. Separate strategies do not guarantee both chronological and customer separation simultaneously.

# Validation — v0.6.0

Linux cloud. 24/24 tests passed with python -m unittest discover -s tests -v. Five new cases cover model reuse with Pipeline.fit blocked during scoring, held-out batch alert parity, training-only probe inputs, calendar derivation, cleaning filters, feature selection, missing and unknown categories, schema errors, stale handles, regression, multiclass and clustering rejection. Existing notebook code-cell parity tests passed.

Real Chromium, VML_PORT=8787 python run.py. Uploaded an 800-row synthetic retention dataset. Logistic regression, Churn positive at 0.25. Changed visits to 9 on source record 1. P(Churn) changed from 0.7% to 35.5% and Stay became Churn. Verified reset, CSV preview and download for three records (Stay, Churn, Stay), invalidation after editing Evaluate and separate Diabetes regression scoring (166.1 to 182.8). These are model outputs, not business outcomes. Inspected desktop screenshots at 1440×900. Checked page width at 1024 and 390 pixels.

Not tested on Windows, touch hardware or other browsers. No maximum-load benchmark, real-world calibration study or Jupyter UI test.

# Validation — v0.5.0

19/19 tests passed on Linux (python -m unittest discover -s tests -v). Four added tests cover cutoff equality, undefined metrics, cost math, both polarities, PR curve consistency, class imbalance, unsupported tasks and missing probability support, stale settings and notebook parity. Traced fold preprocessing indices: each training row appeared in four of five fits. Changing only held-out feature values did not change validation. Executed exported code cells with path redirection for both positive classes, matching the complete API result.

Chromium via VML_PORT=8785 python run.py. Iris displayed the binary-only message. Uploaded synthetic retention CSV (800 rows), chose logistic regression and Churn (first label), switched classes, tested invalid negative weights and applied 0.25 with FP weight 1 and FN weight 5. Validation: 640 OOF predictions, 244 alerts, 136 TP, 108 FP, 35 FN, 361 TN, cost 283. Separate holdout: 160 rows, 64 alerts, 33 TP, 31 FP, 10 FN, 86 TN, cost 81. Downloaded notebook and confirmed CV settings edit cleared the policy. No performance claim on real customer data.

Reviewed 1440×900 screenshots and measured page width at 1024 and 390 pixels. Physical devices, Windows, Jupyter GUI, calibration and large datasets were not tested.

# Validation — v0.4.0

Linux cloud. 15/15 passed via python -m unittest discover -s tests -v. Includes all 11 earlier tests. Four additional cases cover CSV immutability and preview counts, typed filters and invalid conversions, target and order guards, date collision, shared fold fit indices, derived Feature Review and selected features. Executed exported notebook code cells against the downloaded dataset CSV with only its path redirected. The complete returned result matched the API.

Chromium with VML_PORT=8775 python run.py. Uploaded a synthetic 120-row members CSV. Dragged the node after EDA. Applied number conversion, trim, calendar extraction and visits ≥12. Verified preview invalidation, dismissal without changes, confirmation, derived selection, Feature Review, three-fold Lab comparison, Apply, Run and notebook download. 20 failed conversions before filtering, 12 rows removed and 18 missing cells left. Review and Lab used 86 training rows. Evaluation used 22 held-out rows. These are interface tests, not predictive benchmarks.

Reviewed desktop 1440×900 and compact 390×800 renders. Checked page width at 1024×800 and 390×800. No physical mobile, Windows, Jupyter kernel, maximum-size file or touch drag tests. Use click insertion on touch devices.

# Validation — v0.3.0

11/11 unittest tests passed on Linux including existing API, notebook, estimator and CV checks. Added training-only flag isolation, target exclusion, binary labels, support and ranking checks.

Chromium, local Uvicorn app:app on port 8766. Captured at 1440×900. At 1024×720 verified navigation and no page-width overflow on all four tabs. Iris macro recall comparison, Apply, holdout evaluation, feature removal and reselection, drag/drop and click insertion passed. A generated 350-row churn CSV exercised ID, duplicate, constant and missingness flags on 280 training rows. Confirmed three exclusions and evaluated 70 holdout rows. Yes support 24, precision 0.5313, recall 0.7083. Synthetic demonstration only.

Windows, other browsers, screen readers, large-file performance and Jupyter execution unverified. No public deployment.

# Validation — v0.2.0

Linux cloud, python run.py, Chromium 1440×900, real FastAPI and sklearn. No fixture backend.

- python -m unittest discover -s tests -v passed 9/9 including all five original tests. New tests track preprocessing fit indices across four configurations and three folds, exclude holdout indices, exercise mixed missing data, regression ordering, invalid settings, small and rare classes, and shared lock rejection.
- Iris starter, seed 42, three folds, first three algorithms with two presets each. Logistic regression C=1 ranked first in a tie, mean accuracy 95.83%. Exported JSON, applied first candidate, ran separately and observed 93.33% on 30 held-out rows. Downloaded notebook parsed as nbformat 4. Did not execute it in Jupyter.
- Diabetes starter, 353 training and 89 reserved. Ridge alpha=1 ranked first among three single presets by CV RMSE (55.74). No regression holdout score used.
- Browser uploaded a generated 40-row CSV, compared classifiers, opened Data explorer and dragged Remove duplicates after EDA.
- Windows, other browsers, large-data runtime and a full timeout were not tested.

# Validation — v0.1.0

Cloud, Python 3.12, fastapi 0.141.1, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0.

Executed `python -m unittest discover -s tests -v`: **5 test groups passed**, including:
- all 17 estimator families trained on actual sklearn datasets;
- EDA missing rows and duplicate counts;
- real multipart CSV upload with numerical and categorical missing values;
- logistic binary test, ROC AUC and training-partition CV;
- notebook generated and all code cells executed against the same CSV; metrics matched;
- invalid target / order / missing input rejection, HTTP routes/static asset delivery.

`node --check static/app.js`: passed.
`python -m py_compile app.py mlcore.py`: passed.
Example Iris Random Forest + 3-fold CV: holdout accuracy 0.90, CV accuracy 0.9417. Example only; not a prediction of other datasets.

**UI limitation:** attempted Chromium launch (system binary target absent), Playwright browser download (blocked), and cloud browser localhost (connection refused). The actual DOM/layout, drag/reorder, responsive design, export click and full end-user walkthrough are not browser-verified. Run locally on Windows and check the UI before treating this as a stable release.

Manual QA:
1. Open local URL; check sample Iris canvas at 1080p and resized desktop.
2. Drag Remove duplicates ahead of Impute, select model and run. Try invalid node placement and verify readable error.
3. Open Data explorer; select a distribution, scroll table and correlations.
4. Upload a CSV containing numeric and categorical values/nulls. Pick target and run, select appropriate metric tab.
5. Export CSV and notebook; rerun notebook from a separate directory.
6. Try one regression and one clustering model. No user data leaves the local app.
