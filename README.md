# Visual ML Studio · v0.13.9

Build a machine-learning workflow in your browser without writing code. Explore a CSV, prepare columns, compare models and export a report or reproducible notebook. FastAPI runs pandas, NumPy and scikit-learn on your computer. The app requires no API key and sends no data to an external model.

## Choose your data

Studio opens with no dataset. Choose **Upload CSV**, drop one CSV onto the page, or select **Iris flowers**, **Wine** or **Diabetes**. The workflow appears after the data passes validation. Your file name and profile identify the active data.

- For a first run, select **Iris flowers**, choose **Run pipeline**, then open **Business report** in Results.
- For your own CSV, review **Data explorer** and select the target column in the model inspector. For clustering, leave the target empty.
- To switch datasets, use **Upload CSV** in the header or Dataset inspector, drop another CSV, or choose **Example data**. You can select the same file again. Canceling or failing an import keeps the current work.
- Save your project before confirming a replacement or choosing **Start over**. Both clear the current workflow and results on success. **Clear** on the canvas removes pipeline steps while keeping your dataset.
- Refreshing the page starts a new session. To resume, load the original data and use **Project → Choose file → Verify & restore**.

## Quick start on Windows

Extract the ZIP. With Python 3.12 and the Windows py launcher installed, double-click start-windows.bat. Keep the console open. If the browser does not open, use the URL in the console. If port 8765 is occupied, set $env:VML_PORT="8766" in PowerShell and launch .\start-windows.bat from that window. For missing py or installation errors, check Python Launcher and pip connectivity. See TEST-RESULTS.md for the smoke checklist and tested Linux versions.

Upload UTF-8 CSV with unique, nonblank headers and equal field counts. Use empty cells for missing data. Supported separators are comma, semicolon, tab and pipe.

## Manual Windows setup

1. Extract this folder. Install Python 3.11 or 3.12 if not already available.
2. In PowerShell or Command Prompt inside the project directory:

        py -3.12 -m venv .venv
        .venv\Scripts\python.exe -m pip install -r requirements.txt
        .venv\Scripts\python.exe run.py

   Use `py -3.11` if that's your installed version. The first dependency installation requires internet access.

3. Open http://127.0.0.1:8765 in a desktop browser. Close the server console (Ctrl+C) when finished. The server listens on localhost only.

On macOS/Linux, use `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, and `.venv/bin/python run.py`.

## First workflow

- **Data explorer**: shape, missing values, duplicate rows, data types, uniqueness, numeric summary, IQR outliers, distribution, Pearson correlations, preview and source CSV export.
- **Workflow**: drag nodes from the library into the canvas, or click to add at a suitable position. Drag nodes to reorder; select to configure. Nodes form a single ordered chain. Branching is unsupported.
- **Dataset**: select a target. **Select features**: exclude IDs/date leakage or irrelevant columns. **Impute**, **Encode** and **Scale** configure learned transforms. **Remove duplicates** operates after optional cleaning and before splitting.
- **Train/Test Split**: random, chronological or grouped validation. Random classification stratifies; preprocessing is fitted on training only.
- **Model**: 17 built-in estimators (7 classifiers, 7 regressors, 3 clusterers), with relevant validated parameters. XGBoost and deep learning are not part of this version.
- **Evaluate**: classification (accuracy, balanced accuracy, weighted precision/recall/F1, confusion, optional binary ROC/AUC, per-class report and majority baseline); regression (MAE/RMSE/R², mean baseline, actual-v-predicted and residual plot); clustering (sizes, silhouette and Davies–Bouldin where defined, PCA scatter with noise labels). Optional 3-/5-fold CV on training data and held-out permutation importance. Clustering is fitted in-sample, not held-out prediction.
- **Export notebook**: exports the actual Python implementation and selected settings, with no private CSV embedded. Download the source CSV from Data explorer and put it beside the notebook as `dataset.csv`. Run the notebook in a Python kernel with requirements installed.

## Limits and safety

- CSV up to 25 MB, 100,000 rows and 200 columns. Correlations are limited to 24 numeric fields, preview to 40 rows, high-cardinality encoding to 500 levels. The local session holds at most 4 datasets in memory; restarting clears them. Do not expose the localhost service to the public internet.
- No combined time-and-group split, gap, dataset persistence, fitted model export or arbitrary search grids.
- The pipeline reports holdout and optional CV separately. Repeatedly choosing a model based on holdout scores can overfit the holdout. Examine leakage, imbalance, and class counts before trusting results.
- All chart labels are escaped; no CSV formula is executed in the browser/backend. Review sensitive CSV content before exporting.
- Chromium was tested in Linux. The Windows launcher and physical phones were not tested for this release.

## Business report

After a successful run choose Results → Business report → Download HTML. Open the saved file and use Print → Save as PDF. This static report needs no server or scripts. Only the latest run on this server is available. Workflow edits require another run. Export never fits the model. Training CV appears separately when enabled in Evaluate. Lab history is excluded.

Review feature names, class labels and aggregate counts before sharing. They can still identify sensitive groups. No individual records, predictions, scatter points, session tokens or filter literals are exported. Keep the original project and matching data separately for full reproduction.

## Balance classes

Choose a classifier and target with a train/test split. Drag **Balance classes** onto the canvas or click it. It sits between Split and Model. The inspector shows final training counts, shares and class weights. None keeps equal row weights. Balanced assigns each row weight N / (K × class count), using the N rows and K classes available to that fit. Weights are recalculated inside every training fold. Validation, holdout and Feature Review keep their original rows. No synthetic rows, SMOTE or oversampling are used, avoiding invented examples and dataset expansion.

Balanced supports Logistic Regression, Random Forest, Decision Tree and SVC. Experiment Lab limits its choices accordingly. Remove the node before switching to regression or clustering. Structured SVC splits still omit probability calibration and Threshold Lab.

Use macro recall in Experiment Lab to give classes equal importance. For a binary target choose the business-positive class explicitly in Evaluate → Threshold Lab. A minority label need not be the positive one. Without an applied policy the second sorted class is used for binary ranking metrics. Average precision uses probability rankings where available. Compare validation precision, recall and alert volume before committing to a threshold. Class weighting can raise false alarms and shift scores away from real-world probabilities. It does not guarantee better decisions. Cost weights in Threshold Lab do not train the classifier.

## Save and resume

1. Configure a valid pipeline and apply any cleaning, feature, model or threshold choices. In **Project**, choose **Save project**. Keep the original CSV separately.
2. Later load the same sample or upload the original CSV. Open **Project → Choose file**, select the .vml file, then **Verify & restore** and confirm. Save other work first. Loading data starts a fresh session history.
3. Check the settings, then **Run pipeline** to train again. Archived scores are summaries. A restored threshold is an applied setting and does not prove its validation provenance. Repeat Experiment Lab to regenerate full comparisons.

Run history keeps the last 20 entries in the current page, one per evaluation or successful CV candidate. Clear history before saving if desired. Existing downloads remain unchanged. Only the current workflow is restorable. History entries are not individual workflow backups.

The file contains plain JSON (format 1, Studio 0.13.9, up to 512 KiB). Imported CSV projects require an exact byte match including line endings. CSV projects from 0.13.2 through 0.13.8 can reopen against matching bytes. Earlier uploaded-data projects cannot prove that match. Keep them with their original Studio version and recreate the workflow after checking types. Older built-in sample projects can open if their schema and fingerprint still match. It includes schema, a fingerprint of parsed values, order and original uploaded bytes, applied settings, package versions and aggregate history. It excludes raw rows, model objects, sample predictions and session handles. Column names, filter literals and class labels can be sensitive. Keep files private and use trusted sources. The fingerprint checks dataset compatibility, not authorship. Different parser or dependency versions can affect matching or results. v0.7 exported notebooks and summaries lack the full project format and cannot be imported.

## Drag steps from the node library

The starter pipeline already includes **Train / test split**, **ML model** and **Evaluate**. A checkmark in the left library means that step is on the canvas. Click its tile to edit it, or drag the existing canvas card to move it.

To build those three steps yourself, save any work you need and choose **Clear**. This keeps your dataset and removes the other steps.

1. Drag the **Train / test split** tile from the left library onto the clear canvas after Dataset.
2. Drag **ML model** to the blue gap after the split. Choose the algorithm in the Inspector.
3. Drag **Evaluate** after ML model. Select a target for supervised learning and choose **Run pipeline**.

Blue gaps show legal positions. The pointer label names the insertion point. Drop on either half of a card to insert before or after it. Empty canvas space appends a step. Red feedback explains a rejected move. Press Escape during a drag to cancel. Each step can appear once. The order follows the pipeline rules, so some steps have only one valid position. For example, Scale features and One-hot encode can trade places, while Evaluate must follow ML model.

Click a library tile or press Enter to add it in order. On a phone use **Add node**, then tap the step. Use **Earlier** or **Later** for permitted moves.

## Edit a step without leaving the canvas

Select a card to edit it in the Inspector. On wide screens the Inspector stays beside the canvas. At 850 pixels or narrower it sits below the canvas. Scroll either pane independently. **Done** hides the lower pane and keeps draft edits. Choose another card to reopen it. **Run pipeline** stays above both panes.

- Choose **Add node** to search for a step. **Edit** marks steps already in the workflow. On larger screens you can also click or drag from the library. Studio connects each step in sequence.
- Select **Dataset** or **ML model** to set a supervised target. If you try to run without one, Studio focuses the target field. Ordinary settings take effect immediately. Workflow changes clear live results and predictions until the next successful run.
- **Data Cleaning** opens its rules directly. Edits remain in memory when you switch nodes or tabs. **Preview** checks the draft. **Apply rules** updates the workflow. **Cancel** restores the applied rules. A new, empty cleaning step suggests a trim rule, with zero rules applied. Resolve edited drafts before running. Saved projects, exports and comparisons use applied settings only.
- Use **Feature Review**, **Preview split** or **Threshold Lab** for detailed evidence. Use **Back to workflow** or Escape to return. Studio asks before discarding unapplied feature or threshold choices.
- With a keyboard, press Enter or Space on a card to focus its first control. Press Escape in the Inspector to return focus to the selected card. Use **Earlier** or **Later** to reorder movable steps. Scroll horizontally inside wide tables.

## Split preview and validation

Select Train / test split in a supervised workflow. Choose the strategy and key. The Inspector shows the actual train and holdout counts. Choose **Preview split** for fold and class details. The preview uses rows after cleaning, optional deduplication and missing-target removal. It checks partitions, not model fit. The preview fold selector is illustrative. Match it to the desired Lab or Evaluate fold count.

- Random is the seeded default, stratified for classification.
- Chronological accepts a source column of ISO dates or timestamps. Parse other formats in Data Cleaning first. Naive timestamps are UTC. Offsets are converted to UTC. All records on one UTC day stay together. The nearest whole-day boundary by row count reserves the latest period. Expanding validation divides sorted distinct training days into K+1 consecutive blocks, trains on all previous blocks and validates on the next one. First block is warm-up only. A customer can recur. Check label availability and overlapping outcome periods manually.
- Group by ID withholds whole cleaned, trimmed groups. Check imported IDs for formatting and leading zeros. Up to 32 seeded group permutations approximate the requested row share and class proportions without model scores. The heuristic can reject hard cases. Validation uses StratifiedGroupKFold for classification and GroupKFold for regression. Date order is not protected.
- Missing or blank keys, invalid dates, insufficient distinct units and incomplete class coverage fail explicitly. No fallback to random. Actual counts can differ from requested fractions. Both partitions and every classification fold must contain each class. Structured splits disable SVC probability calibration to avoid internal random splits. Use another classifier for thresholding.
- The split column cannot be the target. It is excluded from modelling and Feature Review. Calendar fields derived from that key require explicit selection. Prediction needs the key only when filtering or generating selected features. Check other identifiers or dates yourself. The split strategy does not make post-outcome features safe.
- Changes reset applied thresholds and prediction handles. Training preprocessing is refitted inside each fold. Notebook evaluation follows the same split. Freeze your split and feature policies before evaluating the final holdout.

## Predict and What-if

1. Run a supervised workflow, then use Open Predict in Results or the Predict tab. Clustering is not supported. The local server keeps one fitted supervised pipeline and its training-domain summaries in memory. Another successful run replaces it across tabs. A clustering run clears it. A server restart or eviction of the source dataset invalidates it. Workflow edits clear the UI handle and require another run. No serialized model uploads or files are involved.
2. The first example is a training row. Enter a 1-based source record number and click Load for another baseline. Headers, blank lines and quoted multiline CSV fields are handled by the original CSV reader. The row number counts parsed records. Any eligible source row can be used, including held-out records. Do not use them to tune a model.
3. Edit raw inputs, use Missing for nulls, then Predict. Reset restores the loaded row. Fields include inputs used in cleaning rules, even if only used to filter. The target is excluded. Cleaning, filters and calendar derivations run again before selecting columns. Duplicate removal is a dataset preparation step and is not applied to scoring records. Missing values require a fitted imputer when used by the model. Unseen categories are ignored by the fitted encoder and flagged. Missing and out-of-domain warnings deserve review.
4. Compare numeric predictions or predicted classes and class probabilities. For an applied binary policy the positive class triggers at or above its cutoff, even below 50%. Otherwise the original estimator chooses the class. Percentage point differences use unrounded scores. Probabilities may be uncalibrated.
5. Vary one input substitutes up to seven observed numeric values or eight frequent non-null categories from retained training records. Other raw inputs stay fixed and dependent fields are recomputed. Differences use the current scenario, with the policy class or original baseline class for classification. Filtered variants report errors. This is a local sensitivity check, not a causal claim or SHAP. Marginal ranges cannot establish whether combinations are realistic.
6. Score a separate CSV accepts UTF-8 comma-separated text, at most 500 records and 500 KiB. Use exactly the listed raw headers once each, in any order. No target or generated columns. Empty cells mean missing. Values are capped at 4,096 characters. Numeric input follows the source type. The first rejected record stops the batch. Download includes one-based record numbers in input order, predictions, available probabilities and notices, without source features. Formula-like text is prefixed with an apostrophe. The original dataset is unchanged.

Use one local server process. No prediction row triggers fitting. Notebook export still reproduces evaluation, not interactive scenario history.

## Business Decision Threshold Lab

1. Upload a binary classification CSV. For example, a retention dataset might have Churn and Stay. Choose the target and a classifier in ML model. Freeze cleaning, split and model settings before selecting the cutoff. Experiment Lab still compares models at their native prediction rules.
2. Select Evaluate (drag it after the model if missing), then Threshold Lab. Pick the class that should trigger an alert. Compare candidate cutoffs or move the slider in 0.01 increments. An alert means P(selected class) ≥ cutoff. The curve covers all distinct validation probabilities. Scores may not be calibrated.
3. Each covered row is scored once by a model that excluded its validation fold. Preprocessing fits separately within each fold. The Lab tries up to five folds, capped at the smallest training class count, reducing the count if boundaries require it. Chronological warm-up rows are excluded from threshold statistics. At least two examples of each class must remain in training and both classes must be represented in the test partition. Limit 5,000 rows and 250,000 cells.
4. Precision is the fraction of alerts that were correct. Recall is the fraction of actual positives found. F1 balances the two. Undefined decision metrics use a dash. True positives and negatives are correct calls. A false positive is a false alarm and a false negative is a miss. Weighted cost = false alarms × FP weight + misses × FN weight. These subjective weights (0–1,000,000 each) are not monetary predictions. Only compare totals on the same cohort.
5. Apply threshold saves the choice without scoring the test set. Run pipeline separately to refit on all training rows and evaluate once on the holdout. Do not use this result to retune. Scores from the validation data used for selection may be optimistic. Extra CV report is optional, independent of the Lab, and uses the fixed policy if set.
6. Use default restores native model.predict behavior. Edits to workflow settings clear the policy. Notebook export records the applied choice for evaluation on the corresponding source CSV. It does not re-optimize the threshold. The Lab is unavailable for multiclass, regression, clustering and classifiers without probabilities.

## Data Cleaning Studio

1. Choose a target for supervised learning. Drag Data Cleaning to the canvas or click its library item. It snaps after Dataset and Auto EDA. Edit the rules in the Inspector. The source CSV and Data explorer stay unchanged. The header and workflow summary report source counts.
2. Build up to 12 ordered rules. Add or remove rules in the editor. Rules operate on earlier outputs. Trim and case operations produce text. Numeric rules stop on incompatible values. Text rules use original tokens until explicitly transformed.
3. Keep filters combine sequentially (AND). Numeric comparisons accept finite numbers. Text equality is exact and case sensitive. Comparisons exclude missing cells, even for ≠. Keep missing and Keep non-missing handle them explicitly. Convert invalid numbers before numeric comparison. The selected target is protected, including when Lab chooses another target.
4. Parse date accepts year-month-day, day/month/year or month/day/year. Check the format. The original input becomes ISO date text and three numeric fields are added with suffixes _year, _month and _weekday (Monday 0). Invalid dates become missing. Select Features can exclude raw dates, particularly before encoding many distinct dates. New fields are included by default only when all inputs are selected.
5. Preview shows only this node, before deduplication, missing-target exclusion and train/test split. Affected includes dtype conversions. Source record numbers start at 1. Conversion failures count occurrences at each step. Final missing cells count remaining rows and include derived fields. Examples show up to four records per step. Editing invalidates Preview. Apply requires confirmation for dropped rows or conversion failures. Cancel discards draft edits. Remove all rules, preview and apply to bypass cleaning. Deselect derived columns before removing their rules.
6. Run the pipeline or compare models after applying. Cleaning uses explicit per-row operations without fitted statistics. Imputation, encoding and scaling still fit within each training fold. After changing the cohort, the seeded split may change. Freeze rules before comparing candidates. Avoid filters based on outcomes or future information. Preview is descriptive across the input cohort. No automatic outlier thresholds, arbitrary expressions or user code.

Optional: if port 8765 is in use, set VML_PORT to a free local port before starting. The server remains bound to loopback.

## Business review without code

Use the starter pipeline. Drag steps onto connectors or click a library item. Earlier and Later reorder the selected step. Pick the target and algorithm in ML model. Open Experiment Lab there or from navigation. No notebook or JSON editing is needed.

- Add Select Features after row cleanup and before imputation. Open Feature Review from its inspector or from supervised Results. The review uses only the current training partition, including currently excluded inputs for reselection. Checked means keep. Confirm Apply to update the node. To restore inputs, reopen, Select all and Apply. The ordinary inspector checkboxes still edit directly.
- Flags include constant/all-null fields, missingness ≥40%, possible identifiers (≥95% unique with name, text or ordered integer hints), identical columns, and strongest absolute Pearson correlation ≥0.95 on up to 2,000 seeded training rows with at least eight pairs. Exact target matches, outcome-like names or near-perfect regression target correlation warrant checking availability at prediction time. Flags can miss leakage or flag useful fields. Compare alternatives with training CV.
- Macro precision and recall give each class equal weight. Weighted summaries use class support. Undefined precision/recall is zero. Results show class counts and the confusion matrix (actual rows, predicted columns). For binary AUC, the second sorted string label is positive unless a policy overrides it. Use the per-class row for the business outcome of interest.
- Permutation importance averages three shuffles on the holdout (up to 40 features and 20,000 rows). A negative value means better performance after shuffling. Correlated features can mask one another. This describes the fitted model, not causality or a rule for removing variables.

## Experiment Lab

1. Start with Iris or upload a CSV. In Workflow, keep a model and Train/Test Split. Choose the task and target in Experiment Lab. Clustering remains in Workflow.
2. Pick 1–5 algorithms, 2–5 folds and one preset or a small search. Presets are fixed in experiment.py, independent of inspector hyperparameters. Linear regression and Gaussian NB have one configuration. Compare models runs at most 50 fits. The inspector still shows your current pipeline.
3. Rank by mean accuracy, weighted F1, macro precision or macro recall (higher), or RMSE or MAE (lower), with a second metric for context. SD is population SD across validation folds. Equal means retain request order. Fit time sums preprocessing and estimator fits across folds. It varies by hardware. Depth 0 means unlimited for forests and trees.
4. Export JSON before editing or applying. It records the original workflow, Lab target, dataset fingerprint, sklearn version, split seed, settings, failures and fold scores. Keep the same CSV, row order, software and settings to repeat. No raw rows are embedded.
5. Apply replaces the model configuration and sets the target, clearing the comparison. Run pipeline separately for final metrics and export the notebook for that workflow. Do not tune against the holdout.

All candidates share the Workflow holdout split and identical strategy-specific training-only folds. Each fold fits fresh preprocessing. Each class needs representation in both partitions and at least one training row per fold. Lab caps input at 5,000 rows and 250,000 cells. One training job runs at a time in the default single process. A 60-second budget is checked before each fold, so a fit already running can finish later. Invalid candidates are excluded with a warning. CV selection scores can be optimistic.

### Read the model recommendation

Choose **Rank by** before comparing. The hint below the controls explains the goal. Accuracy counts correct predictions equally. Weighted F1 gives more influence to common classes. Macro recall weights classes equally when counting cases found. Macro precision does the same when checking predicted labels. For numeric targets, choose MAE for average absolute error or RMSE to penalize larger errors more heavily.

After **Compare models**, the card explains the best unrounded mean across shared training folds. It compares the first two presets, including how often each led on the same validation rows. A small average advantage may come from just one fold. Compare fit times if repeated training matters. They include preprocessing and exclude prediction. They vary between runs and never influence selection. The fold standard deviation (SD) describes variation across these folds. It cannot establish significance or guarantee future performance. Classification gaps and SD use percentage points (pp).

- Exact ties retain request order. With one successful candidate there is no head-to-head comparison. Failed fits and non-finite scores are excluded. If every candidate fails, Studio shows an error and makes no recommendation.
- When a forest, boosted ensemble, support vector model or nearest-neighbor model leads, Studio checks the highest-ranked logistic, linear or ridge regression candidate in that same comparison. It suggests that linear model only if its score is at most **0.5 percentage points below** the best classification mean or its regression error is at most **1% above** the lowest mean. At zero error only another zero qualifies. For example, a best MAE of 10 allows a linear alternative up to 10.1.
- This margin is a practical display rule. It does not change the ranking or demonstrate statistical equivalence. Coefficients can be easier to inspect, but transformations and correlated features complicate interpretation. No causal or business outcome follows from this comparison.

**Export JSON** includes the recommendation and fold results. The recommendation uses aggregate scores and model settings only. The export omits detailed failure messages, which can contain input values. Review file names, columns, dates and workflow filters before sharing. The separate business report describes a final run. Choose **Apply** on the desired row and **Run pipeline** when ready for the holdout.

## Developer checks
```
python -m unittest discover -s tests -v
node --check static/app.js
node --check static/dataset.js
node --check static/lab.js
node --check static/workspace.js
node --check static/placement.js
```
Install `httpx` for FastAPI TestClient. For the optional browser checks, install `playwright` and run `python -m playwright install chromium`. Start `python run.py` and run `python tests/browser_import.py`, `python tests/browser_recommendation.py`, `python tests/browser_nodes.py` and `python tests/browser_drag.py` sequentially in a second terminal. A single server shares one training and scoring lock. Set `SCREENSHOTS` to an existing directory to capture the walkthrough. To use an existing Chromium binary, set `CHROMIUM` to its path. Set `VML_PORT` in both terminals if you change the default port.

## Version history

See [the changelog](VERSIONS.md) and [test results](TEST-RESULTS.md).

## Feature stability

Run a supervised model, choose Results → Feature stability and supply a separate, later cohort (UTF-8 CSV, 2 MiB, 5,000 rows, 250,000 cells). Check the dates and independence yourself. Only aggregate comparisons return. The recent file is not saved. Keep column names, units, types and label conventions consistent. Cleaning and optional deduplication precede comparison. No new fitting. A missing cleaning input may block the entire review.

Training versus recent observed values use the maximum absolute empirical CDF gap (numeric KS) or half the sum of absolute category share differences (total variation). Both range from 0 to 1 and require 30 observed values per side. Missing change is in percentage points. Review cutoffs are heuristic, not significance tests. Rare categories and small cohorts can inflate shifts.

For comparable performance require complete valid labels, all trained classes and 30+ rows in both holdout and recent data. Permutation scores use the original three-shuffle scoring and applied threshold. Re-evaluate flags a positive baseline contribution falling by more than half, two recent shuffle standard deviations and a floor (0.05 accuracy or 10% of holdout MAE). Shuffle spread does not capture sampling uncertainty. Retain features pending investigation. No automatic removal or threshold selection. Clustering excluded.

## Contextual help

Choose Help for the current workspace or use an i button in Inspector, Experiment Lab or Feature stability. Tab to the button and press Enter. Change Topic to explore examples and common mistakes. Escape returns to the app. All content is static and local.

### Export for AI Review

After running the pipeline, choose **Results → Export for AI Review**. The download uses the matching completed run and optional stability aggregates. No AI service receives the file. Field and class aliases replace names and labels. Add an optional business goal yourself before sharing. Uploaded CSV provenance is unknown. Review small cohort counts for privacy and confirm the meaning of the positive class. Use training CV for selection and reserve holdout results for evaluation.

### CSV integrity · v0.13.3

An empty cell (including a quoted empty field) is missing. A completely blank physical line outside quotes is skipped. Spaces, NA and NULL are literal. The original upload is available under Data explorer → Download source CSV. Files stay in the local four-dataset memory cache.

1. Check Data explorer. Straightforward numeric columns and text columns still work without a rule. Mixed numeric/text values, numeric codes with padding, precision risks, empty columns and alternate spellings of one number can trigger a type check before fitting. EDA examines the entire source for these issues. A warning is a request to check the field definition, independent of model scores.
2. Add Data Cleaning. For each flagged model input use **To text** for codes (keeps 001 distinct from 1), **To number** for measurements (9 and 9.0 are equal), or Parse date for supported dates. Exclude irrelevant IDs using Select features. If needed apply **Text token → missing** first, then set the type. Only an exact match counts. Review new missing cells and dropped rows before applying. Explicit numeric conversion can merge codes. Nonzero underflow is rejected. Use Trim spaces on a padded group key only if grouping those codes together is correct.
3. Run the workflow. Empty targets are excluded and counted. Classification labels use original spellings. Learned preprocessing fits on training partitions. The same choices govern comparison, thresholds, batch and monitoring. Review input types in the report. Use the exact original CSV for the exported notebook. Re-upload and run again for a changed source. If a code was formatted as an ordinary number throughout, explicitly choose text before fitting.

The screen can block a fit when source formatting changes. It does not determine business meaning, ensure temporal validity or provide decimal accounting precision. Do not use holdout performance to decide whether a code is a measurement.

### Training coverage and scoring · v0.13.3

A supervised predictor needs observed values after cleaning in training and in each training fold used for evaluation, comparison or thresholds. If an error names a field or fold, check collection dates and group coverage. Exclude it explicitly in Select features or add appropriate history. No split is moved to get past this warning.

Use plain decimal measurements such as 3.5 or 3e-1 even if the original CSV contained integers. Row, batch and stability scoring reject underscores, surrounding spaces, padded numeric codes, nonfinite numbers, underflow and magnitudes at or above 2^53. Keep identifiers as text. Blank inputs remain missing. Configure exact missing tokens before To number. Scoring validates new numeric values strictly, including explicit number conversions. Training still allows reviewed conversions to missing via Data Cleaning preview. Check raw inputs for older workflows before scoring them. Refit after opening a project.

### Numeric text · v0.13.4

To text alone preserves source spelling, including spaces and leading zeros. After To number, text rules compare decimal measurements using Python float precision. Integral values omit the decimal point, both zeros become 0, and nonintegral values use shortest round-trip spelling, sometimes in scientific notation. Keep exact codes as text. Preview invalid conversions and use explicit missing tokens before converting. Scoring still rejects padded or whitespace-wrapped numeric inputs unless cleaned appropriately. Re-run restored workflows because old exclusions and metrics may change.

### Strict measurements · v0.13.5

Preview stops at the first incompatible numeric rule, names the field and counts affected observations. Apply stays disabled. The same decimal parser runs before fitting, in exported workflows and during scoring. For measurements with accidental spaces, apply Trim spaces first. Keep padded identifiers such as 00 as To text instead of converting. For a known missing marker such as N/A, use Text token → missing before To number. Deliberate masks have a separate count. Filters act in order. An earlier exclusion removes a record before later rules. Excluded records receive no prediction and stop a batch with a record-specific error. Monitoring compares retained rows. Recheck older workflows because previously accepted malformed numbers may now block a run.
