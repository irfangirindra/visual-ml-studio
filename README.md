# Visual ML Studio

Train and compare models from a CSV in your browser, then score new rows or share a report. Everything runs locally, with no code or API key required.

**v0.15.0** · [Quick start](#quick-start) · [First workflow](#first-workflow) · [User guide](docs/USER_GUIDE.md) · [Test results](TEST-RESULTS.md) · [Changelog](VERSIONS.md)

![Experiment Lab comparing Logistic Regression, Random Forest and Decision Tree on the bundled Iris dataset](docs/experiment-lab.png)

*Experiment Lab on Iris. The recommendation explains how the models performed across training folds while the final test rows stay separate.*

## What works

| Goal | What Studio provides |
| --- | --- |
| Predict a category | Classification with precision and recall to weigh false alarms against missed cases |
| Estimate a number | Regression with MAE and RMSE to show typical errors and the effect of large misses |
| Explore groups | Clustering without a required target or train/test split |
| Score another CSV | Batch predictions from a trained supervised model, with excluded rows accounted for in the export |
| Share or repeat a run | HTML business report, reproducible notebook and saved project settings |

## Quick start

Use **Python 3.12**. Python 3.9.6 lacks the `zip(strict=True)` support Studio uses. Open a terminal in the project folder containing [run.py](run.py). The first installation needs internet access to download [dependencies](requirements.txt).

### Windows

Double-click [start-windows.bat](start-windows.bat) or use PowerShell to select Python 3.12 explicitly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

### macOS and Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Open [Studio on localhost](http://127.0.0.1:8765/) and keep the terminal open. Press **Ctrl+C** to stop Studio. For later sessions, repeat the last command for your platform.

## First workflow

For a quick tour, choose **Iris flowers** on the empty start screen, click **Run pipeline** and open **Business report** under **Evaluate & Predict**.

To compare models before a final run, start with a fresh dataset and follow the five stages.

1. **Load** — Choose an example or upload a CSV. Check the column types and missing values.
2. **Prepare** — Choose features available at prediction time. Review identifiers and columns that reveal the outcome. Enable cleaning, imputation, encoding or scaling as needed.
3. **Split** — Use a time split for future observations or a group split to keep related rows together. Use a random split for independent rows. Clustering skips this stage.
4. **Model** — Check the task and target. In **Experiment Lab**, compare up to five candidates on the same training folds. Choose recall if missed cases cost more, or precision if false alarms cost more. Review the recommendation and click **Apply** to select a configuration.
5. **Evaluate & Predict** — Click **Run pipeline** for final evaluation. Inspect errors and feature importance before exporting a report or scoring a new CSV.

## Limits and privacy

- **Batch prediction** accepts up to 10,000 rows, 250,000 cells and 4 MiB per CSV. All three limits apply.
- **Evaluation** depends on how well the split represents future data. Repeatedly tuning against test results weakens their value as an independent check. Feature importance describes model behavior and cannot establish cause.
- **Local processing** uses FastAPI and scikit-learn on your computer. Recommendations use explicit rules. Studio sends no data to external AI services. Review exports for sensitive information before sharing.
- **Project restore** requires the original CSV with identical file contents. Keep it alongside your saved `.vml` project.

See the [full user guide](docs/USER_GUIDE.md) for preprocessing rules, model settings, validation limits, exports and troubleshooting.
