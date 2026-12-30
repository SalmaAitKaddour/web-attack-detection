# Machine Learning for Web Attack Detection

**SQL Injection detection from HTTP requests — Group 2, Master AI & Cybersecurity, USMS**

This repository is part of the project *Machine Learning for Web Attack Detection Using Web Activity Logs*. The objective is to classify an HTTP request as **Normal (0)** or **Injection (1)**, with a focus on SQL injection. The project compares classical machine-learning models with a fine-tuned DistilBERT model and plans a final evaluation on traffic collected from an isolated OWASP Juice Shop lab.

> **Scope of this README:** it documents the data preparation and DistilBERT work, the exported model files, and how to test the model locally in VS Code. It also situates this work in the overall group project. It does not claim that the FastAPI service, Juice Shop final evaluation, or live monitoring are completed by this contribution.

---
> **Mise à jour (modèle complet) :** le modèle a été ré-entraîné en mode complet sur CSIC (3 époques, `max_len` 256, seuil ≈ 0,21, F1 validation 0,9987). Voir `reports/distilbert/inference_config.json` et `rapport_resultats.md`. Les exemples de prédiction et le statut ci-dessous datent du run QUICK et seront mis à jour après relance.

## 1. My contribution: data preparation and DistilBERT

My work is organized into two notebook stages, followed by local inference and automated tests.

### Stage 1 — `notebooks/etape1_preparation_distilbert.ipynb`

**Purpose:** prepare the data that will be used by the Transformer model and understand its characteristics before training.

The preparation/exploration workflow covers:

- Loading the source dataset(s) and inspecting their columns and records.
- Exploring the class distribution (normal versus anomalous/injection), request lengths, and request characteristics.
- Identifying useful request fields and avoiding source-specific or redundant fields that could create data leakage or shortcut learning.
- Building a textual representation of a request from its HTTP method, URL/path, parameters, and body/content where available.
- Cleaning and preparing the text for model input.
- Removing duplicate examples and preparing train/validation data with class stratification where applicable.
- Checking class imbalance and documenting the final dataset distribution.

The project presentation describes the CSIC exploration as 61,065 HTTP requests: 36,000 normal and 25,065 anomalous before filtering. Importantly, **not every anomalous request is necessarily an SQL injection**; injection filtering and sample verification are required before using those records as injection examples.

The project also references a separate Kaggle SQL Injection dataset. It contains SQL queries rather than complete HTTP requests, so it is a supplementary/fallback source and should not be confused with the CSIC HTTP-request dataset.

### Stage 2 — `notebooks/etape2_finetuning_distilbert_____________2__.ipynb`

**Purpose:** fine-tune DistilBERT for binary classification and evaluate the resulting model.

The notebook includes the following workflow:

1. Configure the Colab environment, PyTorch, Transformers, datasets, and the training parameters.
2. Load the prepared train and validation CSV files.
3. Normalize the text using URL decoding (twice), HTML entity decoding, lowercase conversion, and whitespace normalization.
4. Tokenize requests with the DistilBERT tokenizer. The exported model currently uses a maximum sequence length of **128 tokens**.
5. Load `distilbert-base-uncased` and configure a two-class classification head:
   - `0`: normal
   - `1`: injection
6. Handle class imbalance with class weights in the training loss.
7. Fine-tune the model and inspect training/validation behavior.
8. Evaluate precision, recall, F1-score, accuracy, ROC-AUC, PR-AUC, and the confusion matrix.
9. Compare the default decision threshold (0.50) with a threshold selected on validation data.
10. Inspect prediction errors and token-level explanations/importance produced by the notebook.
11. Compare the Transformer with the Logistic Regression baseline when the baseline results are available.
12. Measure inference latency and save the model and inference configuration.
13. Keep the Juice Shop final test separate: it must be run only after the model, threshold, and preprocessing are frozen.

The notebook supports two training modes:

- `QUICK_TEST = True`: small subset and one epoch, intended to validate the pipeline quickly.
- `QUICK_TEST = False`: full training configuration, intended for the final training run.

**The model currently present in this repository was trained in QUICK mode.** Its metrics are useful for validating the pipeline, but they must not be presented as final full-training or cross-application performance.

---

## 2. Current exported model and configuration

The trained model artifacts are stored in `models/distilbert/`:

```text
models/
└── distilbert/
    ├── config.json
    ├── inference_config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── val_predictions.csv
```

| File | Purpose |
|---|---|
| `model.safetensors` | Fine-tuned DistilBERT weights. |
| `config.json` | Hugging Face model architecture and label configuration. |
| `tokenizer.json` | Tokenizer vocabulary and tokenization rules. |
| `tokenizer_config.json` | Tokenizer configuration. |
| `inference_config.json` | Inference parameters, label mapping, threshold, training mode, and validation metrics. |
| `val_predictions.csv` | Validation predictions exported by the training workflow. |

### Current inference configuration

Values read from the exported `inference_config.json`:

| Parameter | Value |
|---|---:|
| Base model | `distilbert-base-uncased` |
| Maximum sequence length | `128` |
| Decision threshold | `0.66` (stored as approximately `0.6599999999999999`) |
| Training mode | `quick` |
| Training examples recorded | `3,000` |
| Validation examples recorded | `1,500` |
| Epochs | `1` |
| Learning rate | `2e-5` |
| Batch size | `32` |
| Class weight — normal (0) | `0.7895` |
| Class weight — injection (1) | `1.3636` |
| Recorded training duration | `0.37 min` |
| Recorded inference latency | `9.79 ms/request` (training notebook measurement; hardware/context dependent) |

The threshold is applied to the model's **injection probability**:

```text
if injection_probability >= 0.66:
    prediction = INJECTION (1)
else:
    prediction = NORMAL (0)
```

A threshold is a decision rule, not a guarantee. Lowering it usually increases sensitivity/recall but can also increase false alarms. The threshold must be selected using validation data, not the held-out Juice Shop test set.

---

## 3. Repository structure

The following is the relevant project structure. Some folders belong to the wider group project and are not part of the local DistilBERT test procedure.

```text
web-attack-detection/
├── data/
│   ├── sql_injection/
│   ├── processed/
│   └── juiceshop_lab/
├── docs/
│   └── proposal/
├── lab/
│   ├── generators/
│   ├── juice_shop/
│   └── live_test/
├── models/
│   └── distilbert/
├── monitoring/
├── notebooks/
│   ├── etape1_preparation_distilbert.ipynb
│   └── etape2_finetuning_distilbert_____________2__.ipynb
├── reports/
├── serving/
├── src/
│   ├── evaluation/
│   ├── features/
│   ├── inference/
│   ├── models/
│   └── preprocessing/
└── tests/
    └── test_distilbert.py
```

### Separation of responsibilities in the code

- `notebooks/`: experimental workflow for data exploration, preparation, fine-tuning, and evaluation.
- `src/preprocessing/`: reusable request normalization/preprocessing code for the project.
- `src/models/`: model-training implementations.
- `src/inference/`: code intended to load trained model artifacts and perform predictions.
- `models/distilbert/`: exported model and tokenizer artifacts; this is not source code.
- `tests/test_distilbert.py`: local loading, configuration, normalization, and prediction smoke tests for the exported DistilBERT model.
- `serving/`, `lab/`, and `monitoring/`: wider project components for API serving, the local Juice Shop lab, live tests, and monitoring.

---

## 4. Environment setup (Windows / VS Code)

Open PowerShell in the repository root, the directory containing `requirements.txt`.

### 4.1 Check Python

The local test was run with Python 3.11.0.

```powershell
python --version
```

Expected version used for the reported test:

```text
Python 3.11.0
```

### 4.2 Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for this terminal session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4.3 Install dependencies

If the repository's `requirements.txt` contains the project dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The local DistilBERT test requires the packages used by the test script, notably PyTorch, Hugging Face Transformers, and pytest. If they are not already listed in `requirements.txt`, install them with:

```powershell
pip install torch transformers pytest
```

The model is loaded with local files only, so the exported model/tokenizer files must already exist in `models/distilbert/`. No model download should be necessary for this local test.

### 4.4 Check the model files

From the repository root:

```powershell
Get-ChildItem .\models\distilbert
```

Confirm that the folder contains at least the model weights, model config, tokenizer files, and `inference_config.json` listed in Section 2.

---

## 5. Test 1 — automated tests with pytest

Run:

```powershell
python -m pytest tests/test_distilbert.py -v
```

### Actual output obtained

```text
============================== test session starts ===============================
platform win32 -- Python 3.11.0, pytest-9.2.0, pluggy-1.7.0
collected 4 items

tests/test_distilbert.py::test_model_loaded PASSED                          [ 25%]
tests/test_distilbert.py::test_configuration PASSED                         [ 50%]
tests/test_distilbert.py::test_normalization PASSED                          [ 75%]
tests/test_distilbert.py::test_prediction_structure PASSED                  [100%]

=============================== 4 passed in 20.12s ===============================
```

### What do these tests verify?

| Test | What it checks |
|---|---|
| `test_model_loaded` | The tokenizer and fine-tuned DistilBERT can be loaded from the local model directory. |
| `test_configuration` | The inference configuration can be read and contains the expected inference settings. |
| `test_normalization` | The request normalization function produces the expected normalized text. |
| `test_prediction_structure` | Prediction returns the expected structure, including a class and an injection probability. |

**Result:** all four automated tests passed. This confirms that the local artifacts load and the tested inference pipeline works at a basic functional level. It does not, by itself, prove performance on real production traffic or on the separate Juice Shop test set.

---

## 6. Test 2 — run the prediction examples

Run the test file directly:

```powershell
python tests/test_distilbert.py
```

The script loads the model, executes its built-in examples, then opens an interactive prompt.

### Actual output obtained for the built-in examples

```text
Loading DistilBERT...
Loading weights: 100%|██████████████████████████████████| 104/104 [00:00<?, ?it/s]
Model loaded successfully!
Device: cpu
Max length: 128
Threshold: 0.6599999999999999

=================================================================
DISTILBERT WEB ATTACK DETECTION - TEST RESULTS
=================================================================

Request: GET /rest/products/search?q=orange juice
Prediction: NORMAL
Injection probability: 0.0661
Normal probability: 0.9339
Threshold: 0.6599999999999999
-----------------------------------------------------------------

Request: GET /rest/products/search?q=' OR 1=1 --
Prediction: INJECTION
Injection probability: 0.9829
Normal probability: 0.0171
Threshold: 0.6599999999999999
-----------------------------------------------------------------

Request: GET /rest/products/search?q=%27%20UNION%20SELECT%20null,version()--
Prediction: INJECTION
Injection probability: 0.9763
Normal probability: 0.0237
Threshold: 0.6599999999999999
-----------------------------------------------------------------

Request: POST /rest/user/login email=test@example.com&password=' OR '1'='1
Prediction: NORMAL
Injection probability: 0.6235
Normal probability: 0.3765
Threshold: 0.6599999999999999
-----------------------------------------------------------------

Request: GET /rest/products/search?q=having raspberry
Prediction: NORMAL
Injection probability: 0.0944
Normal probability: 0.9056
Threshold: 0.6599999999999999
-----------------------------------------------------------------
```

### Interpretation of these examples

| Example | Expected interpretation | Model output | Explanation |
|---|---|---|---|
| Search for `orange juice` | Normal | NORMAL, 0.0661 injection probability | Correct normal example. |
| `' OR 1=1 --` | SQL injection | INJECTION, 0.9829 | Correctly detected; score is well above the threshold. |
| URL-encoded `UNION SELECT` payload | SQL injection | INJECTION, 0.9763 | Correctly detected after URL decoding/normalization. |
| Login parameter containing `' OR '1'='1` | SQL injection-like test | NORMAL, 0.6235 | **Missed by the current threshold**: the score is below 0.66. This is a false negative if the sample's ground-truth label is injection. |
| Search for `having raspberry` | Normal | NORMAL, 0.0944 | Correct normal example; the word `having` alone does not make the request an injection. |

The fourth example is particularly important: the model assigns an injection probability of **0.6235**, which is relatively high, but the configured threshold is approximately **0.66**. Therefore it returns NORMAL. This demonstrates why error analysis and threshold selection matter. Do not hide this missed example when presenting the results.

---

## 7. Test 3 — interactive mode

After the five built-in examples, the script displays:

```text
Interactive DistilBERT testing
Enter 'exit' to stop.

HTTP request:
```

At this point the program is waiting for input. It has not frozen. Type one complete HTTP request on the same line and press **Enter**.

### Example: normal request

```text
GET /rest/products/search?q=apple
```

### Example: SQL injection request

```text
GET /rest/products/search?q=' OR 1=1 --
```

Expected behavior for the second request, consistent with the built-in example:

```text
Prediction: INJECTION
Injection probability: 0.9829
Normal probability: 0.0171
```

To stop the interactive loop, type:

```text
exit
```

**Tip:** pressing Enter on an empty line does not submit a request. The current script skips empty input and displays the prompt again. Enter a request instead.

You can also test URL-encoded input:

```text
GET /rest/products/search?q=%27%20UNION%20SELECT%20null,version()--
```

Use these examples only in the local project test environment or the isolated Juice Shop lab. The classifier is an alerting/classification component; it does not execute SQL and does not block requests.

---

## 8. Validation metrics recorded during training

The exported `inference_config.json` records the following validation metrics. These are **validation results from the QUICK training run**, not the final Juice Shop test results.

| Metric (injection class unless specified) | Threshold 0.50 | Threshold 0.66 |
|---|---:|---:|
| Accuracy | 0.9940 | 0.9947 |
| Precision | 0.9927 | 0.9963 |
| Recall | 0.9909 | 0.9891 |
| F1-score | 0.9918 | 0.9927 |
| ROC-AUC | 0.9998 | 0.9998 |
| PR-AUC | 0.9996 | 0.9996 |

At threshold 0.66, the recorded validation precision and F1 are slightly higher, while recall is slightly lower than at 0.50. The selected threshold is stored in `inference_config.json` and used by local inference.

**Important limitations:**

- The run used `QUICK_TEST = True`, 3,000 training examples, 1,500 validation examples, and one epoch.
- Very high validation metrics do not guarantee the same performance on another application. CSIC/Kaggle-style requests and Juice Shop API traffic can differ (domain gap).
- The sample predictions above already show a missed injection-like request at the current threshold.
- A final Juice Shop evaluation must use a separate, frozen, labelled test set that was not used for training or threshold tuning.
- The notebook's recorded latency (9.79 ms/request) is environment-specific. The local run shown above uses CPU; measure latency again on the target machine and serving setup.

---

## 9. Reproducing the training workflow in Google Colab

The two notebooks are intended to be run in order:

1. Open `notebooks/etape1_preparation_distilbert.ipynb` and execute the data loading, exploration, cleaning, and preparation cells.
2. Verify the resulting processed CSV files, their columns, labels, class distribution, and train/validation split.
3. Open `notebooks/etape2_finetuning_distilbert_____________2__.ipynb`.
4. Configure the Drive paths (`BASE_DIR`, `DATA_DIR`, and, if necessary, `TRAIN_FILE` and `VAL_FILE`) to point to the prepared files.
5. Keep `QUICK_TEST = True` for a short pipeline check.
6. For the intended full training, set `QUICK_TEST = False`, verify the input files and available GPU, then execute the notebook from top to bottom.
7. Review validation metrics, threshold selection, error analysis, and latency.
8. Export the model directory and its `inference_config.json` together. Do not copy only the weights: tokenizer and configuration files are also needed for inference.
9. Run the local pytest and prediction tests described above after replacing the exported artifacts.

The fine-tuning notebook expects prepared CSV data under its configured Drive directory. Its default `DATA_DIR` is `/content/drive/MyDrive/projet_ml_web_attack/processed`; adapt it to the actual location of the prepared files. It searches for train/validation CSV files, or explicit `TRAIN_FILE` and `VAL_FILE` paths can be set.

---

## 10. Dataset references

The project notes reference these public datasets:

- [CSIC 2010 Web Application Attacks — Kaggle mirror](https://www.kaggle.com/datasets/ispangler/csic-2010-web-application-attacks)
- [SQL Injection Dataset — Kaggle](https://www.kaggle.com/datasets/sajid576/sql-injection-dataset?select=Modified_SQL_Dataset.csv)
- [Kaggle notebook: Detection and Analysis of Web Application Attacks](https://www.kaggle.com/code/aaliyah06/detection-and-analysis-of-web-application-attacks/input)

The intended project test source is traffic collected from the team's own isolated OWASP Juice Shop lab. It is not interchangeable with the public training data.

---

## 11. Important project evaluation principles

- Label convention: `0 = normal`, `1 = injection`.
- Prioritize injection-class **Recall** and **F1-score**; never report accuracy alone.
- Report precision, recall, F1-score, confusion matrix, and accuracy together.
- Tune the decision threshold on validation data only.
- Keep the Juice Shop test set untouched until the model and preprocessing are frozen; run the final evaluation once for the project comparison.
- Analyze false negatives and false positives, including payload encoding, request format, and JSON bodies.
- Keep the lab isolated and local. The project proposal specifies that attack traffic is generated only against the team's own Docker-based Juice Shop lab, not third-party systems.
- The model produces an alert/classification. The project live-test design is alert-only; it does not block traffic.

---

## 12. Troubleshooting

### `FileNotFoundError` when loading the model

Check that the current working directory is the repository root and that `models/distilbert/` contains the model weights, `config.json`, tokenizer files, and `inference_config.json`.

### `ModuleNotFoundError: transformers` or `pytest`

Activate the virtual environment and install the missing package:

```powershell
pip install transformers torch pytest
```

### The script displays `HTTP request:` repeatedly

It is waiting for interactive input. Enter a request before pressing Enter. Empty input is skipped. Type `exit` to stop.

### A SQL injection example is classified as NORMAL

Inspect its injection probability and compare it with the configured threshold. A score below approximately 0.66 is classified as normal. This can be a false negative; record it for error analysis. Do not lower the threshold arbitrarily: evaluate candidate thresholds on the validation set and document the precision/recall trade-off.

### CPU inference is slower than expected

The local test output confirms that the model ran on `cpu`. CPU execution is supported, but latency depends on the machine, batch size, and request length. The training notebook's latency measurement should not be treated as a guaranteed local latency.

---

## 13. Summary of the current status

| Item | Status |
|---|---|
| Data preparation/exploration notebook (Stage 1) | Part of the documented workflow; run before fine-tuning. |
| DistilBERT fine-tuning notebook (Stage 2) | Implemented; current exported artifact is from QUICK mode. |
| Model/tokenizer/config exported locally | Present under `models/distilbert/`. |
| Automated local tests | **4/4 passed**. |
| Built-in inference examples | Executed; normal and two injection examples classified as expected, one injection-like login example missed at threshold 0.66. |
| Interactive local inference | Working; accepts one HTTP request per prompt. |
| Full training (`QUICK_TEST = False`) | Not represented by the currently exported quick artifact. |
| Final held-out Juice Shop evaluation | Separate project step; do not infer its results from the sample tests above. |
| FastAPI, live lab, monitoring | Wider group-project components; not established by the local DistilBERT tests documented here. |

---
`Télécharger le dossier et le placer dans models/distilbert/:`https://drive.google.com/drive/folders/15NB2rJ12Yyxt6JP4fYxRQm0njMO32Fdr?usp=sharing

## 13. Lab Juice Shop (collecte du jeu de test)

- Le lab est local et isolé : conteneur OWASP Juice Shop derrière un proxy nginx (Docker).
- Les requêtes de collecte et d'attaque passent **toujours par le proxy nginx** : `http://127.0.0.1:8080`.
- Le port 3000 (Juice Shop direct) ne produit ni logs ni étiquettes : ne pas l'utiliser pour la collecte.
- Les étiquettes (`0` normal, `1` injection) viennent des en-têtes `X-Label`, `X-Scenario`, `X-Run`, jamais de la réponse du serveur.
- Jeu de test figé : `data/juiceshop_lab/test_v1.csv` (6 850 lignes, 731 injections). Détails, empreinte SHA-256 et limites : voir `data/README.md`.
- Aucun test n'est fait contre un système tiers.

**End of README — DistilBERT data preparation, fine-tuning, export, and local testing.**
