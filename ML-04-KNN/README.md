# ML-04-KNN

ECG Signal Classification is a Python project that uses K-Nearest Neighbors (KNN) to classify heartbeat waveforms from `ECGCvdata.csv` into four balanced rhythm classes (`ARR`, `AFF`, `CHF`, `NSR`). The project includes data loading, quality checks, preprocessing, model training, parameter tuning and testing. Results are saved as `.csv` files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | `ECGCvdata.csv` (1,200 rows, 56 columns, 4 balanced classes × 300 rows) |
| Input | `_data/ECGCvdata.csv`, comma-separated ECG features |
| Missing values | Checked and recorded in `_evaluation/missing_values.csv` |
| Preprocessing | Numeric feature selection (excluding `RECORD` and `ECG_signal`), median imputation, and `StandardScaler` |
| Train / Validation / Test | Stratified 60 / 20 / 20 split (720 / 240 / 240 rows) |
| Scaling & Imputation | Fitted on training data only to prevent data leakage |
| Algorithm | `KNeighborsClassifier`, Euclidean distance, uniform voting |
| Tuning | `K` = 3, 5, 7, 11, 15, 21; selected by validation macro F1 |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), and confusion matrix |

Classification of labeled biosignals (such as ECG and EEG), machine condition monitoring, and household power usage helps turn raw measurements into actionable categories for screening, preventive maintenance, and load management.

## Project Structure

```text
ML-04-KNN/
|-- KNN_main.py                ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all experiment steps
|   |-- prepare_data.py        ## Load, impute, scale and split data
|   |-- train_knn.py           ## Tune K and evaluate on test set
|   `-- plot_results.py        ## Result graphs in _plot_result/
|-- _evaluation/               ## Metrics, tuning and data checks
|-- _plot_result/              ## Generated PNG figures
|-- _result/                   ## Test predictions
|-- requirements.txt           ## Python packages
`-- README.md
```

Run `KNN_main.py` to execute the complete workflow.

### Classification Performance

| Model / Experiment | Selected K | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: | ---: |
| KNN (ECG, 4 classes) | 5 | 0.9500 | 0.9503 |

<table>
  <tr>
    <td align="center">
      <img src="_plot_result/confusion_matrix.png" alt="Test confusion matrix for KNN ECG classification">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Test Confusion Matrix</b><br/>
      Evaluated on the held-out test set using the best K selected on validation data.
    </td>
  </tr>
</table>

### Fine-Tuning KNN Parameters

KNN stores training examples and predicts the majority class among the K nearest neighbors. Distances are computed after scaling so features with larger numeric units do not dominate.

| Parameter | Values tested or used | Role |
| --- | --- | --- |
| `n_neighbors` | 3, 5, 7, 11, 15, 21 | Tuned on validation macro F1 |
| `weights` | `uniform`, fixed | Each neighbor has one vote |
| `metric` | `euclidean`, fixed | Distance between standardized feature vectors |
| Imputation | Training median, fixed | Fills missing numeric values |
| Scaling | `StandardScaler`, fixed | Uses training means and standard deviations |

<table>
  <tr>
    <td align="center" width="100%"><img src="_plot_result/k_comparison.png" alt="Validation macro F1 versus K"></td>
  </tr>
  <tr>
    <td align="center"><b>K selection</b><br/>Choose K using validation data before final test evaluation.</td>
  </tr>
</table>

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white" alt="Matplotlib" />
</p>

## Installation on Windows

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe KNN_main.py
```

## Summary

KNN classifies the four ECG rhythm classes with 0.9500 test accuracy and 0.9503 macro F1 at K = 5. As a non-parametric lazy learner, KNN is sensitive to feature scaling and noise, and inference cost grows with dataset size, so it is best paired with comparison baselines before clinical deployment.

---

Research | Teaching | Innovation
