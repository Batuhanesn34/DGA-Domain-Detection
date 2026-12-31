# DGA Domain Detection

Can a model trained on 2019 domain names recognize names produced by domain generation algorithms (DGAs) in 2025? This project compares two character-based machine learning models and two neural networks on the same 4,000 unseen strings. The models use only the domain text. They never visit a site or send a DNS request for a prediction.

## Results

Logistic regression had the best F1 score on the 2025 test set. The linear SVM caught 16 more DGA strings, but it also flagged 31 more benign strings.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | **87.30%** | **83.66%** | 92.70% | **87.95%** | **0.9372** |
| TF-IDF + linear SVM | 86.93% | 82.63% | **93.50%** | 87.73% | 0.9319 |
| Character CNN | 86.13% | 81.65% | 93.20% | 87.04% | 0.9331 |
| Bidirectional LSTM | 84.95% | 81.26% | 90.85% | 85.79% | 0.9308 |

DGA is the positive class. Each model saw the same 2,000 benign and 2,000 DGA test examples. See the [full metrics](metrics.csv) and [ROC and precision-recall curves](roc_pr_curves.png).

![Confusion matrices for the four models. Rows represent true classes and columns represent predictions.](confusion_matrices.png)

## Run in Google Colab

1. Download [DGA_Colab.ipynb](DGA_Colab.ipynb) and open it in [Google Colab](https://colab.research.google.com/) using **File → Upload notebook**.
2. Select a CPU runtime and choose **Runtime → Run all**. The notebook downloads the source files, samples the data and trains all four models.
3. Under **Live demonstration**, enter a string such as `my-university` without a top-level suffix and select **Compare 4 models**. The two classical models return decision margins. The neural networks return sigmoid scores.
4. The last cell downloads `DGA_Results.zip` with the sample splits, predictions, figures and fitted models.

## Run locally

Use a virtual environment and an internet connection for the dataset download. The reference run used Python 3.13 on a Colab CPU.

Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run these commands from the project directory.

```bash
python -m pip install -r requirements.txt
python benchmark.py
```

The script writes each run to `DGA_Benchmark/`. To compare it with the reference results, open `DGA_Benchmark/results/metrics.csv`. The dataset manifest records the revision, split sizes and file hashes.

## Data and evaluation

[Longitudinal Benign and DGA Domain Name Dataset](https://doi.org/10.21227/za2s-9e09) · [Pinned source files](https://huggingface.co/datasets/snsec-net/dga-detection-drift26dsn/tree/3b31077020cd1c013d0a75cad51042a2327c4521/DRIFT_input_eSLD)

| Split | Observation year | Benign | DGA | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| Training | 2019 | 6,000 | 6,000 | Fit the models and TF-IDF vocabulary |
| Validation | 2019 | 1,500 | 1,500 | Select regularization and neural checkpoints |
| Test | 2025 | 2,000 | 2,000 | Evaluate the selected models once |

The code normalizes case, removes duplicate strings and checks that the splits do not overlap. It uses a fixed seed of 42. The class balance, single test year and use of text alone limit how well these scores describe live traffic. A DGA prediction does not establish that a domain is malicious.

## Authors

Batuhan Esen and Abdullah Eraslan · Visual Programming
