---
<video src="https://github.com/user-attachments/assets/6b583626-bb5e-4405-b3b8-7d31209fc311" width="600" controls></video>
---


# Neural Network Library

A small deep-learning library written from scratch in **NumPy only**, with a command-line pipeline and a Gradio web UI on top of it. It handles image classification (MNIST), binary classification (breast cancer) and regression (bike sharing).

No PyTorch, TensorFlow or scikit-learn inside the library: forward and backward passes, optimizers, regularization, dropout, metrics and the train/val/test splitter are all implemented by hand.

## Results

All numbers are measured on the **test set**, evaluated once after training. Seed is fixed (`42`).

### Classification

| Dataset | Model | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| MNIST (10 classes) | 784-128-64-10, ReLU, Adam | **98.26%** | 0.9826 | 0.9824 | 0.9825 |
| Breast Cancer Wisconsin (binary) | 30-32-16-1, ReLU, Adam | **97.35%** | 0.976 | 0.952 | 0.964 |

- MNIST uses the official 60,000 / 10,000 split. The official test set is never touched during training; the validation set (6,000 images) is taken from the training set. Multi-class precision, recall and F1 are macro-averaged.
- Breast cancer confusion matrix (113 test samples): `[[70, 1], [2, 40]]` → 1 false positive, 2 false negatives. In a medical setting, false negatives are the costly error, so recall is the metric to watch.
- MNIST run settings: Adam, lr 0.001, 30 epochs, batch 64, dropout 0.2, cosine annealing, L2 with λ = 0.1. Set these in the UI Train tab. The MNIST preset in `config.yaml` is simpler (no dropout, no regularization, constant learning rate), so `run_pipeline.py` with the preset gives different numbers.

### Regression

| Dataset | Model | Test MSE | Test R² |
|---|---|---|---|
| Bike Sharing, hourly (UCI), `simple` preset | 12-64-32-1, ReLU, Adam | 17,316.8 | 0.644 |
| Bike Sharing, hourly (UCI), deeper model | 12-128-64-32-1, ReLU, Adam | **6,804.3** | **0.860** |

The `simple` row comes from `run_pipeline.py` (preset: lr 0.001, 69 epochs, batch 64, dropout 0.1, L2 with λ = 0.001). The deeper row was trained for 100 epochs in the UI. The same data with a wider, deeper network and more epochs cuts the test MSE by about 60%, which shows the `simple` model was undertrained: its validation loss was still falling at the last epoch.

Bike Sharing uses a **time-ordered split** (first 70% train, next 10% validation, last 20% test, no shuffling), so the model is tested on a later period than it was trained on. The target (`cnt`, rentals per hour) is not scaled; features are standardized with statistics from the training split only.

## What is implemented

| Area | Contents |
|---|---|
| Layers / network | Dense layers, multi-layer perceptron, inverted dropout (never applied to the output layer) |
| Activations | linear, sigmoid, relu, tanh, softmax |
| Losses | MSE, binary cross-entropy, categorical cross-entropy (softmax and CCE gradient derived by hand) |
| Optimizers | SGD, Momentum, Adam (with bias correction) |
| LR schedulers | constant, step decay, exponential decay, cosine annealing |
| Regularization | L1, L2 (gradient scaled by `1 / n_train`) |
| Initialization | He (ReLU), Xavier (everything else) |
| Metrics | accuracy, confusion matrix, precision, recall, F1, macro averages, MSE, R² |
| Data | train/val/test splitter with optional stratification or time-ordered mode, standard scaler, MNIST / UCI breast-cancer / UCI bike-sharing loaders (auto-download) |
| Tooling | CLI pipeline, Gradio UI, per-run log files |

## Project structure

```
Mini_Li/
├── app3.py                 # Gradio UI
├── run_pipeline.py         # CLI: data / train / evaluate / all
├── config/
│   └── config.yaml         # datasets, split, architectures
├── data_pipeline/
│   ├── data_loader.py      # download + parse the three datasets
│   └── preprocessing.py    # splitter, scaler
├── utils/
│   ├── logger.py           # console + file logging
│   └── plot.py             # figures shared by the UI and the CLI
├── src/mini_li/
│   ├── layer.py            # Dense layer: forward / backward
│   ├── mlp.py
│   ├── activations.py
│   ├── losses.py
│   ├── optimizer.py
│   ├── scheduler.py
│   ├── initializer.py
│   ├── train.py            # training loop, evaluate, predict
│   ├── metrics.py
│   └── one.py              # one-hot encoding
├── data/                   # generated: downloaded datasets
├── models/                 # generated: saved models
├── results/                # generated: comparison results
└── logs/                   # generated: one log file per run
```

## Setup

Requires Python 3.12 (developed with [uv](https://docs.astral.sh/uv/)).

```bash
uv venv
uv pip install numpy pyyaml tqdm matplotlib pillow gradio
or
uv sync
```

Datasets download automatically on first use.

## Usage

### Web UI

```bash
python app3.py
```

Open the printed local URL (usually `http://127.0.0.1:7860`).

| Tab | What it does |
|---|---|
| Train | choose dataset, layers, activation, optimizer, learning rate, regularization, dropout, scheduler; live log and learning curves |
| Evaluate | test-set metrics. Classification: per-class table, confusion matrix, ROC curve (binary). Regression: actual vs predicted and residual plots |
| Save / Load | download the trained model as a `.pkl`, or upload one to continue |
| Predict (CSV) | predict on a CSV of numeric feature columns (30 for breast cancer, 784 raw 0-255 pixels for MNIST, 12 for bike sharing) |
| Predict digit | draw or upload a digit image (MNIST models only) |
| Logs | browse log files |

### Command line

```bash
python run_pipeline.py --mode data     --dataset breast_cancer
python run_pipeline.py --mode train    --dataset breast_cancer --arch simple
python run_pipeline.py --mode evaluate --dataset breast_cancer --arch simple
python run_pipeline.py --mode all      --dataset bike_sharing
```

`--mode all` trains and evaluates every selected architecture and writes `results/all_results.pkl`. Architectures (`simple`, `deep`) are defined in `config/config.yaml`. The CLI also saves the learning curves (and, for classification, the confusion matrix) `results/`.

## Configuration

Everything lives in `config/config.yaml`.

```yaml
data_config:
  random_state: 42
  test_perc: 0.2
  val_perc: 0.1
  stratify: true

architectures:
  simple:
    breast_cancer:
      layers: [null, 32, 16, 1]          # null = input size, filled in from the data
      activations: ["relu", "relu", "sigmoid"]
      loss: "bce"
      optimizer: "adam"
      learning_rate: 0.001
      batch_size: 32
      epochs: 90
      dropout_rate: 0.0
      regularization: "L2"
      r_lambda: 0.0
      scheduler: "constant"
      scheduler_kwargs: {}
```

Rules: `len(activations) == len(layers) - 1`; use `softmax` with `cce`, `sigmoid` with `bce`, `linear` with `mse`.

## Design decisions

- **Test set is used once.** The validation set drives monitoring during training; the test set is only used for the final evaluation. For MNIST the official test set is kept untouched.
- **No leakage in preprocessing.** The scaler is fitted on the training split only, then applied to validation and test.
- **No regularization term in the logged loss.** Training and validation losses are both the data loss only. Note that the training loss is the running average over the epoch with dropout active, so with dropout > 0 it sits above the validation loss even without overfitting.
- **Regularization scales with the dataset, not the batch.** The L2 / L1 gradient is divided by the number of training samples, so its strength does not change with the batch size.
- **Softmax + categorical cross-entropy** uses the full softmax Jacobian-vector product in the backward pass instead of assuming an element-wise derivative.
- **Time-ordered split for time series.** Bike Sharing is never shuffled before splitting, so the test period comes after the training period.
- **Reproducible runs.** The seed fixes the split, weight initialization, shuffling and dropout; running the same command twice gives identical numbers.

## Limitations

- **Pickle security.** The UI saves models as `.pkl` files. Never load a `.pkl` file from a source you do not trust: unpickling can execute arbitrary code.
- **CLI does not store the scaler.** CLI evaluation recomputes it from the same seeded split. Use the UI for predictions on new data.
- **`--mode all` and seeds.** The seed is set once per process, so the second model trained inside `all` starts from a different random state than the same model trained alone.
- **Overfitting on breast cancer.** With `r_lambda: 0.0` the validation loss starts rising after about 20 epochs while the training loss keeps falling. The test result is unaffected here, but a smaller epoch count or a larger λ would be the right fix.
- **Single seed.** The results above come from one seed; differences of a few tenths of a percent between runs are within noise.
- **Limited tests.** backward() was checked against numerical gradients (central differences) for relu / tanh / sigmoid / softmax / linear with BCE / CCE / MSE, with a relative error below 1e-6. That check script is not part of this repository. Dropout and L1/L2 were not covered, and there is no automated test suite.

## Author

 Mohammed Ahmed, [GitHub](https://github.com/mahmedloka-eng),
 [LinkedIn](https://www.linkedin.com/in/mohammed-ahmed-5a891a442/)
