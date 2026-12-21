# flower-mlops

# Flower Classifier MLOps Project

An end-to-end MLOps pipeline that classifies flower photos (daisy, dandelion,
roses, sunflowers, tulips) with a MobileNetV2 transfer-learning model. The
project covers data versioning, configuration management, experiment tracking,
hyperparameter tuning, testing, containerization and CI/CD.

## Tools

| Purpose | Tool |
|---|---|
| Configuration | Hydra |
| Experiment tracking | MLflow |
| Data versioning | DVC (local remote) |
| Hyperparameter tuning | Hydra Optuna sweeper |
| Model | TensorFlow / Keras, MobileNetV2 |
| Web app | FastAPI (planned) |
| Tests | pytest, pytest-cov (planned) |
| Container | Docker / Docker Hub (planned) |
| CI/CD | GitHub Actions (planned) |

## Project structure

```
flower-mlops/
├── conf/                  # Hydra configuration
│   ├── config.yaml        # main config: which groups to combine
│   ├── data/default.yaml
│   ├── model/mobilenet.yaml
│   ├── train/default.yaml
│   ├── tracking/default.yaml
│   └── experiment/tune.yaml   # Optuna sweep
├── src/flower/
│   ├── data.py            # download, split, augment, load
│   ├── model.py           # build, train, fine-tune, save
│   ├── evaluation.py      # confusion matrix, report, curves
│   ├── tracking.py        # MLflow helpers
│   └── train.py           # training entry point
├── tests/
├── data/raw.dvc           # DVC pointer to the raw dataset
├── pyproject.toml
└── requirements.txt
```

## Setup

Python 3.13 was used. The virtual environment lives outside the project folder.

```powershell
python -m venv C:\DevProjects\venvs\flower-mlops
C:\DevProjects\venvs\flower-mlops\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Data

The images are not stored in Git. The raw data is tracked with DVC (a pointer
file `data/raw.dvc` is in Git, the files live in a DVC remote). To get the data
and rebuild the train/validation/test split, run:

```powershell
python -m flower.data
```

This downloads the dataset, splits the **original** images 70/15/15 with a fixed
seed, and then augments **only the training set** (flip, rotation, zoom,
contrast, brightness, crop; 5 copies per image). Splitting before augmenting
prevents data leakage: an augmented copy of a training photo can never end up in
validation or test.

## Configuration

All paths, data settings and model parameters live in `conf/`. Any value can be
overridden from the command line:

```powershell
python -m flower.train train.epochs=3 model.dropout=0.4
```

## Training

```powershell
python -m flower.train tracking.run_name=my-run
```

The run trains in two phases: (1) the new dense head with the MobileNetV2
backbone frozen, (2) fine-tuning of the top 30 backbone layers at a learning
rate of 1e-5. Both phases use early stopping on validation loss. A final run
evaluates the test set once and saves the model to `models/`.

### Experiment tracking

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000. Each run logs its parameters (the full Hydra
config), per-epoch metrics, the confusion matrix, training curves, a per-class
classification report and the model files.

### Hyperparameter tuning

```powershell
python -m flower.train +experiment=tune
```

Hydra runs in MULTIRUN mode with the Optuna sweeper (TPE sampler, 10 trials).
It searches learning rate (log scale), dense units and dropout. The objective is
validation accuracy; the test set is not touched during tuning.

## Results

| Run | Val accuracy | Test accuracy |
|---|---|---|
| Baseline (no early stopping) | 0.872 | 0.885 |
| Baseline + early stopping | 0.872 | 0.885 |
| Tuned head (Optuna best) | 0.881 | 0.883 |
| **Tuned head + fine-tuning** | **0.894** | **0.896** |

Best Optuna trial: learning rate 0.00015, 256 dense units, dropout 0.32
(validation accuracy 0.899 during the sweep).

Observations:

- The baseline overfits: training accuracy is about 99% while validation is
  about 88% and validation loss rises. Early stopping gives the same accuracy
  with a much lower validation loss in 4 instead of 10 epochs.
- Head hyperparameters matter little (all trials scored 86-90% validation).
  Fine-tuning the backbone gave the largest gain (+1.3 points test accuracy).
- Validation and test accuracy agree, which supports that there is no leakage.
- The model still overfits (training accuracy close to 100%) because the dataset
  has only about 2,500 distinct training photos.


## Web app

```powershell
uvicorn flower_web:app --reload
```

Open http://127.0.0.1:8000 to upload a photo. API docs are at `/docs`, and
`/health` reports the service status. The model and class names are read from
`MODEL_PATH` and `CLASS_NAMES_PATH` (defaults: `models/flower_model.keras` and
`models/class_names.json`).

## Tests

```powershell
pytest --cov --cov-report=term-missing --cov-fail-under=75
```

34 unit tests cover the data pipeline (including a check that train, validation
and test do not overlap), the model, evaluation, MLflow helpers, prediction
and the FastAPI endpoints. Total coverage is about 99% (`train.py`, the Hydra
entry point, is excluded). The tests use tiny fake data and a tiny fake model,
so they run offline in about 30 seconds.

## Docker and CI/CD

_To be added: Dockerfile, GitHub Actions workflows, cloud deployment._

## Code style

```powershell
black src tests
flake8 src tests
```