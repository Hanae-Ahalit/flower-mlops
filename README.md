# Flower Classifier MLOps Project

An end-to-end MLOps pipeline that classifies flower photos (daisy, dandelion,
roses, sunflowers, tulips) with a MobileNetV2 transfer-learning model. It covers
data versioning, configuration management, experiment tracking, hyperparameter
tuning, testing, containerization and CI/CD.

## Tools

| Purpose | Tool |
|---|---|
| Configuration | Hydra |
| Experiment tracking | MLflow |
| Data versioning | DVC (local remote) |
| Hyperparameter tuning | Hydra Optuna sweeper |
| Model | TensorFlow / Keras, MobileNetV2 |
| Model registry | Hugging Face Hub |
| Web app | FastAPI |
| Tests | pytest, pytest-cov |
| Container | Docker, Docker Hub |
| CI/CD | GitHub Actions |

## Project structure

```
flower-mlops/
├── conf/                      # Hydra configuration
│   ├── config.yaml            # which config groups to combine
│   ├── data/default.yaml
│   ├── model/mobilenet.yaml
│   ├── train/default.yaml
│   ├── tracking/default.yaml
│   └── experiment/tune.yaml   # Optuna sweep
├── src/flower/
│   ├── data.py                # download, split, augment, load
│   ├── model.py               # build, train, fine-tune, save
│   ├── evaluation.py          # confusion matrix, report, curves
│   ├── tracking.py            # MLflow helpers
│   ├── train.py               # training entry point (Hydra)
│   ├── predict.py             # inference helpers, model download
│   └── settings.py            # environment-based app settings
├── flower_web.py              # FastAPI app
├── tests/                     # pytest unit tests
├── .github/workflows/         # CI/CD and security workflows
├── data/raw.dvc               # DVC pointer to the raw dataset
├── Dockerfile
├── requirements.txt           # full development environment
├── requirements-app.txt       # what the Docker image needs
├── requirements-test.txt      # what the CI test job needs
└── pyproject.toml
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

The images are not stored in Git. The raw data is tracked with DVC: a pointer
file (`data/raw.dvc`) is in Git and the files live in a DVC remote. To get the
data and rebuild the train/validation/test split, run:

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

Training has two phases: (1) the new dense head with the MobileNetV2 backbone
frozen, (2) fine-tuning of the top 30 backbone layers at a learning rate of
1e-5. Both phases use early stopping on validation loss. The test set is
evaluated once, and the model is saved to `models/`.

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

- The baseline overfits: training accuracy is about 99% while validation is
  about 88% and validation loss rises. Early stopping gives the same accuracy
  with a lower validation loss in 4 instead of 10 epochs.
- Head hyperparameters matter little (all trials scored 86-90% validation).
  Fine-tuning the backbone gave the largest gain (+1.3 points test accuracy).
- Validation and test accuracy agree, which supports that there is no leakage.
- The model still overfits (training accuracy close to 100%) because the dataset
  has only about 2,500 distinct training photos.

## Model registry

The trained model and its class names are stored on Hugging Face Hub:
https://huggingface.co/Hanae-Ahalit/flower-classifier (with a model card).
The app uses a local copy in `models/` if it exists, and otherwise downloads
the model from the Hub (`HF_REPO_ID`).

## Web app

```powershell
uvicorn flower_web:app --reload
```

Open http://127.0.0.1:8000 to upload a photo. API docs are at `/docs` and
`/health` reports the service status. Settings are environment variables:
`MODEL_PATH`, `CLASS_NAMES_PATH`, `MAX_UPLOAD_MB`, `HF_REPO_ID`.

## Tests

```powershell
pytest --cov --cov-report=term-missing --cov-fail-under=75
```

37 unit tests cover the data pipeline (including a check that train, validation
and test do not overlap), the model, evaluation, MLflow helpers, prediction
and the FastAPI endpoints. Total coverage is about 99% (`train.py`, the Hydra
entry point, is excluded). The tests use tiny fake data and a tiny fake model,
so they run offline in about 30 seconds.

## Docker

```powershell
docker build -t hanae4/flower-web .
docker run -p 8000:8000 hanae4/flower-web
```

The image contains only the inference code. The model is downloaded from
Hugging Face at startup, so retraining does not require rebuilding the image.
The published image is `hanae4/flower-web` on Docker Hub.

## CI/CD (GitHub Actions)

- `ci.yml` runs on every push: **lint** (black, flake8), **test** (pytest,
  at least 75% coverage), and, only if both pass on `main`, **build** and push
  the Docker image to Docker Hub. Credentials are stored as GitHub secrets.
- `security.yml` runs `pip-audit` on the app dependencies every week, on
  manual start, and when the requirements files change.

## Cloud deployment

The container image is published on Docker Hub and can run on any container
platform (for example Azure Container Instances or Google Cloud Run) with port
8000 and at least 2 GB of memory. A cloud deployment is not part of this
repository yet.

## Code style

```powershell
black src tests flower_web.py
flake8 src tests flower_web.py
```