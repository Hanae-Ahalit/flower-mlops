"""FastAPI web app: upload a flower photo and get the predicted flower type."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from flower.predict import (
    load_model_and_classes,
    predict_image,
    resolve_model_files,
)
from flower.settings import get_settings

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Flower classifier</title>
  <style>
    body { font-family: sans-serif; max-width: 520px; margin: 3rem auto; }
    img { max-width: 100%; margin-top: 1rem; border-radius: 8px; }
    #result { margin-top: 1rem; font-size: 1.2rem; }
  </style>
</head>
<body>
  <h1>Flower classifier</h1>
  <p>Upload a photo of a daisy, dandelion, rose, sunflower or tulip.</p>
  <input type="file" id="file" accept="image/*">
  <button id="send">Predict</button>
  <div id="result"></div>
  <img id="preview" alt="">
  <script>
    const fileInput = document.getElementById("file");
    const result = document.getElementById("result");
    const preview = document.getElementById("preview");
    fileInput.addEventListener("change", () => {
      const file = fileInput.files[0];
      if (file) { preview.src = URL.createObjectURL(file); }
    });
    document.getElementById("send").addEventListener("click", async () => {
      if (!fileInput.files[0]) {
        result.textContent = "Choose an image first.";
        return;
      }
      const body = new FormData();
      body.append("file", fileInput.files[0]);
      result.textContent = "Predicting...";
      const response = await fetch("/predict", { method: "POST", body });
      const data = await response.json();
      if (!response.ok) { result.textContent = data.detail; return; }
      const pct = (data.confidence * 100).toFixed(1);
      result.textContent = data.flower + " (" + pct + "% confident)";
    });
  </script>
</body>
</html>
"""


class Prediction(BaseModel):
    """Response of the /predict endpoint."""

    flower: str
    confidence: float
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup and keep it in the app state."""
    settings = get_settings()
    app.state.settings = settings
    model_path, classes_path = resolve_model_files(
        settings.model_path,
        settings.class_names_path,
        settings.hf_repo_id,
        settings.hf_model_file,
        settings.hf_classes_file,
    )
    app.state.model, app.state.class_names = load_model_and_classes(
        model_path, classes_path
    )
    yield


def create_app() -> FastAPI:
    """Build the FastAPI application with all routes."""
    app = FastAPI(title="Flower classifier", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        """Serve the upload page."""
        return INDEX_HTML

    @app.get("/health")
    def health(request: Request) -> dict:
        """Report whether the service is up and the model is loaded."""
        return {"status": "ok", "model_loaded": hasattr(request.app.state, "model")}

    @app.post("/predict", response_model=Prediction)
    def predict(request: Request, file: UploadFile = File(...)) -> dict:
        """Predict the flower type of an uploaded image."""
        state = request.app.state
        max_bytes = state.settings.max_upload_mb * 1024 * 1024
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"Image larger than {max_bytes // 2**20} MB.")
        try:
            return predict_image(state.model, state.class_names, data)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    return app


app = create_app()
