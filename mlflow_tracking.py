"""
Run this file LOCALLY from the same folder as:
  model.pth
  tfidf_vectorizer.pkl
  label_encoder.pkl

It loads your already-trained RNN and logs the model plus preprocessing
artifacts to a local MLflow tracking store. No Google Colab required.

Run:
  python -m pip install -r requirements_mlflow.txt
  python mlflow_tracking.py
  python -m mlflow ui --host 127.0.0.1 --port 5000
"""

from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pth"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"

EXPERIMENT_NAME = "RNN_NLP_Sentiment_Analysis"


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size,
            device=x.device
        )
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])


def main():
    required = [MODEL_PATH, VECTORIZER_PATH, ENCODER_PATH]
    missing = [f.name for f in required if not f.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing files beside mlflow_tracking.py: " + ", ".join(missing)
        )

    print("Loading saved model and preprocessing files...")
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    input_size = len(vectorizer.get_feature_names_out())
    model = RNN(input_size=input_size, hidden_size=128, num_layers=1)

    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    # Local tracking database and artifact directory are created in this folder.
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="RNN_TFIDF_Saved_Model") as run:
        mlflow.log_params({
            "model_type": "PyTorch SimpleRNN",
            "vectorizer": "TF-IDF",
            "input_size": input_size,
            "hidden_size": 128,
            "num_layers": 1,
            "batch_first": True,
            "prediction_threshold": 0.5,
        })

        # Log the actual trained PyTorch model.
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="rnn_model"
        )

        # Log the exact files required by the Streamlit app.
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="streamlit_files")
        mlflow.log_artifact(str(VECTORIZER_PATH), artifact_path="streamlit_files")
        mlflow.log_artifact(str(ENCODER_PATH), artifact_path="streamlit_files")

        print("\nMLflow logging completed.")
        print("Experiment:", EXPERIMENT_NAME)
        print("Run ID:", run.info.run_id)
        print("Tracking folder:", BASE_DIR / "mlruns")
        print("\nNo accuracy metric was logged because this local script")
        print("does not re-evaluate the test dataset. It logs the saved model")
        print("and its preprocessing artifacts without inventing metrics.")


if __name__ == "__main__":
    main()
