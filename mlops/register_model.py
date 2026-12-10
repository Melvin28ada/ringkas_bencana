import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from model.inference import MODEL_ID, MODEL_REVISION, MAX_INPUT_TOKENS, MAX_NEW_TOKENS, muat_model, ringkas


def main():
    parser = argparse.ArgumentParser(description="Daftarkan model BERT2BERT teruji ke MLflow Registry.")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("RingkasBencana-ModelRegistry")

    print("Memuat checkpoint BERT2BERT...", flush=True)
    tokenizer, model = muat_model()
    contoh = Path("data/uji_awal/artikel/banjir_01.txt").read_text(encoding="utf-8-sig")
    input_example = pd.DataFrame({"text": [contoh.strip()]})
    expected = pd.DataFrame({"ringkasan": [ringkas(contoh.strip(), tokenizer, model)]})
    requirements = [f"{package}=={version(package)}" for package in
                    ("mlflow", "torch", "transformers", "pandas", "safetensors")]

    with mlflow.start_run(run_name="bert2bert-standard-packaging") as run:
        mlflow.log_params({"model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                           "max_input_tokens": MAX_INPUT_TOKENS, "max_new_tokens": MAX_NEW_TOKENS,
                           "num_beams": 2, "do_sample": False, "chunking": False})
        with TemporaryDirectory(prefix="ringkasbencana-model-") as checkpoint:
            print("Menyimpan bobot dan tokenizer ke artifact MLflow...", flush=True)
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            del model, tokenizer
            info = mlflow.pyfunc.log_model(
                name="bert2bert", python_model="mlops/registered_model.py",
                artifacts={"checkpoint": checkpoint}, code_paths=["model"],
                pip_requirements=requirements, signature=infer_signature(input_example, expected),
            )

        print("Menguji model dari artifact...", flush=True)
        loaded = mlflow.pyfunc.load_model(info.model_uri)
        actual = loaded.predict(input_example)
        if not actual.equals(expected):
            raise RuntimeError("Output model terkemas berbeda dari model yang diuji.")
        mlflow.log_metric("artifact_smoke_test", 1)
        registered = mlflow.register_model(info.model_uri, "RingkasBencana-BERT2BERT")
        client = mlflow.MlflowClient()
        client.set_model_version_tag(registered.name, registered.version, "huggingface_revision", MODEL_REVISION)
        print(f"Model {registered.name} versi {registered.version} berhasil didaftarkan.")
        print(f"Run: {run.info.run_id}")


if __name__ == "__main__":
    main()
