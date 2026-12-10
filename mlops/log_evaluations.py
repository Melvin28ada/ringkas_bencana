import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean, quantiles

import mlflow

from model.inference import MODEL_ID, MODEL_REVISION, MAX_INPUT_TOKENS, MAX_NEW_TOKENS


EXPERIMENTS = (
    ("bencana_30", "data/uji_awal", "experiments/hasil_rouge_30_berita.csv", "model"),
    ("bencana_30", "data/uji_awal", "experiments/hasil_rouge_30_berita.csv", "lead2"),
    ("bencana_30", "data/uji_awal", "experiments/hasil_rouge_chunking.csv", "model_chunking"),
    ("indosum_200", "data/indosum_200", "experiments/hasil_rouge_indosum.csv", "model"),
    ("indosum_200", "data/indosum_200", "experiments/hasil_rouge_indosum.csv", "lead2"),
)


def fingerprint(dataset):
    digest = hashlib.sha256()
    for folder in ("artikel", "acuan"):
        for path in sorted((dataset / folder).glob("*.txt")):
            digest.update(path.relative_to(dataset).as_posix().encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def baca_evaluasi(dataset, hasil, metode):
    with hasil.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["metode"] == metode]
    artikel = {path.stem for path in (dataset / "artikel").glob("*.txt")}
    acuan = {path.stem for path in (dataset / "acuan").glob("*.txt")}
    ids = {row["id"] for row in rows}
    if not rows or ids != artikel or ids != acuan or len(rows) != len(ids):
        raise ValueError(f"Data evaluasi {hasil} ({metode}) tidak lengkap atau tidak cocok.")
    return rows


def hitung_metrik(rows, metode):
    latency = [float(row["latency_ms"]) for row in rows]
    return {
        "rouge1_f1": mean(float(row["rouge1_f1"]) for row in rows),
        "rouge2_f1": mean(float(row["rouge2_f1"]) for row in rows),
        "rougeL_f1": mean(float(row["rougeL_f1"]) for row in rows),
        "latency_mean_ms": mean(latency),
        "latency_p95_ms": quantiles(latency, n=100, method="inclusive")[94],
        "input_over_limit": sum(int(row["input_tokens"]) > MAX_INPUT_TOKENS for row in rows),
        "input_truncated": sum(row["input_terpotong"] == "True" for row in rows) if metode != "lead2" else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Catat hasil evaluasi RingkasBencana ke MLflow.")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()

    # Validasi kelima hasil sebelum membuat run agar kesalahan data terlihat lebih awal.
    runs = []
    for nama, folder, file, metode in EXPERIMENTS:
        dataset, hasil = Path(folder), Path(file)
        rows = baca_evaluasi(dataset, hasil, metode)
        runs.append((nama, dataset, hasil, metode, rows, hitung_metrik(rows, metode)))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("RingkasBencana-Evaluasi")
    for nama, dataset, hasil, metode, rows, metrics in runs:
        params = {
            "dataset": nama,
            "dataset_sha256": fingerprint(dataset),
            "jumlah_sampel": len(rows),
            "metode": metode,
            "perangkat": "CPU",
            "rouge_stemmer": False,
        }
        if metode != "lead2":
            params.update(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                          max_input_tokens=MAX_INPUT_TOKENS, max_new_tokens=MAX_NEW_TOKENS,
                          num_beams=2, do_sample=False, chunking=metode == "model_chunking")
        else:
            params["jumlah_kalimat"] = 2

        with mlflow.start_run(run_name=f"{nama}-{metode}") as run:
            mlflow.set_tag("sumber_hasil", "import_csv_evaluasi")
            mlflow.set_tag("jenis_latency", "inferensi_sekuensial")
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(hasil), artifact_path="evaluasi")
            print(f"{nama}-{metode}: {run.info.run_id}")


if __name__ == "__main__":
    main()
