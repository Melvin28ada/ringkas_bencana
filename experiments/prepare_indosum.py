import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

REPO_ID = "joshuasiagian/indosum"
REVISION = "41f5ec51248f363d2005f6687ef9812bc96efa6e"
FILENAME = "data/test.00.jsonl"
SOURCE_SHA256 = "eb0584a2daf87a5fe27323713cf1deb598ecd5275b40da3d5b71a7392c6bef61"


def pilih_sampel(source, jumlah, seed):
    kandidat = []
    artikel_unik = set()
    with source.open(encoding="utf-8-sig") as file:
        for nomor, baris in enumerate(file, start=1):
            if not baris.strip():
                continue
            data = json.loads(baris)
            artikel = data["paragraph"].strip()
            acuan = data["summary"].strip()
            teks_normal = " ".join(artikel.lower().split())
            if artikel and acuan and teks_normal not in artikel_unik:
                artikel_unik.add(teks_normal)
                kandidat.append((nomor, artikel, acuan))

    if len(kandidat) < jumlah:
        raise ValueError(f"Hanya ada {len(kandidat)} artikel unik, diperlukan {jumlah}.")
    return random.Random(seed).sample(kandidat, jumlah)


def main():
    parser = argparse.ArgumentParser(description="Ambil sampel dari split test IndoSum.")
    parser.add_argument("--output", type=Path, default=Path("data/indosum_200"))
    parser.add_argument("--jumlah", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.jumlah < 1:
        parser.error("Jumlah sampel minimal 1.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Folder {args.output} sudah berisi data; gunakan --output lain.")

    from huggingface_hub import hf_hub_download

    print("Mengunduh split test IndoSum fold 00...", flush=True)
    source = Path(hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                                  filename=FILENAME, revision=REVISION))
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    if checksum != SOURCE_SHA256:
        raise ValueError("Checksum file IndoSum tidak sesuai dengan versi yang dikunci.")

    sampel = pilih_sampel(source, args.jumlah, args.seed)
    for folder in ("artikel", "acuan"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)

    with (args.output / "metadata.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "baris_sumber", "repo", "revision", "file_sumber", "seed", "sha256"])
        for nomor, (baris_sumber, artikel, acuan) in enumerate(sampel, start=1):
            id_artikel = f"indosum_{nomor:03d}"
            (args.output / "artikel" / f"{id_artikel}.txt").write_text(artikel + "\n", encoding="utf-8")
            (args.output / "acuan" / f"{id_artikel}.txt").write_text(acuan + "\n", encoding="utf-8")
            writer.writerow([id_artikel, baris_sumber, REPO_ID, REVISION,
                             FILENAME, args.seed, checksum])

    print(f"{len(sampel)} pasangan artikel dan acuan disimpan di {args.output}")


if __name__ == "__main__":
    main()
