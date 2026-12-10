import argparse
import csv
import re
from math import ceil
from pathlib import Path
from time import perf_counter

from rouge_score import rouge_scorer

from model.inference import MAX_INPUT_TOKENS, muat_model, ringkas, ringkas_chunking


def lead_2(teks):
    # Pisahkan akhir kalimat yang diikuti spasi, termasuk jeda antarparagraf.
    kalimat = re.split(r"(?<=[.!?])\s+", teks.strip(), maxsplit=2)
    return " ".join(kalimat[:2])


def main():
    parser = argparse.ArgumentParser(description="Evaluasi ringkasan berita.")
    parser.add_argument("--data", type=Path, default=Path("data/uji_awal"))
    parser.add_argument("--output", type=Path, default=Path("experiments/hasil_rouge.csv"))
    parser.add_argument("--chunking", action="store_true", help="Uji ringkasan artikel panjang secara bertahap.")
    args = parser.parse_args()

    artikel = {path.stem: path for path in (args.data / "artikel").glob("*.txt")}
    acuan = {path.stem: path for path in (args.data / "acuan").glob("*.txt")}
    if not artikel:
        parser.error(f"Tidak ada artikel .txt di {args.data / 'artikel'}")
    if artikel.keys() != acuan.keys():
        parser.error(
            f"Tanpa acuan: {sorted(artikel.keys() - acuan.keys())}. "
            f"Tanpa artikel: {sorted(acuan.keys() - artikel.keys())}."
        )

    print("Memuat model di CPU...", flush=True)
    tokenizer, model = muat_model()
    metrik = ("rouge1", "rouge2", "rougeL")
    scorer = rouge_scorer.RougeScorer(metrik, use_stemmer=False)
    hasil = []
    jumlah_terpotong = 0
    metode_model = ringkas_chunking if args.chunking else ringkas

    for nomor, id_artikel in enumerate(sorted(artikel), start=1):
        teks = artikel[id_artikel].read_text(encoding="utf-8-sig").strip()
        referensi = acuan[id_artikel].read_text(encoding="utf-8-sig").strip()
        if not teks or not referensi:
            parser.error(f"Artikel atau acuan kosong: {id_artikel}")

        jumlah_token = len(tokenizer.tokenize(teks)) + tokenizer.num_special_tokens_to_add()
        melebihi_batas = jumlah_token > MAX_INPUT_TOKENS
        terpotong = melebihi_batas and not args.chunking
        token_khusus = tokenizer.num_special_tokens_to_add()
        jumlah_chunk = ceil((jumlah_token - token_khusus) / (MAX_INPUT_TOKENS - token_khusus)) if args.chunking else 1
        jumlah_terpotong += int(terpotong)
        print(f"[{nomor}/{len(artikel)}] {id_artikel} ({jumlah_token} token, {jumlah_chunk} chunk)", flush=True)

        mulai = perf_counter()
        ringkasan_model = metode_model(teks, tokenizer, model)
        durasi_model = (perf_counter() - mulai) * 1000

        mulai = perf_counter()
        ringkasan_baseline = lead_2(teks)
        durasi_baseline = (perf_counter() - mulai) * 1000

        for metode, ringkasan, durasi in (
            ("model_chunking" if args.chunking else "model", ringkasan_model, durasi_model),
            ("lead2", ringkasan_baseline, durasi_baseline),
        ):
            skor = scorer.score(referensi, ringkasan)
            hasil.append([
                id_artikel,
                metode,
                *(f"{skor[nama].fmeasure:.4f}" for nama in metrik),
                f"{durasi:.2f}",
                ringkasan,
                jumlah_token,
                terpotong,
                jumlah_chunk if metode != "lead2" else 0,
            ])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "metode", "rouge1_f1", "rouge2_f1", "rougeL_f1",
                         "latency_ms", "ringkasan", "input_tokens", "input_terpotong", "jumlah_chunk"])
        writer.writerows(hasil)
    print(f"{len(hasil)} baris evaluasi disimpan ke {args.output}")
    print(f"Artikel terpotong oleh model: {jumlah_terpotong}/{len(artikel)}")


if __name__ == "__main__":
    main()
