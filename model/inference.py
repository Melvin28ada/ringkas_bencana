import argparse
from pathlib import Path
from time import perf_counter

import torch
from transformers import BertTokenizer, EncoderDecoderModel

MODEL_ID = "cahya/bert2bert-indonesian-summarization"
MODEL_REVISION = "2be9212d2b3fb688c461406853bebf54715d635f"


def main():
    parser = argparse.ArgumentParser(description="Ringkas berita dari file teks.")
    parser.add_argument("artikel", type=Path)
    args = parser.parse_args()

    try:
        teks = args.artikel.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"Gagal membaca berita: {error}\n")

    if not teks:
        parser.exit(1, "File berita kosong.\n")

    print("Memuat model di CPU...", flush=True)
    mulai = perf_counter()
    tokenizer = BertTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = EncoderDecoderModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model.eval()
    waktu_muat = perf_counter() - mulai

    mulai = perf_counter()
    input_model = tokenizer(teks, return_tensors="pt", truncation=True, max_length=512)

    with torch.inference_mode():
        hasil = model.generate(
            **input_model,
            decoder_start_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            pad_token_id=tokenizer.pad_token_id,
            max_new_tokens=80,
            num_beams=2,
            do_sample=False,
        )

    ringkasan = tokenizer.decode(hasil[0], skip_special_tokens=True)
    waktu_inferensi = perf_counter() - mulai
    print(f"\nRingkasan\n{ringkasan}")
    print(f"\nWaktu memuat model: {waktu_muat:.2f} detik")
    print(f"Waktu inferensi: {waktu_inferensi:.2f} detik")


if __name__ == "__main__":
    main()
