# Uji Model Hari 2 — RingkasBencana

## Skenario pengujian

- Model: `cahya/bert2bert-indonesian-summarization`
- Perangkat: CPU laptop melalui Ubuntu/WSL
- Input: dua paragraf pertama berita BNPB tentang banjir di Sumatera Utara
- Sumber: https://www.bnpb.go.id/berita/banjir-tujuh-wilayah-sumut-penanganan-warga-terdampak-terus-dilakukan

## Hasil percobaan pertama

- Waktu memuat model: 267,40 detik, termasuk pengunduhan bobot model.
- Waktu inferensi: 1,81 detik untuk satu berita.

Ringkasan model:

> jakarta - penanganan banjir yang melanda tujuh kabupaten / kota di provinsi sumatera utara ( sumut ) terus dilakukan oleh pemerintah daerah bersama unsur terkait.

## Evaluasi singkat

Model mempertahankan lokasi, jumlah wilayah terdampak, dan informasi bahwa
penanganan masih berlangsung. Ringkasan melewatkan tanggal kejadian
1–2 Desember 2026 serta angka dampak, yaitu 4.715 KK dan 4.504 rumah.

Uji ini menunjukkan bahwa model bisa menghasilkan ringkasan secara lokal di CPU.
