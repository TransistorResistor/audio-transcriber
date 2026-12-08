# Implementation checklist

- [x] Phase 0 — Install Windows wheels, verify CPU speech inference, MP3/MP4 decoding and FLAC round trip.
- [x] Phase 0 — Verify actual CUDA FP16 inference with CUDA 12 cuBLAS and cuDNN 9.
- [x] Phase 1 — File transcription, audio stream selection, progress, cancellation and session output.
- [x] Phase 2 — WASAPI loopback, FLAC recording, rolling windows and backlog handling.
- [x] Phase 3 — Persistent vocabulary, correction history and live editing.
- [x] Phase 4 — PDF previews, vocabulary and optional OCR integration.
- [x] Phase 5 — Spoken references, lexical tracking and manual slide events.
- [x] Phase 6 — Session review, audio playback, alignment, refinement and exports.
- [ ] Evaluate correction transfer, latency, terminology accuracy and slide alignment against a long recorded technical presentation.
- [ ] Verify optional OCR on a scanned slide deck with local Tesseract language data.
- [ ] Benchmark optional Nemotron 3 speaker diarisation on the A4500, including long recordings and overlapping voices.
