# Data ingestion and OCR decisions

Status note: 2026-12-26. This records the implementation and discussion to date for review; it is not a claim that OCR quality has been fully validated.

## Problem

Scanned PDFs lacked a reliable text layer. OCR needed to support Marathi and English without hard-coded paths or oversized file reads.

## Approach

- Extract native PDF text first; run OCR only below 50 characters.
- Use Tesseract `mar+eng` at 300 DPI and full-page mode.
- Configure `TESSDATA_DIR` and `TESSERACT_CMD` through environment variables.
- Read only the configured limit plus one byte and reject oversized files.
- Keep OCR text unchanged.

## Why this approach

- Native text is faster and more accurate for digital PDFs.
- The 50-character check handles image and weak-text pages while avoiding unnecessary OCR.
- Marathi and English language packs cover the application's document needs.
- Environment variables keep the OCR setup portable.
- Unchanged OCR text avoids corrupting Devanagari word boundaries with heuristics.
- The extra byte prevents unbounded reads while reliably detecting oversized files.

## Review notes

- The 50-character threshold is unvalidated.
- `TESSERACT_CMD` and the PyMuPDF OCR path need compatibility confirmation.
- OCR quality and warning behavior need a representative document test.

## Verification performed

- Settings and ingestion modules compile.
- `TESSERACT_CMD`, `pytesseract`, and Pillow load correctly.
- Tesseract returned version `5.4.0.20240606`.
- No OCR quality corpus test was run.
