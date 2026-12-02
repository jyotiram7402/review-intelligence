# Customer Review Intelligence

Multimodal analysis of customer reviews (text, voice and image) that separates genuine feedback from fake and AI-generated reviews, finds out what customers actually say about each product aspect, turns praise into advertisement content and turns complaints into a prioritized action list.

## Overview

```mermaid
flowchart TD
    A[Customer reviews<br/>text, voice, image] --> B[Preprocessing<br/>clean text, transcribe audio, prepare image]
    B --> C[Feature extraction<br/>RoBERTa, Whisper + Wav2Vec 2.0, CLIP ViT]
    C --> D[Multimodal fusion<br/>gated fusion + cross-modal consistency]
    D --> E{Authentication}
    E -->|fake / AI-generated| F[Filtered out]
    E -->|genuine| G[Sentiment + aspect-based sentiment]
    G -->|positive| H[Extract benefits<br/>generate ad content]
    G -->|negative| I[Verify complaint<br/>score severity, prioritize]
    I --> J[Suggest corrective measures]
    H --> K[Report, API and dashboard]
    J --> K
```

| Stage | What it does | Models |
|---|---|---|
| Preprocessing | Cleans text, loads and trims audio, transcribes speech, normalizes images | Whisper |
| Feature extraction | Embeddings per modality | RoBERTa, Wav2Vec 2.0, CLIP ViT-B/32 |
| Fusion | Fixed-size multimodal vector with a modality mask, text-voice and text-image consistency scores | Gated fusion network |
| Authentication | AI-generated text detection and fake review detection | RoBERTa detector, stylometry, behavioural signals, optional trained head |
| Sentiment | Overall and aspect-based sentiment | Twitter-RoBERTa, DeBERTa-v3 ABSA |
| Positive reviews | Ranks praised aspects, picks testimonials, writes ad copy | FLAN-T5 |
| Negative reviews | Groups grievances by product and aspect, checks image evidence, scores severity, recommends measures | CLIP zero-shot defect check |

### Authenticity signals

- **AI-generated:** transformer detector score combined with stylometry (uniform sentence lengths, template phrases, lack of informal markers).
- **Fake:** near-duplicate reviews, star rating that contradicts the text, promotional spam, voice or image that does not match the text, many reviews from one reviewer on the same product. The signals are combined with a noisy-OR.
- **Trained head (optional):** a gated multimodal classifier trained on labelled data, blended with the signals above.

### Complaint severity

```
severity = 0.45 * frequency + 0.25 * intensity + 0.20 * critical_terms + 0.10 * verification
```

- **Frequency:** how many genuine reviews report the same issue.
- **Intensity:** how negative those reviews are.
- **Critical terms:** safety words such as fire, smoke or overheating.
- **Verification:** whether a photo or voice note backs up the complaint.

Issues are ranked as `critical`, `high`, `medium` or `low`. Any safety term raises an issue to at least `high`.

## Project structure

```
.
├── configs/                  YAML configurations (full and lite)
├── data/samples/             Sample review dataset
├── src/review_intel/
│   ├── preprocessing/        Text, audio and image preparation
│   ├── features/             RoBERTa, Whisper, Wav2Vec 2.0 and CLIP encoders
│   ├── fusion/               Multimodal fusion, consistency check, gated network
│   ├── analysis/             Sentiment, ABSA, AI and fake detection, visual check
│   ├── insights/             Ad generation, complaint prioritization, measures
│   ├── training/             Authenticity head training
│   ├── api/                  FastAPI service
│   ├── dashboard/            Streamlit dashboard
│   ├── pipeline.py           End-to-end orchestration
│   ├── factory.py            Builds the pipeline from configuration
│   └── cli.py                Command line interface
├── tests/                    Unit and integration tests
├── Dockerfile
└── docker-compose.yml
```

## Getting started

Requires Python 3.10 or newer and `ffmpeg` for compressed audio formats.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Two configurations are provided:

- **`configs/default.yaml`** uses the full transformer models. They download from Hugging Face on first run, about 3 GB.
- **`configs/lite.yaml`** runs on CPU in seconds with lexicon and hashing backends. Use it for quick checks and tests.

## Usage

### Command line

```bash
review-intel --config configs/lite.yaml analyze data/samples/reviews.csv -o outputs/report.json
review-intel --config configs/default.yaml analyze data/samples/reviews.csv
```

Input files can be CSV, JSON or JSONL with these columns: `review_id`, `product_id`, `text`, `rating`, `reviewer_id`, `audio_path`, `image_path`. Media paths are resolved relative to the input file.

### REST API

```bash
uvicorn review_intel.api.main:app --reload
```

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status |
| POST | `/v1/reviews/analyze` | Batch of text reviews as JSON |
| POST | `/v1/reviews/upload` | Single review as multipart form with optional `audio` and `image` files |

Interactive docs are available at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/v1/reviews/analyze \
  -H "Content-Type: application/json" \
  -d '{"reviews": [{"review_id": "1", "product_id": "X1", "text": "Battery overheats while charging", "rating": 1}]}'
```

### Dashboard

```bash
streamlit run src/review_intel/dashboard/app.py
```

The dashboard accepts the sample dataset, an uploaded file or a single review with voice and photo. It shows authenticity results, sentiment and aspect charts, generated advertisements and the prioritized complaint list with recommended measures.

Set the `REVIEW_INTEL_CONFIG` environment variable to choose the configuration for the API and the dashboard.

### Docker

```bash
docker compose up --build
```

The API runs on port 8000 and the dashboard on port 8501.

## Training the authenticity head

Prepare a labelled file with a `text` column and a `label` column. Optional columns are `audio_path`, `image_path`, `rating` and `reviewer_id`. Accepted labels:

- `genuine`, `real`, `OR`
- `fake`, `spam`, `deceptive`
- `ai_generated`, `CG`

The Fake Reviews Dataset (Salminen et al., 2022) works as-is.

```bash
review-intel --config configs/default.yaml train-authenticity data/raw/fake_reviews.csv -o artifacts/authenticity_head.pt --epochs 20
```

Then set `models.authenticity_head: artifacts/authenticity_head.pt` in the configuration. The head must be trained with the same encoders that are used at inference.

## Configuration

All thresholds, model names, aspect keywords, critical terms and corrective measures can be changed in YAML. See [configs/default.yaml](configs/default.yaml) for the main options. Aspect lexicons and measures default to the catalog in `src/review_intel/catalog.py`.

## Testing

```bash
pytest
ruff check src tests
```

The tests use the lite backends, so they run without downloading models.

## Output

The report contains:

- **`summary`:** counts of genuine, fake and AI-generated reviews, plus sentiment and aspect distributions for genuine reviews.
- **`reviews`:** per-review sentiment, aspect sentiments, authenticity probabilities and signals, cross-modal consistency and visual findings.
- **`advertisements`:** headline, tagline, body, highlights and testimonials for each product.
- **`complaints`:** issues ranked by severity, with priority, grievance count, critical terms, sample complaints and recommended measures.
