# AI-Powered Smart Retail & Customer Intelligence Platform

A single deployed system that recognizes returning customers via face
recognition, classifies product images, analyzes review/chat sentiment, and
answers FAQs via a hybrid chatbot — all exposed through one production-style
FastAPI service.

This repo maps directly to the Week 6 syllabus:

| Syllabus Topic | Project Module |
|---|---|
| OpenCV basics | `app/utils/cv_utils.py` |
| Image classification | Product category classifier (`/classify-product`) |
| Face recognition | Customer recognition & visit logging (`/recognize-face`) |
| Text preprocessing | `app/utils/text_utils.py` |
| Sentiment analysis | `/analyze-sentiment` |
| Chatbot basics | `/chatbot` |
| ML pipelines | `app/services/pipeline.py` |
| Pickle / Joblib | All models serialized under `models/` |
| FastAPI | `app/main.py` + routers |
| API deployment | `Dockerfile` + `.github/workflows/deploy.yml` |

---

## 1. Quick Start (VS Code / local machine)

```bash
# 1. Clone/unzip and enter the project
cd smart-retail-ai

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the bundled synthetic demo dataset
#    (product images, labeled reviews, chatbot intents)
python scripts/generate_sample_data.py

# 5. Train and serialize all models
python scripts/train_all_models.py

# 6. Run the API
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for interactive Swagger docs (auto-generated
by FastAPI). Every endpoint (except `/`, `/health`) requires an `x-api-key`
header — the default dev key is `dev-secret-key-change-me` (see `.env.example`).
Click "Authorize" in Swagger and paste the key, or pass it manually in Postman.

To skip auth entirely during local development: `set DISABLE_AUTH=true`
(or add it to a `.env` file) before starting uvicorn.

### VS Code tips
- Open the folder in VS Code, select the `.venv` interpreter (bottom-right, or
  `Ctrl+Shift+P` → "Python: Select Interpreter").
- The `notebooks/*.py` files use `# %%` cell markers — install the **Jupyter**
  or **Python** extension and VS Code will let you run them cell-by-cell like
  a notebook, no `.ipynb` conversion needed.

---

## 2. What's in the bundled demo dataset (and how to use a real one)

`scripts/generate_sample_data.py` creates **synthetic** data so the entire
pipeline runs immediately without downloading anything. Before treating this
as a "real" capstone submission, swap in real data:

| Module | Bundled demo data | Real dataset to swap in |
|---|---|---|
| Product classifier | Synthetic color-block images, 5 classes | Fashion-MNIST or Kaggle "Retail Product Checkout Dataset" |
| Sentiment model | Template-generated reviews | Kaggle "Women's E-Commerce Clothing Reviews" or an Amazon Reviews subset |
| Chatbot | Custom `data/intents.json` (24 intents) | Already original work — extend with more intents as needed |
| Face recognition | **Not synthesized** (see below) | Real, consenting photos only |

See `notebooks/01_image_classifier_training.py` and
`notebooks/03_sentiment_model_training.py` for documented upgrade paths to
MobileNetV2 (TensorFlow) and DistilBERT (HuggingFace) respectively.

### Enrolling faces (required before `/recognize-face` works)
Face recognition **cannot** be demoed with synthetic images — Haar-cascade
detection requires genuine facial structure. To enroll:

1. Create `data/sample_faces/<customer_id>/` for each person.
2. Add 3–5 clear front-facing JPG/PNG photos of that **consenting** person.
3. Re-run `python scripts/train_all_models.py`.

Full instructions are written to `data/sample_faces/README.md` automatically.

---

## 3. API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/recognize-face` | Upload an image → returns customer ID/status, logs the visit |
| `POST` | `/classify-product` | Upload a product image → returns category + confidence |
| `POST` | `/analyze-sentiment` | `{"text": "..."}` → returns Positive/Negative/Neutral + confidence |
| `POST` | `/chatbot` | `{"message": "..."}` → returns bot reply + matched intent |
| `GET` | `/dashboard/stats` | Aggregate visit/sentiment/chat stats (for a simple frontend chart) |
| `GET` | `/health` / `/` | Health check + which models are currently loaded |

All endpoints (except health checks) require header: `x-api-key: <API_KEY>`.

### Example requests

```bash
curl -X POST http://localhost:8000/analyze-sentiment \
  -H "x-api-key: dev-secret-key-change-me" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product exceeded my expectations!"}'

curl -X POST http://localhost:8000/chatbot \
  -H "x-api-key: dev-secret-key-change-me" \
  -H "Content-Type: application/json" \
  -d '{"message": "what is your return policy"}'

curl -X POST http://localhost:8000/classify-product \
  -H "x-api-key: dev-secret-key-change-me" \
  -F "file=@data/products/shoes/shoes_000.png"
```

---

## 4. Running Tests

```bash
pytest tests/ -v
```

Covers health checks, sentiment (positive/negative/validation), chatbot
(rule-based match, ML fallback, gibberish fallback), product classification
(valid + rejected content-type), face recognition error handling, dashboard
stats shape, and API-key auth enforcement.

---

## 5. Docker Deployment

```bash
docker build -t smart-retail-ai .
docker run -p 8000:8000 -e API_KEY=your-real-secret smart-retail-ai
```

The image generates demo data and trains all models **at build time**, so
`docker run` gives you a fully working API immediately. Visit
`http://localhost:8000/docs`.

### Deploying to a cloud provider
- **Render / Railway**: connect the repo, they'll detect the `Dockerfile`
  automatically. Set `API_KEY` as an environment variable in the dashboard.
- **Google Cloud Run**: `gcloud run deploy --source .`
- **AWS EC2**: install Docker, `git clone`, then run the two commands above.

### CI/CD
`.github/workflows/deploy.yml` lints, generates data, trains models, runs
tests, and builds the Docker image on every push to `main`. Add a
registry-push + deploy step (commented in the workflow file) for full
auto-deploy.

---

## 6. Project Structure

```
smart-retail-ai/
  app/
    main.py                 # FastAPI entrypoint
    config.py                # paths, API key, thresholds
    schemas.py                # Pydantic request/response models
    routers/                  # vision.py, nlp.py, chatbot.py, dashboard.py
    services/                  # cv_service.py, nlp_service.py, chatbot_service.py, pipeline.py
    utils/                      # cv_utils.py, text_utils.py, auth.py, storage.py
  models/                        # generated: product_classifier.pkl, face_recognizer.yml, etc.
  notebooks/                       # training walkthroughs + upgrade paths (MobileNetV2, DistilBERT)
  data/                              # reviews.csv, intents.json, products/, sample_faces/
  tests/test_endpoints.py             # pytest suite
  scripts/
    generate_sample_data.py            # creates synthetic demo dataset
    train_all_models.py                 # trains + serializes all 4 models
  logs/                                  # customer_visits.csv, reviews_log.csv, chat_logs.csv (runtime)
  Dockerfile
  requirements.txt
  .github/workflows/deploy.yml
```

---

## 7. Ethics Note: Facial Recognition in Retail (for your report)

Include a discussion covering:
- **Consent**: customers should be informed and opt in before facial data is
  captured/stored; this demo only stores model weights derived from photos,
  never raw images in a persistent customer-facing store.
- **Data privacy**: face embeddings are biometric data in many jurisdictions
  (e.g., GDPR, BIPA) — access controls, retention limits, and deletion
  requests need to be supported in any real deployment.
- **Bias**: face-recognition accuracy has historically varied across
  demographic groups; evaluate accuracy per subgroup, not just in aggregate,
  before deploying.
- **Purpose limitation**: using recognition for loyalty analytics is a
  narrower, more defensible use case than, say, covert tracking — the system
  design and any customer-facing disclosure should reflect that.

---

## 8. Rubric Coverage Checklist

- [x] Model accuracy per module (see training output / `classification_report`)
- [x] Code quality & unified pipeline (`app/services/pipeline.py`)
- [x] API design & docs (FastAPI + auto Swagger at `/docs`)
- [x] Ethics/tradeoffs discussion (Section 7 above — expand in your final report)
- [x] Deployment (Dockerfile + CI workflow)
- [x] Automated tests (`tests/test_endpoints.py`)
