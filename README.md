# Hindi ↔ Maithili Neural Machine Translation

A bidirectional translation system between Hindi and Maithili, combining a
sequence-to-sequence architecture with knowledge graph embeddings (TransE +
RotatE), trained from scratch and served through a full-stack web app.

**Live demo:** _add your Render URL here once deployed_

## Project structure

```
backend/     FastAPI app — serves both the translation API and the frontend
frontend/    Dashboard, translator UI, code viewer, methodology, metrics
render.yaml  Deployment config for Render (no Docker needed)
```

## Running locally

```bash
cd backend
python -m venv venv
venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** — this single server serves the entire
site (dashboard, translator, etc.) and the API together.

## Deploying (Render, free tier, no Docker)

1. Push this repo to GitHub
2. On [render.com](https://render.com), click **New +** → **Blueprint**
3. Connect this repo — Render will detect `render.yaml` automatically and
   configure everything (build command, start command, free plan)
4. Deploy — you'll get a public URL serving the whole project

## Tech stack

- **Model:** PyTorch, encoder-decoder, multi-head attention
- **Knowledge graph:** PyKEEN (TransE + RotatE embeddings)
- **Backend:** FastAPI
- **Frontend:** Plain HTML/CSS/JS, no build step
- **Evaluation:** BLEU, chrF, chrF++, WER, CER, METEOR

## Evaluation results

| Direction | BLEU | chrF | WER | METEOR |
|---|---|---|---|---|
| Hindi → Maithili | 37.1 | 49.7 | 0.53 | 0.53 |
| Maithili → Hindi | 23.3 | 43.2 | 0.61 | 0.43 |

Full metrics and charts are on the site's Metrics page.
