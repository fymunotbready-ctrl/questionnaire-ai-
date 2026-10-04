# Questionnaire Autopilot

Answers customer security questionnaires from your own policy documents.
Every answer cites its source; anything not covered is flagged "Needs human" instead of guessed.

## Run (Codespaces or any Linux machine)
```
pip install -r requirements.txt
curl -fsSL https://ollama.com/install.sh | sh
nohup ollama serve > ollama.log 2>&1 &
ollama pull llama3.2:3b
export APP_KEY=your-long-secret
python -m uvicorn app:app --port 8000
```
Try it with `sample_policy.txt` and `sample_questionnaire.csv` (questions 6 and 7 are not covered and should be flagged).

## How it works
Hybrid search (BM25 + embeddings, rank fusion) -> local LLM answers only from retrieved excerpts -> low-relevance questions are never sent to the model -> Excel export with answers, confidence and sources.
