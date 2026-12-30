# Alumnx AI Labs assistant

## Run
    pip install -r requirements.txt
    cp .env.example .env    # fill in the three values
    uvicorn app:app --env-file .env
Open http://localhost:8000. For the dashboard, type the admin password in the message box and press Dashboard.

## Deploy
Use the Dockerfile on any container host (Render, Railway, etc). Set the three variables there. Mount a persistent disk and set DATA_DIR to it, or history is lost on redeploy. Run one instance.

## Architecture
```mermaid
flowchart TD
  U[WhatsApp-style web chat] --> API[FastAPI agent]
  A[Admin: PDF DOCX TXT] --> I[Extract, chunk, embed] --> DB[(SQLite)]
  API -->|question| R[Retrieval tool: cosine search] --> DB
  R --> L[Gemini: answer, category, sentiment]
  API -->|resume| P[Gemini: profile] --> M[Alumnx MCP: resume + keyword search] --> K[Gemini: rank and explain]
  L --> DB
  K --> DB
  DB --> D[Dashboard: questions, feedback, tokens, cost]
```

## Choices
- SQLite and numpy: the knowledge base is small, so a vector database adds nothing.
- One LLM call returns answer, category and sentiment, which lowers cost.
- Jobs: merge resume and keyword searches, then rerank. Links come only from the portal.
- Security: resume file is not stored, emails and phone numbers are redacted, post_job is never called, secrets live in environment variables.
- Limits: no rate limiting; embedding tokens are estimated; scanned PDFs are not read.
# alumnx-fde-agent
