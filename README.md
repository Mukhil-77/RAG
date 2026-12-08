# StudyRAG

Multi-user document Q&A. Each person signs up, uploads their own files, and only ever sees their own data.

## Environment variables
| Name | Purpose |
|---|---|
| `NVIDIA_API_KEY` | LLM + embeddings (nvapi-...) |
| `AUTH_SECRET` | Long random string that signs login cookies. Generate: `python -c "import secrets;print(secrets.token_hex(32))"` |
| `KV_REST_API_URL`, `KV_REST_API_TOKEN` | Upstash Redis REST credentials (or `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN`) |

Optional: `LLM_MODEL`, `LLM_FAST_MODEL`, `EMBED_MODEL`, `MIN_COSINE` (default 0.30), `NVIDIA_THINKING=1`.

## Pages and accounts
- `/login.html` has Log in and Sign up tabs; `/` is the app and redirects to login when signed out.
- Passwords are hashed with scrypt. Sessions are signed, HTTP-only cookies valid for 7 days.
- All data keys are prefixed with the user's id (`u:<id>:...`), so users cannot read each other's documents, vectors or logs.

## Deleting data
- Delete any uploaded file from the Documents list in the app (removes its text and vectors).
- `DELETE /api/auth/account` removes the account and everything it owns.

## Limits
- Per-file and per-account upload limits default to 50 MB each (`MAX_FILE_MB`, `MAX_ACCOUNT_MB`). The host may cap a single request body lower (about 4.5 MB on serverless platforms).
- Scanned PDFs need OCR before upload.
