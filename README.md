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
- `/login.html` has Log in and Sign up tabs. The pages live in `pages/` and are served by FastAPI itself; the app page is sent only after the session cookie is verified; signed-out visitors get a server redirect to login and never receive the page.
- Passwords are hashed with scrypt. Sessions are signed, HTTP-only cookies valid for 7 days.
- All data keys are prefixed with the user's id (`u:<id>:...`), so users cannot read each other's documents, vectors or logs.

## Deleting data
- Delete any uploaded file from the Documents list in the app (removes its text and vectors).
- `DELETE /api/auth/account` removes the account and everything it owns.

## Uploads and limits
- Files are read in the browser (PDF, DOCX, TXT, MD) and only the extracted text is sent to the server in small pieces, so large files are not blocked by request-size caps.
- Per file: 50 MB (`MAX_FILE_MB`). Per account: 50 MB of uploaded files (`MAX_ACCOUNT_MB`). The usage bar in the account menu and each document's size use the original file size. The search index is allowed up to 3x the account limit.
- Scanned PDFs have no text layer and need OCR first.

## How answers are found
1. Text is read with its line breaks, page numbers and repeating headers/footers are removed, and it is cut into passages of up to ~1000 characters. Lines and sentences stay whole, passages never mix two sections, and each one carries its section heading (for example "4.5 YOLO").
2. Search combines meaning (embeddings) and keywords (BM25), fused by rank.
3. The top candidates are re-scored by NVIDIA's hosted reranker (`RERANK_MODEL`, set `RERANK=0` to disable; if it is unavailable search falls back automatically), near-duplicates are dropped, and the best 6 go to the model.
4. Whole-document requests ("summarize the main ideas", "summarize unit 1", "summarize module 3") skip the passage search: the app picks the named file or unit/module, splits it into parts, summarises the parts in parallel and merges them. Very large selections are sampled evenly. Topic questions such as "key points of NVMe" still use normal search with a wider window.
5. When you ask for an image, diagram, figure or chart, the app shows pictures from the matching pages. Large pictures in PDFs are cropped in the browser at upload time (up to 60 per file; logos and repeated header images are skipped), stored as small JPEGs, and matched by page and by the text next to them. Pictures in Word files are extracted too; Word has no fixed pages, so they are matched by the text around them.
6. If nothing is relevant the app says so instead of guessing. Answers cite passages as [1], [2].

## Answer length
The answer follows your wording: "long / detailed / in depth / essay / step by step" gives roughly 900-1300 words from more passages, "in 500 words" aims for that length, "briefly / in one line" gives 2-4 sentences, and anything else gets a complete answer of normal length. If a long answer hits the model's limit it says so and you can ask it to continue. Long answers are slower, so keep the function time limit at 60 seconds or more.

## Models
- Embeddings: `nvidia/nemotron-3.5-embed-1b` (`EMBED_MODEL`), shortened to `EMBED_DIM` (default 1024). NVIDIA retires models from time to time (HTTP 410), so set `EMBED_MODEL` to a current one if that happens and re-upload documents.
- Open `/api/health` to check configuration, storage, embeddings and the reranker.

## Run locally
```
pip install -r requirements.txt
uvicorn main:app --reload
```
Set the environment variables first. Open http://localhost:8000
(the session cookie is marked secure; modern browsers still accept it on localhost).
