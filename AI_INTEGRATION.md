# Sheldon AI API — chat generation

## What works

The FastAPI application exposes two authenticated AI endpoints. They use the existing Supabase identity, chats and messages. The AI layer adds no separate conversation store. See [the main README](README.md) for the rest of the backend.

| Method | Path | Purpose |
|---|---|---|
| GET | `/ai/models` | Read allowed model names and the server default |
| POST | `/chats/{chat_id}/generate` | Generate and save one question and answer in an existing chat |

`src/routers/ai.py` injects the authenticated user and repositories. `src/ai/service.py` checks ownership, orders history, calls a single async provider and saves the result. `src/ai/images.py` validates uploads. The providers apply the shared Sheldon AI instructions separately from the conversation.

**Verification status.** Both providers passed direct text and image checks. The integration tests use mock repositories. Live Supabase authentication, permissions and persistence remain unverified because this workspace lacked `SUPABASE_URL` and `SUPABASE_KEY`. Startup and Swagger can work without those values.

## Local setup

Use Python 3.12 and run these commands from the repository root in PowerShell. Create the virtual environment only if missing. Prepare the backend `.env` described below before starting Uvicorn. The existing manifest pins uvloop, which cannot run on Windows. The commands below skip only that entry in memory.

```powershell
if (!(Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\Activate.ps1
$pins = Get-Content requirements.txt | Where-Object { $_ -notmatch '^uvloop==' }
python -m pip install @pins
python -m pytest -q
python -m uvicorn src.main:app --host 127.0.0.1 --port 8000 --loop asyncio
```

On macOS or Linux, activate the virtual environment and use `python -m pip install -r requirements.txt`. The API runs at `http://127.0.0.1:8000` with Swagger at [localhost/docs](http://127.0.0.1:8000/docs). Integration tests use mocks. They require neither a live database nor live AI calls.

Keep credentials in the backend's ignored `.env`. Never include the file in Git or share server credentials with the browser.

| Variable | Use |
|---|---|
| `SUPABASE_URL`, `SUPABASE_KEY` | Required for live authentication and persistence. Ask Eren for the development configuration. |
| `GEMINI_API_KEY` | Required for Gemini. Use a confirmed Free Tier project. The server cannot determine the key's billing tier. See [Google pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite). |
| `GEMINI_MODEL` | Defaults to `gemini-3.5-flash-lite`. Must match the listed cloud model. |
| `OLLAMA_BASE_URL` | Defaults to `http://localhost:11434`. Use a loopback address on the API host. The AI code reads this variable independently of Ollama's `OLLAMA_HOST`. |
| `OLLAMA_MODEL` | Defaults to `qwen3.5:9b`. Must match the listed local model. |
| `AI_DEFAULT_MODEL` | Optional. Defaults to `qwen3.5:9b` to keep requests local unless configured otherwise. |

For local generation, install [Ollama](https://ollama.com/download) on the API host. Start the Ollama app or run `ollama serve` if it is stopped. Confirm that `ollama list` shows the installed local `qwen3.5:9b` model. If missing, arrange installation with the machine owner. The backend never downloads models. Local thinking is off. The model list describes supported choices even if the corresponding service is offline.

Provider deadlines are 60 seconds for Gemini and 120 seconds for Ollama, including local model loading. Allow extra time for authentication, history and persistence. Neither provider automatically retries or switches services.

## Frontend integration — Veselin

Use the existing `POST /auth/login` flow. Send `Authorization: Bearer <access_token>` on both endpoints. For POST, send `Content-Type: application/json`. Use a chat ID from `POST /chats/create` or `GET /chats/all`. Never submit user IDs, history, prompts for the system role, keys or provider URLs.

### GET /ai/models

```json
{
  "data": {
    "default_model": "qwen3.5:9b",
    "models": [
      {"model": "qwen3.5:9b", "provider": "ollama"},
      {"model": "gemini-3.5-flash-lite", "provider": "gemini"}
    ]
  }
}
```

Show the selected model before sending. Selecting Gemini sends the current content, any attached image and the chat's text history to Google, including earlier locally generated turns. There is no automatic failover.

### POST /chats/d512ca2e-7273-434f-be06-0303ee180bcb/generate

Generate a UUID v4 with `crypto.randomUUID()` once per new send. Retain the same `request_id` and payload for retries. Wait for the previous response before sending another question in that chat. Different IDs can run concurrently and see the same earlier history. Omit `model` to use the server default. Text is limited to 16,000 characters.

```json
{
  "request_id": "0748a8b5-31d5-47cf-a951-3e6ba4ca7121",
  "model": "qwen3.5:9b",
  "content": "What is the capital of Bulgaria?"
}
```

An example HTTP 200 response follows. Render `data.text` as text, show `data.model` and use the returned message IDs for reconciliation. Gemini may return a versioned model name. Use only a name from `GET /ai/models` for the next request. The API has already saved both rows.

```json
{
  "data": {
    "chat_id": "d512ca2e-7273-434f-be06-0303ee180bcb",
    "request_id": "0748a8b5-31d5-47cf-a951-3e6ba4ca7121",
    "request_message_id": "b8c528b9-d24e-58d5-be3c-d0809ce3e17b",
    "message_id": "19a6629f-431b-50e8-bac5-5a654d142c0b",
    "text": "Sofia.",
    "model": "qwen3.5:9b",
    "input_tokens": 180,
    "output_tokens": 3,
    "total_tokens": 183
  }
}
```

### Optional image

Use a single `image` object with standard Base64 and no data URL prefix. For `FileReader.readAsDataURL`, keep only the part after the first comma. The example uses a one-pixel blue PNG. A caption is optional when a picture is present.

```json
{
  "request_id": "bd0f1b1a-6de2-43fa-8187-26301c0bfb8f",
  "model": "gemini-3.5-flash-lite",
  "content": "Какъв е цветът?",
  "image": {
    "mime_type": "image/png",
    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
  }
}
```

Only static PNG, JPEG and WebP files are supported (`image/png`, `image/jpeg`, `image/webp`). Limits are 5 MiB decoded, 16 million pixels and 7 MiB for the whole JSON request. The server verifies format and decodes pixels. Keep the Pillow pin when installing. WebP size checks use Pillow 13's internal header reader before allocating a canvas. Retest this when upgrading. The selected provider receives the original bytes, so remove sensitive metadata before uploading. No file URLs, audio, video or PDFs.

### Errors

Read the HTTP status and `detail`, for example `{"detail":"provider_rate_limit"}`.

| HTTP | Examples and action |
|---|---|
| 401 | `unauthenticated` — refresh the session or sign in again |
| 403 / 404 | `chat_forbidden` / `chat_not_found` — check the selected chat |
| 409 | `request_in_progress` — wait for the pending response. |
| 409 | `request_already_saved` — the question is stored. Check whether an answer exists before resending. |
| 413 | `image_too_large`, `request_too_large` — reduce dimensions or size |
| 415 | `unsupported_image_type`, `image_type_mismatch`, `animated_image` |
| 422 | `invalid_model`, `invalid_request`, `empty_message`, `invalid_image`, `provider_invalid_request` |
| 429 | `provider_rate_limit` — wait for quota, avoid immediate retries |
| 502 | `provider_authentication`, `provider_empty_response`, `provider_invalid_response` |
| 503 | `provider_unavailable`, `provider_model_not_found`, `provider_configuration`, `database_unavailable`, `history_unavailable`, `invalid_history`, `persistence_failed` |
| 504 | `provider_timeout` |
| 500 | `internal_error` — ask the backend team to investigate |

## Persistence and limitations — Eren

- The API checks `get_current_user()` against `Chats.get_by_id()` before reading messages and again before writing. Keep ownership checks on any future history endpoint.
- `MessagesRepository.get_last_messages(chat_id)` returns at most 20 rows newest first. The service reverses them, maps `request` to `user` and `response` to `assistant`, and includes only text or captions. Foreign chat IDs or unknown roles stop generation. The new question is sent separately, once.
- A provider error causes no writes. After a timeout, retry with the **same ID and payload**. Generation can consume quota even when the response never arrives. On success, two calls to `MessagesRepository.insert()` save the question then the answer.
- **Duplicate handling.** A process reserves a question ID while checking history, generating and saving. An overlapping attempt on that process returns 409. The reservation is released on success, failure or cancellation. A separate lookup by question ID also detects earlier saves outside the last 20 messages. A saved question returns 409 even after a partial save. The API does not replay answers or compare payloads.
- **Multiple processes.** Workers and restarts do not share reservations. Two workers can both call the provider. The service derives stable UUIDs from the chat, authenticated user, request ID and role. Duplicate row prevention requires the database to preserve these IDs and enforce uniqueness on `message_id`. An insert conflict can surface as 503. A new request ID always counts as a new send.
- **A 503 during persistence can mean zero, one or both rows were committed.** Check the rows before creating another request ID. Never automatically delete the first row or resend with a fresh ID. There is no recovery endpoint yet. A transaction or RPC for both rows and a replay contract require coordination with Eren.
- `MessagesRepository.insert()` omits null fields in its payload. The database must accept the supplied UUIDs and return complete rows on insert and select. Verify that `file_path`, `input_tokens`, `output_tokens` and `total_tokens` are returned even when null. The existing `Message` model requires those keys. Missing keys can cause `persistence_failed` after a successful insert.
- Only the assistant row receives token counts. The response uses null for missing counts. The provider total takes precedence and can include thinking tokens. Otherwise the sum is computed when both counts exist. The service does not update `chats.total_tokens`.
- The current backend message model has no field for model attribution. Model identity is returned immediately but cannot be restored from saved rows. Agree on a column with Eren before adding durable attribution. Image requests save `content_type=image`, the caption or `[Image]`, and a null file path. Image bytes are not retained or reloaded.
- Before deployment, verify owner and non-owner access, generated IDs, nullable fields and retries in an isolated development database. Frontend wiring, cross-origin settings and file storage still need team coordination.

### Existing backend checks for Eren

The separate `GET /chats/{chat_id}` handler authenticates the user but does not compare the returned chat owner in Python. Review its database access policies and ownership checks before relying on it. The AI generation handler performs its own comparison. Review the existing repository's raw insert-error logging before using real user data.

Repository-wide `python -m mypy --cache-dir=nul src test` on Windows reports the same three issues as baseline `a7fb4fc`. They concern type inference in `src/repository/chats.py:91`, the missing sort column in `MessagesRepository.get_all()` at `src/repository/messages.py:28`, and the repository protocol's `delete` signature at `src/repository/messages.py:110`. AI generation uses `get_last_messages()` and never calls `get_all()` or `delete()`.
