# Truvera AI integration

The API generates one complete answer in an existing authenticated chat. It saves the question and answer and returns both as the shared `src.models.message.Message`. The browser sends multipart data even for a text-only turn. The previous Base64 JSON upload format is retired.

## Setup

Use Python 3.12 and an isolated virtual environment. From the backend root on Windows, these PowerShell commands skip the existing Unix-only `uvloop` pin locally. Keep the shared requirements file intact.

```powershell
py -3.12 -m venv .venv
Get-Content requirements.txt | Where-Object { $_ -notmatch '^uvloop==' } | .\.venv\Scripts\python.exe -m pip install -r -
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
.\.venv\Scripts\python.exe -m mypy --follow-imports=silent src/ai src/dependencies/ai.py src/routers/ai.py test/test_ai_integration.py test/test_ai_providers.py
.\.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

On a supported Unix host install `requirements.txt` directly in the virtual environment. The media worker needs the pinned PyAV and pikepdf packages, including the lxml dependency, and permission to launch the same Python executable. Swagger is at [localhost /docs](http://127.0.0.1:8000/docs). The automated tests mock startup configuration, authentication and external I/O. Live startup checks Supabase configuration.

| Server environment variable | Meaning |
| --- | --- |
| `SUPABASE_URL`, `SUPABASE_KEY` | Required by the application lifespan. Obtain the development project values privately from Eren. |
| `GEMINI_API_KEY` | Required only when selecting Gemini. Confirm the project's [billing tier](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite) before use. The API cannot determine it from the key. |
| `GEMINI_MODEL` | Defaults to `gemini-3.5-flash-lite`. Must match the listed cloud model. |
| `OLLAMA_BASE_URL` | Defaults to `http://localhost:11434`. Use a loopback server root without an API suffix. |
| `OLLAMA_MODEL` | Defaults to `qwen3.5:9b`. This model must already be installed on the API host. |
| `AI_DEFAULT_MODEL` | Defaults to `qwen3.5:9b`. Only the two listed identifiers are valid. |

Keep secrets in the server environment or ignored `.env`. Never include server credentials in JavaScript, test fixtures, screenshots, logs or commits. The browser only needs its own user access token. Local inference still uses Supabase for authentication, chat storage and uploaded files.

## API contract

Both routes use `Authorization: Bearer <user access token>`. The backend obtains the account through `get_current_user`. Neither route offers guest generation. Existing CORS settings allow the frontend at `http://127.0.0.1:5500` and `http://localhost:5500`.

### GET /ai/models

Read `data.default_model` and populate the picker from `data.models`. The list describes accepted inputs. It does not probe model readiness, keys or quotas.

```json
{
  "data": {
    "default_model": "qwen3.5:9b",
    "models": [
      {"model": "qwen3.5:9b", "provider": "ollama", "media_types": ["image/png", "image/jpeg", "image/webp"]},
      {"model": "gemini-3.5-flash-lite", "provider": "gemini", "media_types": ["image/png", "image/jpeg", "image/webp", "audio/wav", "audio/mpeg", "video/mp4", "application/pdf"]}
    ]
  }
}
```

### POST /chats/{chat_id}/generate

Use an existing chat UUID owned by the authenticated account. Send `multipart/form-data` with one part per field. Repeated and unknown parts are rejected.

| Part | Required | Value |
| --- | --- | --- |
| `message` | Yes | A JSON **string** with `chat_id` matching the path, `message_type` equal to `request` and optional `content` up to 16,000 characters. Blank or null text requires a file. |
| `request_id` | Yes | A new UUID v4 for each logical send. Retain the same value for retries. |
| `model` | Recommended | Exact picker value. Omit to use the configured default. Empty or unknown names fail. |
| `file` | No | One binary File. Omit the part for text-only requests. |

The server parses the JSON into the existing `Message`. The nullable fields `message_id`, `created_at`, `file_path`, `file_url`, `input_tokens`, `output_tokens` and `total_tokens` must be null or omitted. The backend derives `content_type` from the actual upload. User IDs, custom history, URLs, system instructions and provider settings are rejected. The complete multipart body is limited to 13 MiB.

A successful HTTP 200 response for an illustrative text turn follows. The ID and timestamp values are examples.

```json
{
  "request_id": "bc99320a-35d3-4bed-91be-dace816a4127",
  "model": "qwen3.5:9b",
  "request": {
    "message_id": "c840b2d8-be2e-5214-bd5a-3746b934c712",
    "chat_id": "d512ca2e-7273-434f-be06-0303ee180bcb",
    "message_type": "request", "content_type": "text", "content": "Hello",
    "created_at": "2026-12-31T12:00:00Z",
    "file_path": null, "file_url": null,
    "input_tokens": null, "output_tokens": null, "total_tokens": null
  },
  "data": {
    "message_id": "2108e132-fce2-4e84-a265-c2ba680338f2",
    "chat_id": "d512ca2e-7273-434f-be06-0303ee180bcb",
    "message_type": "response", "content_type": "text", "content": "Hello! How can I help?",
    "created_at": "2026-12-31T12:00:01Z",
    "file_path": null, "file_url": null,
    "input_tokens": 112, "output_tokens": 8, "total_tokens": 120
  }
}
```

`request` is the saved question and `data` is the saved assistant message. Both contain the IDs and timestamps returned by the repository. A captionless file has null `content` and a media-specific `content_type`. The question's `file_url` can contain a signed URL valid for one hour. The storage path stays private in this response. The top-level `model` is the reported model version or the configured name. Use the picker identifier for subsequent sends.

## Frontend handoff for Veselin

Reviewed [frontend ce5d550](https://github.com/Veselin-Dimov/truvera-ai/tree/ce5d550122d9b5a67f96cf8c8173f3fdd4b3a3a8). These are example edits for the frontend owner. No frontend files are included here.

1. In `js/api.js`, branch on `FormData` while keeping the existing JSON behavior. Let the browser supply the multipart boundary. Keep `js/authorizedRequest.js` and its single 401 refresh using the same body.

```js
function sendRequest(method, path, data, accessToken) {
  const multipart = data instanceof FormData;
  const headers = multipart ? {} : { "Content-Type": "application/json" };
  if (accessToken) headers.Authorization = "Bearer " + accessToken;
  return fetch(API_ADDRESS + path, {
    method,
    headers,
    body: multipart ? data : JSON.stringify(data)
  });
}
```

2. After login call `sendAuthorizedRequest("GET", "/ai/models")` and check `response.ok` before using its JSON. Use the selected model's media list for the file picker. In `js/questionForm.js` keep the existing chat creation when `openChatId === null`. Use `getChatTitle(question)`, which already supplies a fallback for blank captions. Keep guest UI separate.
3. Create and retain one turn object per authenticated submission, including the file and chat ID. Disable Send while waiting or when both text and file are empty. Use the same turn object after an uncertain network failure.

```js
// Run once after chat creation. selectedModel and selectedFile come from the UI.
const turn = {
  chatId: openChatId, requestId: crypto.randomUUID(),
  model: selectedModel, text: question.trim(), file: selectedFile || null
};

async function generateTurn(turn) {
  const form = new FormData();
  form.set("message", JSON.stringify({
    chat_id: turn.chatId, message_type: "request", content: turn.text || null
  }));
  form.set("request_id", turn.requestId);
  form.set("model", turn.model);
  if (turn.file) form.set("file", turn.file);

  const response = await sendAuthorizedRequest(
    "POST", "/chats/" + encodeURIComponent(turn.chatId) + "/generate", form
  );
  const body = await response.json();
  if (!response.ok) {
    throw Object.assign(new Error(body.detail), { status: response.status });
  }
  if (openChatId === turn.chatId) {
    showMessage(body.request);
    showMessage(body.data);
  }
  return body;
}
```

4. Await `generateTurn(turn)` inside the existing submit handler. Remove the authenticated optimistic `showMessage` call or replace the pending row using `request_id` and the saved IDs. Never call `/messages/add` for the same turn. Keep a pending turn until its save status is known. Reset busy state in `finally`.
5. `js/messageList.js` already reads `content`, `message_type` and `created_at`. Key rows by `message_id`, group by `chat_id`, and render text with `textContent`. Add a media element or safe link for a valid Storage URL, with an attachment label when the caption or URL is absent. Treat signed URLs as temporary sensitive data. Show the top-level model and `data.total_tokens` if available. Avoid logging response bodies.

## Accepted media

| Input | Ollama | Gemini | Application limits |
| --- | --- | --- | --- |
| Text | Yes | Yes | 16,000 input characters per turn |
| Static PNG, JPEG, WebP | Yes | Yes | 5 MiB and 16 million decoded pixels. Pillow checks the format, container and decoded pixels. |
| WAV, MP3 | No | Yes | 12 MiB and 120 seconds. Mono or stereo, 8–96 kHz, integer PCM WAV or MPEG Layer III. Also accepts `audio/x-wav` and `audio/mp3`. |
| MP4 | No | Yes | 12 MiB and 60 seconds. One H.264 track, optionally one AAC track. Up to 2,073,600 pixels per frame and 3,600 frames. |
| PDF | No | Yes | 12 MiB and 100 pages. Requires a readable, unencrypted PDF without embedded files or a document open action. |

The byte, codec, frame, page and validation time budgets are application choices. They narrow the set of inputs supported by the upstream APIs. Filenames never decide the format. PyAV inspects tracks and decodes frames to verify durations. pikepdf opens documents without repair. Validation is structural and is not a malware scanner. Two validations can run in parallel per worker. The separate audio, video and PDF parser has a 20-second deadline. For production, also enforce process memory, request rate and concurrency limits at deployment.

[Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) receives bytes through the SDK's inline parts. See Google's [audio](https://ai.google.dev/gemini-api/docs/audio), [video](https://ai.google.dev/gemini-api/docs/video-understanding) and [PDF](https://ai.google.dev/gemini-api/docs/document-processing) documentation. `audio/mpeg` is sent to Gemini as `audio/mp3`. No provider file upload API is needed. The SDK handles encoding.

[Qwen3.5 9B](https://ollama.com/library/qwen3.5:9b) receives text and images via Ollama's [vision chat API](https://docs.ollama.com/capabilities/vision). Only the internal `/api/chat` payload uses Base64 images. Local audio, video and PDF requests fail with HTTP 415. There is no cloud fallback, automatic download, billing change or automatic model retry.

## Persistence and handoff for Eren

- The AI router uses `get_current_user`, `get_chat_service` and `get_message_service`. Ownership is checked before reading history and again after inference. Sync repository, storage and decoding calls run in worker threads. Async model deadlines are 60 seconds for Gemini and 120 seconds for Ollama.
- The question ID is `uuid5(chat_id, f"{user_id}:{request_id}:request")`. A process-local reservation blocks concurrent duplicates. Only a repository 404 permits a new request. An existing row blocks replay even outside the last 20 messages. Different workers could still generate concurrently. Require a unique database message ID and non-overwriting uploads.
- `MessagesRepository.get_last_messages` returns the last 20 rows newest first. Reverse them and use only text and captions. Do not fetch old attachments or expose storage paths. Each adapter adds its own system instruction and the new question once. Selecting Gemini shares that textual context and current file with Google.
- Generation precedes all writes. `SupabaseFilesStorage.upload_file` stores a verified file in the existing `files` bucket under `{chat_id}/{question_id}.{extension}`. Use server-selected extensions. Sign the saved path only after both inserts. URL generation failure leaves both saved records intact with a null URL.
- Insert the question directly through `MessageService.messages.insert`, because `MessageService.insert` always assigns a random UUID. Use `MessageService.insert` for the assistant and return the actual persisted row. No storage operations are needed for the assistant.
- Ensure the development database accepts nullable content on file-only turns and returns the full `Message` fields, including nullable token counts, `file_path`, a generated timestamp and IDs. Confirm the bucket's MIME allowlist, file size cap, signed-link rules and row-level access policies. No schema, policy or service changes are included.
- Only the assistant receives token statistics. Gemini reports prompt, candidate and total counts. The total can include hidden usage. Ollama reports prompt and evaluation counts. Sum only when both counts exist and the provider omitted its total. Missing measurements remain null. The AI service does not update `chats.total_tokens`. Model identity has no database column and is available only in the immediate response.

### Errors and retries

Errors have a short `detail` string, for example `{"detail":"request_already_saved"}`.

| HTTP status | What to do |
| --- | --- |
| 400, 413, 415, 422 | Check form syntax, sizes, model, message and file. `unsupported_media_for_model` requires a different input or an explicit user model selection. |
| 401 | Refresh the user's session once, preserving the same form and ID. |
| 403, 404 | Check ownership and whether the selected chat exists. |
| 409 | `request_in_progress` means wait. `request_already_saved` means reconcile the saved history before doing anything else. |
| 429, 502, 504 | Check quota, upstream credentials, invalid output or timeout. Retry deliberately with the same ID. |
| 500, 503 | Check configuration, validation capacity, provider and database availability. Handle `upload_failed` and `persistence_failed` as uncertain writes. |

The provider call, storage upload and two inserts are separate operations. A lost response or a policy blocking SELECT can hide a successful write. A saved question without an answer blocks automatic replay. An upload with no saved question can leave an orphan that blocks another upload at the same path. Never blindly delete a file or issue a fresh request ID on a timeout. Have the backend owner check the deterministic question ID, both records and the storage object with authorized access before reconciling partial results. A transaction or durable request ledger would require a coordinated backend change.

### Checks before a shared demonstration

1. Eren should review `src/routers/messages.py`. In isolated checks, `/messages/all/{chat_id}` and `/messages/last/{chat_id}` return a data wrapper despite list response annotations, triggering FastAPI response validation. The latter also calls `get_all`. Verify the other message route annotations, ownership enforcement in the generic chat/message routes, repository logging and access policies before relying on reload or signed URL renewal. The AI route performs its own ownership checks.
2. With development credentials only, use a dedicated account and disposable chat. Send a text turn and a synthetic captionless image. Compare IDs, timestamps, file path, signed URL and usage with the two rows per turn. Retry the original ID and expect 409 without extra rows. Verify denial for a second dedicated account. Do not use shared personal conversations.
3. Veselin should test login refresh, model selection, no duplicate rendering, file-only send, switching chats mid-request and history reload after the generic response issue is resolved.
