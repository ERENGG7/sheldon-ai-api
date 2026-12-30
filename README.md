# Truvera AI API

## Description

**Truvera AI API** is the backend of Truvera AI, an assistant that helps clients to communicate with the ai models.

It is written in **Python 3** and uses FastAPI routers to organize its endpoints.
It supports local **LLMs** through **Ollama** and **Google's Gemini** models through the **google-genai** SDK.

## 🚀Features

- User registration and login, with secure storage of user data.
- Support for text and files (images, video, PDF and audio), depending on the model.
- Chat history stored in PostgreSQL (Supabase), so the model can remember the conversation.

## Project structure

```
src
├── __init__.py
├── auth
│   ├── __init__.py
│   ├── auth.py
│   └── supabase.py
├── dependencies
│   ├── __init__.py
│   └── dependencies.py
├── exceptions
│   ├── __init__.py
│   ├── storage.py
│   └── supabase_exceptions.py
├── main.py
├── models
│   ├── __init__.py
│   ├── authenticate.py
│   ├── chat.py
│   ├── message.py
│   ├── refresh_token.py
│   ├── supabase_config.py
│   └── tokens.py
├── repository
│   ├── __init__.py
│   ├── chats.py
│   ├── messages.py
│   └── repository.py
├── routers
│   ├── __init__.py
│   ├── auth.py
│   └── chat.py
├── services
│   ├── __init__.py
│   ├── chats.py
│   └── message.py
└── storage
    ├── __init__.py
    ├── storage.py
    └── supabase_storage.py


test
└── test_auth_dependencies.py

```

## ⭐️ Installation

1. Generate venv virtual environment then run it

- for MacOS or Linux (bash/zsh)

```
    python3 -m venv .venv
    source .venv/bin/activate
```

- for Windows (PowerShell)

```
    python3 -m venv .venv
    .\venv\Scripts\Activate.ps1
```

- for Windows (Command Prompt)

```
    python3 -m venv .venv
    .\.venv\Scripts\activate.bat
```

If PowerShell says running scripts is disabled, run this first. It allows scripts in that window only:

```
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Source: [mimo](https://mimo.org/tutorials/python/how-to-activate-a-virtual-environment-in-python)

2. Install dependencies from **requirements.txt**

```
    pip install -r requirements.txt
```

3. Setup

- Create **.gitignore** if not exists add this in it

```
    .env
    venv/
    .venv/
    *__pycache__/
    .DS_Store
    .pytest_cache/
    .mypy_cache/
```

- Create **.env** file

```
    SUPABASE_URL=your supabase project's url
    SUPABASE_KEY=your supabase project's secret key
    GEMINI_API_KEY=your_api_key_here
    OLLAMA_HOST=http://localhost:1111
```

## To run the api

```
    fastapi dev src/main.py
```

## 🧪 To run pytest

```
    python -m pytest
```

or

```
    python -m pytest -v
```
