from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.dependencies.dependencies import get_supabase_key_url
from src.routers import auth, chat

load_dotenv()

# TODO: Add livespan
# TODO: Remove if the api and website are on the same origin.


@asynccontextmanager
async def lifespan(app: FastAPI):
    #TODO: Add for GEMINI_API_KEY
    _ = get_supabase_key_url()
    yield


app = FastAPI(title="Truvera AI", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(auth.router)
app.include_router(chat.router)
