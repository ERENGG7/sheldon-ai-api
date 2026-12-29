from dotenv import load_dotenv
from fastapi import FastAPI

from src.routers import auth, chat
from src.routers import ai

load_dotenv()

app = FastAPI(title="Shaldon AI")


app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(ai.router)
