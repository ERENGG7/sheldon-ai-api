from dotenv import load_dotenv
from fastapi import FastAPI

from src.routers import auth, chat

load_dotenv()

app = FastAPI(title="Shaldon AI")


app.include_router(auth.router)
app.include_router(chat.router)
