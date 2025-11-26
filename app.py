from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from scalar_fastapi import get_scalar_api_reference
import uvicorn

from api.routers.ach_router import router as ach_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Inicializando API...")
    yield
    print("Cerrando aplicación...")

app = FastAPI(
    title="ACH Document Data Extractor API",
    version="1.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ach_router)

@app.get("/")
async def root():
    return {"message": "API activa y modular"}

@app.get("/info")
async def info():
    return {
        "version": "1.1.0",
        "modules": ["ACH"],
        "description": "API para extracción de datos ACH usando Clean Architecture."
    }

app.mount("/scalar", get_scalar_api_reference(), name="Scalar Docs")

if __name__ == "__main__":
    import sys
    is_dev = "--dev" in sys.argv
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=is_dev)