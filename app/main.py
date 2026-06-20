from fastapi import FastAPI
from .api.proxy import router as proxy_router

app = FastAPI()
app.include_router(proxy_router)

@app.get("/")
async def read_root():
    return {"Hello": "World"}