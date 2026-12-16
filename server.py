import os
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

REPO_ID = "mradermacher/Qwen3.5-4B-abliterated-GGUF"
FILENAME = "Qwen3.5-4B-abliterated.Q4_K_M.gguf"

print(f"📥 Téléchargement {FILENAME} sur le Runner...")
model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
print(f"✅ Modèle local : {model_path}")

llm = Llama(
    model_path=model_path,
    n_ctx=4096,
    n_threads=os.cpu_count(),
    n_gpu_layers=0,
)

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    history: list = []

@app.post("/api/chat")
def chat(req: ChatRequest):
    messages = []
    for h in req.history:
        messages.append({"role": "user", "content": h["user"]})
        messages.append({"role": "assistant", "content": h["bot"]})
    messages.append({"role": "user", "content": req.message})
    out = llm.create_chat_completion(
        messages=messages, max_tokens=512, temperature=0.7,
    )
    return {"response": out["choices"][0]["message"]["content"]}

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse("static/index.html")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
