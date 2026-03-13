import ollama

EMBED_MODEL = "qwen3-embedding:0.6b"

# Warm up — ensures model is loaded
ollama.embed(model=EMBED_MODEL, input=["test"])

response = ollama.ps()
for model in response.models:
    vram = model.size_vram
    total = model.size
    device = "GPU" if vram > 0 else "CPU"
    print(f"{model.model}: {device} (size={total//1024//1024}MB, vram={vram//1024//1024}MB)")
