import os
import gradio as gr
import uvicorn

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(fn):
        return fn

from app.main import app


@gpu_decorator
def check_compute():
    return "MammoCBIR Engine Ready"


with gr.Blocks(title="MammoCBIR API") as demo:
    gr.Markdown("### MammoCBIR FastAPI Backend")
    status_out = gr.Textbox(value="Online", label="Status")
    btn = gr.Button("Verify Runtime")
    btn.click(fn=check_compute, outputs=status_out)

has_root = any(getattr(route, "path", None) == "/" for route in app.routes)
if not has_root:
    @app.get("/")
    def root_health():
        return {"status": "online", "service": "MammoCBIR API"}

app = gr.mount_gradio_app(app, demo, path="/ui")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)