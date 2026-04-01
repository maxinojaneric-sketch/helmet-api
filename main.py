from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from core.inference import HelmetDetector

app = FastAPI(title="Computer Vision Backend")

# Initialize the detector globally to avoid reloading the model on every request
try:
    detector = HelmetDetector(model_path="models/cvsu_helmet_v8s.pt")
except Exception as e:
    print(f"Failed to initialize HelmetDetector: {e}")
    detector = None

def run_inference(source: str):
    if detector:
        try:
            # Note: GUI operations (imshow) in background threads may be unstable on some OS.
            # Local Windows environment should allow display=True.
            detector.process_video_stream(source=source, display=False)
        except Exception as e:
            print(f"Inference error on source {source}: {e}")
    else:
        print("Detector not initialized. Please check model path.")

class StreamRequest(BaseModel):
    source: str

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/analyze-stream")
async def analyze_stream(request: StreamRequest, background_tasks: BackgroundTasks):
    """
    Accepts a video stream URL or file path for analysis.
    """
    # Run the inference loop in a background task so we can immediately return a response
    background_tasks.add_task(run_inference, request.source)
    return {
        "status": "processing",
        "message": f"Started analysis for source: {request.source} in background.",
        "source": request.source
    }
