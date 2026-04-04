import cv2
import os
import shutil
from fastapi import FastAPI, BackgroundTasks, File, UploadFile, Form
from pydantic import BaseModel
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from core.inference import HelmetDetector
from core.inference import HelmetDetector

# 1. Initialize the App
app = FastAPI(title="Helmet Detection Cloud Command Center")

# --- Cloud Storage Setup ---
CLOUD_CAPTURES_DIR = "cloud_captures"
os.makedirs(CLOUD_CAPTURES_DIR, exist_ok=True)

# Organize any legacy flat files into date folders
for file_name in os.listdir(CLOUD_CAPTURES_DIR):
    f_path = os.path.join(CLOUD_CAPTURES_DIR, file_name)
    if os.path.isfile(f_path) and file_name.endswith(('.jpg', '.jpeg', '.png')):
        date_dir = file_name.split("_")[0] if "_" in file_name else "Unknown_Date"
        target_dir = os.path.join(CLOUD_CAPTURES_DIR, date_dir)
        os.makedirs(target_dir, exist_ok=True)
        shutil.move(f_path, os.path.join(target_dir, file_name))

# Mount the static directory so images are publicly accessible via browser
app.mount("/cloud_captures", StaticFiles(directory=CLOUD_CAPTURES_DIR), name="cloud_captures")

# 2. Load the Model (The "Engine")
try:
    # Make sure this path matches where your .pt file is in the Docker container
    detector = HelmetDetector(model_path="models/cvsu_helmet_v8s.pt")
except Exception as e:
    print(f"Failed to initialize HelmetDetector: {e}")
    detector = None

# --- TEXT API ENDPOINTS ---

@app.get("/health")
async def health_check():
    return {"status": "ok"}

class StreamRequest(BaseModel):
    source: str

@app.post("/analyze-stream")
async def analyze_stream(request: StreamRequest, background_tasks: BackgroundTasks):
    """Triggers the background text-logging you saw earlier."""
    if detector:
        background_tasks.add_task(detector.process_video_stream, source=request.source, display=False)
        return {"status": "processing", "source": request.source}
    return {"status": "error", "message": "Detector not initialized"}

# --- THE NEW VIDEO STREAMING ENDPOINT ---

@app.get("/video-feed")
async def video_feed():
    def generate():
        # Path to the video we teleported to the AWS server
        video_path = "/app/test_media/traffic_test.mp4"
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video at {video_path}")
            return

        while cap.isOpened():
            # Skip frames to keep the stream smooth over the internet
            for _ in range(2): 
                cap.grab()
                
            success, frame = cap.read()
            if not success:
                break
            
            # Use the model to detect helmets
            # Note: We use detector.model because detector is your HelmetDetector class
            results = detector.model(frame) 
            
            # Draw the boxes and labels
            annotated_frame = results[0].plot() 
            
            # Encode frame to JPEG
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            
            # Stream the bytes to the browser
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        cap.release()

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


# --- NEW EDGE-AI ENFORCEMENT ENDPOINTS ---

@app.post("/report-violation")
async def report_violation(
    timestamp: str = Form(...),
    v_type: str = Form(...),
    node_id: str = Form("EDGE-01"),
    image: UploadFile = File(...)
):
    """
    Receives violation reports from edge devices.
    Saves the image locally and returns a success status.
    """
    # Create a nice clean filename: timestamp_type.jpg
    # Replacing some chars just in case the timestamp format has colons
    safe_time = timestamp.replace(":", "-").replace(" ", "_")
    safe_node = node_id.replace("_", "-")
    
    # Create the date-specific folder inside cloud_captures
    parts = safe_time.split("_")
    date_folder = parts[0] if parts else "Unknown_Date"
    target_dir = os.path.join(CLOUD_CAPTURES_DIR, date_folder)
    os.makedirs(target_dir, exist_ok=True)
    
    filename = f"{safe_time}_{v_type}_{safe_node}.jpg"
    file_path = os.path.join(target_dir, filename)
    
    # Save the file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)
        
    return {
        "status": "success", 
        "message": f"Violation captured and saved as {date_folder}/{filename}",
        "file_url": f"/cloud_captures/{date_folder}/{filename}"
    }

@app.get("/dashboard", response_class=HTMLResponse)
async def view_dashboard():
    """Returns a simple HTML 'Wall of Shame' dashboard for the cloud center."""
    # Read the directory to get our files recursively
    image_files = []
    for root, _, files in os.walk(CLOUD_CAPTURES_DIR):
        for f in files:
            if f.endswith(('.jpg', '.jpeg', '.png')):
                # Get path relative to CLOUD_CAPTURES_DIR so we can serve it later
                rel_dir = os.path.relpath(root, CLOUD_CAPTURES_DIR)
                if rel_dir == ".":
                    rel_path = f
                else:
                    rel_path = os.path.join(rel_dir, f).replace("\\", "/")
                image_files.append(rel_path)
                
    # Sort them by modification time
    image_files.sort(key=lambda x: os.path.getmtime(os.path.join(CLOUD_CAPTURES_DIR, x)), reverse=True)
    
    # Calculate latest capture for telemetry
    latest_capture = image_files[0] if image_files else None
    latest_time = "N/A"
    active_node = "EDGE-01"
    if latest_capture:
        basename = os.path.basename(latest_capture)
        name_parts = basename.replace(".jpg", "").split("_")
        if len(name_parts) >= 4:
            active_node = name_parts[-1].upper()
        
        if len(name_parts) >= 3:
            latest_time = f"{name_parts[0]} {name_parts[1].replace('-', ':')}"
        else:
            latest_time = " ".join(name_parts[:-1]).replace("-", ":") if len(name_parts) >= 2 else "Recent"

    # Group files by date
    from collections import defaultdict
    grouped_files = defaultdict(list)

    def fmt_date(d):
        """Convert YYYYMMDD to YYYY-MM-DD for display."""
        if len(d) == 8 and d.isdigit():
            return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        return d
    
    for img_file in image_files:
        basename = os.path.basename(img_file)
        name_parts = basename.replace(".jpg", "").split("_")
        date_group = name_parts[0] if len(name_parts) >= 3 else "Unknown Date"
        grouped_files[date_group].append(img_file)

    # Build HTML for Folders and Captures
    folders_html = ""
    captures_html = ""
    
    for date_group, group_files in grouped_files.items():
        # 1. Generate Folder Card
        folders_html += f"""
        <div onclick="openDateFolder('{date_group}')" class="bg-slate-800 rounded-lg p-6 border border-slate-700 hover:border-blue-500 cursor-pointer transition flex flex-col items-center justify-center gap-3 shadow-md group">
            <svg class="w-16 h-16 text-slate-500 group-hover:text-blue-400 transition-colors" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"></path></svg>
            <div class="text-center">
                <h3 class="text-slate-200 font-mono font-bold text-lg">{fmt_date(date_group)}</h3>
                <p class="text-slate-500 text-xs font-mono uppercase tracking-widest mt-1">{len(group_files)} FILES</p>
            </div>
        </div>
        """
        
        # 2. Generate Evidence Cards for this Date
        cards_html = ""
        for img_file in group_files:
            basename = os.path.basename(img_file)
            name_parts = basename.replace(".jpg", "").split("_")
            
            node_id = name_parts[-1].upper() if len(name_parts) >= 4 else "EDGE-01"
            # Join all parts between time (index 1) and node_id (last) to get full violation type
            # e.g. ['20260404','174402','No','Helmet','EDGE-01'] → "NO_HELMET"
            if len(name_parts) >= 4:
                display_type = "_".join(name_parts[2:-1]).upper()
            else:
                display_type = name_parts[-1].upper() if len(name_parts) >= 2 else "UNKNOWN"
                
            if len(name_parts) >= 3:
                display_time = f"{fmt_date(name_parts[0])} {name_parts[1].replace('-', ':')}"
            else:
                display_time = " ".join(name_parts[:-1]).replace("-", ":") if len(name_parts) >= 2 else "Unknown Time"
            
            file_id = f"EV-{basename[:8].upper()}" if len(basename) > 8 else "EV-0000"
            
            cards_html += f"""
            <div class="bg-slate-900 rounded-lg overflow-hidden shadow-md border border-slate-700 hover:border-blue-500 transition-colors duration-200">
                <div class="relative h-48 w-full overflow-hidden bg-black cursor-pointer" onclick="openModal('/cloud_captures/{img_file}')">
                    <img src="/cloud_captures/{img_file}" alt="Evidence Image" class="w-full h-full object-contain opacity-80 hover:opacity-100 transition-opacity">
                    <div class="absolute top-2 right-2 bg-red-900 border border-red-500 text-white text-[10px] uppercase tracking-wider font-mono px-2 py-0.5 rounded">
                        {display_type}
                    </div>
                </div>
                <div class="p-4 border-t border-slate-800">
                    <div class="flex justify-between items-center mb-2">
                        <p class="text-xs text-slate-400 font-mono">ID: {file_id}</p>
                        <p class="text-[10px] text-emerald-400 font-mono border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 rounded" title="Captured by Node">{node_id}</p>
                    </div>
                    <div class="mb-4">
                        <p class="text-[10px] text-slate-500 uppercase tracking-widest mb-1">Timestamp</p>
                        <p class="text-sm text-slate-200 font-mono">{display_time}</p>
                    </div>
                    <a href="/cloud_captures/{img_file}" download="{basename}" class="block w-full text-center bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-600 hover:text-white text-xs font-mono py-2 rounded transition-colors">
                        &#128190; DOWNLOAD EVIDENCE
                    </a>
                </div>
            </div>
            """
            
        captures_html += f"""
        <div id="folder-{date_group}" class="date-folder-content hidden animate-fade-in">
            <div class="flex items-center justify-between border-b border-slate-700 pb-2 mb-4">
                <h3 class="text-xl font-semibold text-slate-300 font-mono tracking-wide flex items-center">
                    <svg class="w-5 h-5 text-blue-500 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"></path></svg>{fmt_date(date_group)}
                </h3>
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
                {cards_html}
            </div>
        </div>
        """
        
    if not folders_html:
        folders_html = """
        <div class="col-span-full h-64 flex flex-col items-center justify-center text-slate-600 border border-dashed border-slate-700 rounded-lg bg-slate-900 bg-opacity-50">
            <p class="text-sm font-mono tracking-wider">NO DATE FOLDERS FOUND.</p>
        </div>
        """

    # Assemble the full HTML string
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>VMS | Enforcement Portal</title>
        <!-- Tailwind CSS via CDN for rapid styling -->
        <script src="https://cdn.tailwindcss.com"></script>
        <style>
            body {{ background-color: #0f172a; /* Tailwind slate-900 */ }}
            /* Custom Scrollbar for VMS feel */
            ::-webkit-scrollbar {{ width: 8px; }}
            ::-webkit-scrollbar-track {{ background: #0f172a; }}
            ::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 4px; }}
            ::-webkit-scrollbar-thumb:hover {{ background: #475569; }}
        </style>
    </head>
    <body class="text-slate-300 min-h-screen font-sans selection:bg-blue-900 selection:text-white">
        
        <!-- Top Nav -->
        <header class="bg-slate-900 border-b border-slate-800 sticky top-0 z-20 shadow-lg">
            <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3 flex items-center justify-between">
                <div class="flex items-center space-x-4">
                    <div class="w-9 h-9 rounded border border-blue-500/30 bg-blue-900/50 flex items-center justify-center text-blue-400 font-bold shadow-[0_0_10px_rgba(59,130,246,0.2)]">
                        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"></path></svg>
                    </div>
                    <div>
                        <h1 class="text-lg font-semibold text-slate-100 tracking-wide">
                            CVSU TRAFFIC VMS
                        </h1>
                        <p class="text-[10px] font-mono text-slate-500 uppercase tracking-widest">Secure Enforcement Portal</p>
                    </div>
                </div>
                <div class="flex items-center space-x-3 bg-slate-800/50 px-3 py-1.5 rounded-sm border border-slate-700/50">
                     <span class="flex h-2 w-2 relative">
                      <span class="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                      <span class="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                    </span>
                    <span class="text-xs font-medium text-emerald-400 font-mono tracking-wider">SYSTEM ONLINE</span>
                </div>
            </div>
        </header>

        <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 w-full">
            
            <!-- Welcome / Header Section -->
            <div class="mb-6 flex flex-col md:flex-row md:items-end justify-between gap-4">
                <div>
                    <h2 class="text-2xl font-light text-white tracking-tight">Live Enforcement Log</h2>
                    <p class="text-sm font-mono text-slate-400 mt-1">Real-time edge-AI anomaly capture feed</p>
                </div>
                <div class="text-xs font-mono text-slate-500 border border-slate-700 bg-slate-800/50 px-3 py-1.5 rounded">
                    NODE: {active_node} | PROTOCOL: WSS
                </div>
            </div>

            <!-- Telemetry / Stats Row -->
            <div class="grid grid-cols-1 md:grid-cols-3 gap-4 mb-8">
                <div class="bg-slate-800/80 border border-slate-700 p-4 rounded-lg shadow-sm">
                    <p class="text-[10px] font-mono text-slate-400 uppercase tracking-widest mb-1">Total Evidence Files</p>
                    <p class="text-2xl font-semibold text-white font-mono">{len(image_files)}</p>
                </div>
                <div class="bg-slate-800/80 border border-slate-700 p-4 rounded-lg shadow-sm">
                    <p class="text-[10px] font-mono text-slate-400 uppercase tracking-widest mb-1">System Status</p>
                    <p class="text-2xl font-semibold text-emerald-400 font-mono">ONLINE</p>
                </div>
                <div class="bg-slate-800/80 border border-slate-700 p-4 rounded-lg shadow-sm">
                    <p class="text-[10px] font-mono text-slate-400 uppercase tracking-widest mb-1">Latest Capture</p>
                    <p class="text-sm font-semibold text-blue-400 font-mono truncate mt-1.5">{latest_time}</p>
                </div>
            </div>

            <!-- Evidence Folders View -->
            <div id="foldersView" class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
                {folders_html}
            </div>

            <!-- Specific Captures View -->
            <div id="capturesView" class="hidden">
                <button onclick="backToFolders()" class="mb-6 text-slate-400 hover:text-white font-mono text-xs uppercase tracking-widest flex items-center gap-2 border border-slate-700 hover:border-slate-500 bg-slate-800 px-4 py-2 rounded transition w-max">
                    &larr; BACK TO DATE FOLDERS
                </button>
                {captures_html}
            </div>

        </main>
        
        <!-- Lightbox Modal -->
        <div id="imageModal" class="fixed inset-0 z-50 hidden bg-slate-900/95 backdrop-blur-sm flex items-center justify-center p-4 opacity-0 transition-opacity duration-300">
            <div class="relative max-w-5xl w-full flex flex-col items-center">
                <button onclick="closeModal()" class="absolute -top-10 right-0 text-slate-400 hover:text-white font-mono text-sm tracking-wider flex items-center gap-2 transition-colors focus:outline-none">
                    [X] CLOSE
                </button>
                <img id="modalImage" src="" alt="Evidence Full View" class="max-h-[85vh] w-auto object-contain border border-slate-700 rounded shadow-2xl bg-black">
                <div class="mt-4 text-xs font-mono text-slate-500 uppercase tracking-widest">
                    CLASSIFIED EVIDENCE // DO NOT DISTRIBUTE
                </div>
            </div>
        </div>

        <script>
            // Modal Logic
            const modal = document.getElementById('imageModal');
            const modalImg = document.getElementById('modalImage');

            function openModal(imgSrc) {{
                modalImg.src = imgSrc;
                modal.classList.remove('hidden');
                // Small delay to allow display:block to apply before changing opacity for transition
                setTimeout(() => {{
                    modal.classList.remove('opacity-0');
                }}, 10);
            }}

            function closeModal() {{
                modal.classList.add('opacity-0');
                setTimeout(() => {{
                    modal.classList.add('hidden');
                    modalImg.src = '';
                }}, 300);
            }}

            // Close modal on background click
            modal.addEventListener('click', (e) => {{
                if (e.target === modal) {{
                    closeModal();
                }}
            }});

            // Close modal on Escape key
            document.addEventListener('keydown', (e) => {{
                if (e.key === 'Escape' && !modal.classList.contains('hidden')) {{
                    closeModal();
                }}
            }});

            // --- Navigation Flow Logic ---
            let currentFolder = null;

            function openDateFolder(dateStr) {{
                // Hide folders view
                document.getElementById('foldersView').classList.add('hidden');
                document.getElementById('capturesView').classList.remove('hidden');
                
                // Hide all specific folder contents
                document.querySelectorAll('.date-folder-content').forEach(el => el.classList.add('hidden'));
                
                // Show the target folder
                const target = document.getElementById('folder-' + dateStr);
                if(target) {{
                    target.classList.remove('hidden');
                }}
                currentFolder = dateStr;
            }}

            function backToFolders() {{
                document.getElementById('capturesView').classList.add('hidden');
                document.getElementById('foldersView').classList.remove('hidden');
                currentFolder = null;
            }}

            // Auto-refresh feature with safeguard
            let refreshInterval = setInterval(() => {{
                // Only refresh if we are on the main folders view and no modal is open
                if (modal.classList.contains('hidden') && currentFolder === null) {{
                    window.location.reload();
                }}
            }}, 15000); // 15 seconds
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)