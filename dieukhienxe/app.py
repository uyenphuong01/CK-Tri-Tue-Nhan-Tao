"""
Web App điều khiển xe bằng giọng nói
Flask backend: nhận audio từ trình duyệt → GMM + SVM → WebSocket → ESP32

Cài thư viện:
    pip install flask flask-socketio librosa scikit-learn joblib websockets numpy soundfile

Chạy:
    python app.py
Rồi mở trình duyệt: http://localhost:5000
Hoặc từ điện thoại cùng WiFi: http://<IP_LAPTOP>:5000
"""

import os, io, time, asyncio, threading, tempfile
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit

# ─────────────────────────────────────────────
# CẤU HÌNH – chỉnh lại trước khi chạy
# ─────────────────────────────────────────────
MODEL_DIR    = "./models"          # ← thư mục chứa 5 file .pkl
ESP32_IP     = "192.168.1.49"     # ← IP của ESP32 (xem Serial Monitor)
ESP32_PORT   = 8765
WS_URI       = f"ws://{ESP32_IP}:{ESP32_PORT}"

SAMPLE_RATE  = 16000
N_MFCC       = 13
GMM_THRESHOLD = 0.0

COMMAND_INFO = {
    "go":    {"label": "ĐI TỚI",  "icon": "↑", "color": "#00ff88"},
    "stop":  {"label": "DỪNG",    "icon": "■", "color": "#ff4455"},
    "left":  {"label": "RẼ TRÁI", "icon": "←", "color": "#00ccff"},
    "right": {"label": "RẼ PHẢI", "icon": "→", "color": "#00ccff"},
    "down":  {"label": "LÙI",     "icon": "↓", "color": "#ffaa00"},
    "on":    {"label": "BẬT",     "icon": "⏻", "color": "#aa88ff"},
}

# ─────────────────────────────────────────────
# FLASK + SOCKETIO
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "voicecar2024"
sio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
models = {}

def load_models():
    import joblib
    files = {
        "svm": "svm_command.pkl", "scaler_svm": "scaler_svm.pkl",
        "gmm_owner": "gmm_owner.pkl", "gmm_others": "gmm_others.pkl",
        "scaler_gmm": "scaler_gmm.pkl",
    }
    for key, fname in files.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không tìm thấy: {path}")
        models[key] = joblib.load(path)
    print("✅ Đã tải model xong")

# ─────────────────────────────────────────────
# TRÍCH ĐẶC TRƯNG MFCC
# ─────────────────────────────────────────────
def extract_mfcc(y, sr=SAMPLE_RATE):
    import librosa
    y, _ = librosa.effects.trim(y, top_db=20)
    if len(y) < sr * 0.1:
        return None
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] < 9:
        mfcc = np.pad(mfcc, ((0, 0), (0, 9 - mfcc.shape[1])), mode='edge')
    delta    = librosa.feature.delta(mfcc)
    delta2   = librosa.feature.delta(mfcc, order=2)
    combined = np.vstack([mfcc, delta, delta2])
    return np.hstack([combined.mean(axis=1), combined.std(axis=1)]).reshape(1, -1)

# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
def predict(audio_bytes):
    import librosa, soundfile as sf
    # Decode audio từ webm/ogg → numpy array
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
        os.unlink(tmp_path)
    except:
        return {"error": "Không đọc được audio"}

    feat = extract_mfcc(y, SAMPLE_RATE)
    if feat is None:
        return {"error": "Âm thanh quá ngắn hoặc lặng"}

    # Tầng 1: GMM
    f_gmm = models["scaler_gmm"].transform(feat)
    llr   = float(models["gmm_owner"].score_samples(f_gmm)[0]
                - models["gmm_others"].score_samples(f_gmm)[0])
    is_owner = llr > GMM_THRESHOLD

    if not is_owner:
        return {"is_owner": False, "llr": round(llr, 2)}

    # Tầng 2: SVM
    f_svm   = models["scaler_svm"].transform(feat)
    proba   = models["svm"].predict_proba(f_svm)[0]
    classes = models["svm"].classes_
    best_i  = int(np.argmax(proba))
    command = classes[best_i]
    conf    = float(proba[best_i])

    all_proba = {c: round(float(p)*100, 1) for c, p in zip(classes, proba)}

    return {
        "is_owner": True,
        "llr": round(llr, 2),
        "command": command,
        "confidence": round(conf*100, 1),
        "all_proba": all_proba,
    }

# ─────────────────────────────────────────────
# WEBSOCKET CLIENT → ESP32
# ─────────────────────────────────────────────
class ESP32Client:
    def __init__(self):
        self.ws        = None
        self.connected = False
        self.loop      = asyncio.new_event_loop()
        self._thread   = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())

    async def _connect(self):
        try:
            import websockets.legacy.client as wsl
        except ImportError:
            import websockets as wsl
        while True:
            try:
                print(f"🔌 Kết nối ESP32: {WS_URI}")
                async with wsl.connect(WS_URI, ping_interval=5,
                                       ping_timeout=10, open_timeout=5) as ws:
                    self.ws = ws
                    self.connected = True
                    sio.emit("esp32_status", {"connected": True})
                    print("✅ ESP32 kết nối thành công")
                    async for msg in ws:
                        sio.emit("esp32_msg", {"msg": msg})
            except Exception as e:
                self.connected = False
                self.ws = None
                sio.emit("esp32_status", {"connected": False})
                print(f"⚠️  Mất kết nối ESP32: {e}")
            await asyncio.sleep(3)

    def send(self, cmd):
        if not self.connected or self.ws is None:
            return False
        future = asyncio.run_coroutine_threadsafe(self.ws.send(cmd), self.loop)
        try:
            future.result(timeout=2)
            return True
        except:
            return False

esp32 = ESP32Client()

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           esp32_ip=ESP32_IP,
                           commands=COMMAND_INFO)

@app.route("/predict", methods=["POST"])
def predict_route():
    audio_bytes = request.data
    if not audio_bytes:
        return jsonify({"error": "Không có audio"}), 400

    result = predict(audio_bytes)

    if result.get("is_owner") and result.get("command"):
        sent = esp32.send(result["command"])
        result["sent"] = sent

    sio.emit("prediction", result)
    return jsonify(result)

@app.route("/send/<cmd>")
def send_cmd(cmd):
    """Gửi lệnh thủ công (nút bấm)"""
    if cmd not in COMMAND_INFO:
        return jsonify({"error": "Lệnh không hợp lệ"}), 400
    sent = esp32.send(cmd)
    sio.emit("manual_cmd", {"command": cmd, "sent": sent})
    return jsonify({"command": cmd, "sent": sent})

@app.route("/esp32/status")
def esp32_status():
    return jsonify({"connected": esp32.connected, "uri": WS_URI})

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import socket
    load_models()
    # Lấy IP laptop
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
    except:
        local_ip = "localhost"
    finally:
        s.close()

    print("\n" + "═"*50)
    print("  🚗  VOICE CAR CONTROL  –  Web App")
    print("═"*50)
    print(f"  Laptop : http://localhost:5000")
    print(f"  Android: http://{local_ip}:5000")
    print("═"*50 + "\n")
    sio.run(app, host="0.0.0.0", port=5000, debug=False)
