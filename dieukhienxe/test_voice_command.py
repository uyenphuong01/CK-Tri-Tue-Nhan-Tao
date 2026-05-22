
import os, sys, time, asyncio, threading
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────
MODEL_DIR   = "D:\DUT\Year4\Term8\AI\dieukhienxe\models"         
ESP32_IP      = "10.126.138.165"   
ESP32_PORT    = 8765
WS_URI        = f"ws://{ESP32_IP}:{ESP32_PORT}"

SAMPLE_RATE   = 16000
N_MFCC        = 13
DURATION      = 2.0              # giây ghi âm
GMM_THRESHOLD = 0.0              # hạ xuống -2~-5 nếu hay bị từ chối

COMMANDS      = ['go', 'stop', 'left', 'right', 'down', 'on']
COMMAND_LABEL = {
    "go":    "⬆️  ĐI TỚI",
    "stop":  "🛑  DỪNG",
    "left":  "⬅️  RẼ TRÁI",
    "right": "➡️  RẼ PHẢI",
    "down":  "⬇️  LÙI",
    "on":    "🔛  BẬT / SẴN SÀNG",
}

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_models():
    import joblib
    files = {
        "svm_command": "svm_command.pkl",
        "scaler_svm":  "scaler_svm.pkl",
        "gmm_owner":   "gmm_owner.pkl",
        "gmm_others":  "gmm_others.pkl",
        "scaler_gmm":  "scaler_gmm.pkl",
    }
    models = {}
    print(" Đang tải model...")
    for key, fname in files.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"   Không tìm thấy: {path}")
            sys.exit(1)
        models[key] = joblib.load(path)
        print(f"    {fname}")
    return models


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
# NHẬN DẠNG
# ─────────────────────────────────────────────
def predict(audio, models, threshold=GMM_THRESHOLD):
    feat = extract_mfcc(audio)
    if feat is None:
        return None, None, None, None

    feat_gmm = models["scaler_gmm"].transform(feat)
    llr = (models["gmm_owner"].score_samples(feat_gmm)
           - models["gmm_others"].score_samples(feat_gmm))[0]
    is_owner = llr > threshold

    feat_svm   = models["scaler_svm"].transform(feat)
    command    = models["svm_command"].predict(feat_svm)[0]
    confidence = models["svm_command"].predict_proba(feat_svm)[0].max() * 100

    return command, confidence, llr, is_owner


# ─────────────────────────────────────────────
# GHI ÂM
# ─────────────────────────────────────────────
def record_audio(duration=DURATION, sr=SAMPLE_RATE):
    import sounddevice as sd
    print(f"    Ghi âm {duration}s... nói ngay!")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


# ─────────────────────────────────────────────
# WEBSOCKET CLIENT (chạy trong thread riêng)
# ─────────────────────────────────────────────
class WSClient:
    def __init__(self, uri):
        self.uri       = uri
        self.ws        = None
        self.connected = False
        self.loop      = asyncio.new_event_loop()
        self._thread   = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())

    async def _connect(self):
        import websockets.legacy.client as ws_legacy
        while True:
            try:
                print(f"    Đang kết nối ESP32: {self.uri}")
                async with ws_legacy.connect(
                    self.uri,
                    ping_interval=5,
                    ping_timeout=10,
                    open_timeout=5
                ) as ws:
                    self.ws        = ws
                    self.connected = True
                    print("   ✅ Kết nối ESP32 thành công!\n")
                    async for msg in ws:
                        print(f"   📩 ESP32: {msg}")
            except Exception as e:
                self.connected = False
                self.ws        = None
                print(f"   ❌ Lỗi WebSocket: {e}")
                print(f"    Thử lại sau 3 giây...")
                await asyncio.sleep(3)


    def send(self, command: str):
        """Gửi lệnh thread-safe từ main thread."""
        if not self.connected or self.ws is None:
            print("     Chưa kết nối ESP32, lệnh bị bỏ qua")
            return
        future = asyncio.run_coroutine_threadsafe(
            self.ws.send(command), self.loop
        )
        try:
            future.result(timeout=2)
            print(f"    Đã gửi: [{command}]")
        except Exception as e:
            print(f"    Gửi thất bại: {e}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("╔══════════════════════════════════════════════╗")
    print("║    ĐIỀU KHIỂN XE BẰNG GIỌNG NÓI + WiFi       ║")
    print("╚══════════════════════════════════════════════╝\n")

    # Kiểm tra IP đã đổi chưa
    if "192.168.x.x" in ESP32_IP:
        print("  Bạn chưa đổi ESP32_IP trong file này!")
        print("   Xem IP trên Serial Monitor của Arduino IDE\n")
        sys.exit(1)

    models = load_models()
    ws     = WSClient(WS_URI)

    # Chờ kết nối
    time.sleep(2)
    if not ws.connected:
        print("\n  Chưa kết nối được ESP32.")
        print("   Kiểm tra:")
        print("   1. ESP32 và laptop cùng WiFi?")
        print("   2. IP đúng chưa? (xem Serial Monitor)")
        print("   3. ESP32 đã nạp code và chạy chưa?\n")
        cont = input("Tiếp tục thử không? (y/N): ").strip().lower()
        if cont != "y":
            sys.exit(0)

    print("\n" + "─" * 47)
    print("  [ Enter ] ghi âm   |   [ Ctrl+C ] thoát")
    print("─" * 47 + "\n")

    try:
        while True:
            input("▶  Nhấn Enter để nói lệnh... ")

            audio = record_audio()
            command, confidence, llr, is_owner = predict(audio, models)

            print("\n" + "═" * 47)
            if command is None:
                print("    Âm thanh quá ngắn/lặng, bỏ qua")
            else:
                print(f"  🔊 Giọng chủ xe : {'✅ CÓ' if is_owner else '❌ KHÔNG'}  (LLR={llr:.2f})")
                if not is_owner:
                    print("  ⛔ Từ chối – không phải giọng chủ xe")
                else:
                    label = COMMAND_LABEL.get(command, command.upper())
                    bar   = "█" * int(confidence / 5)
                    print(f"   Lệnh : {label}")
                    print(f"   Tin cậy: {bar} {confidence:.1f}%")
                    ws.send(command)
            print("═" * 47 + "\n")

    except KeyboardInterrupt:
        print("\n  🛑 Dừng. Gửi lệnh STOP về xe...")
        ws.send("stop")
        time.sleep(0.5)
        print("  Thoát.")


if __name__ == "__main__":
    main()