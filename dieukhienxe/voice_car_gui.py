"""
╔══════════════════════════════════════════════════════╗
║    VOICE CAR CONTROLLER  — Modern Dashboard Edition  ║
║    pip install customtkinter sounddevice librosa     ║
║         joblib scikit-learn websockets numpy         ║
╚══════════════════════════════════════════════════════╝
"""

import os, sys, time, threading, asyncio, queue
import warnings; warnings.filterwarnings("ignore")
import customtkinter as ctk
from PIL import Image, ImageDraw
import io

# ── CONFIG ─────────────────────────────────────────────
MODEL_DIR   = r"D:\DUT\Year4\Term8\AI\dieukhienxe\models"
ESP32_IP    = "10.126.138.165"
ESP32_PORT  = 8765
WS_URI      = f"ws://{ESP32_IP}:{ESP32_PORT}"
SAMPLE_RATE = 16000
N_MFCC      = 13
DURATION    = 2.0
GMM_THRESHOLD = 0.0

COMMANDS = ['go', 'stop', 'left', 'right', 'down', 'on']
COMMAND_META = {
    "go":    {"label": "ĐI TỚI",   "symbol": "▲", "accent": "#00f0ff"}, # Cyan hiện đại hơn
    "stop":  {"label": "DỪNG LẠI", "symbol": "■", "accent": "#ff3355"},
    "left":  {"label": "RẼ TRÁI",  "symbol": "◀", "accent": "#ffb300"},
    "right": {"label": "RẼ PHẢI", "symbol": "▶", "accent": "#ffb300"},
    "down":  {"label": "LÙI XE",   "symbol": "▼", "accent": "#e0e6ed"},
    "on":    {"label": "SẴN SÀNG","symbol": "◆", "accent": "#00ff66"},
}

# ── PALETTE NÂNG CẤP (Sâu hơn, sang hơn) ───────────────
BG        = "#080b10"  # Tối sâu hơn
PANEL     = "#0f131e"  # Khối nền mịn
PANEL2    = "#141a29"  # Cell nền
BORDER    = "#182030"  
BORDER2   = "#222c40"  
TEAL      = "#00f0ff"  # Neon Cyan
GREEN     = "#00ff66"  
RED       = "#ff3355"  
ORANGE    = "#ffb300"  
TEXT      = "#e2e8f0"  
TEXT2     = "#94a3b8"  # Thêm sắc xám mờ hiện đại
TEXT3     = "#475569"  

# ── ML FUNCTIONS ───────────────────────────────────────
def load_models():
    import joblib
    keys = ["svm_command","scaler_svm","gmm_owner","gmm_others","scaler_gmm"]
    fmap = {k: f"{k}.pkl" for k in keys}
    models = {}
    for key, fname in fmap.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không tìm thấy: {path}")
        models[key] = joblib.load(path)
    return models

def extract_mfcc(y, sr=SAMPLE_RATE):
    import librosa, numpy as np
    y, _ = librosa.effects.trim(y, top_db=20)
    if len(y) < sr * 0.1: return None
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] < 9:
        mfcc = np.pad(mfcc, ((0,0),(0,9-mfcc.shape[1])), mode='edge')
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    c  = np.vstack([mfcc, d1, d2])
    return np.hstack([c.mean(axis=1), c.std(axis=1)]).reshape(1,-1)

def predict(audio, models, threshold=GMM_THRESHOLD):
    import numpy as np
    feat = extract_mfcc(audio)
    if feat is None: return None, None, None, None
    fg = models["scaler_gmm"].transform(feat)
    llr = (models["gmm_owner"].score_samples(fg)
           - models["gmm_others"].score_samples(fg))[0]
    fs  = models["scaler_svm"].transform(feat)
    cmd = models["svm_command"].predict(fs)[0]
    conf = models["svm_command"].predict_proba(fs)[0].max() * 100
    return cmd, conf, llr, llr > threshold

# ── WEBSOCKET CLIENT ───────────────────────────────────
class WSClient:
    def __init__(self, uri, on_status):
        self.uri = uri; self.ws = None; self.connected = False
        self.on_status = on_status
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())
    async def _connect(self):
        import websockets.legacy.client as wsl
        while True:
            try:
                self.on_status("connecting")
                async with wsl.connect(self.uri, ping_interval=5, ping_timeout=10, open_timeout=5) as ws:
                    self.ws = ws; self.connected = True; self.on_status("connected")
                    async for _ in ws: pass
            except:
                self.ws = None; self.connected = False; self.on_status("disconnected")
                await asyncio.sleep(3)
    def send(self, cmd):
        if not self.connected or not self.ws: return False
        fut = asyncio.run_coroutine_threadsafe(self.ws.send(cmd), self.loop)
        try: fut.result(timeout=2); return True
        except: return False

# ══════════════════════════════════════════════════════
#  MAIN APP (UPGRADED UI)
# ══════════════════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        
        self.title("Voice Car Cockpit Control")
        self.configure(fg_color=BG)
        
        self.geometry("920x580")
        self.resizable(False, False)

        self._models = None
        self._ws     = None
        self._rec    = False
        self._log_q  = queue.Queue()
        self._dir_widgets = {}   

        self._build()
        self._poll_log()
        threading.Thread(target=self._load_models, daemon=True).start()

    def _build(self):
        # ─── TOP HEADER BAR ───
        hdr = ctk.CTkFrame(self, fg_color="#0a0d14", corner_radius=0, height=60, border_width=1, border_color=BORDER)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        ctk.CTkLabel(hdr, text="⚡ VOICE CAR CONTROLLER", font=("Segoe UI", 16, "bold"),
                     text_color=TEAL).place(x=24, y=16)

        status_container = ctk.CTkFrame(hdr, fg_color="transparent")
        status_container.place(relx=1, x=-24, y=18, anchor="ne")
        
        self._dot = ctk.CTkLabel(status_container, text="●", font=("Arial", 14), text_color=ORANGE)
        self._dot.pack(side="left", padx=(0, 6))
        
        self._conn_lbl = ctk.CTkLabel(status_container, text="Đang kết nối thiết bị...",
                                       font=("Segoe UI", 12, "bold"), text_color=ORANGE)
        self._conn_lbl.pack(side="left")

        # ─── MAIN CONTENT SPLIT (Left / Right Layout) ───
        main_container = ctk.CTkFrame(self, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=20, pady=20)

        # ── COL LEFT: Control Panel (Grid & Mic Button) ──
        left_col = ctk.CTkFrame(main_container, fg_color="transparent")
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 10))

        grid_outer = ctk.CTkFrame(left_col, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        grid_outer.pack(fill="both", expand=True, pady=(0, 14))

        ctk.CTkLabel(grid_outer, text="HỆ THỐNG ĐIỀU KHIỂN HƯỚNG", font=("Segoe UI", 11, "bold"),
                     text_color=TEXT2).pack(anchor="w", padx=20, pady=(14, 6))

        grid = ctk.CTkFrame(grid_outer, fg_color="transparent")
        grid.pack(expand=True, padx=20, pady=(0, 14))

        layout = [
            [None,    "go",   "on"  ],
            ["left",  "stop", "right"],
            [None,    "down",  None ],
        ]
        
        # Render Command Grid mượt mà và trực quan hơn
        for r, row in enumerate(layout):
            for c, cmd in enumerate(row):
                if cmd:
                    m = COMMAND_META[cmd]
                    cell = ctk.CTkFrame(grid, width=125, height=95,
                                        fg_color=PANEL2, corner_radius=12,
                                        border_width=1, border_color=BORDER)
                    cell.grid(row=r, column=c, padx=6, pady=6)
                    cell.grid_propagate(False)
                    
                    sym = ctk.CTkLabel(cell, text=m["symbol"],
                                       font=("Segoe UI Symbol", 28), text_color=TEXT3)
                    sym.place(relx=0.5, rely=0.35, anchor="center")
                    
                    txt = ctk.CTkLabel(cell, text=m["label"],
                                       font=("Segoe UI", 11, "bold"), text_color=TEXT3)
                    txt.place(relx=0.5, rely=0.75, anchor="center")
                    
                    self._dir_widgets[cmd] = (cell, sym, txt)
                else:
                    # Tạo placeholder trống để giữ form lưới cân xứng hoàn hảo
                    ph = ctk.CTkFrame(grid, width=125, height=95, fg_color="transparent")
                    ph.grid(row=r, column=c, padx=6, pady=6)

        # Nút nhấn nói tích hợp hiệu ứng
        self._mic_btn = ctk.CTkButton(
            left_col,
            text="🎙   NHẤN GIỮ ĐỂ NÓI LỆNH",
            font=("Segoe UI", 14, "bold"),
            fg_color=TEAL, hover_color="#00cbd9",
            text_color="#06090e",
            height=54, corner_radius=14,
            command=self._on_mic,
            state="disabled"
        )
        self._mic_btn.pack(fill="x", side="bottom")

        # Thanh Progress Bar chạy ghi âm tinh gọn được lồng khéo léo ngay trên đỉnh nút bấm
        self._rec_bar = ctk.CTkProgressBar(left_col, height=4, corner_radius=2,
                                            fg_color=PANEL, progress_color=RED)
        self._rec_bar.set(0)
        self._rec_bar.pack(fill="x", side="bottom", pady=(0, 6))


        # ── COL RIGHT: Monitoring & Diagnostics ──
        right_col = ctk.CTkFrame(main_container, fg_color="transparent", width=460)
        right_col.pack(side="right", fill="both", padx=(10, 0))
        right_col.pack_propagate(False)

        # PANEL KẾT QUẢ NHẬN DIỆN
        res = ctk.CTkFrame(right_col, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        res.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(res, text="PHÂN TÍCH NHẬN DIỆN GIỌNG NÓI", font=("Segoe UI", 11, "bold"),
                     text_color=TEXT2).pack(anchor="w", padx=20, pady=(14, 10))

        # Khối hiển thị Lệnh lớn trực quan
        r1 = ctk.CTkFrame(res, fg_color=PANEL2, corner_radius=10, height=48)
        r1.pack(fill="x", padx=16, pady=4)
        r1.pack_propagate(False)
        ctk.CTkLabel(r1, text="LỆNH PHÁT HIỆN:", font=("Segoe UI", 12), text_color=TEXT2).pack(side="left", padx=14)
        self._cmd_lbl = ctk.CTkLabel(r1, text="WAITING...", font=("Courier New", 18, "bold"), text_color=TEXT3)
        self._cmd_lbl.pack(side="right", padx=14)

        # Độ tin cậy SVM
        r2 = ctk.CTkFrame(res, fg_color="transparent")
        r2.pack(fill="x", padx=16, pady=8)
        ctk.CTkLabel(r2, text="Độ tin cậy", font=("Segoe UI", 12), text_color=TEXT2).pack(side="left")
        self._conf_pct = ctk.CTkLabel(r2, text="—", font=("Courier New", 13, "bold"), text_color=TEXT2)
        self._conf_pct.pack(side="right")
        
        self._conf_bar = ctk.CTkProgressBar(res, height=6, corner_radius=3, fg_color=BORDER, progress_color=TEAL)
        self._conf_bar.set(0)
        self._conf_bar.pack(fill="x", padx=16, pady=(0, 10))

        # Xác thực chủ xe GMM
        r3 = ctk.CTkFrame(res, fg_color=PANEL2, corner_radius=10, height=40)
        r3.pack(fill="x", padx=16, pady=(4, 16))
        r3.pack_propagate(False)
        ctk.CTkLabel(r3, text="XÁC THỰC CHỦ XE:", font=("Segoe UI", 12), text_color=TEXT2).pack(side="left", padx=14)
        
        owner_right_box = ctk.CTkFrame(r3, fg_color="transparent")
        owner_right_box.pack(side="right", padx=14, fill="y")
        
        self._owner_lbl = ctk.CTkLabel(owner_right_box, text="CHƯA XÁC ĐỊNH", font=("Segoe UI", 12, "bold"), text_color=TEXT3)
        self._owner_lbl.pack(side="left", fill="y")
        self._llr_lbl = ctk.CTkLabel(owner_right_box, text="", font=("Courier New", 11), text_color=TEXT3)
        self._llr_lbl.pack(side="left", padx=(6, 0), fill="y")

        # SYSTEM LOG PANEL (Được kéo giãn rộng rãi, dễ đọc log debug)
        log_outer = ctk.CTkFrame(right_col, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        log_outer.pack(fill="both", expand=True)

        ctk.CTkLabel(log_outer, text="LOG TRẠNG THÁI HỆ THỐNG", font=("Segoe UI", 11, "bold"),
                     text_color=TEXT2).pack(anchor="w", padx=20, pady=(12, 6))

        self._log_box = ctk.CTkTextbox(
            log_outer, font=("Courier New", 12),
            fg_color="#0a0d14", text_color=TEXT2,
            border_width=1, border_color=BORDER,
            corner_radius=10,
            scrollbar_button_color=BORDER2,
            wrap="word", state="disabled",
        )
        self._log_box.pack(padx=16, pady=(0, 16), fill="both", expand=True)
        self._log_box.tag_config("ok",   foreground=GREEN)
        self._log_box.tag_config("err",  foreground=RED)
        self._log_box.tag_config("warn", foreground=ORANGE)
        self._log_box.tag_config("info", foreground=TEXT2)

        # STATUS BAR DƯỚI ĐÁY BẢNG ĐIỀU KHIỂN
        self._status = ctk.CTkLabel(self, text="Đang cấu hình hệ thống...",
                                     font=("Segoe UI", 11), text_color=TEXT3, anchor="w")
        self._status.place(x=24, rely=1, y=-22)

    # ── LOGGING ────────────────────────────────────────
    def _poll_log(self):
        while True:
            try:
                msg, tag = self._log_q.get_nowait()
                self._append_log(msg, tag)
            except queue.Empty:
                break
        self.after(80, self._poll_log)

    def _log(self, msg, tag="info"):
        self._log_q.put((msg, tag))

    def _append_log(self, msg, tag="info"):
        ts = time.strftime("%H:%M:%S")
        self._log_box.configure(state="normal")
        self._log_box.insert("end", f"[{ts}] ", "info")
        self._log_box.insert("end", f"{msg}\n", tag)
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    # ── LOAD MODELS ────────────────────────────────────
    def _load_models(self):
        try:
            self._log("Đang khởi tạo các mô hình AI...", "info")
            self._models = load_models()
            self._log("Hệ thống AI đã sẵn sàng ✓", "ok")
            self.after(0, lambda: [
                self._mic_btn.configure(state="normal"),
                self._status.configure(text="Sẵn sàng tiếp nhận lệnh thoại.", text_color=GREEN)
            ])
            self._ws = WSClient(WS_URI, self._ws_status)
        except Exception as e:
            self._log(f"Lỗi tải model: {e}", "err")
            self.after(0, lambda: self._status.configure(text=f"Lỗi: {e}", text_color=RED))

    # ── WS STATUS ──────────────────────────────────────
    def _ws_status(self, st):
        def _u():
            if st == "connected":
                self._dot.configure(text_color=GREEN)
                self._conn_lbl.configure(text=f"ESP32 CONNECTED ({ESP32_IP})", text_color=GREEN)
                self._log(f"Kết nối thành công đến trạm ESP32 [{ESP32_IP}]", "ok")
            elif st == "disconnected":
                self._dot.configure(text_color=RED)
                self._conn_lbl.configure(text="MẤT KẾT NỐI ESP32", text_color=RED)
                self._log("Mất liên kết với ESP32 — Đang tự động kết nối lại sau 3s...", "err")
            else:
                self._dot.configure(text_color=ORANGE)
                self._conn_lbl.configure(text="LINKING...", text_color=ORANGE)
        self.after(0, _u)

    # ── MIC BUTTON ─────────────────────────────────────
    def _on_mic(self):
        if self._rec or self._models is None: return
        threading.Thread(target=self._do_record, daemon=True).start()

    def _do_record(self):
        import sounddevice as sd, numpy as np
        self._rec = True
        self.after(0, lambda: [
            self._mic_btn.configure(state="disabled",
                text=f"⏺   ĐANG THU ÂM HỆ THỐNG ({DURATION}s)",
                fg_color=RED, text_color="white"),
            self._reset_result(),
        ])
        self._animate_rec(0)

        try:
            audio = sd.rec(int(DURATION * SAMPLE_RATE),
                           samplerate=SAMPLE_RATE, channels=1, dtype="float32")
            sd.wait()
            audio = audio.flatten()
            cmd, conf, llr, is_owner = predict(audio, self._models)
            self.after(0, lambda: self._show_result(cmd, conf, llr, is_owner))
        except Exception as e:
            self._log(f"Lỗi thu âm: {e}", "err")
        finally:
            self._rec = False
            self.after(0, lambda: [
                self._mic_btn.configure(state="normal",
                    text="🎙   NHẤN GIỮ ĐỂ NÓI LỆNH",
                    fg_color=TEAL, hover_color="#00cbd9", text_color="#06090e"),
                self._rec_bar.set(0),
            ])

    def _animate_rec(self, step):
        if not self._rec: return
        self._rec_bar.set((step % 100) / 100)
        self.after(40, lambda: self._animate_rec(step + 3))

    # ── RESULT ─────────────────────────────────────────
    def _reset_result(self):
        self._cmd_lbl.configure(text="PROCESSING...", text_color=TEXT2)
        self._conf_bar.configure(progress_color=TEAL); self._conf_bar.set(0)
        self._conf_pct.configure(text="—", text_color=TEXT2)
        self._owner_lbl.configure(text="XÁC THỰC...", text_color=TEXT2)
        self._llr_lbl.configure(text="")
        for cmd, (cell, sym, txt) in self._dir_widgets.items():
            cell.configure(border_color=BORDER, border_width=1, fg_color=PANEL2)
            sym.configure(text_color=TEXT3)
            txt.configure(text_color=TEXT3)

    def _show_result(self, cmd, conf, llr, is_owner):
        if cmd is None:
            self._cmd_lbl.configure(text="UNKNW", text_color=ORANGE)
            self._log("Tín hiệu âm thanh quá yếu hoặc không hợp lệ.", "warn")
            return

        m = COMMAND_META.get(cmd, {"label": cmd.upper(), "accent": TEAL})
        color = m["accent"] if is_owner else RED

        # Hiển thị lệnh bằng chữ in hoa, màu sắc thay đổi dựa trên kết quả kiểm tra chủ xe
        self._cmd_lbl.configure(text=m["label"], text_color=color)

        # Thanh tin cậy đổi màu thông minh theo mức độ chính xác
        bar_col = GREEN if conf >= 70 else (ORANGE if conf >= 50 else RED)
        self._conf_bar.configure(progress_color=bar_col)
        self._conf_bar.set(conf / 100)
        self._conf_pct.configure(text=f"{conf:.1f}%", text_color=bar_col)

        # Trạng thái xác thực chủ xe trực quan
        if is_owner:
            self._owner_lbl.configure(text="CHỦ XE VERIFIED", text_color=GREEN)
        else:
            self._owner_lbl.configure(text="BỊ TỪ CHỐI (GUEST)", text_color=RED)
        self._llr_lbl.configure(text=f" [LLR: {llr:.2f}]", text_color=TEXT3)

        # Kích hoạt hiệu ứng "Sáng rực" (Glow Accent) trên Ô Lưới điều hướng tương ứng
        if cmd in self._dir_widgets:
            cell, sym, txt = self._dir_widgets[cmd]
            # Nếu đúng chủ xe: đổi nền sang tone màu lệnh dịu, viền sáng đậm. Sai: Đổi cụm sang màu cảnh báo đỏ chìm.
            cell.configure(border_color=color, border_width=2,
                           fg_color="#0c1d24" if is_owner else "#1c0d12")
            sym.configure(text_color=color)
            txt.configure(text_color=color)

        # Gửi dữ liệu & Ghi Log
        if is_owner:
            sent = self._ws.send(cmd) if self._ws else False
            self._log(
                f"Đã thực thi [{cmd.upper()}] (Độ tin cậy: {conf:.1f}%) → Gửi ESP32: {'Thành công ✓' if sent else 'Thất bại ✗ (Chưa kết nối)'}",
                "ok" if sent else "warn"
            )
            self._status.configure(
                text=f"✓ Chấp nhận lệnh thoại: {m['label']}", text_color=GREEN)
        else:
            self._log(f"Từ chối quyền điều khiển — Sai lệch nhận dạng vân giọng (LLR={llr:.2f})", "err")
            self._status.configure(text="⛔ Từ chối: Vân giọng không trùng khớp với chủ xe!", text_color=RED)

# ──────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
