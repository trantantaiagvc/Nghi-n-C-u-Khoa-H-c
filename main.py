from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageTk, ImageFont, ImageDraw
import customtkinter as ctk
from tkinter import filedialog, messagebox
from waste_mapping import get_waste_info 

MODEL_PATH = Path(r"D:\Garbage_Detection\demo\dataset\runs\detect\train_yolov8m_gpu3\weights\best.pt")
APP_TITLE = "Nhận dạng & Phân loại rác thông minh"
APP_W, APP_H = 1200, 760

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")


class SmartWasteApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry(f"{APP_W}x{APP_H}")
        self.minsize(1000, 660)

        self.cap = None
        self.running = False
        self.model = None
        self.save_dir = Path("captures"); self.save_dir.mkdir(parents=True, exist_ok=True)
        self.conf = ctk.DoubleVar(value=0.35)
        self.fps_str = ctk.StringVar(value="FPS 0.0")
        self.status_str = ctk.StringVar(value="Đang khởi tạo...")
        self.device_opt = "cuda" if self._has_cuda() else "cpu"
        self.detect_on = True

        self.cam_id = ctk.StringVar(value="0")
        self.static_image = None

        self._build_layout()
        self._auto_load_model()
        self.after(1000, self._start_cam)
        self._last_tab = "Camera"
        self.after(1000, self._check_tab_change)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ========================= UI =========================
    def _build_layout(self):
        sidebar = ctk.CTkFrame(self, corner_radius=20)
        sidebar.pack(side="left", fill="y", padx=16, pady=16)

 
        ctk.CTkLabel(sidebar, text="ĐỘ TIN CẬY (conf)").pack()
        ctk.CTkSlider(sidebar, from_=0.1, to=0.9, number_of_steps=17, variable=self.conf).pack(padx=12, pady=(2, 14), fill="x")

        ctk.CTkButton(sidebar, text="Chụp ảnh", command=self._capture).pack(padx=12, pady=(4, 8))
        ctk.CTkButton(sidebar, text="Chọn ảnh", command=self._choose_image).pack(padx=12, pady=(0, 8))

        ctk.CTkLabel(sidebar, textvariable=self.status_str, wraplength=220,
                     fg_color=("gray90", "gray70"), corner_radius=12,
                     padx=10, pady=8, anchor="w", text_color="black").pack(
            padx=12, pady=(8, 6), fill="x")
        ctk.CTkLabel(sidebar, textvariable=self.fps_str, text_color="white").pack(pady=(0, 10))

   
        ctk.CTkLabel(sidebar, text="", fg_color="transparent").pack(fill="y", expand=True) 

        legend_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        legend_frame.pack(fill="x", padx=10, pady=(10, 16))

        ctk.CTkLabel(legend_frame, text="Chú giải phân loại:", font=("Segoe UI", 16, "bold"), anchor="w").pack(fill="x", pady=(0, 8))

        # 1. Hữu cơ (Xanh lá)
        ctk.CTkLabel(legend_frame, text="🗑️  Hữu cơ", text_color="#2ECC71", font=("Segoe UI", 14, "bold"), anchor="w").pack(fill="x", pady=2)
        
        # 2. Vô cơ (Xanh dương)
        ctk.CTkLabel(legend_frame, text="🗑️  Vô cơ", text_color="#DB3434", font=("Segoe UI", 14, "bold"), anchor="w").pack(fill="x", pady=2)
        
        # 3. Rác còn lại (Cam)
        ctk.CTkLabel(legend_frame, text="🗑️  Rác còn lại", text_color="#E3E622", font=("Segoe UI", 14, "bold"), anchor="w").pack(fill="x", pady=2)
        
        # 4. Không xác định (Xám)
        ctk.CTkLabel(legend_frame, text="🗑️  Không xác định", text_color="#95A5A6", font=("Segoe UI", 14, "bold"), anchor="w").pack(fill="x", pady=2)
        
        tabs = ctk.CTkTabview(self, corner_radius=20)
        tabs.pack(side="left", fill="both", expand=True, padx=(0, 16), pady=16)
        tabs.add("Camera")
        tabs.add("Ảnh")
        self.tabs = tabs

        cam_tab = tabs.tab("Camera")
        bar = ctk.CTkFrame(cam_tab, corner_radius=16)
        bar.pack(fill="x", padx=16, pady=12)
        ctk.CTkLabel(bar, text="Camera ID").pack(side="left", padx=(12, 6))
        self.cam_menu = ctk.CTkOptionMenu(bar, values=self._probe_cameras(), variable=self.cam_id, width=90)
        self.cam_menu.pack(side="left", padx=(0, 8))
        ctk.CTkButton(bar, text="Làm mới", width=90, command=self._refresh_cams).pack(side="left", padx=(0, 8))
        ctk.CTkButton(bar, text="Dừng", command=self._stop_cam, height=36, fg_color="#FF4C4C").pack(side="left", padx=6)

        self.video_frame = ctk.CTkFrame(cam_tab, corner_radius=16)
        self.video_frame.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.video_label = ctk.CTkLabel(self.video_frame, text="Video sẽ hiển thị ở đây")
        self.video_label.pack(expand=True, fill="both", padx=12, pady=12)

        img_tab = tabs.tab("Ảnh")
        self.img_frame = ctk.CTkFrame(img_tab, corner_radius=16)
        self.img_frame.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.img_label = ctk.CTkLabel(self.img_frame, text="Ảnh sẽ hiển thị ở đây")
        self.img_label.pack(expand=True, fill="both", padx=12, pady=12)

    # ========================= MODEL =========================
    def _auto_load_model(self):
        from ultralytics import YOLO
        if not MODEL_PATH.exists():
            self.status_str.set(f"Không tìm thấy model: {MODEL_PATH}")
            return
        self.model = YOLO(str(MODEL_PATH))
        try:
            self.model.fuse()
        except Exception:
            pass
        self.status_str.set("Mô hình nhận dạng đã sẵn sàng")

    def _has_cuda(self):
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    # ========================= CAMERA =========================
    def _probe_cameras(self, max_id=5):
        found = []
        for i in range(max_id):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                found.append(str(i))
            cap.release()
        return found or ["0"]

    def _refresh_cams(self):
        self.status_str.set("Đang quét lại camera...")
        self.update_idletasks()
        new_cams = self._probe_cameras()
        self.cam_menu.configure(values=new_cams)
        if self.cam_id.get() not in new_cams:
            self.cam_id.set(new_cams[0])
        self._stop_cam()
        time.sleep(0.5)
        self._start_cam()
        self.status_str.set(f"Đã cập nhật camera (ID {self.cam_id.get()})")

    def _start_cam(self):
        if self.running:
            return
        try:
            cam_id = int(self.cam_id.get())
        except ValueError:
            cam_id = 0
        self.cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera", f"Không mở được camera {cam_id}")
            return
        self.running = True
        self.status_str.set(f"Đang quét camera (ID {cam_id})...")
        self._last_ts = time.time()
        self._update_cam_loop()

    def _stop_cam(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.video_label.configure(image=None, text="Đã dừng camera")
        self.fps_str.set("FPS 0.0")

    def _update_cam_loop(self):
        if not self.running or not self.cap:
            return
        ok, frame = self.cap.read()
        if not ok:
            self._stop_cam()
            return
        frame = self._run_detect(frame)
        now = time.time()
        fps = 1.0 / max(1e-5, now - self._last_ts)
        self._last_ts = now
        self.fps_str.set(f"FPS {fps:.1f}")
        self._render_to_label(frame, self.video_label)
        self.after(1, self._update_cam_loop)

    # ========================= IMAGE =========================
    def _choose_image(self):
        path = filedialog.askopenfilename(title="Chọn ảnh", filetypes=[("Ảnh", "*.jpg;*.jpeg;*.png")])
        if not path:
            return
        self._stop_cam()
        img = self._read_image(path)
        self.static_image = img
        self.status_str.set(f"📷 Ảnh: {Path(path).name}")
        self._render_to_label(img, self.img_label)
        self._process_current_image()

    def _process_current_image(self):
        if self.static_image is None or self.model is None:
            return
        frame = self._run_detect(self.static_image.copy())
        self._render_to_label(frame, self.img_label)

    # ========================= DETECTION =========================
    def _run_detect(self, frame):
        res = self.model.predict(frame, imgsz=640, conf=float(self.conf.get()), device=self.device_opt, verbose=False)
        annotated = frame.copy() 

        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 32) 
        except Exception: 
            font = ImageFont.load_default()

        boxes = res[0].boxes
        names = res[0].names
        
        labels_to_draw = []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy

                current_label = names[cls_id]
                current_color = (0, 255, 0) 
                current_group = ""
                display_text = ""
                
                conf_percent_str = f"{conf*100:.0f}%"
                if conf < 0.5:
                    current_label = "Không xác định"
                    current_color = (128, 128, 128)  
                    current_group = "Không xác định"
                    display_text = f"{current_label} ({conf_percent_str}) => {current_group}"
                else:
                    info = get_waste_info(current_label)
                    color_from_info = info.get("color", (0, 255, 0)) # Mặc định xanh nếu không có
                    if isinstance(color_from_info, str) and color_from_info.startswith("#"):              
                        current_color = tuple(int(color_from_info[i:i+2], 16) for i in (1, 3, 5))
                    else:                      
                        current_color = color_from_info
                    
                    current_group = info.get("group", "Chưa phân loại") # Mặc định nếu không có group

                    display_text = f"{current_label} ({conf_percent_str}) => {current_group}"
                
                labels_to_draw.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "color": current_color, 
                    "text": display_text
                })

                cv2.rectangle(annotated, (x1, y1), (x2, y2), current_color, 5)

        pil_base = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay  = Image.new("RGBA", pil_base.size, (0, 0, 0, 0))
        draw     = ImageDraw.Draw(overlay)

        for item in labels_to_draw:
            x1, y1, y2 = item["x1"], item["y1"], item["y2"] 
            color = item["color"]
            text = item["text"]

            pad = 8
            try:

                left, top, right, bottom = font.getbbox(text)
                tw, th = right - left, bottom - top
            except AttributeError: 
                tw, th = font.getsize(text)
            
            img_w, img_h = annotated.shape[1], annotated.shape[0]

            bx1 = max(4, min(x1, img_w - tw - 2*pad - 4)) 
            by2 = y1 - 2
            by1 = max(4, by2 - th - 2*pad) 

            bx2 = min(bx1 + tw + 2*pad, img_w - 4) 
            bx1 = max(4, bx2 - (tw + 2*pad)) 

            try:
                outline_color_rgba = (color[2], color[1], color[0], 255)
            except (IndexError, TypeError):
                outline_color_rgba = (0, 255, 0, 255) 

            draw.rounded_rectangle((bx1, by1, bx2, by2), radius=6, 
                                fill=(0, 0, 0, 150), outline=outline_color_rgba, width=2)

            tx, ty = bx1 + pad, by1 + pad
            draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
        
        pil_out   = Image.alpha_composite(pil_base, overlay).convert("RGB")
        final_annotated = cv2.cvtColor(np.array(pil_out), cv2.COLOR_RGB2BGR)

        return final_annotated

    # ========================= UTILS =========================
    def _render_to_label(self, frame_bgr, tk_label):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        w = tk_label.winfo_width() or (APP_W - 380)
        h = tk_label.winfo_height() or (APP_H - 220)
        im.thumbnail((w, h), Image.LANCZOS)
        tkimg = ImageTk.PhotoImage(im)
        tk_label.configure(image=tkimg, text="")
        tk_label.image = tkimg

    def _read_image(self, path):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = cv2.imread(path)
        return img

    def _capture(self):
        if not (self.cap and self.running):
            messagebox.showinfo("Capture", "Hãy bật camera trước.")
            return
        ok, frame = self.cap.read()
        if not ok:
            messagebox.showerror("Capture", "Không đọc được khung hình.")
            return
        ts = time.strftime("%Y%m%d-%H%M%S")
        out = self.save_dir / f"frame_{ts}.jpg"
        cv2.imwrite(str(out), frame)
        self.status_str.set(f"Đã lưu: {out.name}")

    def _check_tab_change(self):
        try:
            tab = self.tabs.get()
        except Exception:
            tab = "Camera"
        if tab != getattr(self, "_last_tab", None):
            if tab == "Ảnh":
                self._stop_cam()
                self.status_str.set("Đang ở chế độ xem ảnh (Camera tạm dừng)")
            elif tab == "Camera":
                self._start_cam()
            self._last_tab = tab
        self.after(1000, self._check_tab_change)

    def _on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    SmartWasteApp().mainloop()
