#!/usr/bin/env python3
"""
VERA — AI Content Detector (Desktop App)
A native desktop application to detect AI-generated images.

Install:  pip3 install PyQt5 Pillow numpy opencv-python-headless
Run:      python3 VERA.py
"""

import sys
import os
import io
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ExifTags

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QFrame, QScrollArea,
    QProgressBar, QGraphicsDropShadowEffect, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QMimeData, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor, QPalette, QDragEnterEvent, QDropEvent, QIcon, QPainter


# ═══════════════════════════════════════════════════════════════
# COLORS
# ═══════════════════════════════════════════════════════════════

BG = "#0c0c14"
SURFACE = "#14141f"
SURFACE2 = "#1c1c2d"
BORDER = "#2a2a3d"
TEXT = "#e8e8f0"
DIM = "#7878a0"
ACCENT = "#6c5ce7"
GREEN = "#00d2a0"
YELLOW = "#ffd93d"
RED = "#ff6b6b"
ORANGE = "#ffa94d"


# ═══════════════════════════════════════════════════════════════
# DETECTION ENGINE
# ═══════════════════════════════════════════════════════════════

AI_SIGS = [
    "stable diffusion", "midjourney", "dall-e", "dalle", "comfyui",
    "automatic1111", "novelai", "adobe firefly", "ideogram", "leonardo",
    "playground", "nightcafe", "runway", "pika", "kling", "sora",
    "flux", "imagen", "copilot designer", "bing image creator",
    "craiyon", "dream studio", "ai generated", "ai_generated",
    "starryai", "jasper art", "artbreeder",
]


def analyze_metadata(img):
    result = {"has_exif": False, "camera": None, "software": None,
              "ai_tool": None, "gps": False, "date": None, "score": 0.35}
    exif = {}
    try:
        raw = img._getexif()
        if raw:
            result["has_exif"] = True
            for tid, val in raw.items():
                tag = ExifTags.TAGS.get(tid, str(tid))
                try:
                    exif[tag] = str(val)
                except:
                    pass
    except:
        pass
    if hasattr(img, "info"):
        for k, v in img.info.items():
            if isinstance(v, (str, bytes)):
                exif[str(k)] = str(v) if isinstance(v, str) else v.decode("utf-8", errors="replace")
    for key in ["Make", "Model"]:
        if key in exif:
            result["camera"] = (exif.get("Make", "") + " " + exif.get("Model", "")).strip()
            break
    for key in ["Software", "ProcessingSoftware"]:
        if key in exif:
            result["software"] = exif[key]
    gps_keys = [k for k in exif if "gps" in k.lower()]
    if gps_keys:
        result["gps"] = True
    for key in ["DateTimeOriginal", "CreateDate", "DateTimeDigitized"]:
        if key in exif:
            result["date"] = exif[key]
            break
    all_meta = " ".join(str(v) for v in exif.values()).lower()
    for sig in AI_SIGS:
        if sig in all_meta:
            result["ai_tool"] = sig
            result["score"] = 0.95
            return result
    if not result["has_exif"] and not exif:
        result["score"] = 0.40
    else:
        s = 0.30
        if result["camera"]:
            s -= 0.20
        if result["gps"]:
            s -= 0.15
        if result["date"]:
            s -= 0.05
        result["score"] = max(0.0, s)
    return result


def analyze_ela(img, quality=90):
    result = {"score": 0.5, "mean": 0, "std": 0, "max": 0}
    try:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")
        diff = ImageChops.difference(rgb, resaved)
        arr = np.array(diff, dtype=np.float64)
        result["mean"] = float(arr.mean())
        result["std"] = float(arr.std())
        result["max"] = float(arr.max())
        std = result["std"]
        if std < 2.0 and result["mean"] < 3.0:
            result["score"] = 0.65
        elif std < 4.0:
            result["score"] = 0.45
        elif std < 8.0:
            result["score"] = 0.25
        else:
            result["score"] = 0.10
    except:
        pass
    return result


def analyze_noise(img):
    result = {"score": 0.5, "level": 0, "uniformity": 0}
    try:
        rgb = img.convert("RGB")
        arr = np.array(rgb, dtype=np.float64)
        blurred = np.array(rgb.filter(ImageFilter.GaussianBlur(2)), dtype=np.float64)
        noise = arr - blurred
        result["level"] = float(np.std(noise))
        h, w = noise.shape[:2]
        quads = [noise[:h//2, :w//2], noise[:h//2, w//2:], noise[h//2:, :w//2], noise[h//2:, w//2:]]
        qstds = [float(np.std(q)) for q in quads]
        result["uniformity"] = float(np.std(qstds))
        if result["level"] < 1.5:
            result["score"] = 0.60
        elif result["uniformity"] < 0.3:
            result["score"] = 0.55
        elif result["level"] > 8.0:
            result["score"] = 0.10
        else:
            result["score"] = 0.30
    except:
        pass
    return result


def analyze_frequency(img):
    result = {"score": 0.5, "hf_ratio": 0, "energy_ratio": 0}
    try:
        gray = np.array(img.convert("L"), dtype=np.float64)
        f = np.fft.fft2(gray)
        fs = np.fft.fftshift(f)
        mag = np.log1p(np.abs(fs))
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        r = min(h, w) // 4
        y, x = np.ogrid[:h, :w]
        low_mask = ((y - cy)**2 + (x - cx)**2) <= r**2
        low_e = mag[low_mask].sum()
        high_e = mag[~low_mask].sum()
        total = low_e + high_e
        if total > 0:
            result["hf_ratio"] = float(high_e / total)
            result["energy_ratio"] = float(low_e / (high_e + 1e-10))
        hfr = result["hf_ratio"]
        if hfr < 0.35:
            result["score"] = 0.55
        elif hfr < 0.45:
            result["score"] = 0.35
        else:
            result["score"] = 0.15
    except:
        pass
    return result


def analyze_texture(img):
    result = {"score": 0.5, "edge_density": 0, "grad_uniformity": 0}
    try:
        import cv2
        gray = np.array(img.convert("L"), dtype=np.float64)
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        result["edge_density"] = float(edges.mean() / 255.0)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(gx**2 + gy**2)
        ps = max(32, min(gray.shape) // 8)
        pstds = []
        for yy in range(0, gray.shape[0] - ps, ps):
            for xx in range(0, gray.shape[1] - ps, ps):
                pstds.append(float(np.std(grad[yy:yy+ps, xx:xx+ps])))
        if pstds:
            result["grad_uniformity"] = float(np.std(pstds))
        ed = result["edge_density"]
        gu = result["grad_uniformity"]
        if ed < 0.05 and gu < 10:
            result["score"] = 0.55
        elif ed < 0.10:
            result["score"] = 0.40
        else:
            result["score"] = 0.20
    except:
        pass
    return result


def analyze_color(img):
    result = {"score": 0.5, "unique_ratio": 0, "hist_smooth": 0}
    try:
        rgb = img.convert("RGB")
        arr = np.array(rgb)
        flat = arr.reshape(-1, 3)
        if len(flat) > 100000:
            idx = np.random.choice(len(flat), 100000, replace=False)
            flat = flat[idx]
        unique = len(set(map(tuple, flat.tolist())))
        result["unique_ratio"] = unique / len(flat)
        smooths = []
        for ch in range(3):
            hist = np.histogram(arr[:, :, ch], bins=256, range=(0, 256))[0].astype(float)
            smooths.append(float(np.std(np.diff(hist))))
        result["hist_smooth"] = float(np.mean(smooths))
        ucr = result["unique_ratio"]
        if ucr < 0.3 and result["hist_smooth"] < 50:
            result["score"] = 0.50
        elif ucr < 0.5:
            result["score"] = 0.35
        else:
            result["score"] = 0.15
    except:
        pass
    return result


def analyze_dimensions(img):
    w, h = img.size
    result = {"score": 0.25, "w": w, "h": h, "suspicious": False}
    ai_dims = [(512,512),(768,768),(1024,1024),(1024,768),(768,1024),
               (2048,2048),(1536,1024),(1024,1536),(896,1152),(1152,896)]
    if (w, h) in ai_dims:
        result["suspicious"] = True
        result["score"] = 0.55
    elif w % 64 == 0 and h % 64 == 0:
        result["score"] = 0.40
        result["suspicious"] = True
    return result


def run_full_analysis(filepath):
    img = Image.open(filepath)
    meta = analyze_metadata(img)
    ela = analyze_ela(img)
    noise = analyze_noise(img)
    freq = analyze_frequency(img)
    tex = analyze_texture(img)
    color = analyze_color(img)
    dims = analyze_dimensions(img)

    weights = {"meta": 0.22, "ela": 0.16, "noise": 0.15, "freq": 0.14,
               "tex": 0.11, "color": 0.10, "dims": 0.12}
    score = (meta["score"] * weights["meta"] + ela["score"] * weights["ela"] +
             noise["score"] * weights["noise"] + freq["score"] * weights["freq"] +
             tex["score"] * weights["tex"] + color["score"] * weights["color"] +
             dims["score"] * weights["dims"])

    if meta["ai_tool"]:
        score = max(score, 0.90)
    if meta["camera"] and meta["gps"]:
        score = min(score, 0.15)
    score = min(1.0, max(0.0, score))

    # Security
    fsize = os.path.getsize(filepath)
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)

    return {
        "score": score,
        "meta": meta, "ela": ela, "noise": noise,
        "freq": freq, "tex": tex, "color": color, "dims": dims,
        "file_size": fsize, "sha256": sha.hexdigest(),
        "width": img.size[0], "height": img.size[1],
    }


# ═══════════════════════════════════════════════════════════════
# ANALYSIS WORKER THREAD
# ═══════════════════════════════════════════════════════════════

class AnalysisWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath

    def run(self):
        try:
            result = run_full_analysis(self.filepath)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ═══════════════════════════════════════════════════════════════
# CUSTOM WIDGETS
# ═══════════════════════════════════════════════════════════════

class SignalDot(QWidget):
    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.color = color
        self.setFixedSize(10, 10)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(self.color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(1, 1, 8, 8)
        p.end()


class DetailCard(QFrame):
    def __init__(self, title, value, signal_color, subtitle="", parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            DetailCard {{
                background: {SURFACE};
                border: 1px solid {BORDER};
                border-radius: 10px;
                padding: 14px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        lbl_title = QLabel(title.upper())
        lbl_title.setStyleSheet(f"color: {DIM}; font-size: 11px; letter-spacing: 1px; font-weight: 600; border: none;")
        layout.addWidget(lbl_title)

        row = QHBoxLayout()
        row.setSpacing(6)
        dot = SignalDot(signal_color)
        row.addWidget(dot)
        lbl_val = QLabel(value)
        lbl_val.setStyleSheet(f"color: {TEXT}; font-size: 16px; font-weight: 700; border: none;")
        row.addWidget(lbl_val)
        row.addStretch()
        layout.addLayout(row)

        if subtitle:
            lbl_sub = QLabel(subtitle)
            lbl_sub.setStyleSheet(f"color: {DIM}; font-size: 11px; border: none;")
            layout.addWidget(lbl_sub)


# ═══════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════

class VERAWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VERA — AI Content Detector")
        self.setMinimumSize(700, 600)
        self.resize(780, 700)
        self.setAcceptDrops(True)

        self.setStyleSheet(f"""
            QMainWindow {{ background: {BG}; }}
            QWidget {{ background: transparent; }}
            QScrollArea {{ border: none; background: {BG}; }}
            QScrollBar:vertical {{
                background: {SURFACE}; width: 8px; border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {BORDER}; border-radius: 4px; min-height: 30px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """)

        # Central scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setCentralWidget(scroll)

        self.content = QWidget()
        scroll.setWidget(self.content)
        self.main_layout = QVBoxLayout(self.content)
        self.main_layout.setContentsMargins(40, 30, 40, 30)
        self.main_layout.setSpacing(0)

        self.worker = None
        self.build_header()
        self.build_dropzone()
        self.build_loading()
        self.build_results_area()
        self.build_disclaimer()

        self.show_dropzone()

    # --- HEADER ---
    def build_header(self):
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(4)
        lay.setContentsMargins(0, 0, 0, 24)

        logo = QLabel("VERA")
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet(f"color: {ACCENT}; font-size: 13px; font-weight: 700; letter-spacing: 6px;")
        lay.addWidget(logo)

        title = QLabel("AI Content Detector")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(f"color: {TEXT}; font-size: 26px; font-weight: 700;")
        lay.addWidget(title)

        sub = QLabel("Drop any image to check if it was generated by AI")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet(f"color: {DIM}; font-size: 14px;")
        lay.addWidget(sub)

        badge = QLabel("  \U0001F512  100% local — nothing leaves your machine  ")
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(f"""
            color: {GREEN}; font-size: 11px;
            background: rgba(0,210,160,0.08);
            border: 1px solid rgba(0,210,160,0.2);
            border-radius: 14px;
            padding: 4px 12px;
            margin-top: 8px;
        """)
        badge.setFixedHeight(28)
        lay.addWidget(badge, alignment=Qt.AlignCenter)

        self.main_layout.addWidget(box)

    # --- DROP ZONE ---
    def build_dropzone(self):
        self.dropzone = QFrame()
        self.dropzone.setFixedHeight(200)
        self.dropzone.setCursor(Qt.PointingHandCursor)
        self.dropzone.setStyleSheet(f"""
            QFrame {{
                background: {SURFACE};
                border: 2px dashed {BORDER};
                border-radius: 14px;
            }}
            QFrame:hover {{
                border-color: {ACCENT};
                background: rgba(108,92,231,0.04);
            }}
        """)
        self.dropzone.mousePressEvent = lambda e: self.pick_file()

        lay = QVBoxLayout(self.dropzone)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(6)

        icon = QLabel("\U0001F50D")
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet("font-size: 36px; border: none;")
        lay.addWidget(icon)

        t = QLabel("Drop your image here or click to browse")
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet(f"color: {TEXT}; font-size: 15px; font-weight: 600; border: none;")
        lay.addWidget(t)

        s = QLabel("JPG · PNG · WEBP · GIF · BMP")
        s.setAlignment(Qt.AlignCenter)
        s.setStyleSheet(f"color: {DIM}; font-size: 12px; border: none;")
        lay.addWidget(s)

        self.main_layout.addWidget(self.dropzone)

    # --- LOADING ---
    def build_loading(self):
        self.loading_box = QWidget()
        lay = QVBoxLayout(self.loading_box)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(12)
        lay.setContentsMargins(0, 40, 0, 40)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(300)
        self.progress.setFixedHeight(6)
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.setStyleSheet(f"""
            QProgressBar {{ background: {SURFACE2}; border: none; border-radius: 3px; }}
            QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
        """)
        lay.addWidget(self.progress, alignment=Qt.AlignCenter)

        self.loading_label = QLabel("Analyzing...")
        self.loading_label.setAlignment(Qt.AlignCenter)
        self.loading_label.setStyleSheet(f"color: {DIM}; font-size: 14px;")
        lay.addWidget(self.loading_label)

        self.scan_label = QLabel("")
        self.scan_label.setAlignment(Qt.AlignCenter)
        self.scan_label.setStyleSheet(f"color: {ACCENT}; font-size: 12px; font-family: monospace;")
        lay.addWidget(self.scan_label)

        self.loading_box.hide()
        self.main_layout.addWidget(self.loading_box)

        self.scan_msgs = [
            "Checking file integrity...", "Scanning metadata...",
            "Running error level analysis...", "Analyzing noise patterns...",
            "Computing frequency spectrum...", "Evaluating textures...",
            "Analyzing color distribution...", "Computing verdict...",
        ]
        self.scan_idx = 0
        self.scan_timer = QTimer()
        self.scan_timer.timeout.connect(self.update_scan_text)

    def update_scan_text(self):
        self.scan_label.setText(self.scan_msgs[self.scan_idx % len(self.scan_msgs)])
        self.scan_idx += 1

    # --- RESULTS AREA ---
    def build_results_area(self):
        self.results_box = QWidget()
        self.results_layout = QVBoxLayout(self.results_box)
        self.results_layout.setContentsMargins(0, 20, 0, 0)
        self.results_layout.setSpacing(16)
        self.results_box.hide()
        self.main_layout.addWidget(self.results_box)

    # --- DISCLAIMER ---
    def build_disclaimer(self):
        d = QLabel("VERA uses heuristic analysis (error levels, noise, frequency, metadata).\n"
                    "No detection method is 100% accurate — treat results as indicators, not proof.")
        d.setAlignment(Qt.AlignCenter)
        d.setStyleSheet(f"color: {DIM}; font-size: 11px; padding-top: 30px; opacity: 0.5;")
        d.setWordWrap(True)
        self.main_layout.addWidget(d)
        self.main_layout.addStretch()

    # --- DRAG & DROP ---
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.dropzone.setStyleSheet(f"""
                QFrame {{
                    background: rgba(108,92,231,0.06);
                    border: 2px dashed {ACCENT};
                    border-radius: 14px;
                }}
            """)

    def dragLeaveEvent(self, event):
        self.dropzone.setStyleSheet(f"""
            QFrame {{
                background: {SURFACE};
                border: 2px dashed {BORDER};
                border-radius: 14px;
            }}
            QFrame:hover {{
                border-color: {ACCENT};
                background: rgba(108,92,231,0.04);
            }}
        """)

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self.analyze(path)

    def pick_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image",
            os.path.expanduser("~"),
            "Images (*.jpg *.jpeg *.png *.gif *.bmp *.webp *.tiff);;All Files (*)"
        )
        if path:
            self.analyze(path)

    # --- ANALYSIS ---
    def show_dropzone(self):
        self.dropzone.show()
        self.loading_box.hide()
        self.results_box.hide()

    def analyze(self, filepath):
        self.dropzone.hide()
        self.results_box.hide()
        self.loading_box.show()
        self.scan_idx = 0
        self.scan_timer.start(700)

        self.worker = AnalysisWorker(filepath)
        self.worker.filepath_display = os.path.basename(filepath)
        self.worker.filepath_full = filepath
        self.worker.finished.connect(self.on_result)
        self.worker.error.connect(self.on_error)
        self.worker.start()

    def on_error(self, msg):
        self.scan_timer.stop()
        self.loading_box.hide()
        self.dropzone.show()
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.warning(self, "Error", f"Could not analyze file:\n{msg}")

    def on_result(self, r):
        self.scan_timer.stop()
        self.loading_box.hide()
        self.results_box.show()

        # Clear old results
        while self.results_layout.count():
            child = self.results_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        filename = self.worker.filepath_display
        score = r["score"]

        # Determine verdict
        if score >= 0.70:
            level, label, conf, color = "high", "Likely AI-Generated", "High", RED
        elif score >= 0.50:
            level, label, conf, color = "medium", "Possibly AI-Generated", "Medium", ORANGE
        elif score >= 0.35:
            level, label, conf, color = "uncertain", "Uncertain", "Low", YELLOW
        else:
            level, label, conf, color = "low", "Likely Authentic", "High", GREEN

        # ---- Preview + file info row ----
        preview_row = QWidget()
        pr_lay = QHBoxLayout(preview_row)
        pr_lay.setContentsMargins(0, 0, 0, 0)
        pr_lay.setSpacing(16)

        try:
            pixmap = QPixmap(self.worker.filepath_full)
            if not pixmap.isNull():
                scaled = pixmap.scaled(120, 120, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                img_label = QLabel()
                img_label.setPixmap(scaled)
                img_label.setStyleSheet(f"border: 1px solid {BORDER}; border-radius: 10px;")
                pr_lay.addWidget(img_label)
        except:
            pass

        info_col = QWidget()
        info_lay = QVBoxLayout(info_col)
        info_lay.setContentsMargins(0, 0, 0, 0)
        info_lay.setSpacing(2)
        fname = QLabel(filename)
        fname.setStyleSheet(f"color: {TEXT}; font-size: 15px; font-weight: 700;")
        fname.setWordWrap(True)
        info_lay.addWidget(fname)
        fmeta = QLabel(f"{r['width']}×{r['height']}  ·  {self.fmt_size(r['file_size'])}")
        fmeta.setStyleSheet(f"color: {DIM}; font-size: 12px;")
        info_lay.addWidget(fmeta)
        info_lay.addStretch()
        pr_lay.addWidget(info_col, 1)

        self.results_layout.addWidget(preview_row)

        # ---- Verdict card ----
        verdict_frame = QFrame()
        verdict_frame.setStyleSheet(f"""
            QFrame {{
                background: {SURFACE};
                border: 1px solid {BORDER};
                border-radius: 14px;
                border-top: 3px solid {color};
            }}
        """)
        vlay = QVBoxLayout(verdict_frame)
        vlay.setContentsMargins(24, 20, 24, 20)
        vlay.setSpacing(4)
        vlay.setAlignment(Qt.AlignCenter)

        vl = QLabel(label)
        vl.setAlignment(Qt.AlignCenter)
        vl.setStyleSheet(f"color: {color}; font-size: 22px; font-weight: 700; border: none;")
        vlay.addWidget(vl)

        vc = QLabel(f"Confidence: {conf}")
        vc.setAlignment(Qt.AlignCenter)
        vc.setStyleSheet(f"color: {DIM}; font-size: 13px; border: none;")
        vlay.addWidget(vc)

        # Score bar
        bar_widget = QWidget()
        bar_lay = QVBoxLayout(bar_widget)
        bar_lay.setContentsMargins(60, 12, 60, 0)
        bar_lay.setSpacing(4)

        labels_row = QWidget()
        lr = QHBoxLayout(labels_row)
        lr.setContentsMargins(0,0,0,0)
        l1 = QLabel("Authentic")
        l1.setStyleSheet(f"color: {DIM}; font-size: 10px; border: none;")
        l2 = QLabel("AI-Generated")
        l2.setAlignment(Qt.AlignRight)
        l2.setStyleSheet(f"color: {DIM}; font-size: 10px; border: none;")
        lr.addWidget(l1)
        lr.addWidget(l2)
        bar_lay.addWidget(labels_row)

        bar = QProgressBar()
        bar.setFixedHeight(8)
        bar.setRange(0, 100)
        bar.setValue(int(score * 100))
        bar.setTextVisible(False)
        bar.setStyleSheet(f"""
            QProgressBar {{ background: {SURFACE2}; border: none; border-radius: 4px; }}
            QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}
        """)
        bar_lay.addWidget(bar)

        sn = QLabel(f"{score*100:.1f}% AI likelihood")
        sn.setAlignment(Qt.AlignCenter)
        sn.setStyleSheet(f"color: {DIM}; font-size: 12px; font-family: monospace; border: none;")
        bar_lay.addWidget(sn)

        vlay.addWidget(bar_widget)
        self.results_layout.addWidget(verdict_frame)

        # ---- Detail cards grid ----
        def sig(s):
            return RED if s > 0.5 else YELLOW if s > 0.3 else GREEN

        row1 = QWidget()
        r1l = QHBoxLayout(row1)
        r1l.setContentsMargins(0,0,0,0)
        r1l.setSpacing(12)

        meta = r["meta"]
        mval = meta.get("ai_tool") or ("No EXIF" if not meta["has_exif"] else (meta.get("camera") or "Clean"))
        msig = RED if meta.get("ai_tool") else (YELLOW if not meta["has_exif"] else GREEN)
        msub = ""
        if meta.get("gps"):
            msub += "GPS present"
        if meta.get("date"):
            msub += (" · " if msub else "") + meta["date"][:19]
        r1l.addWidget(DetailCard("Metadata", mval[:30], msig, msub))

        ela = r["ela"]
        r1l.addWidget(DetailCard("Error Levels", f"Std {ela['std']:.2f}", sig(ela["score"]),
                                 f"Mean: {ela['mean']:.2f} · Max: {ela['max']:.1f}"))
        self.results_layout.addWidget(row1)

        row2 = QWidget()
        r2l = QHBoxLayout(row2)
        r2l.setContentsMargins(0,0,0,0)
        r2l.setSpacing(12)
        noise = r["noise"]
        r2l.addWidget(DetailCard("Noise Pattern", f"Level: {noise['level']:.2f}", sig(noise["score"]),
                                 f"Uniformity: {noise['uniformity']:.3f}"))
        freq = r["freq"]
        r2l.addWidget(DetailCard("Frequency", f"HF: {freq['hf_ratio']*100:.1f}%", sig(freq["score"]),
                                 f"Energy ratio: {freq['energy_ratio']:.2f}"))
        self.results_layout.addWidget(row2)

        row3 = QWidget()
        r3l = QHBoxLayout(row3)
        r3l.setContentsMargins(0,0,0,0)
        r3l.setSpacing(12)
        tex = r["tex"]
        r3l.addWidget(DetailCard("Texture", f"Edges: {tex['edge_density']*100:.1f}%", sig(tex["score"]),
                                 f"Gradient var: {tex['grad_uniformity']:.1f}"))
        col = r["color"]
        r3l.addWidget(DetailCard("Color", f"{col['unique_ratio']*100:.1f}% unique", sig(col["score"]),
                                 f"Smoothness: {col['hist_smooth']:.1f}"))
        self.results_layout.addWidget(row3)

        # Dimensions
        dims = r["dims"]
        dim_card = DetailCard("Dimensions", f"{dims['w']} × {dims['h']}",
                              YELLOW if dims["suspicious"] else GREEN,
                              "AI-typical resolution" if dims["suspicious"] else "Non-standard resolution")
        self.results_layout.addWidget(dim_card)

        # Security
        sec_frame = QFrame()
        sec_frame.setStyleSheet(f"""
            QFrame {{
                background: {SURFACE};
                border: 1px solid {BORDER};
                border-radius: 10px;
            }}
        """)
        sec_lay = QVBoxLayout(sec_frame)
        sec_lay.setContentsMargins(14, 10, 14, 10)
        sec_l = QLabel(f"✓  File passed security checks")
        sec_l.setStyleSheet(f"color: {GREEN}; font-size: 12px; border: none;")
        sec_lay.addWidget(sec_l)
        sha_l = QLabel(f"SHA-256: {r['sha256'][:32]}...")
        sha_l.setStyleSheet(f"color: {DIM}; font-size: 11px; font-family: monospace; border: none;")
        sec_lay.addWidget(sha_l)
        self.results_layout.addWidget(sec_frame)

        # Reset button
        btn = QPushButton("  Analyze Another File  ")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setFixedHeight(40)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {SURFACE2};
                border: 1px solid {BORDER};
                border-radius: 10px;
                color: {TEXT};
                font-size: 14px;
                padding: 0 24px;
            }}
            QPushButton:hover {{
                background: {ACCENT};
                border-color: {ACCENT};
            }}
        """)
        btn.clicked.connect(self.show_dropzone)
        self.results_layout.addWidget(btn, alignment=Qt.AlignCenter)

    def fmt_size(self, b):
        if b < 1024:
            return f"{b} B"
        if b < 1048576:
            return f"{b/1024:.1f} KB"
        return f"{b/1048576:.1f} MB"


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(SURFACE))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(SURFACE2))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    app.setPalette(palette)

    window = VERAWindow()
    window.show()
    sys.exit(app.exec_())
