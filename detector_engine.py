"""
AI Content Detection Engine
Combines multiple analysis methods to estimate whether media is AI-generated.
"""

import os
import io
import json
import struct
import hashlib
import math
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ExifTags
import cv2


# ---------------------------------------------------------------------------
# 1. FILE INTEGRITY & SECURITY (runs silently)
# ---------------------------------------------------------------------------

MAGIC_BYTES = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG\r\n\x1a\n": "PNG",
    b"\x47\x49\x46\x38": "GIF",
    b"\x52\x49\x46\x46": "WEBP/AVI",
    b"\x00\x00\x00\x18ftypmp4": "MP4",
    b"\x00\x00\x00\x1cftypmp4": "MP4",
    b"\x00\x00\x00\x20ftypmp4": "MP4",
    b"\x00\x00\x00\x18ftypisom": "MP4",
    b"\x00\x00\x00\x1cftypisom": "MP4",
    b"\x00\x00\x00\x20ftypisom": "MP4",
}

MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB

KNOWN_DANGEROUS_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".scr", ".pif", ".com",
    ".vbs", ".js", ".wsf", ".msi", ".dll", ".sys",
}


def check_file_security(filepath: str) -> dict:
    """Silent security scan — returns warnings only if something is off."""
    result = {"safe": True, "warnings": [], "file_hash": "", "file_size": 0}

    try:
        fsize = os.path.getsize(filepath)
        result["file_size"] = fsize

        # Size check
        if fsize == 0:
            result["safe"] = False
            result["warnings"].append("File is empty (0 bytes).")
            return result
        if fsize > MAX_FILE_SIZE:
            result["safe"] = False
            result["warnings"].append(f"File exceeds {MAX_FILE_SIZE // (1024*1024)} MB limit.")
            return result

        # Extension check
        ext = Path(filepath).suffix.lower()
        if ext in KNOWN_DANGEROUS_EXTENSIONS:
            result["safe"] = False
            result["warnings"].append(f"Potentially dangerous file type: {ext}")
            return result

        # Magic bytes validation
        with open(filepath, "rb") as f:
            header = f.read(32)

        recognised = False
        for magic, fmt in MAGIC_BYTES.items():
            if header[: len(magic)] == magic:
                recognised = True
                break
        # Also accept ftyp anywhere in first 12 bytes for MP4 variants
        if not recognised and b"ftyp" in header[:12]:
            recognised = True

        if not recognised:
            result["warnings"].append(
                "File header does not match known image/video formats. "
                "Proceed with caution."
            )

        # SHA-256 hash for traceability
        sha = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        result["file_hash"] = sha.hexdigest()

        # Check for embedded scripts inside images (polyglot detection)
        with open(filepath, "rb") as f:
            raw = f.read(min(fsize, 1024 * 64))  # first 64 KB
        suspicious_patterns = [b"<script", b"<?php", b"eval(", b"onerror="]
        for pat in suspicious_patterns:
            if pat in raw.lower() if isinstance(raw, bytes) else pat in raw:
                result["warnings"].append(
                    "Suspicious embedded code pattern detected inside file."
                )
                result["safe"] = False
                break

    except Exception as e:
        result["warnings"].append(f"Security scan error: {str(e)}")

    return result


# ---------------------------------------------------------------------------
# 2. METADATA / EXIF ANALYSIS
# ---------------------------------------------------------------------------

AI_TOOL_SIGNATURES = [
    "stable diffusion", "midjourney", "dall-e", "dalle",
    "comfyui", "automatic1111", "novelai", "adobe firefly",
    "ideogram", "leonardo", "playground", "nightcafe",
    "artbreeder", "runway", "pika", "kling", "sora",
    "flux", "imagen", "copilot designer", "bing image creator",
    "craiyon", "deep dream", "starryai", "jasper art",
    "ai generated", "ai_generated", "dream_studio",
]


def analyze_metadata(img: Image.Image) -> dict:
    """Check EXIF and metadata for AI generation clues."""
    result = {
        "has_exif": False,
        "camera_info": None,
        "software": None,
        "ai_tool_detected": None,
        "creation_date": None,
        "gps": False,
        "suspicious_metadata": [],
        "score": 0.0,  # 0 = likely real, 1 = likely AI
    }

    exif_data = {}
    try:
        raw_exif = img._getexif()
        if raw_exif:
            result["has_exif"] = True
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                try:
                    exif_data[tag_name] = str(value)
                except Exception:
                    pass
    except Exception:
        pass

    # Also check PNG text chunks
    if hasattr(img, "info"):
        for k, v in img.info.items():
            if isinstance(v, (str, bytes)):
                exif_data[str(k)] = str(v) if isinstance(v, str) else v.decode("utf-8", errors="replace")

    # Check for camera info (strong signal of real photo)
    for key in ["Make", "Model", "LensModel", "LensMake"]:
        if key in exif_data:
            result["camera_info"] = exif_data.get("Make", "") + " " + exif_data.get("Model", "")
            break

    # Check for software
    for key in ["Software", "ProcessingSoftware", "Creator Tool"]:
        if key in exif_data:
            result["software"] = exif_data[key]

    # Check for GPS (strong signal of real photo)
    gps_keys = [k for k in exif_data if "gps" in k.lower()]
    if gps_keys:
        result["gps"] = True

    # Check for creation date
    for key in ["DateTimeOriginal", "CreateDate", "DateTimeDigitized"]:
        if key in exif_data:
            result["creation_date"] = exif_data[key]
            break

    # Scan all metadata for AI tool signatures
    all_meta_text = " ".join(str(v) for v in exif_data.values()).lower()
    for sig in AI_TOOL_SIGNATURES:
        if sig in all_meta_text:
            result["ai_tool_detected"] = sig
            result["score"] = 0.95
            break

    # Scoring logic
    if result["ai_tool_detected"]:
        result["score"] = 0.95
    elif not result["has_exif"] and not exif_data:
        # No metadata at all — suspicious but not conclusive
        result["score"] = 0.35
        result["suspicious_metadata"].append("No EXIF or metadata found (common in AI images)")
    else:
        if result["camera_info"]:
            result["score"] -= 0.25
        if result["gps"]:
            result["score"] -= 0.20
        if result["creation_date"]:
            result["score"] -= 0.10
        result["score"] = max(0.0, result["score"])

    return result


# ---------------------------------------------------------------------------
# 3. ERROR LEVEL ANALYSIS (ELA)
# ---------------------------------------------------------------------------

def error_level_analysis(img: Image.Image, quality: int = 90) -> dict:
    """
    Resave image at known quality and compare. AI images typically show
    more uniform error levels; real photos have varied error patterns.
    """
    result = {"score": 0.0, "mean_error": 0.0, "std_error": 0.0, "max_error": 0.0, "ela_image": None}

    try:
        # Ensure RGB
        img_rgb = img.convert("RGB")

        # Resave at target quality
        buf = io.BytesIO()
        img_rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")

        # Compute difference
        diff = ImageChops.difference(img_rgb, resaved)
        diff_arr = np.array(diff, dtype=np.float64)

        # Amplify for visibility
        scale = 255.0 / max(diff_arr.max(), 1)
        ela_arr = (diff_arr * scale).clip(0, 255).astype(np.uint8)
        result["ela_image"] = Image.fromarray(ela_arr)

        # Statistics
        result["mean_error"] = float(diff_arr.mean())
        result["std_error"] = float(diff_arr.std())
        result["max_error"] = float(diff_arr.max())

        # AI images tend to have very uniform (low std) error levels
        # Real photos have higher variance
        uniformity = result["std_error"]
        mean_e = result["mean_error"]

        if uniformity < 2.0 and mean_e < 3.0:
            result["score"] = 0.65  # Suspiciously uniform
        elif uniformity < 4.0:
            result["score"] = 0.45
        elif uniformity < 8.0:
            result["score"] = 0.25
        else:
            result["score"] = 0.10  # High variance = likely real

    except Exception as e:
        result["score"] = 0.5  # Uncertain

    return result


# ---------------------------------------------------------------------------
# 4. NOISE PATTERN ANALYSIS
# ---------------------------------------------------------------------------

def analyze_noise(img: Image.Image) -> dict:
    """
    AI images often have unnaturally smooth or patterned noise.
    Real camera photos have sensor noise with specific characteristics.
    """
    result = {"score": 0.0, "noise_level": 0.0, "noise_uniformity": 0.0}

    try:
        img_rgb = img.convert("RGB")
        arr = np.array(img_rgb, dtype=np.float64)

        # Extract noise by subtracting a blurred version
        blurred = np.array(img_rgb.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float64)
        noise = arr - blurred

        # Global noise stats
        result["noise_level"] = float(np.std(noise))

        # Check noise uniformity across image quadrants
        h, w = noise.shape[:2]
        quadrants = [
            noise[: h // 2, : w // 2],
            noise[: h // 2, w // 2:],
            noise[h // 2:, : w // 2],
            noise[h // 2:, w // 2:],
        ]
        quad_stds = [float(np.std(q)) for q in quadrants]
        result["noise_uniformity"] = float(np.std(quad_stds))

        # AI images: very uniform noise across quadrants, or unnaturally low noise
        if result["noise_level"] < 1.5:
            result["score"] = 0.60  # Suspiciously smooth
        elif result["noise_uniformity"] < 0.3:
            result["score"] = 0.55  # Too uniform
        elif result["noise_level"] > 8.0:
            result["score"] = 0.10  # Noisy = likely real camera
        else:
            result["score"] = 0.30

    except Exception:
        result["score"] = 0.5

    return result


# ---------------------------------------------------------------------------
# 5. FREQUENCY DOMAIN ANALYSIS (DCT / FFT)
# ---------------------------------------------------------------------------

def analyze_frequency(img: Image.Image) -> dict:
    """
    AI-generated images often have different frequency spectra than real photos.
    GAN artifacts show up as spectral peaks; diffusion models have smoother spectra.
    """
    result = {"score": 0.0, "spectral_energy_ratio": 0.0, "high_freq_ratio": 0.0}

    try:
        gray = np.array(img.convert("L"), dtype=np.float64)

        # 2D FFT
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.log1p(np.abs(f_shift))

        h, w = magnitude.shape
        cy, cx = h // 2, w // 2

        # Split into low and high frequency regions
        radius = min(h, w) // 4
        y, x = np.ogrid[:h, :w]
        low_mask = ((y - cy) ** 2 + (x - cx) ** 2) <= radius ** 2
        high_mask = ~low_mask

        low_energy = magnitude[low_mask].sum()
        high_energy = magnitude[high_mask].sum()
        total = low_energy + high_energy

        if total > 0:
            result["high_freq_ratio"] = float(high_energy / total)
            result["spectral_energy_ratio"] = float(low_energy / (high_energy + 1e-10))

        # AI images often lack high-frequency detail that real photos have
        hfr = result["high_freq_ratio"]
        if hfr < 0.35:
            result["score"] = 0.55  # Low high-freq = possibly AI
        elif hfr < 0.45:
            result["score"] = 0.35
        else:
            result["score"] = 0.15  # Rich high-freq = likely real

    except Exception:
        result["score"] = 0.5

    return result


# ---------------------------------------------------------------------------
# 6. STATISTICAL TEXTURE ANALYSIS
# ---------------------------------------------------------------------------

def analyze_texture(img: Image.Image) -> dict:
    """
    Analyze local texture patterns. AI images often have repetitive micro-patterns
    or unnaturally smooth gradients.
    """
    result = {"score": 0.0, "edge_density": 0.0, "gradient_uniformity": 0.0}

    try:
        gray = np.array(img.convert("L"), dtype=np.float64)

        # Edge detection
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        result["edge_density"] = float(edges.mean() / 255.0)

        # Gradient analysis
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)

        # Check gradient uniformity in patches
        patch_size = max(32, min(gray.shape) // 8)
        patch_stds = []
        for y in range(0, gray.shape[0] - patch_size, patch_size):
            for x in range(0, gray.shape[1] - patch_size, patch_size):
                patch = grad_mag[y: y + patch_size, x: x + patch_size]
                patch_stds.append(float(np.std(patch)))

        if patch_stds:
            result["gradient_uniformity"] = float(np.std(patch_stds))

        # AI images: lower edge density, more uniform gradients
        ed = result["edge_density"]
        gu = result["gradient_uniformity"]

        if ed < 0.05 and gu < 10:
            result["score"] = 0.55
        elif ed < 0.10:
            result["score"] = 0.40
        else:
            result["score"] = 0.20

    except Exception:
        result["score"] = 0.5

    return result


# ---------------------------------------------------------------------------
# 7. COLOR DISTRIBUTION ANALYSIS
# ---------------------------------------------------------------------------

def analyze_color_distribution(img: Image.Image) -> dict:
    """
    AI images often have smoother, more idealized color distributions.
    Real photos have more complex color histograms with sensor noise artifacts.
    """
    result = {"score": 0.0, "unique_colors_ratio": 0.0, "histogram_smoothness": 0.0}

    try:
        img_rgb = img.convert("RGB")
        arr = np.array(img_rgb)
        total_pixels = arr.shape[0] * arr.shape[1]

        # Unique colors ratio
        flat = arr.reshape(-1, 3)
        # Sample for performance on large images
        if len(flat) > 100000:
            idx = np.random.choice(len(flat), 100000, replace=False)
            flat = flat[idx]
        unique = len(set(map(tuple, flat.tolist())))
        result["unique_colors_ratio"] = unique / len(flat)

        # Histogram smoothness
        smoothness_scores = []
        for ch in range(3):
            hist = np.histogram(arr[:, :, ch], bins=256, range=(0, 256))[0].astype(float)
            # Smoothness = how close the histogram is to a smooth curve
            diff = np.diff(hist)
            smoothness_scores.append(float(np.std(diff)))

        result["histogram_smoothness"] = float(np.mean(smoothness_scores))

        # AI images tend to use fewer unique colors and smoother histograms
        ucr = result["unique_colors_ratio"]
        hs = result["histogram_smoothness"]

        if ucr < 0.3 and hs < 50:
            result["score"] = 0.50
        elif ucr < 0.5:
            result["score"] = 0.35
        else:
            result["score"] = 0.15

    except Exception:
        result["score"] = 0.5

    return result


# ---------------------------------------------------------------------------
# 8. JPEG ARTIFACT ANALYSIS
# ---------------------------------------------------------------------------

def analyze_jpeg_artifacts(img: Image.Image) -> dict:
    """
    Real photos that have been through JPEG compression show characteristic
    8x8 block artifacts. AI images generated as PNG then converted may lack these
    or show inconsistent patterns.
    """
    result = {"score": 0.0, "block_artifact_strength": 0.0, "double_compression": False}

    try:
        gray = np.array(img.convert("L"), dtype=np.float64)
        h, w = gray.shape

        # Measure 8x8 block boundary discontinuities
        h_boundaries = []
        v_boundaries = []

        for y in range(8, h - 8, 8):
            diff = np.abs(gray[y, :] - gray[y - 1, :]).mean()
            h_boundaries.append(diff)

        for x in range(8, w - 8, 8):
            diff = np.abs(gray[:, x] - gray[:, x - 1]).mean()
            v_boundaries.append(diff)

        if h_boundaries and v_boundaries:
            block_strength = (np.mean(h_boundaries) + np.mean(v_boundaries)) / 2
            result["block_artifact_strength"] = float(block_strength)

            # Real JPEG photos have consistent block artifacts
            # AI images converted to JPEG may have weaker or inconsistent ones
            if block_strength < 1.0:
                result["score"] = 0.40  # Very few block artifacts — could be AI (or high quality)
            elif block_strength < 3.0:
                result["score"] = 0.25
            else:
                result["score"] = 0.15  # Strong artifacts = likely real JPEG

    except Exception:
        result["score"] = 0.5

    return result


# ---------------------------------------------------------------------------
# VIDEO ANALYSIS — Extract frames and analyze
# ---------------------------------------------------------------------------

def extract_video_frames(video_path: str, max_frames: int = 8) -> list:
    """Extract evenly spaced frames from a video."""
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return frames

        step = max(1, total // max_frames)
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
                if len(frames) >= max_frames:
                    break
        cap.release()
    except Exception:
        pass
    return frames


def get_video_metadata(video_path: str) -> dict:
    """Get basic video info."""
    info = {"fps": 0, "frame_count": 0, "width": 0, "height": 0, "duration_s": 0}
    try:
        cap = cv2.VideoCapture(video_path)
        info["fps"] = cap.get(cv2.CAP_PROP_FPS)
        info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if info["fps"] > 0:
            info["duration_s"] = info["frame_count"] / info["fps"]
        cap.release()
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# MAIN ANALYSIS ORCHESTRATOR
# ---------------------------------------------------------------------------

def analyze_image(img: Image.Image) -> dict:
    """Run all detection methods on an image and produce combined verdict."""
    results = {}

    # Run all analyses
    results["metadata"] = analyze_metadata(img)
    results["ela"] = error_level_analysis(img)
    results["noise"] = analyze_noise(img)
    results["frequency"] = analyze_frequency(img)
    results["texture"] = analyze_texture(img)
    results["color"] = analyze_color_distribution(img)
    results["jpeg_artifacts"] = analyze_jpeg_artifacts(img)

    # Weighted combination
    weights = {
        "metadata": 0.25,
        "ela": 0.15,
        "noise": 0.15,
        "frequency": 0.15,
        "texture": 0.10,
        "color": 0.10,
        "jpeg_artifacts": 0.10,
    }

    weighted_score = sum(
        results[k]["score"] * w for k, w in weights.items()
    )

    # If metadata found a known AI tool, override to high confidence
    if results["metadata"]["ai_tool_detected"]:
        weighted_score = max(weighted_score, 0.90)

    # If strong camera info + GPS, lower the score significantly
    if results["metadata"]["camera_info"] and results["metadata"]["gps"]:
        weighted_score = min(weighted_score, 0.15)

    results["final_score"] = round(weighted_score, 3)
    results["verdict"] = classify_score(weighted_score)

    return results


def classify_score(score: float) -> dict:
    """Convert numeric score to human-readable verdict."""
    if score >= 0.75:
        return {"label": "Likely AI-Generated", "confidence": "High", "level": "high"}
    elif score >= 0.55:
        return {"label": "Possibly AI-Generated", "confidence": "Medium", "level": "medium"}
    elif score >= 0.35:
        return {"label": "Uncertain", "confidence": "Low", "level": "uncertain"}
    else:
        return {"label": "Likely Authentic", "confidence": "High", "level": "low"}


def analyze_file(filepath: str) -> dict:
    """Main entry point — handles both images and videos."""
    result = {
        "filename": os.path.basename(filepath),
        "file_type": "",
        "security": {},
        "analysis": {},
        "timestamp": datetime.now().isoformat(),
    }

    # Step 1: Security check (always runs first, silently)
    result["security"] = check_file_security(filepath)
    if not result["security"]["safe"] and result["security"]["warnings"]:
        # If file is dangerous, stop here
        serious = any("dangerous" in w.lower() or "empty" in w.lower() for w in result["security"]["warnings"])
        if serious:
            result["analysis"] = {
                "final_score": -1,
                "verdict": {"label": "File Blocked", "confidence": "N/A", "level": "blocked"},
            }
            return result

    ext = Path(filepath).suffix.lower()
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
    image_exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp", ".svg"}

    if ext in video_exts:
        result["file_type"] = "video"
        result["video_info"] = get_video_metadata(filepath)
        frames = extract_video_frames(filepath, max_frames=8)
        if not frames:
            result["analysis"] = {
                "final_score": -1,
                "verdict": {"label": "Could not read video", "confidence": "N/A", "level": "error"},
            }
            return result

        # Analyze each frame
        frame_results = []
        for f in frames:
            frame_results.append(analyze_image(f))

        # Average scores across frames
        avg_score = np.mean([fr["final_score"] for fr in frame_results])
        result["analysis"] = {
            "frame_count_analyzed": len(frame_results),
            "frame_scores": [fr["final_score"] for fr in frame_results],
            "final_score": round(float(avg_score), 3),
            "verdict": classify_score(float(avg_score)),
            "details": frame_results[0],  # Include first frame's detailed breakdown
        }

    elif ext in image_exts:
        result["file_type"] = "image"
        try:
            img = Image.open(filepath)
            result["analysis"] = analyze_image(img)
            result["image_info"] = {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
            }
        except Exception as e:
            result["analysis"] = {
                "final_score": -1,
                "verdict": {"label": f"Error: {str(e)}", "confidence": "N/A", "level": "error"},
            }
    else:
        result["file_type"] = "unsupported"
        result["analysis"] = {
            "final_score": -1,
            "verdict": {"label": f"Unsupported format: {ext}", "confidence": "N/A", "level": "error"},
        }

    return result
