#!/usr/bin/env python3
"""
VERA - AI Content Detector
Run: python3 app.py
Open: http://localhost:5000
"""

import os
import sys
import tempfile
import webbrowser
from threading import Timer
from pathlib import Path

from flask import Flask, request, jsonify, render_template

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector_engine import analyze_file

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"))
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "vera_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    safe_name = Path(f.filename).name
    filepath = os.path.join(UPLOAD_DIR, safe_name)
    f.save(filepath)

    try:
        result = analyze_file(filepath)
        # Remove non-serializable PIL images
        if "ela" in result.get("analysis", {}):
            result["analysis"]["ela"].pop("ela_image", None)
        if "details" in result.get("analysis", {}):
            if "ela" in result["analysis"]["details"]:
                result["analysis"]["details"]["ela"].pop("ela_image", None)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try:
            os.remove(filepath)
        except Exception:
            pass


def open_browser():
    webbrowser.open("http://localhost:5000")


if __name__ == "__main__":
    print()
    print("  ======================================")
    print("       VERA - AI Content Detector       ")
    print("                                        ")
    print("    Open: http://localhost:5000          ")
    print("    Press Ctrl+C to quit                ")
    print("                                        ")
    print("    100% local. No data sent anywhere.  ")
    print("  ======================================")
    print()

    Timer(1.5, open_browser).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
