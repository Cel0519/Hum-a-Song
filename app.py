import os
import uuid
import subprocess
import numpy as np
from flask import Flask, render_template, request

from model_utils import extract_mfcc_fingerprint, identify_song

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

MELODY_INDEX_PATH = os.path.join(DATA_DIR, "melody_index.npy")
MELODY_NAMES_PATH = os.path.join(DATA_DIR, "melody_names.npy")

if os.path.exists(MELODY_INDEX_PATH):
    REF_VECS = np.load(MELODY_INDEX_PATH, allow_pickle=True)
    REF_NAMES = np.load(MELODY_NAMES_PATH, allow_pickle=True)
    print(f"[APP] Loaded reference DB: {len(REF_NAMES)} songs.")
else:
    REF_VECS = np.array([], dtype=object)
    REF_NAMES = np.array([], dtype=object)
    print("[APP] No reference DB found — run build_melody_reference.py first.")

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/identify", methods=["POST"])
def identify():
    # 1) DB sanity check
    if REF_VECS.size == 0:
        return render_template(
            "result.html",
            status="no_db",
            match_name=None,
            message="Reference database is empty. Add WAV files and rebuild.",
            best_dist=None,
            second_best=None,
        )

    # 2) Check audio in request
    if "audio_data" not in request.files:
        return render_template(
            "result.html",
            status="no_audio",
            match_name=None,
            message="No audio was received from the browser.",
            best_dist=None,
            second_best=None,
        )

    webm_file = request.files["audio_data"]
    if webm_file.filename == "":
        return render_template(
            "result.html",
            status="no_audio",
            match_name=None,
            message="No recording detected. Try pressing and holding the button.",
            best_dist=None,
            second_best=None,
        )

    # 3) Save / convert to WAV via ffmpeg
    clip_id = str(uuid.uuid4())
    webm_path = os.path.join(UPLOAD_DIR, f"{clip_id}.webm")
    wav_path = os.path.join(UPLOAD_DIR, f"{clip_id}.wav")

    webm_file.save(webm_path)

    try:
        # force mono 22.05 kHz to match feature extraction
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                webm_path,
                "-ac",
                "1",
                "-ar",
                "22050",
                wav_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print("[FFMPEG ERROR]", e)
        try:
            os.remove(webm_path)
        except FileNotFoundError:
            pass
        return render_template(
            "result.html",
            status="conv_error",
            match_name=None,
            message="Could not convert your recording to WAV (ffmpeg error).",
            best_dist=None,
            second_best=None,
        )
    finally:
        # webm is no longer needed after conversion attempt
        if os.path.exists(webm_path):
            os.remove(webm_path)

    # 4) Extract fingerprint
    query_vec = extract_mfcc_fingerprint(wav_path)
    try:
        os.remove(wav_path)
    except FileNotFoundError:
        pass

    if query_vec is None:
        # Either recording too short or mostly silence / noise
        return render_template(
            "result.html",
            status="bad_audio",
            match_name=None,
            message="Could not extract a clear melody. "
                    "Try humming a bit longer (5–7 seconds) and closer to the mic.",
            best_dist=None,
            second_best=None,
        )

    # 5) Identify song
    match_name, best_dist, second_best, status = identify_song(
        query_vec,
        REF_VECS,
        REF_NAMES,
        threshold=0.10,          # main distance threshold for accepting a match
        ambiguous_margin=0.02,   # if second_best is too close to best, treat as ambiguous
    )

    # round for display
    best_dbg = round(best_dist, 4) if best_dist is not None else None
    second_dbg = round(second_best, 4) if second_best is not None else None

    print(f"[MATCH RESULT] status={status}, match={match_name}, "
          f"best={best_dbg}, second_best={second_dbg}")

    # 6) Render result screen with status
    if status == "match":
        msg = None
    elif status == "ambiguous":
        msg = (
            "We found a close match, but it’s a bit too similar to other songs in the DB. "
            "This is our best guess."
        )
    else:
        msg = (
            "We couldn’t confidently match your humming to any of the reference songs. "
            "Try humming the main chorus a bit louder and with less background noise."
        )

    return render_template(
        "result.html",
        status=status,
        match_name=match_name,
        message=msg,
        best_dist=best_dbg,
        second_best=second_dbg,
    )


if __name__ == "__main__":
    # debug=True is fine for development
    app.run(debug=True)
