import librosa
import numpy as np
from scipy.spatial.distance import cosine


def extract_mfcc_fingerprint(wav_path, n_mfcc=20):
    """
    Extract a compact MFCC fingerprint: mean + variance (40-dim vector).

    Returns:
        np.ndarray (40,) or None if audio is too short / too quiet.
    """
    try:
        y, sr = librosa.load(wav_path, sr=22050)

        # Require at least 0.4 sec of audio
        if len(y) < int(sr * 0.4):
            print("[MFCC] Too short:", len(y) / sr, "seconds")
            return None

        # Basic energy check to ignore nearly-silent clips
        rms = np.sqrt(np.mean(y ** 2))
        if rms < 0.01:
            print("[MFCC] Too quiet, RMS:", rms)
            return None

        # Compute MFCCs: shape (n_mfcc, frames)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

        # Normalize each MFCC coefficient
        mfcc_norm = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (
            np.std(mfcc, axis=1, keepdims=True) + 1e-8
        )

        # Fingerprint = mean + variance across time (40 values)
        mfcc_mean = np.mean(mfcc_norm, axis=1)
        mfcc_var = np.var(mfcc_norm, axis=1)

        fingerprint = np.concatenate([mfcc_mean, mfcc_var])  # shape: (40,)
        return fingerprint

    except Exception as e:
        print("MFCC ERROR:", e)
        return None


def identify_song(query_vec, ref_vecs, ref_names, threshold=0.30, ambiguous_margin=0.08):
    """
    Compare query fingerprint against reference fingerprints using cosine distance.

    Args:
        query_vec: np.ndarray (40,)
        ref_vecs: np.ndarray of fingerprints
        ref_names: np.ndarray of filenames
        threshold: max distance for accepting a confident match
        ambiguous_margin: if (second_best - best) < ambiguous_margin, treat as ambiguous

    Returns:
        (best_name, best_dist, second_best_dist, status)
        status ∈ {"match", "ambiguous", "no_match"}
    """
    best_name = None
    best_dist = float("inf")
    second_best = float("inf")

    for ref_vec, name in zip(ref_vecs, ref_names):
        if ref_vec is None:
            continue

        dist = cosine(query_vec, ref_vec)
        print(f"COMPARE {name} → distance={dist}")

        if dist < best_dist:
            second_best = best_dist
            best_dist = dist
            best_name = name
        elif dist < second_best:
            second_best = dist

    if best_name is None:
        return None, None, None, "no_match"

    # Decide status based on thresholds
    if best_dist > threshold:
        status = "no_match"
        match_name = None
    else:
        # if top two are very close, we call it ambiguous
        if second_best - best_dist < ambiguous_margin:
            status = "ambiguous"
        else:
            status = "match"
        match_name = best_name

    print(f"[IDENTIFY] status={status}, best={best_dist}, second_best={second_best}")
    return match_name, best_dist, second_best, status
