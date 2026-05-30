import os
import numpy as np
from model_utils import extract_mfcc_fingerprint

SONG_DIR = "data/reference_songs"
INDEX_PATH = "data/melody_index.npy"
NAMES_PATH = "data/melody_names.npy"

fps = []
names = []

print("\nBuilding MFCC fingerprint database...\n")

if not os.path.isdir(SONG_DIR):
    os.makedirs(SONG_DIR, exist_ok=True)
    print(f"[WARN] Created empty folder {SONG_DIR}. "
          f"Drop your reference .wav files there and rerun.")
    exit(0)

for file in sorted(os.listdir(SONG_DIR)):
    if not file.lower().endswith(".wav"):
        continue

    full_path = os.path.join(SONG_DIR, file)
    print("Extracting:", file)

    fp = extract_mfcc_fingerprint(full_path)

    if fp is None:
        print("  -> Could not extract fingerprint (too short / silent). Skipping.")
        continue

    fps.append(fp)
    names.append(file)

fps = np.array(fps, dtype=object)
names = np.array(names, dtype=object)

np.save(INDEX_PATH, fps)
np.save(NAMES_PATH, names)

print("\nSaved MFCC fingerprints!")
print("Total songs:", len(names))
print("Index:", INDEX_PATH)
print("Names:", NAMES_PATH)
