Project Name: Hum-A-Song – A Mini Shazam Clone (Humming-Based Melody Matching)

Celest Kester

---
1. Project Overview
Hum-A-Song is a lightweight Shazam-like web application that identifies songs based on humming input.
You press and hold a recording button, hum a melody, and the system returns the closest matching song from a reference database.
The system uses:
MFCC Fingerprint Extraction (mean + variance compression)
Cosine Distance Matching
Flask Frontend + Backend
Browser microphone recording API
FFmpeg conversion (WEBM → WAV)
No machine learning model is trained.
Instead, each song has a 40-dimensional MFCC fingerprint saved into a database that the humming clip is compared against.
---
2. Features
✔ Web-based humming input
✔ Shazam-style recording UI
✔ MFCC fingerprinting for fast matching
✔ Real-time identification
✔ Cosine distance–based scoring
✔ Reference song database
✔ Works entirely offline after setup
✔ Very lightweight and fast
---
3. Technologies Used
Python 3.10 or 3.11
Flask
librosa
NumPy
SciPy
FFmpeg
HTML/CSS/JS
MediaRecorder API (browser)
---
4. Folder Structure
```
project/
│
├── app.py
├── model_utils.py
├── build_melody_reference.py
├── requirements.txt
├── README.md
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── data/
│   ├── melody_index.npy
│   ├── melody_names.npy
│   └── reference_songs/
│       ├── song1.wav
│       ├── song2.wav
│       └── ...
│
└── uploads/   (auto generated)
```
---
5. Setup Instructions (Works on ANY Laptop)
5.1 Install Python
Use Python:
3.10
or 3.11
Do NOT use Python 3.12 — librosa breaks.
Check version:
```
python3 --version
```
---
6. Create a Virtual Environment
Inside the project folder:
```
python3 -m venv venv
```
Activate it:
Mac / Linux
```
source venv/bin/activate
```
Windows
```
venv\Scripts\activate
```
---
7. Install Requirements
```
pip install -r requirements.txt
```
If librosa fails, install this:
```
pip install soundfile
```
---
8. Install FFmpeg
Mac
```
brew install ffmpeg
```
Windows
Download FFmpeg from:
https://www.gyan.dev/ffmpeg/builds/
Add FFmpeg’s `bin/` folder to PATH.
Linux
```
sudo apt install ffmpeg
```
---
9. Add Reference Songs
Place clean, instrumental or vocal-only WAV clips (10–30 seconds) inside:
```
data/reference_songs/
```
Important:
Must be .wav format
Should be mono or stereo 44.1kHz or 22kHz
Should contain the main melody clearly
Rename them:
```
taylor_swift_love_story.wav
katy_perry_last_friday_night.wav
...
```
---
10. Build Fingerprint Database
Run:
```
python build_melody_reference.py
```
This will generate:
`melody_index.npy`
`melody_names.npy`
Output example:
```
Building MFCC fingerprint database...

Extracting: love_story.wav
Extracting: last_friday_night.wav
Extracting: shape_of_you.wav

Saved MFCC fingerprints!
Total songs: 3
```
---
11. Run the Web App
Start Flask:
```
python app.py
```
Output:
```
 * Running on http://127.0.0.1:5000/
```
Open browser:
```
http://127.0.0.1:5000/
```
Hold the mic button → hum → result screen appears.
---
12. How to Add More Songs Later
Add new WAV files into:
```
data/reference_songs/
```
Delete old database:
```
rm data/melody_index.npy
rm data/melody_names.npy
```
(Windows)
```
del data\melody_index.npy
del data\melody_names.npy
```
Rebuild:
```
python build_melody_reference.py
```
Restart Flask:
```
python app.py
```
---
13. Troubleshooting
Problem: "No close match found" for every humming
Fix:
Hum louder + closer
Hum longer (at least 2 seconds)
Use only one melody line
Ensure song WAV files are clean
Lower threshold in `identify_song()`:
```
threshold=0.85
```
---
Problem: FFmpeg not working
Run:
```
ffmpeg -version
```
If not found → reinstall.
---
Problem: Browser not recording audio
Safari sometimes blocks it. Use:
Chrome
Edge
---
Problem: Always predicts the same song
Caused by:
Poor reference audio
MFCC fingerprints too similar
Need more variance (instrumental part removed)
Fix:
Use clear melody-only samples for reference.
---
14. Demo Recording Instructions
Your final presentation needs:
Introduce team (Celest + Ishika)
Explain problem & motivation
Explain code structure:
app.py: routing + recording handling
model_utils.py: MFCC extraction + cosine distance
build_melody_reference.py: fingerprint creation
HTML templates: UI + recording
Demonstrate humming → identification
Show failure case (limitations)
Elevator pitch: Why someone would buy this
---
15. Limitations / Future Work
MFCC + cosine is simple → not perfect
Background noise affects results
Needs more robust pitch tracking
Could add:
DTW-based alignment
Deep learning embedding models
Noise reduction
Tempo normalization
---
16. Potential Buyers (Elevator Pitch)
Music teachers
Karaoke apps
Casual music learners
Assistive apps for people who can hum but can’t recall lyrics
Mobile developers looking to embed humming search
---

