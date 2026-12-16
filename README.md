# Audio Fingerprinting System

A Shazam-inspired audio identification application built with Python, signal processing, and Streamlit. Upload a short WAV or MP3 clip and the application analyzes its spectral structure, generates audio fingerprints, and searches for matching fingerprints in a precomputed song database.

## Features

- **Song library:** Browse the tracks stored in the fingerprint database and view their spectral-peak constellation plots.
- **Single-clip identification:** Upload a WAV or MP3 clip and retrieve the strongest matching song candidate.
- **Batch identification:** Submit multiple audio clips together and download the predictions as a CSV file.
- **Match diagnostics:** Inspect the query spectrogram, detected spectral peaks, candidate scores, time-offset histogram, and per-stage processing times.
- **Custom interface:** Streamlit interface with a dark theme and interactive visualizations.

## How it works

The matching pipeline uses landmark-style audio fingerprints:

1. **Audio loading:** The uploaded audio is loaded and resampled to 22,050 Hz using Librosa.
2. **Spectrogram calculation:** A spectrogram is computed using SciPy's signal-processing tools.
3. **Peak detection:** A local-maximum filter identifies prominent time-frequency peaks, retaining peaks above a relative threshold.
4. **Fingerprint generation:** Nearby peaks are paired to form hashes based on two frequency-bin indices and the time difference between them.
5. **Database lookup:** Query hashes are looked up in the precomputed database. Matching entries contribute time-offset votes for candidate tracks.
6. **Candidate ranking:** Tracks are ranked by their strongest offset consensus. The application reports a confident match when the best score reaches the threshold implemented in the code (5).

This approach is designed to tolerate changes in the query's starting position and can identify a song from a shorter excerpt when enough fingerprints match.

## Tech stack

- Python
- NumPy and Pandas
- SciPy
- Librosa
- Matplotlib
- Streamlit
- Pickle and Gzip for the serialized fingerprint database

## Repository structure

```text
Audio-Fingerprinting-Song-Matcher-main/
├── app.py                 # Streamlit application and fingerprinting pipeline
├── database.pkl.gz        # Precomputed compressed song-fingerprint database
├── requirements.txt       # Python dependencies
├── packages.txt           # System package dependencies (FFmpeg)
└── .devcontainer/
    └── devcontainer.json  # Development-container configuration
```

## Getting started

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd song-matcher-main
```

Replace `<YOUR_REPOSITORY_URL>` with the URL of your GitHub repository.

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Use Python 3.11 or a compatible Python version.

```bash
pip install -r requirements.txt
```

The project also lists FFmpeg in `packages.txt`. Install FFmpeg using your operating system's package manager if your audio setup requires it.

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) that you can open in your browser.

## Using the application

1. Open the **LIBRARY** tab to browse the tracks represented in the database.
2. Open **IDENTIFY** and upload a WAV or MP3 clip to identify a single recording.
3. Review the predicted track, candidate scores, processing-time metrics, spectrogram, constellation peaks, and offset histogram.
4. Open **BATCH** to upload multiple clips and export the predictions as `results.csv`.

## Database and audio files

The repository includes `database.pkl.gz`, a precomputed, compressed fingerprint database used by the application. The original audio tracks are not included in this repository.

If the database file is absent, the application can attempt to build a new database from a local `songs/` directory containing `.wav` or `.mp3` files. Place the audio files in that directory before starting the app. Building the database may take several minutes, depending on the size of the audio collection.

## Notes

- The application uses a precomputed fingerprint database; uploaded query clips are compared against the tracks represented in that database.
- The match-confidence threshold and fingerprint parameters are defined in `app.py`.
- Only upload audio that you have the right to use. Do not commit copyrighted audio files or other material without permission.
- The database is a pickle file. Only load pickle files from sources you trust.

## Contributors

Developed as a collaborative course project:

- **Jatin Agarwal** 
- **Nishchay Kapoor**

