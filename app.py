import os
import time
import pickle
import gzip
import numpy as np
import pandas as pd
import scipy.signal as signal
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
import librosa
import streamlit as st

# --- UI STYLING FUNCTION ---
def set_custom_ui():
    custom_css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Space+Grotesk:wght@700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0B1121 !important; color: #94A3B8 !important; }
    [data-testid="stAppViewContainer"] { background-color: #0B1121; }
    [data-testid="stHeader"] { background-color: transparent; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #F8FAFC !important; }
    button[data-baseweb="tab"] { background-color: transparent !important; color: #64748B !important; border-bottom: 2px solid transparent; font-weight: 600; letter-spacing: 1px; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #2DD4BF !important; border-bottom: 2px solid #2DD4BF !important; }
    .metric-card { background-color: #111827; border: 1px solid #1E293B; border-radius: 8px; padding: 15px; text-align: center; }
    .metric-value { color: #F8FAFC; font-size: 1.2rem; font-weight: 800; font-family: monospace; }
    .metric-label { color: #64748B; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 5px; }
    .stButton>button { background-color: #2DD4BF; color: #0B1121; border-radius: 6px; border: none; padding: 10px 24px; font-weight: 800; transition: all 0.2s ease; }
    .stButton>button:hover { background-color: #14B8A6; color: #0B1121; }
    [data-testid="stFileUploadDropzone"] { background-color: #0F172A; border: 1px solid #1E293B; border-radius: 10px; }
    .score-container { display: flex; align-items: center; margin-bottom: 8px; }
    .score-name { width: 30%; font-size: 0.9rem; color: #E2E8F0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .score-bar-bg { width: 60%; height: 8px; background-color: #1E293B; border-radius: 4px; margin: 0 15px; position: relative; }
    .score-bar-fill { height: 100%; background-color: #2DD4BF; border-radius: 4px; }
    .score-val { width: 10%; text-align: right; font-family: monospace; color: #94A3B8; }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)

# --- CORE MATH & SIGNAL PROCESSING ---
def compute_spectrogram(y, sr, n_fft=2048, hop_length=512):
    f, t, Sxx = signal.spectrogram(y, fs=sr, window='hann', nperseg=n_fft, noverlap=n_fft - hop_length)
    Sxx_log = 10 * np.log10(Sxx + 1e-10)
    return f, t, Sxx_log

def get_constellation_map(Sxx, neighborhood_size=20):
    local_max = ndimage.maximum_filter(Sxx, size=neighborhood_size) == Sxx
    threshold = np.max(Sxx) - 40
    peaks = local_max & (Sxx > threshold)
    return np.argwhere(peaks)

def generate_hashes(peaks, fan_value=5):
    hashes = []
    peaks_sorted = peaks[peaks[:, 1].argsort()]
    for i in range(len(peaks_sorted)):
        for j in range(1, fan_value):
            if (i + j) < len(peaks_sorted):
                freq1 = peaks_sorted[i]
                freq2 = peaks_sorted[i + j]
                t1 = peaks_sorted[i][1]
                t2 = peaks_sorted[i + j][1]
                t_delta = t2 - t1
                if 0 <= t_delta <= 200:
                    hashes.append((int(freq1[0]), int(freq2[0]), int(t_delta), int(t1)))
    return hashes

# --- DICTIONARY DATABASE ENGINE ---
def build_database(db_directory="songs"):
    db = {'songs': {}, 'hashes': {}, 'peaks': {}}
    files = [f for f in os.listdir(db_directory) if f.endswith(".wav") or f.endswith(".mp3")]
    progress_bar = st.progress(0)
    st.info(f"Building dictionary from {len(files)} audio files. This will take a few minutes...")
    for i, file in enumerate(files):
        try:
            path = os.path.join(db_directory, file)
            y, sr = librosa.load(path, sr=22050)
            song_name = os.path.splitext(file)[0]
            db['songs'][i] = song_name
            f, t, Sxx = compute_spectrogram(y, sr)
            peaks = get_constellation_map(Sxx)
            db['peaks'][i] = peaks
            hashes = generate_hashes(peaks)
            for h1, h2, dt, t1 in hashes:
                key = (h1, h2, dt)
                if key not in db['hashes']:
                    db['hashes'][key] = []
                db['hashes'][key].append((i, t1))
        except Exception as e:
            st.error(f"Failed to process {file}: {e}")
        progress_bar.progress((i + 1) / len(files))
    st.success("Database built successfully!")
    return db

@st.cache_resource
def load_database(db_path="database.pkl.gz"):
    if os.path.exists(db_path):
        with gzip.open(db_path, 'rb') as f:
            return pickle.load(f)
    elif os.path.exists("songs"):
        db = build_database("songs")
        with gzip.open(db_path, 'wb') as f:
            pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)
        return db
    else:
        return None

def match_query(y, sr, db):
    metrics = {}
    t0 = time.time()
    f, t, Sxx = compute_spectrogram(y, sr)
    metrics['t_spec'] = int((time.time() - t0) * 1000)

    t0 = time.time()
    peaks = get_constellation_map(Sxx)
    metrics['t_const'] = int((time.time() - t0) * 1000)
    metrics['num_peaks'] = len(peaks)

    t0 = time.time()
    query_hashes = generate_hashes(peaks)
    metrics['t_hash'] = int((time.time() - t0) * 1000)
    metrics['num_hashes'] = len(query_hashes)

    t0 = time.time()
    matches_per_song = {}
    for h1, h2, dt, t_query in query_hashes:
        key = (h1, h2, dt)
        if key in db['hashes']:
            for song_id, t_db in db['hashes'][key]:
                offset = t_db - t_query
                if song_id not in matches_per_song:
                    matches_per_song[song_id] = []
                matches_per_song[song_id].append(offset)
                
    metrics['t_lookup'] = int((time.time() - t0) * 1000)
    metrics['num_tracks'] = len(matches_per_song)

    t0 = time.time()
    scores = {}
    for song_id, offsets in matches_per_song.items():
        if len(offsets) > 0:
            scores[song_id] = pd.Series(offsets).value_counts().max()
    
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    metrics['t_score'] = int((time.time() - t0) * 1000)

    top_candidates = []
    best_song_name = None
    winning_offsets = []
    
    for sid, score in sorted_scores[:5]:
        s_name = db['songs'][sid]
        top_candidates.append((s_name, score))
        if sid == sorted_scores[0][0]:
            best_song_name = s_name
            # Grab the offsets for the winning song to plot the histogram
            winning_offsets = matches_per_song[sid]

    best_score = sorted_scores[0][1] if sorted_scores else 0
    if best_score >= 5:
        # Added winning_offsets to the return statement
        return best_song_name, best_score, top_candidates, metrics, f, t, Sxx, peaks, winning_offsets
    else:
        return None, best_score, top_candidates, metrics, f, t, Sxx, peaks, []

# --- MAIN APP ---
def main():
    st.set_page_config(page_title="EE200: Audio Fingerprinting", layout="wide", page_icon="🎛️")
    set_custom_ui()
    
    st.markdown("<h1><span style='color:#2DD4BF'>|||</span> EE200: Audio Fingerprinting</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.8rem; letter-spacing: 2px; color: #64748B;'>SIGNALS, SYSTEMS & NETWORKS • PROJECT DEMO</p>", unsafe_allow_html=True)
    st.write("---")

    with st.spinner("Loading highly compressed database into RAM..."):
        db = load_database()
        
    if db is None:
        st.error("No database found and no 'songs' folder available to build one.")
        return

    tab_lib, tab_id, tab_batch = st.tabs(["❖ LIBRARY", "◎ IDENTIFY", "▤ BATCH"])

    with tab_lib:
        st.markdown("<h3 style='font-size: 1rem; color: #64748B;'>IN THE DATABASE</h3>", unsafe_allow_html=True)
        cols = st.columns(4)
        for i, (song_id, song_name) in enumerate(db['songs'].items()):
            col = cols[i % 4]
            with col:
                st.markdown(f"<div style='background:#111827; padding:10px; border-radius:8px; border:1px solid #1E293B; margin-bottom:15px;'>", unsafe_allow_html=True)
                if song_id in db['peaks']:
                    peaks = db['peaks'][song_id]
                    fig, ax = plt.subplots(figsize=(3, 1.5))
                    fig.patch.set_facecolor('#0F172A')
                    ax.set_facecolor('#0F172A')
                    ax.scatter(peaks[:, 1], peaks[:, 0], s=0.5, c='#2DD4BF', alpha=0.7)
                    ax.axis('off')
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                st.markdown(f"<p style='margin:0; color:#F8FAFC; font-weight:600; font-size:0.9rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>{song_name}</p>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    with tab_id:
        st.markdown("<h3 style='font-size: 1.2rem; margin-bottom: 0;'>Identify a clip</h3>", unsafe_allow_html=True)
        query_file = st.file_uploader("Upload • WAV, MP3", type=["wav", "mp3"], label_visibility="collapsed")
        if query_file is not None:
            os.makedirs("temp", exist_ok=True)
            temp_path = os.path.join("temp", f"temp_{query_file.name}")
            with open(temp_path, "wb") as f: f.write(query_file.getbuffer())
                
            y, sr = librosa.load(temp_path, sr=22050)
            st.audio(query_file, format=f'audio/{query_file.name.split(".")[-1]}')
            os.remove(temp_path)
            
            with st.spinner("Analyzing and matching hashes..."):
                # Capturing all 9 returned variables, including winning_offsets
                song_name, best_score, candidates, metrics, f, t, Sxx, peaks, winning_offsets = match_query(y, sr, db)
            
            st.write("---")
            total_time = sum([metrics['t_spec'], metrics['t_const'], metrics['t_hash'], metrics['t_lookup'], metrics['t_score']])
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.markdown(f"<div class='metric-card'><div class='metric-label'>① Spectrogram</div><div class='metric-value'>{metrics['t_spec']} ms</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='metric-card'><div class='metric-label'>② Peaks</div><div class='metric-value'>{metrics['t_const']} ms</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='metric-card'><div class='metric-label'>③ Hashing</div><div class='metric-value'>{metrics['t_hash']} ms</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='metric-card'><div class='metric-label'>④ Lookup</div><div class='metric-value'>{metrics['t_lookup']} ms</div></div>", unsafe_allow_html=True)
            m5.markdown(f"<div class='metric-card'><div class='metric-label'>⑤ Scoring</div><div class='metric-value'>{metrics['t_score']} ms</div></div>", unsafe_allow_html=True)
            m6.markdown(f"<div style='text-align:right; padding-top:20px;'><span style='color:#2DD4BF; font-family:monospace; font-weight:800;'>total {total_time} ms</span></div>", unsafe_allow_html=True)
            
            st.write("<br>", unsafe_allow_html=True)

            if song_name:
                st.markdown(f"<div style='background-color:#0B1121; border:1px solid #1E293B; border-radius:10px; padding:20px;'><p style='color:#2DD4BF; font-size:0.75rem; font-weight:800; letter-spacing:1.5px; margin:0;'>MATCH FOUND</p><h1 style='margin:0; font-size:2.5rem; color:#F8FAFC;'>{song_name}</h1><p style='color:#64748B; font-family:monospace; margin-top:5px;'>cluster score <span style='color:#2DD4BF; font-weight:bold;'>{best_score}</span></p></div>", unsafe_allow_html=True)
            else:
                st.error(f"❌ No confident match found. Best partial alignment only had {best_score} hashes.")

            if candidates:
                st.write("<br>", unsafe_allow_html=True)
                st.markdown("<div style='background-color:#0F172A; border:1px solid #1E293B; border-radius:10px; padding:20px;'>", unsafe_allow_html=True)
                max_cand_score = candidates[0][1] if candidates else 1
                for cand_name, cand_score in candidates:
                    fill_pct = int((cand_score / max_cand_score) * 100)
                    fill_color = "#2DD4BF" if cand_name == song_name else "#334155"
                    st.markdown(f"<div class='score-container'><div class='score-name'>{cand_name}</div><div class='score-bar-bg'><div class='score-bar-fill' style='width:{fill_pct}%; background-color:{fill_color};'></div></div><div class='score-val'>{cand_score}</div></div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            st.write("<br><br>", unsafe_allow_html=True)
            
            # --- THE RUBRIC FIX: ADDED 3rd GRAPH ---
            col1, col2, col3 = st.columns(3)
            plt.style.use('dark_background') 
            
            with col1:
                st.markdown("<h4 style='text-align: center; color: #94A3B8; font-family: sans-serif; font-size: 1rem; margin-bottom: 15px;'>Raw Spectrogram</h4>", unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#0F172A')
                ax.set_facecolor('#0F172A')
                ax.pcolormesh(t, f, Sxx, shading='gouraud', cmap='magma')
                st.pyplot(fig)
            
            with col2:
                st.markdown("<h4 style='text-align: center; color: #2DD4BF; font-family: sans-serif; font-size: 1rem; margin-bottom: 15px;'>Constellation of Peaks</h4>", unsafe_allow_html=True)
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                fig2.patch.set_facecolor('#0F172A')
                ax2.set_facecolor('#0F172A')
                if len(peaks) > 0:
                    ax2.scatter(t[peaks[:, 1]], f[peaks[:, 0]], color='#2DD4BF', s=10, alpha=0.8)
                st.pyplot(fig2)

            with col3:
                st.markdown("<h4 style='text-align: center; color: #60A5FA; font-family: sans-serif; font-size: 1rem; margin-bottom: 15px;'>Offset Histogram</h4>", unsafe_allow_html=True)
                fig3, ax3 = plt.subplots(figsize=(6, 4))
                fig3.patch.set_facecolor('#0F172A')
                ax3.set_facecolor('#0F172A')
                if len(winning_offsets) > 0:
                    # Plots the histogram of time differences that proved the match
                    ax3.hist(winning_offsets, bins=50, color='#60A5FA', alpha=0.8)
                    ax3.set_xlabel("Time Offset", color="#94A3B8")
                    ax3.tick_params(colors="#94A3B8")
                    # Hide y-axis for cleaner UI
                    ax3.get_yaxis().set_visible(False)
                    for spine in ax3.spines.values():
                        spine.set_visible(False)
                st.pyplot(fig3)

    with tab_batch:
        st.markdown("<h3>Identify many clips at once</h3>", unsafe_allow_html=True)
        batch_files = st.file_uploader("Upload multiple clips", type=["wav", "mp3"], accept_multiple_files=True, label_visibility="collapsed")
        
        if batch_files and st.button("Run Batch"):
            results = []
            progress_bar = st.progress(0)
            os.makedirs("temp", exist_ok=True)
            for idx, file in enumerate(batch_files):
                temp_path = os.path.join("temp", f"temp_{file.name}")
                with open(temp_path, "wb") as f: f.write(file.getbuffer())
                y, sr = librosa.load(temp_path, sr=22050)
                os.remove(temp_path)
                # Catch 9 variables now
                song_name, _, _, _, _, _, _, _, _ = match_query(y, sr, db)
                
                # --- THE RUBRIC FIX: LOWERCASE COLUMNS ---
                results.append({"filename": file.name, "prediction": song_name if song_name else "none"})
                
                progress_bar.progress((idx + 1) / len(batch_files))
            
            df_results = pd.DataFrame(results)
            df_results.index = df_results.index + 1
            st.dataframe(df_results, use_container_width=True)
            
            csv = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download results.csv",
                data=csv,
                file_name="results.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()