
# # Cell 1: Install dependencies
# #pip install tensorflow tensorflow-hub librosa soundfile noisereduce scipy moviepy


# import os
# import uuid
# import numpy as np
# import librosa
# import soundfile as sf
# import tensorflow as tf
# import tensorflow_hub as hub
# import noisereduce as nr
# from scipy.signal import butter, filtfilt
# from scipy.ndimage import uniform_filter1d
# from moviepy.editor import VideoFileClip
# import csv


# # Path to your input video file
# video_path = 'E:\Engine-sound-classifiation\videos\whatsapp-video.mp4'   # <-- CHANGE THIS

# # Folder to save output audio
# audio_output_dir = 'E:\Engine-sound-classifiation\audio-recodes'
# os.makedirs(audio_output_dir, exist_ok=True)

# # ===================================================================
# # STEP 1: VIDEO → AUDIO CONVERSION
# # ===================================================================
# print("\n" + "="*60)
# print("STEP 1: VIDEO TO AUDIO CONVERSION")
# print("="*60)

# output_audio_path_mp3 = os.path.join(audio_output_dir, 'car_audio-1.mp3')

# if not os.path.exists(video_path):
#     raise FileNotFoundError(f"Video not found at {video_path}")

# print(f"✓ Found video: {video_path}")
# try:
#     video = VideoFileClip(video_path)
#     video.audio.write_audiofile(output_audio_path_mp3, codec='mp3')
#     print(f"✓ Audio extracted to: {output_audio_path_mp3}")
# except Exception as e:
#     raise RuntimeError(f"Video-to-audio conversion failed: {e}")

# # ===================================================================
# # STEP 2: LOAD AUDIO
# # ===================================================================
# print("\n" + "="*60)
# print("STEP 2: LOAD AUDIO")
# print("="*60)

# y, sr = librosa.load(output_audio_path_mp3, sr=16000)
# print(f"✓ Audio loaded | Duration: {len(y)/sr:.2f}s | Sample rate: {sr} Hz")

# # ===================================================================
# # STEP 3: YAMNet ENGINE SOUND DETECTION
# # ===================================================================
# print("\n" + "="*60)
# print("STEP 3: DETECTING ENGINE SOUND SEGMENTS")
# print("="*60)

# yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

# # Load YAMNet class names
# class_map_path = yamnet_model.class_map_path().numpy().decode('utf-8')
# class_names = []
# with tf.io.gfile.GFile(class_map_path) as f:
#     reader = csv.DictReader(f)
#     for row in reader:
#         class_names.append(row['display_name'])
# class_names = np.array(class_names)

# # Define keywords for engine-related classes
# engine_keywords = [
#     'engine', 'motor', 'car', 'vehicle', 'truck', 'bus', 'train',
#     'motorcycle', 'accelerat', 'idle', 'rev', 'diesel', 'generator',
#     'tractor', 'blower', 'combustion', 'lawn mower', 'fan', 'power tool'
# ]
# engine_classes = [i for i, name in enumerate(class_names)
#                   if any(k in name.lower() for k in engine_keywords)]

# print(f"✓ Found {len(engine_classes)} engine-related YAMNet classes")

# # Segment audio (0.96s windows, 75% overlap)
# segment_length = int(0.96 * sr)
# hop_length = int(0.24 * sr)
# engine_segments = []

# for start in range(0, len(y) - segment_length, hop_length):
#     segment = y[start:start + segment_length]
#     scores, _, _ = yamnet_model(segment)
#     scores = scores.numpy()
#     engine_score = np.max(scores[:, engine_classes])
#     top_class = np.argmax(scores)
#     if top_class in engine_classes and engine_score > 0.3:
#         engine_segments.append((start, start + segment_length, engine_score))

# print(f"✓ Detected {len(engine_segments)} potential engine segments")

# if not engine_segments:
#     raise RuntimeError("No engine sounds detected. Try lowering threshold or check input audio.")

# # ===================================================================
# # STEP 4: MERGE ENGINE SEGMENTS
# # ===================================================================
# print("\n" + "="*60)
# print("STEP 4: MERGING ENGINE SEGMENTS")
# print("="*60)

# engine_segments.sort(key=lambda x: x[0])
# merged_segments = []
# sr_gap = int(0.2 * sr)  # merge gap threshold (0.2 sec)
# start, end, _ = engine_segments[0]

# for s, e, _ in engine_segments[1:]:
#     if s <= end + sr_gap:
#         end = max(end, e)
#     else:
#         merged_segments.append((start, end))
#         start, end = s, e
# merged_segments.append((start, end))

# print(f"✓ Merged into {len(merged_segments)} continuous segments")

# # Concatenate engine-only portions
# engine_audio = np.concatenate([y[s:e] for s, e in merged_segments])
# print(f"✓ Total engine audio duration: {len(engine_audio)/sr:.2f}s")

# # ===================================================================
# # STEP 5: ADVANCED ENHANCEMENT PIPELINE
# # ===================================================================
# print("\n" + "="*60)
# print("STEP 5: ADVANCED ENHANCEMENT PIPELINE (BEST QUALITY)")
# print("="*60)

# # 1️⃣ Multi-Stage Noise Reduction
# print("[1] Multi-stage noise reduction...")
# reduced_1 = nr.reduce_noise(y=engine_audio, sr=sr, stationary=True, prop_decrease=0.8)
# reduced_2 = nr.reduce_noise(y=reduced_1, sr=sr, stationary=False, prop_decrease=0.6)
# noise_reduced = reduced_2 / (np.max(np.abs(reduced_2)) + 1e-8)

# # 2️⃣ Harmonic-Percussive Separation
# print("[2] Harmonic-percussive separation...")
# harmonic, percussive = librosa.effects.hpss(noise_reduced)
# enhanced = harmonic * 1.1 + percussive * 0.6

# # 3️⃣ Adaptive Spectral Enhancement
# print("[3] Adaptive spectral enhancement...")
# stft = librosa.stft(enhanced, n_fft=2048, hop_length=512)
# mag, phase = np.abs(stft), np.angle(stft)
# median_energy = np.median(mag)
# gain_map = np.clip((mag / (median_energy + 1e-8)) ** 0.6, 0.8, 1.4)
# mag_enhanced = mag * gain_map
# enhanced_spectral = librosa.istft(mag_enhanced * np.exp(1j * phase), hop_length=512)

# # 4️⃣ Bandpass Filtering (40–8000 Hz)
# print("[4] Bandpass filter (40Hz–8kHz)...")
# def butter_bandpass(lowcut, highcut, fs, order=5):
#     nyq = 0.5 * fs
#     low = max(lowcut / nyq, 0.01)
#     high = min(highcut / nyq, 0.99)
#     b, a = butter(order, [low, high], btype='band')
#     return b, a

# b, a = butter_bandpass(40, 8000, sr, order=4)
# filtered = filtfilt(b, a, enhanced_spectral)

# # 5️⃣ Dynamic Range Compression
# print("[5] Smooth compression...")
# compressed = np.sign(filtered) * (np.abs(filtered) ** 0.9)

# # 6️⃣ Temporal Smoothing
# print("[6] Temporal smoothing...")
# smoothed = uniform_filter1d(compressed, size=5)

# # 7️⃣ Smart Normalization
# print("[7] Smart normalization...")
# final_audio = smoothed / (np.max(np.abs(smoothed)) + 1e-8)
# final_audio = final_audio * 0.96

# # Save enhanced file with unique ID
# unique_id = uuid.uuid4().hex[:8]
# output_final = os.path.join(audio_output_dir, f'engine_best_quality_{unique_id}.wav')
# sf.write(output_final, final_audio, sr)

# print(f"\n✓ FINAL BEST-QUALITY AUDIO SAVED: {output_final}")
# print(f"  Duration: {len(final_audio)/sr:.2f}s | Sample Rate: {sr} Hz")
# print(f"  Unique ID: {unique_id}")
# print("\n🎧 The audio is enhanced for maximum clarity, ready for playback or ML training.")

# # ===================================================================
# # STEP 6: PLAY FINAL AUDIO
# # ===================================================================
# from IPython.display import Audio, display
# print("\n" + "="*60)
# print("PLAYBACK: FINAL ENHANCED ENGINE AUDIO")
# print("="*60)
# display(Audio(output_final))



# ===================================================================
# ENGINE SOUND DETECTOR & ENHANCER (Batch Video Processing)
# ===================================================================
# Author: Sunil (2025)
# Description:
#   Converts all videos in a folder to audio, detects engine segments
#   using YAMNet, enhances clarity using a multi-stage DSP pipeline,
#   and saves best-quality audios with unique filenames.
# ===================================================================

#pip install tensorflow tensorflow-hub librosa soundfile noisereduce scipy moviepy

import os
import uuid
import glob
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
import noisereduce as nr
from scipy.signal import butter, filtfilt
from scipy.ndimage import uniform_filter1d
from moviepy.editor import VideoFileClip
import csv

# ===================================================================
# CONFIGURATION
# ===================================================================
video_folder = r"E:\Engine-sound-classifiation\testing_videos"   # <-- Folder containing all your videos
audio_output_dir = r"E:\Engine-sound-classifiation\audio-recodes"
os.makedirs(audio_output_dir, exist_ok=True)

# List all video files (supports .mp4, .avi, .mov)
video_files = []
for ext in ('*.mp4', '*.avi', '*.mov', '*.mkv'):
    video_files.extend(glob.glob(os.path.join(video_folder, ext)))

if not video_files:
    raise FileNotFoundError(f"No video files found in {video_folder}")

print(f"\nFound {len(video_files)} video files to process.\n")

# ===================================================================
# LOAD YAMNet MODEL ONCE
# ===================================================================
print("="*60)
print("LOADING YAMNet MODEL...")
print("="*60)
yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

# Load YAMNet class names
class_map_path = yamnet_model.class_map_path().numpy().decode('utf-8')
class_names = []
with tf.io.gfile.GFile(class_map_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        class_names.append(row['display_name'])
class_names = np.array(class_names)

# Engine-related class keywords
engine_keywords = [
    'engine', 'motor', 'car', 'vehicle', 'truck', 'bus', 'train',
    'motorcycle', 'accelerat', 'idle', 'rev', 'diesel', 'generator',
    'tractor', 'blower', 'combustion', 'lawn mower', 'fan', 'power tool'
]
engine_classes = [i for i, name in enumerate(class_names)
                  if any(k in name.lower() for k in engine_keywords)]

print(f"✓ Loaded YAMNet | {len(engine_classes)} engine-related classes found.\n")

# ===================================================================
# FUNCTION DEFINITIONS
# ===================================================================

def butter_bandpass(lowcut, highcut, fs, order=5):
    """Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 0.01)
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype='band')
    return b, a


def enhance_audio(engine_audio, sr):
    """Apply multi-stage audio enhancement pipeline."""
    # 1️⃣ Noise Reduction
    reduced_1 = nr.reduce_noise(y=engine_audio, sr=sr, stationary=True, prop_decrease=0.8)
    reduced_2 = nr.reduce_noise(y=reduced_1, sr=sr, stationary=False, prop_decrease=0.6)
    noise_reduced = reduced_2 / (np.max(np.abs(reduced_2)) + 1e-8)

    # 2️⃣ Harmonic-Percussive Separation
    harmonic, percussive = librosa.effects.hpss(noise_reduced)
    enhanced = harmonic * 1.1 + percussive * 0.6

    # 3️⃣ Adaptive Spectral Enhancement
    stft = librosa.stft(enhanced, n_fft=2048, hop_length=512)
    mag, phase = np.abs(stft), np.angle(stft)
    median_energy = np.median(mag)
    gain_map = np.clip((mag / (median_energy + 1e-8)) ** 0.6, 0.8, 1.4)
    mag_enhanced = mag * gain_map
    enhanced_spectral = librosa.istft(mag_enhanced * np.exp(1j * phase), hop_length=512)

    # 4️⃣ Bandpass Filtering
    b, a = butter_bandpass(40, 8000, sr, order=4)
    filtered = filtfilt(b, a, enhanced_spectral)

    # 5️⃣ Dynamic Range Compression
    compressed = np.sign(filtered) * (np.abs(filtered) ** 0.9)

    # 6️⃣ Temporal Smoothing
    smoothed = uniform_filter1d(compressed, size=5)

    # 7️⃣ Smart Normalization
    final_audio = smoothed / (np.max(np.abs(smoothed)) + 1e-8)
    final_audio = final_audio * 0.96

    return final_audio


# ===================================================================
# MAIN LOOP
# ===================================================================
usable_videos = 0
non_usable_videos = 0

for idx, video_path in enumerate(video_files, start=1):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print("\n" + "="*60)
    print(f"[{idx}/{len(video_files)}] PROCESSING VIDEO: {video_name}")
    print("="*60)

    # ---------------------------------------------------------------
    # STEP 1: VIDEO TO AUDIO
    # ---------------------------------------------------------------
    try:
        print("Extracting audio...")
        temp_audio_path = os.path.join(audio_output_dir, f"temp_{uuid.uuid4().hex[:6]}.mp3")
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(temp_audio_path, codec='mp3', verbose=False, logger=None)
    except Exception as e:
        print(f"❌ Failed to extract audio from {video_name}: {e}")
        non_usable_videos += 1
        continue

    # ---------------------------------------------------------------
    # STEP 2: LOAD AUDIO
    # ---------------------------------------------------------------
    try:
        y, sr = librosa.load(temp_audio_path, sr=16000)
        os.remove(temp_audio_path)  # cleanup
        print(f"✓ Audio loaded ({len(y)/sr:.2f}s, {sr} Hz)")
    except Exception as e:
        print(f"❌ Failed to load audio: {e}")
        non_usable_videos += 1
        continue

    # ---------------------------------------------------------------
    # STEP 3: ENGINE SOUND DETECTION
    # ---------------------------------------------------------------
    segment_length = int(0.96 * sr)
    hop_length = int(0.24 * sr)
    engine_segments = []

    for start in range(0, len(y) - segment_length, hop_length):
        segment = y[start:start + segment_length]
        scores, _, _ = yamnet_model(segment)
        scores = scores.numpy()
        engine_score = np.max(scores[:, engine_classes])
        top_class = np.argmax(scores)
        if top_class in engine_classes and engine_score > 0.3:
            engine_segments.append((start, start + segment_length, engine_score))

    print(f"✓ Detected {len(engine_segments)} engine segments")

    if not engine_segments:
        print("⚠ No engine sounds detected — skipping this video.")
        non_usable_videos += 1
        continue

    # ---------------------------------------------------------------
    # STEP 4: MERGE SEGMENTS
    # ---------------------------------------------------------------
    engine_segments.sort(key=lambda x: x[0])
    merged_segments = []
    sr_gap = int(0.2 * sr)
    start, end, _ = engine_segments[0]

    for s, e, _ in engine_segments[1:]:
        if s <= end + sr_gap:
            end = max(end, e)
        else:
            merged_segments.append((start, end))
            start, end = s, e
    merged_segments.append((start, end))

    print(f"✓ Merged into {len(merged_segments)} continuous segments")

    # Concatenate engine-only portions
    engine_audio = np.concatenate([y[s:e] for s, e in merged_segments])
    print(f"✓ Engine-only audio duration: {len(engine_audio)/sr:.2f}s")

    # ---------------------------------------------------------------
    # STEP 5: ENHANCEMENT PIPELINE
    # ---------------------------------------------------------------
    print("Enhancing engine sound...")
    final_audio = enhance_audio(engine_audio, sr)

    # ---------------------------------------------------------------
    # STEP 6: SAVE OUTPUT
    # ---------------------------------------------------------------
    unique_id = uuid.uuid4().hex[:8]
    output_final = os.path.join(audio_output_dir, f"engine_best_quality_{unique_id}.wav")
    sf.write(output_final, final_audio, sr)
    print(f"✅ Saved enhanced audio: {output_final}")

    usable_videos += 1

# ===================================================================
# SUMMARY
# ===================================================================
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"Total videos processed: {len(video_files)}")
print(f"Usable audios saved: {usable_videos}")
print(f"Skipped/failed videos: {non_usable_videos}")
print(f"\nAll enhanced audios saved in: {audio_output_dir}")
print("="*60)
