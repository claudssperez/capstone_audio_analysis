
import io
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st

#this here is the interface
#using streamlit to create the web app for the systek
#open source code was used

st.set_page_config(
    page_title="Voice Tagging Demo",
    layout="wide"
)

st.title("Voice Tagging System")
st.write("Phase 1: Silence Detection and Audio Segmentation")

uploaded = st.file_uploader(
    "Upload a WAV recording",
    type=["wav"]
)

if uploaded is None:
    st.info("Upload a WAV file to begin.")
    st.stop()

# Read audio
#MULAW as well

try:
    audio, sr = sf.read(
        io.BytesIO(uploaded.getvalue()),
        dtype="float64"
    )
except Exception as error:
    st.error(f"Cannot read audio: {error}")
    st.stop()

# Convert stereo to mono
if audio.ndim > 1:
    audio = audio.mean(axis=1)

if len(audio) == 0 or sr <= 0:
    st.error("Invalid recording.")
    st.stop()

duration = len(audio) / sr

# Convert audio to standard PCM WAV

def make_wav(samples):
    buffer = io.BytesIO()
    sf.write(
        buffer,
        samples,
        sr,
        format="WAV",
        subtype="PCM_16"
    )
    return buffer.getvalue()

st.audio(make_wav(audio))

st.write(
    f"Sample rate: {sr} Hz | "
    f"Duration: {duration:.2f} seconds"
)

#settings for detection

st.subheader("Silence Detection Settings")

window_ms = st.slider(
    "Window size (milliseconds)",
    20, 400, 200, 20  #Andres asked for 200ms window size, so I set the default to 200ms
)

multiplier = st.slider(
    "Noise threshold multiplier",
    1.0, 8.0, 3.0, 0.5
)

min_silence = st.slider(
    "Minimum silence for splitting (seconds)",
    0.1, 2.0, 0.3, 0.1
)

#Claudia's MS original alg

window_size = max(
    1,
    round(window_ms * sr / 1000)
)

starts = np.arange(
    0, len(audio), window_size
)

ends = np.minimum(
    starts + window_size,
    len(audio)
)

rms_values = []

for start, end in zip(starts, ends):
    window = audio[start:end]

    rms = np.sqrt(
        np.mean(window ** 2)
    )

    rms_values.append(rms)

rms_values = np.array(rms_values)

# noise estimation
noise_level = np.percentile(
    rms_values, 20
)

threshold = max(
    noise_level * multiplier,
    0.0001
)

# Classify every window
sound_labels = rms_values >= threshold

# Find the silence intervals

silence_intervals = []

i = 0

while i < len(sound_labels):

    if sound_labels[i]:
        i += 1
        continue

    start = i

    while (
        i < len(sound_labels)
        and not sound_labels[i]
    ):
        i += 1

    # Store time in seconds
    a = starts[start] / sr
    b = ends[i - 1] / sr

    silence_intervals.append((a, b))

# Pauses sufficiently long for splitting
long_pauses = [
    (a, b)
    for a, b in silence_intervals
    if b - a >= min_silence
]

st.subheader("Detection Results")

st.write(
    "Noise estimate:",
    round(float(noise_level), 5)
)

st.write(
    "Threshold:",
    round(float(threshold), 5)
)

st.write(
    "Detected silence intervals:",
    len(silence_intervals)
)

st.write(
    "Significant pauses:",
    len(long_pauses)
)

# matplotlib plot of RMS energy and the detected silence


fig, ax = plt.subplots(figsize=(12, 4))

times = starts / sr

ax.plot(
    times,
    rms_values,
    color="blue",
    label="RMS Energy"
)

ax.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)

# Highlight silence in pink

for a, b in silence_intervals:
    ax.axvspan(
        a, b,
        color="pink",
        alpha=0.6
    )

# Mark split boundaries
#In green

for a, b in long_pauses:
    ax.axvline(
        (a + b) / 2,
        color="green",
        linestyle=":",
        alpha=0.8
    )

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("RMS Energy")
ax.set_title("Silence Detection Using RMS")

ax.set_xlim(0, duration)
ax.legend()
ax.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)

# Intervals of silence and their durations

st.subheader("Detected Silence")

for number, (a, b) in enumerate(
    silence_intervals, start=1
):
    st.write(
        f"Silence {number}: "
        f"{a:.2f}s to {b:.2f}s "
        f"({b-a:.2f}s)"
    )

# Splitting the audio into chunks based on detected silence 
#(important) for manual speaker labeling

st.subheader("Audio Segmentation")

chunks = []
position = 0.0

for a, b in long_pauses:
    if a > position:
        chunks.append((position, a))
    position = b

if position < duration:
    chunks.append((position, duration))

# Remove very short chunks 
#Not necessary

chunks = [
    (a, b)
    for a, b in chunks
    if b - a >= 0.1
]

st.write("Number of chunks:", len(chunks))

# Manual labeling of the speaker or syllable for each chunk

st.subheader("Manual Voice Tagging")

st.write(
    "Listen to each chunk and identify "
    "the speaker and syllable manually."
)

for number, (a, b) in enumerate(
    chunks, start=1
):

    st.markdown(f"### Chunk {number}")

    st.write(
        f"Start: {a:.2f}s | End: {b:.2f}s"
    )

    start_sample = round(a * sr)
    end_sample = round(b * sr)

    chunk_audio = audio[
        start_sample:end_sample
    ]

    st.audio(make_wav(chunk_audio))

    st.selectbox(
        "Speaker",
        [
            "Unidentified",
            "Marina",
            "Student|Participant",
            "Other?"
        ],
        key=f"speaker_{number}_{a:.3f}_{b:.3f}"
    )

    st.text_input(
        "Syllable / Notes",
        key=f"syllable_{number}_{a:.3f}_{b:.3f}"
    )

st.caption(
    "This prototype detects silence and proposes "
    "audio chunks. Speaker and syllable labels "
    "are entered manually."
)
