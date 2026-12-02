#imported libraries
import io
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate

#this here is the interface
#using streamlit to create the web app for the systek
#open source code was used

st.set_page_config( #configuration of te page
    page_title="Voice Tagging Demo",
    layout="wide"
)

st.title("Voice Tagging System")
st.write("Silence Detection and Audio Segmentation")

uploaded = st.file_uploader( #provided by streamlit
    "Upload the WAV recording",
    type=["wav"]
)

#checking whether a file has been uploaded
#prevent the program from running a file that does not exist
if uploaded is None:
    st.info("Upload a WAV file to begin.")
    st.stop()

#Read audio
#MULAW as well

try: #could fail
    audio, sr = sf.read(
        io.BytesIO(uploaded.getvalue()),
        dtype="float64"
    )
except Exception as error:
    st.error(f"Cannot read audio: {error}")
    st.stop()

#convert stereo(two dimensions:samples and channels) to mono(one dimension)
#we dont have to calculate the left and righ channels separately so converting to mono will simplify the calculations

if audio.ndim > 1: #checking if multiple channels exist
    audio = audio.mean(axis=1) #combining into one mono signal

#checking number of samples
if len(audio) == 0 or sr <= 0:
    st.error("Invalid recording.")
    st.stop()

#recording duration in seconds
# duration = 441000samples/44100Hz = 10 seconds
duration = len(audio) / sr

#WAV playback

def make_wav(samples):
    buffer = io.BytesIO() #empty memory buffer
    sf.write(             #writing the samples into the buffer
        buffer,
        samples,
        sr,               #sampling rate
        format="WAV",
        subtype="PCM_16"
    )
    return buffer.getvalue()

st.audio(make_wav(audio)) #display sn audio player in sl

st.write(
    f"Sample rate: {sr} Hz | " #inserting the sampling rate
    f"Duration: {duration:.2f} seconds"  #displaying duration with 2dp
)

#settings for detection

st.subheader("Silence Detection Settings")

window_ms = st.slider(
    "Window size (milliseconds)",
    20, 400, 200, 20  #Andres asked for 200ms window size, so I set the default to 200ms
)
#result stored in (window_ms)


multiplier = st.slider(
    "Noise threshold multiplier", #how far detection treshold is above the estimated bg
    1.0, 8.0, 3.0, 0.5
)

#how long silent interval should be
min_silence = st.slider(
    "Minimum silence for splitting (seconds)",
    0.1, 2.0, 0.3, 0.1  #default is 0.3 seconds
)

#Claudia's RMS original alg

window_size = max(   #cnverting window duration from ms into various audio samples
    1,                #if we had samplingrate -> 44,100 and window duration of 200 ms
    round(window_ms * sr / 1000)       # window size = 200 x 44100/1000 = 8820 samples
)      #int

starts = np.arange(     #spaced num values
    0, len(audio), window_size
)

#calculating the ending sample pos of each window
ends = np.minimum(  #ensuring the last window does not extend the recording
    starts + window_size,
    len(audio)
)

#here we are creating an empty list so that the rms results are stored
rms_values = []

#repeating the operation for every window
for start, end in zip(starts, ends): #pairing start and end positions
    window = audio[start:end]

    #calculating rms (the formula here)
    rms = np.sqrt(
        np.mean(window ** 2)
    )

    rms_values.append(rms)  #adding rms value to the list

rms_values = np.array(rms_values) #list into numpy array for efficient processing

# bg noise estimation
noise_level = np.percentile(
    rms_values, 20 #value below which 20% of the window rms values fall
)                   #this is a heuristic estimate, not a guaranteed measurement of the actual bg noise
                    #assumes that the lower energy part of the recording represnts noise floor

#calculating the treshold that distinguishes sound from silence
threshold = max(   #never falls bellow 0.0001, some might have low noise estimates --> small treshold --> silence detection unreliable
    noise_level * multiplier,
    0.0001
)

# classify every window

sound_labels = rms_values >= threshold
#comparing every rms value with the treshold
#if rms is greatre or eqaul to the treshold the window is classified as sound
#if rms is below the treshold its classified as silence

#finding the consecutive silence intervals

silence_intervals = []

i = 0

while i < len(sound_labels):

    if sound_labels[i]:
        i += 1
        continue  #if the current window has sound itll move to the next window

    start = i    #if current window starts with silence the position will be recorded at the silence interval

    while (      #moves forward on the window, while it remains silent
        i < len(sound_labels)
        and not sound_labels[i]   #current window got classified as silence
    ):                             #when silence gets detected again the loop will end
        i += 1

    #store time (start and end positions) in seconds
    #since we're dividing by the samplingrate it will divide the samples into time
    a = starts[start] / sr
    b = ends[i - 1] / sr

    silence_intervals.append((a, b))

#pauses long enough for splitting
long_pauses = [
    (a, b)
    for a, b in silence_intervals
    if b - a >= min_silence
]  #the default is 0.3 s -> we can change  manually tho
    #we detect silence first then it will decide which pauses are long enough for the splitting

st.subheader("Detected Results")

st.write(
    "Noise estimate:",
    round(float(noise_level), 5) #rounded to 5 dec
)

st.write(
    "Threshold:",
    round(float(threshold), 5) #calculated treshold
)

st.write(
    "Detected silence intervals:",
    len(silence_intervals) #displaying silence intervals
)

st.write(
    "Significant pauses:",
    len(long_pauses)
)

#matplotlib plot (for grapsh) of RMS energy and for the detected silence

#figure |  area
fig, ax = plt.subplots(figsize=(12, 4))

times = starts / sr  #converting into seconds

ax.plot(
    times,
    rms_values,
    color="blue",       #energy measured in each window
    label="RMS Energy"  #rms values over time
)

ax.axhline(
    threshold,
    color="orange",
    linestyle="--",    #dashed orange line to represent the treshold
    label="Threshold"    #any rms value bellow the line is silence
)

#highlighting silence intervals in pinkk

for a, b in silence_intervals:
    ax.axvspan(  #vertical region
        a, b,    #a starting time b ending time
        color="pink",
        alpha=0.6
    )

#midpoint of significant pauses
#in green

for a, b in long_pauses:
    ax.axvline(
        (a + b) / 2,
        color="green",
        linestyle=":",
        alpha=0.8
    )

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("RMS Energy")
ax.set_title("Silence Detected Using RMS")

ax.set_xlim(0, duration) #graph cover the entire recording duration
ax.legend()
ax.grid(alpha=0.3)       #visible grid

st.pyplot(fig)           #strealit lets us show graphs from matplotlib through this function
plt.close(fig)           #close after displa


#  ++ SIGNAL ANALYSIS (APPLYING THE CLASSES RECOMMENDED)
# Envelope, Zero Crossing Rate, Periodicity
# Doesnt change rms!!!

st.header("Signal Analysis")
st.write(
    "Energy envelope, zero-crossing rate, "
    "autocorrelation-based periodicity and fundamental frequency. "
    "RMS still controls audio segmentation."
)

# envelope: smoothed absolute magnitude (10 ms moving average).
smooth_samples = max(1, round(0.010 * sr))
envelope = uniform_filter1d(
    audio ** 2, size=smooth_samples, mode="nearest"
)

# analyze with 40 ms frames and 20 ms hop; independent of rms windows.
frame_size = max(2, round(0.040 * sr))
hop_size = max(1, round(0.020 * sr))

# experimental voice fundamental frequency search range.
min_frequency = 70
max_frequency = 700
min_lag = max(1, int(np.ceil(sr / max_frequency)))
max_lag = int(np.floor(sr / min_frequency))

feature_times = []
zcr_values = []
periodicity_values = []

for frame_start in range(0, len(audio) - frame_size + 1, hop_size):
    frame = audio[frame_start:frame_start + frame_size]
    feature_times.append((frame_start + frame_size / 2) / sr)

    # ZCR: fraction of adjacent sample pairs with different signs.
    sign_changes = np.signbit(frame[1:]) != np.signbit(frame[:-1])
    zcr_values.append(float(np.mean(sign_changes)))

    # normalize away DC offset before autocorrelation.
    centered = frame - np.mean(frame)
    frame_rms = float(np.sqrt(np.mean(centered ** 2)))

    # mark insufficient-activity frames as N/A (not zero periodicity).
    if frame_rms < threshold:
        periodicity_values.append(np.nan)
        continue

    # FFT autocorrelation, retaining zero and positive lags.
    corr = correlate(centered, centered, mode="full", method="fft")
    corr = corr[len(centered) - 1:]
    if corr[0] <= 1e-12:
        periodicity_values.append(np.nan)
        continue

    # normalize lagged correlation by overlap energies, reducing bias
    # toward smaller lags. Score is clipped to 0..1 for presentation.
    squares = centered ** 2
    prefix = np.concatenate(([0.0], np.cumsum(squares)))
    n = len(centered)
    upper_lag = min(max_lag, n - 2)
    if min_lag > upper_lag:
        periodicity_values.append(np.nan)
        continue
    lags = np.arange(min_lag, upper_lag + 1)
    left_energy = prefix[n - lags]
    right_energy = prefix[n] - prefix[lags]
    denom = np.sqrt(np.maximum(left_energy * right_energy, 1e-20))
    normalized = corr[lags] / denom
    periodicity_values.append(float(np.clip(np.max(normalized), 0.0, 1.0)))


#Fundamental Frequency (F0)

from scipy.signal import find_peaks

def estimate_f0(frame):

    #remove DC offset
    centered = frame - np.mean(frame)

    #ignore frames with very low activity
    if np.sqrt(np.mean(centered ** 2)) < threshold:
        return np.nan

    #calculate autocorrelation
    corr = correlate(centered, centered, mode="full", method="fft")
    corr = corr[len(centered) - 1:]

    #define the range of possible lags
    upper_lag = min(max_lag, len(centered) - 2)

    if min_lag > upper_lag:
        return np.nan

    lags = np.arange(min_lag, upper_lag + 1)

    #normalize the autocorrelation
    prefix = np.concatenate(([0.0], np.cumsum(centered ** 2)))
    n = len(centered)

    denom = np.sqrt(np.maximum(
        prefix[n - lags] * (prefix[n] - prefix[lags]), 1e-20
    ))

    normalized = corr[lags] / denom

    #find strong correlation peaks
    peaks, _ = find_peaks(normalized, height=0.65)

    if len(peaks) == 0:
        return np.nan

    #select the earliest peak close to the strongest peak
    strongest = np.max(normalized[peaks])
    peak = peaks[normalized[peaks] >= 0.9 * strongest][0]

    best_lag = lags[peak]

    #calculate fundamental frequency in Hz
    return sr / best_lag


#calculate F0 for each audio frame

f0_values = []

for frame_start in range(0, len(audio) - frame_size + 1, hop_size):
    frame = audio[frame_start:frame_start + frame_size]
    f0 = estimate_f0(frame)
    f0_values.append(f0)


# 4 aligned graphs

fig_features, feature_axes = plt.subplots(
    4, 1, figsize=(12, 12), sharex=True
)

# limit displayed envelope points to keep plotting responsive.
plot_step = max(1, len(audio) // 15000)

feature_axes[0].plot(
    np.arange(0, len(audio), plot_step) / sr,
    envelope[::plot_step],
    color="firebrick", linewidth=1
)

feature_axes[0].set_title("Energy Envelope (10 ms)")
feature_axes[0].set_ylabel("Mean Squared Amplitude")

if feature_times:
    feature_axes[1].plot(
        feature_times, zcr_values, color="green", linewidth=1
    )
    feature_axes[2].plot(
        feature_times, periodicity_values,
        color="darkorange", linewidth=1
    )
else:
    st.info("Recording is shorter than one 40 ms analysis frame.")

feature_axes[1].set_title("Zero-Crossing Rate (40 ms frames)")
feature_axes[1].set_ylabel("Rate")
feature_axes[1].set_ylim(
    0, max(0.01, max(zcr_values, default=0) * 1.1) #automatically adjusts the vertical axis according to values of file
)

feature_axes[2].set_title("Periodicity via Autocorrelation (70-700 Hz)")
feature_axes[2].set_ylabel("Score")
feature_axes[2].set_ylim(0, 1)

#fundamental frequency graph

feature_axes[3].plot(
    feature_times,
    f0_values,
    color="blue",
    marker=".",
    markersize=2
)

feature_axes[3].set_title("Estimated Fundamental Frequency (F0)")
feature_axes[3].set_ylabel("Frequency (Hz)")
feature_axes[3].set_ylim(min_frequency, max_frequency)
feature_axes[3].set_xlabel("Time (seconds)")
feature_axes[3].set_xlim(0, duration)

for feature_ax in feature_axes:
    feature_ax.grid(alpha=0.3)

fig_features.tight_layout()
st.pyplot(fig_features)
plt.close(fig_features)

st.caption(
    "These features do not affect silence (at least yet) "
    "detection or chunk boundaries. Blank periodicity values indicate "
    "frames skipped because their RMS was below the activity threshold. "
    "A high periodicity value doesnt identify a speaker or syllable. "
    "Missing F0 values indicate frames without a reliable frequency estimate."
)


#intervals of silence and their durations

st.subheader("Detected Silence")

#looping through all the detected silece intervals
for number, (a, b) in enumerate(   #number to each intervsl
    silence_intervals, start=1
):
    st.write(
        f"Silence {number}: "
        f"{a:.2f}s to {b:.2f}s "
        f"({b-a:.2f}s)" #total duration in 2 dec
    )

#splitting the audio into chunks based on detected silence
#(important) for manual speaker labeling

st.subheader("Audio Segmentation") #audio chunks

chunks = []
position = 0.0

#our system for every significant silence interval
#itll check whethr there is audio before the pause
#if yes it will add that section as a chunk
#moves the current position to the end of the pause

#significant silence will exclude the resulting chunks

for a, b in long_pauses:
    if a > position:
        chunks.append((position, a))
    position = b

if position < duration:
    chunks.append((position, duration))  #adding the audion segment
                               #if there is audio remaining after the last significant pause

#remove very short chunks
#not necessary

chunks = [
    (a, b)
    for a, b in chunks
    if b - a >= 0.1 #less than 0.1 secs
]

st.write("Number of chunks:", len(chunks))

#manual labeling of the speaker/student/marina or syllable for each chunk

st.subheader("Manual Voice Tagging")

st.write(
    "Listen to each chunk and identify "
    "the speaker and syllable manually."
)

#looping through each chunk and assigning it a number
for number, (a, b) in enumerate(
    chunks, start=1
):

    st.markdown(f"### Chunk {number}")

    st.write(
        f"Start: {a:.2f}s | End: {b:.2f}s"
    )

    start_sample = round(a * sr)  #converting the chunk time
    end_sample = round(b * sr)    #into sample positions

    chunk_audio = audio[
        start_sample:end_sample
    ]

    st.audio(make_wav(chunk_audio))
    #extracted sample into wav file --> displays an audio player

    #drop down menu

    st.selectbox(
        "Class",
        [
            "Non-usable audio",
            "Caregiver",
            "Participant",
            "Noise"
        ],
        index = None,
        placeholder = "Select a class",
        key=f"speaker_{number}_{a:.3f}_{b:.3f}"
    )

    #text input for the syllable or observations
    #we have yet to be able to save observations into a database
    st.text_input(
        "Syllable / Notes",
        key=f"syllable_{number}_{a:.3f}_{b:.3f}"
    )

st.caption(
    "This demo will detect silence and creates "
    "audio chunks. Speakers and syllable labels "
    "are entered manually."
)