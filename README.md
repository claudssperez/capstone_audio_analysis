# Voice Tagging Capstone Demo

## Running the demo

Install Python 3.10+ then in this folder run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser should open to the app. If you don't upload a WAV file, the app uses a **synthetic tone sample**, not human vowel audio. Upload a consented WAV recording for a real-data demonstration.

## Recommended live walkthrough (5 minutes)

1. Open the app and explain the recording context.
2. Play the audio and show waveform activity as the RMS plot.
3. Point out the automatic threshold, sound intervals, and silence.
4. Adjust the window size and the gap-merging slider. Explain that a long gap can merge syllables.
5. In the editable table, mark a speaker as Student or Caregiver manually and type one syllable label (e.g. `a`).
6. Export the annotated segments to CSV.

## Scope and honest limitations

Current prototype detects acoustic activity using RMS energy; it **does not** automatically recognize syllables or speakers. The manual labels are annotations, not AI predictions. Background noise and overlapping speakers affect segmentation. Do not present the sample synthetic tones as a child's recordings.

## Suggested next iterations

- Add a waveform with draggable segment boundaries.
- Validate segmentation on real consented recordings and report precision/recall against human-annotated timestamps.
- Build a reliable caregiver-versus-student speaker assignment stage.
- Collect manually labeled vowel/syllable examples, with permissions and privacy safeguards.
- Compare syllable identification approaches and evaluate across speakers and recording conditions.
