import soundcard as sc
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
import numpy as np

# Find microphone
mics = sc.all_microphones()

print(mics)

# Use Microphone Array
mic = mics[0]

print("Speak now...")

# Record 5 seconds
audio = mic.record(
    samplerate=44100,
    numframes=44100 * 5
)

# Convert audio format
audio_int16 = np.int16(audio * 32767)

# Save audio
write("voice.wav", 44100, audio_int16)

print("Transcribing...")

# Load Whisper model
model = WhisperModel("tiny")

# Speech to text
segments, info = model.transcribe("voice.wav")

print("\nYou said:")

for segment in segments:
    print(segment.text)