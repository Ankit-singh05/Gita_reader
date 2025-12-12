# fixed_temp_test.py  --  FIXED TEMP FILE + PLAYBACK
import tempfile
import os
from piper.voice import PiperVoice
import sounddevice as sd
import soundfile as sf

print("Loading Rohan voice...")
voice = PiperVoice.load("piper/hi_IN-rohan-medium.onnx")
print("Voice loaded! Speaking in 3 seconds...")

text = "Jai Shri Krishna. This is Rohan speaking. The voice is working perfectly now."

# Create and CLOSE the temp file BEFORE writing
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
    temp_filename = temp_wav.name
temp_wav.close()  # ← KEY FIX: Close before synthesizing

try:
    # Synthesize to WAV file
    with open(temp_filename, 'wb') as wav_file:
        voice.synthesize(text, wav_file)

    # Now read and play
    data, fs = sf.read(temp_filename, dtype='float32')
    print(f"Audio loaded: shape {data.shape}, sample rate {fs}")
    sd.play(data, fs)
    sd.wait()

    print("SUCCESS! You heard Rohan speak the sentence.")
except Exception as e:
    print(f"ERROR: {e}")

# Clean up
os.unlink(temp_filename)