import tkinter as tk
from tkinter import scrolledtext, ttk
import threading
import queue
import json
import os
import time

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
from vosk import Model, KaldiRecognizer
import pyaudio
import piper

# ============================================
# 1. GLOBAL VARIABLES
# ============================================
speech_queue = queue.Queue()

current_voice_path = "piper/hi_IN-rohan-medium.onnx"
voice_speed = 1.0   # normal speed (1.0)

# ============================================
# 2. PIPER VOICE ENGINE (THREAD SAFE)
# ============================================
def speaker_worker():
    global current_voice_path, voice_speed

    # Load default voice
    voice = piper.PiperVoice(current_voice_path)

    while True:
        item = speech_queue.get()
        if item is None:
            break

        text, voice_path, speed = item

        # If voice changed → reload
        if voice_path != current_voice_path:
            current_voice_path = voice_path
            voice = piper.PiperVoice(current_voice_path)

        try:
            voice.speak(text, length_scale=1/speed)  # speed control
        except Exception as e:
            print("Voice error:", e)

        speech_queue.task_done()


threading.Thread(target=speaker_worker, daemon=True).start()

def speak(text):
    speech_queue.put((text, current_voice_path, voice_speed))


# ============================================
# 3. LOAD LOCAL LLM
# ============================================
def load_llm():
    global llm
    llm = Llama(
        model_path="Llama-3.2-3B-Instruct-Q4_0.gguf",
        n_ctx=2048,
        n_threads=6,
        verbose=False
    )
    chat_window.insert(tk.END, "✔ कृष्ण मॉडल तैयार है!\n")

threading.Thread(target=load_llm, daemon=True).start()


# ============================================
# 4. LOAD TEXT + EMBEDDINGS
# ============================================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

with open("Bhagavad Gita.txt", "r", encoding="utf-8", errors="ignore") as f:
    full_text = f.read()

chunks = [p.strip() for p in full_text.split("\n\n") if p.strip()]
embeddings = embed_model.encode(chunks)


# ============================================
# 5. MAIN ANSWER GENERATION
# ============================================
def generate_answer(question):
    context_ids = cosine_similarity(
        embed_model.encode([question]), embeddings
    ).flatten().argsort()[-3:][::-1]

    context = "\n\n".join(chunks[i] for i in context_ids)

    prompt = f"""
आप श्रीकृष्ण हैं। केवल हिंदी में शांत और दिव्य तरीके से उत्तर दें।

संदर्भ:
{context}

प्रश्न: {question}

श्रीकृष्ण का उत्तर:
"""

    try:
        out = llm(prompt, max_tokens=250, temperature=0.6)
        return out["choices"][0]["text"].strip()
    except:
        return "हे अर्जुन, धैर्य रखो।"


# ============================================
# 6. SPEECH-TO-TEXT (VOSK)
# ============================================
vosk_model = Model("models/vosk-model-small-hi-0.22")
recognizer = KaldiRecognizer(vosk_model, 16000)
audio = pyaudio.PyAudio()


def voice_input():
    chat_window.insert(tk.END, "🎙 Listening...\n")
    stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000,
                        input=True, frames_per_buffer=4096)

    while True:
        data = stream.read(4096, exception_on_overflow=False)
        if recognizer.AcceptWaveform(data):
            text = json.loads(recognizer.Result()).get("text", "")
            if text:
                entry.delete(0, tk.END)
                entry.insert(0, text.capitalize())
                stream.stop_stream(); stream.close()
                ai_process()
                break


# ============================================
# 7. GUI FUNCTIONS
# ============================================
def ai_process():
    q = entry.get().strip()
    if not q:
        return

    entry.delete(0, tk.END)
    chat_window.insert(tk.END, f"👤 You: {q}\n\n")

    def worker():
        ans = generate_answer(q)
        chat_window.insert(tk.END, f"🤖 कृष्ण: {ans}\n\n")
        speak(ans)

    threading.Thread(target=worker, daemon=True).start()


def change_voice(event=None):
    global current_voice_path

    selected = voice_dropdown.get()
    if selected == "Rohan (Male)":
        current_voice_path = "piper/hi_IN-rohan-medium.onnx"
    else:
        current_voice_path = "piper/hi_IN-priyamvada-medium.onnx"

    chat_window.insert(tk.END, f"🎤 Voice changed to: {selected}\n")


def change_speed(event=None):
    global voice_speed
    voice_speed = float(speed_slider.get())
    chat_window.insert(tk.END, f"⚡ Speed: {voice_speed}\n")


# ============================================
# 8. GUI LAYOUT
# ============================================
root = tk.Tk()
root.title("Bhagavad Gita AI – पिपर आवाज़")
root.geometry("900x750")
root.configure(bg="#0b1a0b")

tk.Label(root, text="श्रीमद्भगवद्गीता – AI सहायक",
         font=("Arial", 26, "bold"), fg="gold", bg="#0b1a0b").pack(pady=10)

chat_window = scrolledtext.ScrolledText(root, bg="#001a00", fg="#00ff9d",
                                        font=("Segoe UI", 13), wrap=tk.WORD)
chat_window.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

entry = tk.Entry(root, font=("Arial", 16), bg="#003300", fg="white")
entry.pack(padx=20, pady=10, fill=tk.X)


# --- Voice Selector ---
voice_frame = tk.Frame(root, bg="#0b1a0b")
voice_frame.pack()

tk.Label(voice_frame, text="Voice:", fg="white", bg="#0b1a0b").pack(side=tk.LEFT)
voice_dropdown = ttk.Combobox(voice_frame,
                              values=["Rohan (Male)", "Priyamvada (Female)"])
voice_dropdown.current(0)
voice_dropdown.pack(side=tk.LEFT)
voice_dropdown.bind("<<ComboboxSelected>>", change_voice)

# --- Speed Slider ---
tk.Label(voice_frame, text="   Speed:", fg="white", bg="#0b1a0b").pack(side=tk.LEFT)
speed_slider = tk.Scale(voice_frame, from_=0.5, to=2.0, resolution=0.1,
                        orient=tk.HORIZONTAL, bg="#0b1a0b", fg="white",
                        command=change_speed)
speed_slider.set(1.0)
speed_slider.pack(side=tk.LEFT)

# --- Buttons ---
btn_frame = tk.Frame(root, bg="#0b1a0b")
btn_frame.pack(pady=5)

tk.Button(btn_frame, text="Ask", font=("Arial", 16),
          command=ai_process, bg="#006400", fg="gold").pack(side=tk.LEFT, padx=10)

tk.Button(btn_frame, text="🎙 Speak", font=("Arial", 16),
          bg="#8b0000", fg="white",
          command=lambda: threading.Thread(target=voice_input, daemon=True).start()).pack(side=tk.LEFT)


entry.bind("<Return>", lambda e: ai_process())

root.mainloop()
