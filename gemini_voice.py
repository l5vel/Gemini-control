import time
import whisper
import torch
import pyaudio
import numpy as np
from openwakeword.model import Model
import asyncio
import os
import google.generativeai as genai

# --- Configuration ---

# Wake Word & Audio Configuration
WAKE_WORD = "dart"
WHISPER_MODEL = "small.en"  # Models: "tiny.en", "base.en", "small.en", "medium.en"
SENSITIVITY = 0.5           # A value between 0.0 and 1.0. Higher is more sensitive.
RECORD_TIMEOUT = 10         # Max seconds to record a command after the wake word.
SILENCE_THRESHOLD = 1000    # Audio level below which is considered silence.
# Number of consecutive silent chunks to stop recording.
# A chunk is 80ms (1280 samples / 16000 Hz). 25 chunks is ~2 seconds of silence.
SILENCE_CHUNKS = 25

# Gemini AI Configuration
# It is a security best practice to set your API key as an environment variable.
# The SDK will automatically find it if you name it 'GEMINI_API_KEY'.
#
# To set it in your terminal (for the current session):
# macOS/Linux: export GEMINI_API_KEY='YOUR_API_KEY'
# Windows:     set GEMINI_API_KEY=YOUR_API_KEY
SYSTEM_INSTRUCTION = "You are an LLM that converts user tasks into structured robot commands. The user input describes a high-level task for a single-arm mobile manipulation robot. Break down the task into an ordered sequence of subtasks and return them as a single string in strict JSON format. The tasks should be exhaustive .The output must always be a string in the form: '{\"steps\": [ {\"navigation\": \"<location>\", \"manipulation\": \"<verb,object,place or action>\"}, ... ]}'. Rules: Each element in 'steps' is a dictionary. 'navigation' refers to the location/object where the robot should move. 'manipulation' must always be in the form 'verb,object,place'. If no object/place applies, use 'verb,location'. Allowed verbs: [open, close, pick, place]. Example: user_input: 'Get the doordash order from the door and put it in the fridge' -> output: '{\"steps\": [ {\"navigation\": \"front door\", \"manipulation\": \"open,front door\"}, {\"navigation\": \"front door\", \"manipulation\": \"pick,doordash bag,ground\"}, {\"navigation\": \"counter top\", \"manipulation\": \"place,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"open,refrigerator\"}, {\"navigation\": \"counter top\", \"manipulation\": \"pick,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"place,doordash bag,refrigerator\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"close,refrigerator\"} ]}'"


async def process_command_with_gemini(chat_session, command_text):
    """
    Sends the transcribed command to the Gemini model asynchronously and prints the response.
    """
    print(f"Sending to Gemini: '{command_text}'")
    try:
        # The Google GenAI SDK is used for building applications with the Gemini API.
        response = await chat_session.send_message_async(command_text)
        print(f"\n🤖 Gemini Response:\n{response.text}\n")
    except Exception as e:
        print(f"An error occurred while communicating with Gemini: {e}")


async def main():
    """
    Main asynchronous function to run the wake word detection, command transcription,
    and AI processing loop.
    """
    # --- 1. Initialization ---

    # Check for CUDA availability for GPU acceleration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the Whisper model for speech-to-text
    print(f"Loading Whisper model: '{WHISPER_MODEL}'...")
    whisper_model = whisper.load_model(WHISPER_MODEL, device=device)
    print("Whisper model loaded.")

    # Initialize openWakeWord for wake word detection
    print("Initializing openWakeWord model...")
    oww = Model(wakeword_models=[f"models/dart.tflite"])
    oww_model_key = "dart"
    print("openWakeWord model initialized.")

    # Configure and initialize the Gemini model
    print("Configuring Gemini...")
    try:
        api_key = 'AIzaSyDMpFc4hm1g1HjlPVz4CHnr4G9gDtnZ2_c'
        if not api_key:
            print("🛑 Error: 'GEMINI_API_KEY' environment variable not found.")
            return
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name='gemini-2.5-flash',
            system_instruction=SYSTEM_INSTRUCTION
        )
        chat = model.start_chat(history=[])
        print("Gemini configured and chat session started.")
    except Exception as e:
        print(f"🛑 Error configuring Gemini: {e}")
        return

    # Setup PyAudio for microphone input
    pa = pyaudio.PyAudio()
    sample_rate = 16000
    chunk_samples = 1280  # 80ms of audio at 16kHz

    stream = pa.open(
        rate=sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=chunk_samples
    )

    print(f"\n✅ Ready! Listening for wake word '{WAKE_WORD}'...")

    # --- 2. Main Asynchronous Loop ---
    try:
        while True:
            # Run the blocking stream.read in a separate thread
            audio_chunk = await asyncio.to_thread(stream.read, chunk_samples)
            audio_array = np.frombuffer(audio_chunk, dtype=np.int16)

            # Feed audio to openWakeWord
            prediction = oww.predict(audio_array)
            #print(prediction)

            # Check if the wake word score is above the sensitivity threshold
            if prediction[oww_model_key] > SENSITIVITY:
                print(f"Wake word '{WAKE_WORD}' detected!")
                oww.reset()

                # --- Start Recording Command ---
                print("Listening for your command...")
                recorded_frames = []
                silent_chunks_count = 0
                start_time = time.time()

                while True:
                    if time.time() - start_time > RECORD_TIMEOUT:
                        print("Recording timed out.")
                        break

                    # Run the blocking stream.read in a separate thread
                    command_audio_chunk = await asyncio.to_thread(stream.read, chunk_samples)
                    recorded_frames.append(command_audio_chunk)

                    audio_level = np.frombuffer(command_audio_chunk, dtype=np.int16).max()
                    if audio_level < SILENCE_THRESHOLD:
                        silent_chunks_count += 1
                    else:
                        silent_chunks_count = 0

                    if silent_chunks_count > SILENCE_CHUNKS:
                        print("Silence detected, processing command.")
                        break

                # --- Transcribe and Process ---
                audio_data_np = np.frombuffer(b''.join(recorded_frames), dtype=np.int16)
                audio_float32 = audio_data_np.astype(np.float32) / 32768.0

                if audio_float32.size > 0:
                    result = whisper_model.transcribe(audio_float32, fp16=torch.cuda.is_available())
                    command_text = result['text'].strip()

                    if command_text:
                        print(f"Dart heard: {command_text}")
                        # Await the async function directly, no need for asyncio.run()
                        await process_command_with_gemini(chat, command_text)
                    else:
                        print("Did not catch a command.")
                else:
                    print("No audio recorded for the command.")

                print(f"\nListening for wake word '{WAKE_WORD}'...")

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        # --- 3. Cleanup ---
        if 'stream' in locals() and stream.is_active():
            stream.stop_stream()
            stream.close()
        if 'pa' in locals():
            pa.terminate()
        print("Cleanup complete. Exiting.")


if __name__ == "__main__":
    try:
        # Start the single, persistent event loop
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Program interrupted by user.")
