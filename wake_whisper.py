import time
import whisper
import torch
import pyaudio
import numpy as np
from openwakeword.model import Model

# --- Configuration ---
WAKE_WORD = "alexa"
WHISPER_MODEL = "small.en"  # "tiny.en", "base.en", "small.en"
SENSITIVITY = 0.5 # A value between 0.0 and 1.0. Higher is more sensitive.
RECORD_TIMEOUT = 5 # Seconds to record the command after the wake word.
SILENCE_THRESHOLD = 1000 # Audio level below which is considered silence.
SILENCE_CHUNKS = 75 # Number of consecutive silent chunks to stop recording. (75 chunks * 160ms/chunk ~= 2 seconds of silence)

def main():
    """
    Main function to run the wake word detection and command transcription loop.
    """
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the Whisper model
    print(f"Loading Whisper model: '{WHISPER_MODEL}'...")
    whisper_model = whisper.load_model(WHISPER_MODEL, device=device)
    print("Whisper model loaded.")

    # Initialize openWakeWord
    print("Downloading and initializing openWakeWord model...")
    oww_model_name = "alexa_v0.1" # The specific model for "Alexa"
    oww = Model(wakeword_models=[f"/home/kasi/anaconda3/envs/gemini/lib/python3.10/site-packages/openwakeword/resources/models/alexa_v0.1.tflite"])
    print("openWakeWord model initialized.")

    # Setup PyAudio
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

    print(f"\nListening for wake word '{WAKE_WORD}'...")

    try:
        while True:
            # Read a chunk of audio from the stream
            audio_chunk = stream.read(chunk_samples)
            
            # Convert buffer to numpy array
            audio_array = np.frombuffer(audio_chunk, dtype=np.int16)

            # Feed to openWakeWord
            prediction = oww.predict(audio_array)
            
            # Check if the wake word score is above the sensitivity threshold
            if prediction[oww_model_name] > SENSITIVITY:
                print(f"Wake word '{WAKE_WORD}' detected!")
                oww.reset() # Reset the model state

                # --- Start Recording Command ---
                print("Listening for your command...")
                
                recorded_frames = []
                silent_chunks_count = 0
                start_time = time.time()

                while True:
                    # Check for recording timeout
                    if time.time() - start_time > RECORD_TIMEOUT:
                        print("Recording timed out.")
                        break

                    # Read audio for the command
                    command_audio_chunk = stream.read(chunk_samples)
                    recorded_frames.append(command_audio_chunk)

                    # Simple silence detection
                    audio_level = np.frombuffer(command_audio_chunk, dtype=np.int16).max()
                    if audio_level < SILENCE_THRESHOLD:
                        silent_chunks_count += 1
                    else:
                        silent_chunks_count = 0
                    
                    if silent_chunks_count > SILENCE_CHUNKS:
                        print("Silence detected, processing command.")
                        break
                
                # --- Transcribe Command with Whisper ---
                # Combine all recorded frames
                audio_data_np = np.frombuffer(b''.join(recorded_frames), dtype=np.int16)
                
                # Convert to the format Whisper expects (float32)
                audio_float32 = audio_data_np.astype(np.float32) / 32768.0

                if audio_float32.size > 0:
                    result = whisper_model.transcribe(audio_float32, fp16=torch.cuda.is_available())
                    command_text = result['text'].strip()

                    if command_text:
                        print(f"Alexa heard: {command_text}")
                        # --- YOUR ACTION LOGIC GOES HERE ---
                        # process_command(command_text)
                    else:
                        print("Did not catch a command.")
                else:
                    print("No audio recorded for the command.")

                print(f"\nListening for wake word '{WAKE_WORD}'...")

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        if stream.is_active():
            stream.stop_stream()
            stream.close()
        pa.terminate()

if __name__ == "__main__":
    main()