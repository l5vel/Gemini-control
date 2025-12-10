import time
import whisper
import torch
import pyaudio
import numpy as np
from openwakeword.model import Model
import asyncio
import os
import google.generativeai as genai
import socket
import json
import re

# --- Configuration ---
WAKE_WORD = "dart"
WHISPER_MODEL = "small.en"
SENSITIVITY = 0.5
RECORD_TIMEOUT = 15
SILENCE_THRESHOLD = 1000
SILENCE_CHUNKS = 25

# Robot connection
ROBOT_IP = "192.168.0.225" #"172.16.0.24"
ROBOT_PORT = 8888

SYSTEM_INSTRUCTION = """You are an LLM that converts user tasks into structured robot commands. The user input describes a high-level task for a single-arm mobile manipulation robot. Break down the task into an ordered sequence of subtasks and return them as a single string in strict JSON format. The tasks should be exhaustive. The output must always be a string in the form: '{"steps": [ {"navigation": "<location>", "manipulation": "<verb,object,place or action>"}, ... ]}'.

Rules: 
1. Each element in 'steps' is a dictionary. 
2. 'navigation' refers to the location/object where the robot should move. 
3. 'manipulation' must always be in the form 'verb,object,place'. If no object/place applies, use 'verb,location'. 
4. Allowed verbs: [open, close, pick, place]. 
5. The available navigable locations are: ["refrigerator", "user", "door", "grocery bag pickup ground", "table", "tray"]. 
6. If the given task can be fully executed using only these locations, return the response as specified. Otherwise, return an empty string "".

Example: 
user_input: 'Get the grocery bag from pickup and put it on the table' 
-> output: '{"steps": [ {"navigation": "grocery bag pickup ground", "manipulation": "pick,grocery bag, ground"}, {"navigation": "table", "manipulation": "place,grocery bag,table"} ]}'"""

def extract_json_from_response(response_text: str) -> str:
    """Extract JSON from Gemini response, handling markdown formatting"""
    # Remove markdown code blocks if present
    if "```json" in response_text:
        json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
    
    # If no markdown, look for JSON object
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        return json_match.group(0).strip()
    
    return response_text.strip()

async def send_command_to_robot(command_json: str) -> bool:
    """Send JSON command to robot PC and wait for completion"""
    try:
        print(f"📡 Sending command to robot at {ROBOT_IP}:{ROBOT_PORT}")
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(300)  # 5 minute timeout for complex tasks
            s.connect((ROBOT_IP, ROBOT_PORT))
            s.sendall(command_json.encode('utf-8'))
            
            # Wait for robot response
            response = s.recv(1024).decode('utf-8')
            print(f"🤖 Robot response: {response}")
            
            return response == "SUCCESS"
            
    except Exception as e:
        print(f"❌ Failed to send command to robot: {e}")
        return False

async def process_command_with_gemini(chat_session, command_text):
    """Process command with Gemini and send to robot"""
    print(f"Sending to Gemini: '{command_text}'")
    try:
        response = await chat_session.send_message_async(command_text)
        json_text = extract_json_from_response(response.text)
        print(f"📋 Extracted JSON: {json_text}")
    
        # Validate JSON response
        try:
            parsed_response = json.loads(json_text)
            if 'steps' in parsed_response:
                print(f"✅ Valid JSON with {len(parsed_response['steps'])} steps")
                
                # Send to robot
                success = await send_command_to_robot(json_text)
                if success:
                    print("✅ Task completed successfully!")
                    print("🎤 Ready for next command...")
                else:
                    print("❌ Task failed on robot")
            else:
                print("❌ Invalid JSON format - missing 'steps' key")
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON response: {e}")
            print(f"Raw response: {json_text}")
            
    except Exception as e:
        print(f"An error occurred while communicating with Gemini: {e}")

async def main():
    """Main function for host PC voice processing"""
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load Whisper model
    print(f"Loading Whisper model: '{WHISPER_MODEL}'...")
    whisper_model = whisper.load_model(WHISPER_MODEL, device=device)
    print("Whisper model loaded.")

    # Initialize OpenWakeWord
    print("Initializing openWakeWord model...")
    oww = Model(wakeword_models=[f"models/dart.tflite"])
    oww_model_key = "dart"
    print("openWakeWord model initialized.")

    # Configure Gemini
    print("Configuring Gemini...")
    try:
        api_key = 'AIzaSyDMpFc4hm1g1HjlPVz4CHnr4G9gDtnZ2_c'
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

    # Setup PyAudio
    pa = pyaudio.PyAudio()
    sample_rate = 16000
    chunk_samples = 1280

    stream = pa.open(
        rate=sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=chunk_samples
    )

    print(f"\n✅ Ready! Listening for wake word '{WAKE_WORD}'...")
    print(f"🔗 Robot connection: {ROBOT_IP}:{ROBOT_PORT}")

    # Main loop
    try:
        while True:
            audio_chunk = await asyncio.to_thread(stream.read, chunk_samples)
            audio_array = np.frombuffer(audio_chunk, dtype=np.int16)

            prediction = oww.predict(audio_array)

            if prediction[oww_model_key] > SENSITIVITY:
                print(f"Wake word '{WAKE_WORD}' detected!")
                oww.reset()

                # Record command
                print("Listening for your command...")
                recorded_frames = []
                silent_chunks_count = 0
                start_time = time.time()

                while True:
                    if time.time() - start_time > RECORD_TIMEOUT:
                        print("Recording timed out.")
                        break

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

                # Transcribe and process
                if recorded_frames:
                    audio_data_np = np.frombuffer(b''.join(recorded_frames), dtype=np.int16)
                    audio_float32 = audio_data_np.astype(np.float32) / 32768.0

                    if audio_float32.size > 0:
                        result = whisper_model.transcribe(audio_float32, fp16=torch.cuda.is_available())
                        command_text = result['text'].strip()

                        if command_text:
                            print(f"Host heard: {command_text}")
                            await process_command_with_gemini(chat, command_text)
                        else:
                            print("Did not catch a command.")

                print(f"\nListening for wake word '{WAKE_WORD}'...")

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if 'stream' in locals() and stream.is_active():
            stream.stop_stream()
            stream.close()
        if 'pa' in locals():
            pa.terminate()
        print("Cleanup complete. Exiting.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Program interrupted by user.")