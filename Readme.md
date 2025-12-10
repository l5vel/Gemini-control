# Gemini S-bot Control
**Gemini Control** is a Python-based robotic control system that integrates **Google's Gemini AI** for semantic reasoning and **OpenAI's Whisper** for speech-to-text transcription. This project allows users to control a robotic gripper or arm using natural voice commands.

## 🚀 Features

*   **Voice Activation:** Uses a wake word detection system (likely via Whisper or a lightweight model) to initiate listening.
*   **Speech-to-Text:** Utilizes OpenAI's **Whisper** model for accurate transcription of voice commands.
*   **AI Reasoning:** Powered by **Google Gemini API** to interpret natural language commands (e.g., "Pick up the red ball") and translate them into actionable robotic tasks.
*   **Robotic Control:** Dedicated modules for controlling gripper hardware.
*   **Voice Feedback:** Includes a text-to-speech (TTS) module to provide audio feedback to the user.
*   **Asynchronous Processing:** efficient handling of API requests and hardware control loops.

## 📂 File Structure

*   **`voice_robot_control.py`**: The main entry point of the application. It orchestrates the flow: Wake Word → Whisper STT → Gemini Processing → Robot Action.
*   **`gemini_api.py`**: Handles authentication and communication with the Google Gemini API.
*   **`gemini_async.py`**: Asynchronous implementation of the Gemini API interactions for improved performance.
*   **`gemini_gripper.py`**: Contains the low-level logic to control the robotic gripper hardware (likely via Serial/UART).
*   **`wake_whisper.py`**: Manages the microphone input and "wake word" detection loop.
*   **`gemini_voice.py`**: Handles Text-to-Speech (TTS) generation for the robot's voice responses.
*   **`whisper_trial.py`**: A test script to verify that OpenAI Whisper is installed and working correctly on your machine.
*   **`models/`**: Directory for storing local models (e.g., Whisper weights) or configuration files.

## 🛠️ Prerequisites

*   **Python 3.8+**
*   **Microphone** (for voice input)
*   **Robotic Hardware** (e.g., a serial-controlled gripper, Arduino, or similar)
*   **API Keys:**
    *   Google Gemini API Key

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/l5vel/Gemini-control.git
    cd Gemini-control
    ```

2.  **Install dependencies:**
    *(Note: A `requirements.txt` was not found, but based on the imports, you will likely need the following)*
    ```bash
    pip install google-generativeai openai-whisper pyaudio speechrecognition pyttsx3 pyserial numpy
    ```
3.  **Install FFmpeg:**
    Whisper requires FFmpeg to be installed on your system.
    *   **Ubuntu/Debian:** `sudo apt update && sudo apt install ffmpeg`

## 🔑 Configuration

1.  **Gemini API Key:**
    You need to set up your Google Gemini API key.
    *   Open `gemini_api.py` (or look for a `.env` file if one exists).
    *   Replace the placeholder key with your actual API key from [Google AI Studio](https://aistudio.google.com/).
    *   *Recommendation: Use environment variables for security.*


## ⚡ Usage

1.  **Test Microphone & Whisper:**
    Run the trial script to ensure your audio setup is working.
    ```bash
    python whisper_trial.py
    ```
### For Demos, to take the input from user and execute it at the s-bot:
1.  **Start the Controller:**
    Run the main control script to start the voice assistant.
    ```bash
    python voice_robot_control.py
    ```
 ##   **When ready, use wakeword "Dart" enabling Whisper to listen to the command. Give the command and Gemini will convert it to s-bot executable commands and send it to voice_manipulation.py running on the bot.**
