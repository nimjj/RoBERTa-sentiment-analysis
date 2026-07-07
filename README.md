# Live Speech-to-Text & RoBERTa Sentiment Analysis Pipeline

A concurrent, multi-threaded Python CLI application that captures live microphone audio, transcribes the speech in real-time using a local Whisper engine, and instantly performs sentiment classification using CardiffNLP's fine-tuned RoBERTa model.

---

## 🧠 Architectural Overview

This system utilizes a decoupled, non-blocking multi-threaded architecture to ensure real-time performance and prevent CPU/memory bottlenecks:

```
[Audio Input] ---> [RealtimeSTT (Whisper)] ---> [Thread-Safe Queue] ---> [RoBERTa Engine] ---> [Console Report]
```

* **Thread 1 (Whisper Engine - `main.py`):** Runs the speech-to-text recording loop. It opens a continuous microphone audio stream using the `RealtimeSTT` orchestration layer. Voice Activity Detection (VAD) handles silent pauses, and `faster-whisper` transcribes completed phrases. The moment a text chunk is finalized, it is pushed straight into a thread-safe `queue.Queue`.
* **Thread 2 (RoBERTa Engine - `sentiment_analyzer.py`):** Concurrently monitors the shared `Queue` in the background. It instantly pulls any incoming phrase and routes it through the `cardiffnlp/twitter-roberta-base-sentiment-latest` sentiment classification pipeline.
* **Orchestration & Synchronization (`main.py`):** Coordinates both threads. It intercept keyboard interrupts (`Ctrl+C`) to signal termination events, safely stopping the threads and releasing microphone stream handles without locking memory resources.

---

## 💾 Local Model Caching & Hardware Optimization

The pipeline is optimized for offline-first local execution:
* **Whisper Backend:** Runs on CPU using **INT8 quantization** via `faster-whisper` for low-memory CPU execution (~145 MB memory footprint).
* **RoBERTa Backend:** Uses PyTorch, automatically mapping model evaluation to a GPU if CUDA is available, otherwise falling back cleanly to CPU processing.
* **Offline Caching:** On first boot, model weights are downloaded from the Hugging Face Hub. On subsequent launches, they load directly from your local hardware cache, enabling full offline functionality.
  * Whisper Cache: `%USERPROFILE%\.cache\huggingface\hub`
  * RoBERTa Cache: `%USERPROFILE%\.cache\huggingface\hub`

---

## 🚀 Environment Setup & Installation

Due to compilation requirements on Windows for packages like `PyAudio` and `webrtcvad`, this project utilizes the **`uv`** package manager to pin **Python 3.11**, which allows downloading fully pre-compiled binaries from PyPI and bypasses local C++ build tool dependencies.

### 1. Install UV Package Manager
Install `uv` globally on your machine:
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Initialize the Virtual Environment
Navigate to the project root and create the isolated Python 3.11 virtual environment:
```powershell
# 1. Create a Python 3.11 isolated virtual environment
uv venv --python 3.11
```

### 3. Install Dependencies
Run the package installation using pre-compiled wheels:
```powershell
uv pip install torch transformers "RealtimeSTT[faster-whisper]" sounddevice
```

---

## 💻 Running the Application

Always run the commands using `uv run` to ensure they run inside the pinned `.venv` virtual environment:

### 1. Simulated Demo Mode (Verification)
Verify the concurrent pipeline without needing microphone input. This mode simulates transcription outputs at realistic intervals and feeds them into the queue:
```powershell
uv run python -u main.py --demo
```
**Expected Output:**
```
======================================================================
         LIVE SPEECH TRANSCRIPTION & SENTIMENT ANALYZER              
======================================================================
[RoBERTa Engine] Loading sentiment model 'cardiffnlp/twitter-roberta-base-sentiment-latest'...
[RoBERTa Engine] System Ready! Monitoring queue for incoming phrases...

[Whisper Engine] Initializing recorder... Please wait.
[Whisper Engine] Initializing in DEMO mode (simulating speech)...
[System] Both engines started. Speak into your microphone or wait for demo data.
Press Ctrl+C to terminate cleanly.

Hello, yes, I need support immediately.
[LIVE TEXT]: "Hello, yes, I need support immediately." -> [SENTIMENT SCORE]: NEUTRAL (0.61)

My mobile banking app just crashed for the fourth time today.
[LIVE TEXT]: "My mobile banking app just crashed for the fourth time today." -> [SENTIMENT SCORE]: NEGATIVE (0.93)
```

### 2. Live Microphone Mode
Run the speech transcriber using live microphone capture:
```powershell
uv run python -u main.py --mic
```
*Speak into your microphone. Once you pause, the local Whisper backend transcribes your voice, prints the transcription, and routes it to the RoBERTa engine to report the sentiment score instantly.*

### 3. Terminating the Application
Press **`Ctrl+C`** in the terminal. The engines catch the interrupt and shut down concurrently:
```
[System] Keyboard interrupt detected. Shutting down...
[System] Shutdown complete. Goodbye!
```