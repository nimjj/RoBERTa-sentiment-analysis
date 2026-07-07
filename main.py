import argparse
import sys
import time

from sentiment_analyzer import SentimentAnalyzer

class MockAudioToTextRecorder:
    """
    Inline mock recorder used to simulate Whisper speech transcription
    when running the script in --demo mode.
    """
    def __init__(self, *args, **kwargs):
        import queue
        import threading
        print("[Whisper Engine] Initializing in DEMO mode (simulating speech)...")
        self.queue = queue.Queue()
        self.mock_transcripts = [
            "Hello, yes, I need support immediately.",
            "My mobile banking app just crashed for the fourth time today.",
            "I was trying to pay my electricity bill which is due in an hour.",
            "I don't know if my payment went through, and I'm very stressed.",
            "Okay, checking the servers now sounds good, thank you.",
            "I appreciate your quick help, it seems to be working now."
        ]
        self.thread = threading.Thread(target=self._generator, daemon=True)
        self.thread.start()

    def _generator(self):
        for phrase in self.mock_transcripts:
            time.sleep(3.5)
            self.queue.put(phrase)

    def text(self):
        import queue
        try:
            return self.queue.get(timeout=1.0)
        except queue.Empty:
            return ""

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description="Real-time Speech Transcription with RoBERTa Sentiment Hook")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in demo mode simulating Whisper live transcription"
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Force microphone capture mode"
    )
    args = parser.parse_args()

    print("======================================================================")
    print("         LIVE SPEECH TRANSCRIPTION & SENTIMENT ANALYZER              ")
    print("======================================================================")

    # Initialize modular sentiment analysis background thread
    analyzer = SentimentAnalyzer()
    analyzer.start()

    print("\n[Whisper Engine] Initializing recorder... Please wait.")
    
    # Initialize the recorder wrapper (original parameters preserved for mic mode)
    if args.demo:
        recorder = MockAudioToTextRecorder()
    else:
        from RealtimeSTT import AudioToTextRecorder
        recorder = AudioToTextRecorder(
            model="base",             # Sweet spot for your AMD CPU
            device="cpu",             # Forces CPU usage on your AMD machine
            compute_type="int8"       # Low-memory quantized compression
        )
    
    print("[System] Both engines started. Speak into your microphone or wait for demo data.")
    print("Press Ctrl+C to terminate cleanly.\n")
    
    try:
        while True:
            text = recorder.text()
            if text:
                # Original printing step from repository
                print(text, flush=True)
                
                # Modular integration: hook to route transcription chunk straight to RoBERTa queue
                analyzer.analyze(text)
            else:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n[System] Keyboard interrupt detected. Shutting down...")
    finally:
        analyzer.stop()
        if hasattr(recorder, "close"):
            recorder.close()
        print("[System] Shutdown complete. Goodbye!")

if __name__ == '__main__':
    main()