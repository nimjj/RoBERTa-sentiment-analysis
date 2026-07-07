import queue
import sys
import threading
import torch
from transformers import pipeline

class SentimentAnalyzer:
    """
    Houses the CardiffNLP RoBERTa sentiment analysis pipeline.
    Runs concurrently in a background thread and processes transcription chunks from a thread-safe Queue.
    """
    def __init__(self):
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None
        
        # Load the CardiffNLP model
        print("[RoBERTa Engine] Loading sentiment model 'cardiffnlp/twitter-roberta-base-sentiment-latest'...")
        device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline(
            task="sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=device,
            truncation=True
        )
        
        # Standardize sentiment label outputs
        self.label_mapping = {
            "negative": "NEGATIVE",
            "neutral": "NEUTRAL",
            "positive": "POSITIVE",
            "label_0": "NEGATIVE",
            "label_1": "NEUTRAL",
            "label_2": "POSITIVE"
        }
        
    def start(self):
        """
        Launches the concurrent background worker thread.
        """
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._worker, name="Sentiment-Worker", daemon=True)
        self.thread.start()
        print("[RoBERTa Engine] System Ready! Monitoring queue for incoming phrases...")

    def analyze(self, text: str):
        """
        Queues a new transcribed phrase for non-blocking sentiment evaluation.
        """
        if text and text.strip():
            self.queue.put(text.strip())

    def _worker(self):
        """
        Target loop for the background thread. Continuously monitors the queue,
        evaluates text phrases, and prints results live in the requested format.
        """
        while not self.stop_event.is_set():
            try:
                # Poll the queue with a timeout to allow checking the stop_event
                phrase = self.queue.get(timeout=0.5)
                
                results = self.classifier(phrase)
                if results:
                    result = results[0]
                    raw_label = result['label']
                    score = result['score']
                    
                    formatted_label = self.label_mapping.get(raw_label.lower(), raw_label.upper())
                    
                    # Output formatting:
                    # [LIVE TEXT]: "What I am speaking right now..." -> [SENTIMENT SCORE]: NEGATIVE (0.89)
                    print(f'\n[LIVE TEXT]: "{phrase}" -> [SENTIMENT SCORE]: {formatted_label} ({score:.2f})', flush=True)
                    
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\n[RoBERTa Engine] Analysis error: {e}", file=sys.stderr, flush=True)

    def stop(self):
        """
        Requests the worker thread to stop and waits for its termination.
        """
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2.0)
