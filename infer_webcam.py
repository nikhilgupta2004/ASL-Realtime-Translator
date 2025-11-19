# infer_webcam.py - FINAL SCRIPT WITH SPEED AND NLP ACCURACY IMPROVEMENTS

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3 
import json 
import time
import threading 
import keyboard 

# --- NLP IMPORTS ---
from spellchecker import SpellChecker  
from textblob import TextBlob          
# -------------------

# --- CONFIGURATION (Match your local setup) ---
MODEL_PATH = 'asl_mediapipe_model.h5'
CLASSES_PATH = 'classes.json'
CONF_THRESHOLD = 0.85          
CAPTURE_THRESHOLD = 15         # Speed Restored for faster capture
SENTIMENT_THRESHOLD = 0.2      # Tighter threshold for Sentiment Accuracy
# ---------------------------------------------

# --- STATE VARIABLES ---
WORD_BUFFER = ""               
LAST_CAPTURED_LETTER = ""      
SENTENCE_BUFFER = ""           
word_capture_timer = 0         
prev_label = ""

# --- TTS Thread Function ---
def speak_sign(label_to_speak):
    """Speaks the given text in a non-blocking thread."""
    try:
        engine = pyttsx3.init()
        engine.say(label_to_speak)
        engine.runAndWait()
    except Exception as e:
        print(f"TTS Thread Error: {e}")

# --- SETUP: Load Model and MediaPipe ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, 'r') as f:
        classes = json.load(f)
except Exception as e:
    print(f"ERROR: Could not load model or classes file. Error: {e}")
    exit()

mp_hands = mp.solutions.hands
hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, 
                       min_detection_confidence=0.6, min_tracking_confidence=0.5)
cap = cv2.VideoCapture(0) 
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit()

# --- Normalization Function ---
def process_landmarks(landmark_list):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmark_list])
    wrist = pts[0]
    s = pts - wrist
    maxv = np.max(np.abs(s))
    if maxv != 0:
        s = s / maxv
    return s.flatten()

# --- MAIN LOOP ---
print("\n--- Project Started: Press 'SPACE' to Add Word to Sentence ---")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1) 
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)
    current_sign = "..." 

    if res.multi_hand_landmarks:
        # Draw landmarks and Predict
        mp.solutions.drawing_utils.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
        x = process_landmarks(res.multi_hand_landmarks[0].landmark)
        pred = model.predict(x.reshape(1, -1), verbose=0)
        idx = np.argmax(pred)
        label = classes[idx]
        conf = float(pred[0, idx])
        current_sign = f"{label} ({conf:.2f})"
        
        # --- WORD CAPTURE LOGIC ---
        if conf >= CONF_THRESHOLD and label == prev_label:
            word_capture_timer += 1
        else:
            word_capture_timer = 0
            
        prev_label = label 
        
        # 1. CAPTURE TRIGGER: Timer reached and the captured letter is new
        if word_capture_timer >= CAPTURE_THRESHOLD and label != LAST_CAPTURED_LETTER:
            
            if label not in ['del', 'space', 'nothing']: 
                WORD_BUFFER += label
                LAST_CAPTURED_LETTER = label
                print(f"Captured: {label} -> Current Word: {WORD_BUFFER}")
                
                # --- TTS RESTORED: Speak the captured letter ---
                tts_thread = threading.Thread(target=speak_sign, args=(label,))
                tts_thread.start()
            
            word_capture_timer = 0 
            
    else:
        word_capture_timer = 0
        prev_label = ""

    # --- KEYBOARD INPUT CHECK (SENTENCE / NLP TRIGGER) ---
    
    # SPACEBAR: Confirm Word, Process NLP, Add to Sentence, and Speak
    if keyboard.is_pressed('space') and len(WORD_BUFFER) > 0:
        
        current_word = WORD_BUFFER # Use current buffer for NLP
        
        # --- 1. NLP: SPELLING CORRECTION (Novelty 1) ---
        spell = SpellChecker()
        # Custom vocabulary to prevent miscorrection of common ASL words
        custom_words = ['YES', 'NO', 'LOVE', 'HAPPY', 'SAD', 'GOOD', 'BAD', 'I', 'YOU', 'ME'] 
        spell.word_frequency.load_words(custom_words) 

        corrected_word_lower = spell.correction(current_word.lower()) 

        # Final check and capitalization
        if corrected_word_lower is None or len(corrected_word_lower) > 15 or len(current_word) == 1:
            corrected_word = current_word.upper()
        else:
            corrected_word = corrected_word_lower.upper()

        # --- 2. NLP: SENTIMENT ANALYSIS (Novelty 2) ---
        analysis = TextBlob(corrected_word)
        polarity = analysis.sentiment.polarity
        
        sentiment_label = "Neutral"
        if polarity >= SENTIMENT_THRESHOLD: # Using tighter 0.2 threshold
            sentiment_label = "Positive"
        elif polarity <= -SENTIMENT_THRESHOLD:
            sentiment_label = "Negative"
        
        # --- 3. FINAL OUTPUT & TTS ---
        
        SENTENCE_BUFFER += corrected_word + " " # Add CORRECTED word to sentence
        
        print(f"\n--- NLP ANALYSIS ---")
        print(f"Original Word: {current_word} | Corrected: {corrected_word}")
        print(f"Polarity: {polarity:.2f} ({sentiment_label})")
        print(f"Current Sentence: {SENTENCE_BUFFER}")
        
        # Speak the complete sentence (Non-blocking TTS)
        tts_thread = threading.Thread(target=speak_sign, args=(SENTENCE_BUFFER,))
        tts_thread.start()
        
        # Reset word buffer and capture state after speaking
        WORD_BUFFER = ""
        LAST_CAPTURED_LETTER = ""
        time.sleep(0.5) # Debounce

    # BACKSPACE: Delete last letter
    if keyboard.is_pressed('backspace') and len(WORD_BUFFER) > 0:
        WORD_BUFFER = WORD_BUFFER[:-1] 
        LAST_CAPTURED_LETTER = WORD_BUFFER[-1] if len(WORD_BUFFER) > 0 else ""
        print(f"Deleted. Current Word: {WORD_BUFFER}")
        time.sleep(0.3) 

    # --- DISPLAY STATUS ---
    cv2.putText(frame, f"SENTENCE: {SENTENCE_BUFFER}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(frame, f"WORD: {WORD_BUFFER}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    cv2.putText(frame, f"Sign: {current_sign}", (20, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1)
    cv2.putText(frame, f"Capture Timer: {word_capture_timer}/{CAPTURE_THRESHOLD}", (20, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
    
    cv2.imshow('ASL Live Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print("Live detection ended.")