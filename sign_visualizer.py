# sign_visualizer.py - FINAL SCRIPT WITH TEXT-TO-SIGN VISUALIZATION AND TTS

import matplotlib.pyplot as plt
import cv2
import os
import numpy as np
import pyttsx3       # TTS (Text-to-Speech)
import threading     # For non-blocking sound
import time          
import random        # <<< ADDED: To pick a random, potentially better, sample image

# --- CONFIGURATION (Match your local setup) ---
# NOTE: '.' means the script will look for A/, B/, C/ folders in the current directory (ASL_LIVE_DEMO)
DATASET_ROOT_PATH = "." 

# --- TTS Thread Function ---
def speak_sign(label_to_speak):
    """Speaks the given text in a non-blocking thread."""
    try:
        engine = pyttsx3.init()
        engine.say(label_to_speak)
        engine.runAndWait()
    except Exception as e:
        print(f"TTS Error during visualization: {e}")

# --- Core Visualization Function ---
def display_sign_image(letter):
    """Takes a letter (A-Z), displays a sample image, and speaks the letter."""
    
    letter = letter.upper()
    if not 'A' <= letter <= 'Z':
        print(f"Error: '{letter}' is not a valid ASL alphabet letter.")
        return

    # Construct the path to the letter folder (e.g., './B')
    letter_folder = os.path.join(DATASET_ROOT_PATH, letter)
    
    if not os.path.isdir(letter_folder):
        print(f"Error: Dataset folder for '{letter}' not found at {letter_folder}")
        print("Please ensure the dataset folders (A, B, C...) are copied to the ASL_LIVE_DEMO folder.")
        return

    # Find all image files
    images = [img for img in os.listdir(letter_folder) if img.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    if not images:
        print(f"Error: No image found in the folder for '{letter}'.")
        return

    # --- IMAGE SELECTION: Pick a random image for better quality/variety ---
    image_path = os.path.join(letter_folder, random.choice(images)) 
    
    # Read and display the image
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # --- Trigger TTS in a separate thread ---
        print(f"Speaking: {letter}")
        tts_thread = threading.Thread(target=speak_sign, args=(letter,))
        tts_thread.start()
        
        # --- Display the image with quality improvement (bicubic interpolation) ---
        plt.imshow(img_rgb, interpolation='bicubic') # <<< IMAGE QUALITY IMPROVEMENT
        plt.title(f"Sign Visualization: '{letter}'")
        plt.axis('off') # Hide axis numbers
        plt.show() # Display the window
        
    except Exception as e:
        print(f"Error displaying image: {e}")
        
# --- MAIN EXECUTION LOOP ---
if __name__ == '__main__':
    
    print("--- Text-to-Sign Visualization Started ---")
    print("Enter a letter (A-Z) or type 'exit' to quit.")
    
    while True:
        try:
            user_input = input("Enter Letter: ").strip()
            
            if user_input.lower() == 'exit':
                break
                
            if len(user_input) == 1 and user_input.isalpha():
                display_sign_image(user_input)
            else:
                print("Invalid input. Please enter a single letter (A-Z).")
                
        except EOFError:
            break
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            break

    print("Visualization tool closed.")