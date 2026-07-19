import os
import time
import shutil
import xml.etree.ElementTree as ET
import requests
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# 1. HARDWARE STORAGE SETUP
import hardware_setup
AI_DEVICE, AI_COMPUTE = hardware_setup.get_device_config()

from faster_whisper import WhisperModel

# 2. APPLICATION CONFIGURATION
INPUT_DIRECTORY = os.path.abspath("inputs")
OUTPUT_DIRECTORY = os.path.abspath("outputs")
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL_NAME = "llama3"

os.makedirs(INPUT_DIRECTORY, exist_ok=True)
os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

# 3. INITIALIZE SPEECH ENGINE
print(f"Loading Whisper large-v3 model onto {AI_DEVICE.upper()}...")
whisper_engine = WhisperModel("large-v3", device=AI_DEVICE, compute_type=AI_COMPUTE)


# --- CORE PIPELINE UTILITIES ---

def extract_patient_name(transcript_text):
    """Uses a local LLM to cleanly parse out the patient's name from context."""
    analysis_prompt = f"""
    Extract the patient's name from the following medical dictation transcript.
    Return ONLY the patient's first and last name, separated by an underscore (e.g., John_Doe).
    If no patient name is mentioned, return exactly: Unknown_Patient
    Do not include any other text, punctuation, or explanation.
    
    Transcript: {transcript_text}
    """
    
    request_payload = {
        "model": OLLAMA_MODEL_NAME,
        "prompt": analysis_prompt,
        "stream": False
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=request_payload)
        if response.status_code == 200:
            raw_name = response.json().get("response", "").strip()
            return raw_name.replace(" ", "_").replace(".", "").replace(",", "")
    except Exception as e:
        print(f"[!] Local Ollama connection error: {e}")
        
    return "Unknown_Patient"


def mark_olympus_file_completed(xml_file_path):
    """Updates the internal Olympus XML sidecar status to 'Transcribed'."""
    try:
        xml_tree = ET.parse(xml_file_path)
        xml_root = xml_tree.getroot()
        
        status_element = xml_root.find(".//Status")
        if status_element is None:
            header_element = xml_root.find(".//Header")
            if header_element is not None:
                status_element = ET.SubElement(header_element, "Status")
        
        if status_element is not None:
            status_element.text = "Transcribed"
            
        xml_tree.write(xml_file_path, encoding="utf-8", xml_declaration=True)
    except Exception as e:
        print(f"[!] Failed to update metadata XML: {e}")


# --- FOLDER EVENT LISTENER ---

class OlympusDropHandler(FileSystemEventHandler):
    """Monitors, processes, and purges the input directory."""
    
    def on_created(self, event):
        if event.is_directory or not event.src_path.lower().endswith('.xml'):
            return
            
        xml_path = event.src_path
        wav_path = os.path.splitext(xml_path)[0] + ".wav"
        
        time.sleep(1.0) # Wait for file lock release
        
        if not os.path.exists(wav_path):
            return
            
        print(f"\n[+] Processing: {os.path.basename(wav_path)}")
        
        # Transcribe
        audio_segments, _ = whisper_engine.transcribe(wav_path, beam_size=5)
        transcript = "".join(segment.text for segment in audio_segments).strip()
        
        # Identify patient name
        patient_name = extract_patient_name(transcript)
        
        # Define outputs
        target_wav = os.path.join(OUTPUT_DIRECTORY, f"{patient_name}.wav")
        target_txt = os.path.join(OUTPUT_DIRECTORY, f"{patient_name}.txt")
        target_xml = os.path.join(OUTPUT_DIRECTORY, f"{patient_name}.xml")
            
        # Update Metadata
        mark_olympus_file_completed(xml_path)
        
        # Create output files
        shutil.copy2(wav_path, target_wav)
        shutil.copy2(xml_path, target_xml)
        
        with open(target_txt, "w", encoding="utf-8") as f:
            f.write(transcript)
            
        # Purge original source files
        os.remove(wav_path)
        os.remove(xml_path)
        print(f"[✓] Successfully transcribed: {patient_name}")


# --- RUNTIME ---

if __name__ == "__main__":
    print(f"Monitoring: {INPUT_DIRECTORY}")
    
    observer = Observer()
    observer.schedule(OlympusDropHandler(), INPUT_DIRECTORY, recursive=False)
    observer.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()