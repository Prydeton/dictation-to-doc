# Dictate to Doc

## Prerequisits

**Python Version:** You MUST use **Python 3.9, 3.10, or 3.11**. (Python 3.12+ will fail to build the required C++ GPU bindings). If you have multiple versions of python installed, run 
    ```powershell
    py -3.11 -m venv venv
    ```

**Ollama:** Ensure [Ollama](https://ollama.com) is installed and running in the background.

**LLM Model:** Make sure your target model is pulled and ready:
   ```powershell
   ollama run llama3
   ```

## Install

```powershell
# Create a fresh virtual environment
python -m venv venv

# Activate the environment
.\venv\Scripts\Activate.ps1

# Install required dependencies
pip install -r requirements.txt
```

## Run the script

```powershell
python dictate_to_doc.py
```
