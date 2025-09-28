# YouTube Vocabulary Extension with RL

A Chrome extension that overlays vocabulary words from YouTube captions, showing meanings based on difficulty. Uses SentenceTransformer embeddings for context-aware difficulty. New RL feature: User clicks (tick/?) reinforce word difficulty levels per device, with periodic updates via Flask backend.

## Setup
1. **Generate Base Data**:
   - Run `python colab/generate_embeddings.py` (requires Python deps: see below).
   - Copy `data/word_space_multi_context.json` to `extension/` and `backend/`.

2. **Backend**:
   - `cd backend`
   - `pip install flask numpy` (if not installed).
   - `python app.py` (runs on http://localhost:5000).

3. **Schedule Updates**:
   - Use Windows Task Scheduler to run `backend/update_embeddings.py` every 5 minutes (see instructions in code comments).

4. **Extension**:
   - In Chrome: chrome://extensions/ > Load unpacked > Select `extension/` folder.
   - Test on YouTube videos with captions enabled.

5. **Python Dependencies** (install in root or backend): pip install transformers sentence-transformers datasets scikit-learn nltk torch numpy flask


## Features
- Difficulty levels (1=easy, 3=hard) per context (math, science, etc.).
- RL Reinforcement: Tick (?) adjusts toward easy/hard over 2-3 clicks.
- Per-device personalization via backend.
- Fallback to local JSON if backend offline.

## Folders
- `colab/`: Data generation script.
- `extension/`: Chrome extension (JS/CSS/JSON).
- `data/`: Generated embeddings.
- `backend/`: Flask API + RL update script.