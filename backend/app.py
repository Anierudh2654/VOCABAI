from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import json
import os
import uuid
import numpy as np
from datetime import datetime
import logging

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_PATH = 'interactions.db'
BASE_JSON_PATH = 'word_space_multi_context.json'  # Your generated file

# Constants for updates (tune as needed; align with main updater)
PROGRESS_STEP = 0.15  # Finer step for gradual changes
FEEDBACK_THRESHOLD = 3  # Net feedbacks needed for full level step (2-3 steps intent)
ADJUSTMENT_STRENGTH = 0.1  # % pull toward prototype
NEIGHBOR_PROPAGATION = 0.1  # % of delta to propagate to neighbors

# Init DB
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS interactions
                 (device_id TEXT, word TEXT, context TEXT, action TEXT, timestamp TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS devices
                 (device_id TEXT PRIMARY KEY, last_update TEXT)''')
    conn.commit()
    conn.close()

init_db()

# Load base word space (with debug log)
try:
    with open(BASE_JSON_PATH, 'r', encoding='utf-8') as f:
        base_word_space = json.load(f)
    num_entries = len(base_word_space) - 1 if '__prototypes__' in base_word_space else len(base_word_space)
    logger.info(f"✅ Loaded base word space with {num_entries} entries (file size ~{os.path.getsize(BASE_JSON_PATH) / (1024**2):.1f} MB)")
except Exception as e:
    logger.error(f"❌ Error loading JSON: {e}")
    base_word_space = {}  # Fallback empty

# Per-device word spaces (load on demand)
device_word_spaces = {}

@app.route('/log_interaction', methods=['POST'])
def log_interaction():
    data = request.json
    device_id = data.get('device_id')
    word = data.get('word').lower()
    context = data.get('context', 'general')
    action = data.get('action')  # 'easy' or 'hard'
    timestamp = datetime.now().isoformat()

    if not device_id or not word or action not in ['easy', 'hard']:
        return jsonify({'error': 'Invalid data'}), 400

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO interactions VALUES (?, ?, ?, ?, ?)",
              (device_id, word, context, action, timestamp))
    conn.commit()
    conn.close()

    logger.info(f"Logged: {device_id} - {word} - {action}")
    return jsonify({'status': 'ok'})

def flatten(lst):
    # Flattens nested lists (e.g., [[...], [...]] -> [...]) if needed
    if isinstance(lst, list) and lst and isinstance(lst[0], list):
        return [item for sublist in lst for item in sublist]
    return lst

@app.route('/get_wordspace/<device_id>')
def get_wordspace(device_id):
    # Check for new interactions to invalidate cache
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT MAX(timestamp) FROM interactions WHERE device_id=?", (device_id,))
    last_interaction = c.fetchone()[0]  # None if no interactions
    conn.close()
    
    cache_stale = False
    if device_id in device_word_spaces:
        cached_updated = device_word_spaces[device_id].get('last_updated', '1970-01-01T00:00:00')
        if last_interaction and last_interaction > cached_updated:
            cache_stale = True
            logger.info(f"Cache stale for {device_id}: new interactions since {cached_updated}")
    
    if device_id in device_word_spaces and not cache_stale:
        logger.info(f"Using cached wordspace for {device_id}")
        return jsonify(device_word_spaces[device_id])
    
    # Deep copy base
    device_word_space = json.loads(json.dumps(base_word_space))
    
    # Aggregate interactions (net counts per word/context to avoid over-amplification)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT word, context, 
               SUM(CASE WHEN action='easy' THEN 1 ELSE 0 END) as easy_count,
               SUM(CASE WHEN action='hard' THEN 1 ELSE 0 END) as hard_count
        FROM interactions WHERE device_id=? GROUP BY word, context
    """, (device_id,))
    agg_interactions = c.fetchall()
    conn.close()
    
    if not agg_interactions:
        logger.info(f"No interactions for {device_id}; returning base")
        device_word_space['last_updated'] = last_interaction or datetime.now().isoformat()
        device_word_spaces[device_id] = device_word_space
        return jsonify(device_word_space)
    
    prototypes = device_word_space.get('__prototypes__', {})
    reinforce_count = 0
    neighbor_reinforce_count = 0
    
    for word, context, easy_count, hard_count in agg_interactions:
        word = word.lower()
        if word not in device_word_space:
            continue
        # Check if context exists for this word
        word_contexts = [ctx['context'] for ctx in device_word_space[word]['contexts']]
        if context not in word_contexts:
            continue
        
        net_easy = easy_count - hard_count
        if abs(net_easy) < 1:  # Skip if no net change
            continue
        
        # Find target context data
        ctx_data = next(c for c in device_word_space[word]['contexts'] if c['context'] == context)
        current_progress = ctx_data.get('progress', 0.5)
        current_level = ctx_data.get('level', 2)
        
        # Gradual progress adjustment (finer steps)
        progress_delta = net_easy * PROGRESS_STEP
        new_progress = np.clip(current_progress + progress_delta, 0, 1)
        new_level = max(1, min(3, int(3 * (1 - new_progress) + 1)))
        
        # Threshold for bigger level step (2-3 steps intent)
        if abs(net_easy) >= FEEDBACK_THRESHOLD:
            if net_easy > 0:
                new_level = max(1, current_level - 1)  # Step down
            else:
                new_level = min(3, current_level + 1)  # Step up
            new_progress = 1 - ((new_level - 1) / 2)  # Align progress to level
        
        ctx_data['progress'] = new_progress
        ctx_data['level'] = new_level
        ctx_data['easy_count'] = easy_count  # Track for reference
        ctx_data['hard_count'] = hard_count
        
        # Prototype-based embedding adjustment (align with main updater)
        emb_list = ctx_data.get('embedding', [])
        if emb_list and 'easy' in prototypes and 'hard' in prototypes:
            # Handle nested: emb_list = [[sent1_emb], [sent2_emb], ...]
            emb_array = np.array(emb_list)  # Shape: (n_sentences, 384) if nested correctly
            if emb_array.ndim == 1:  # If flat, treat as single embedding
                emb_array = emb_array.reshape(1, -1)
            
            proto_key = 'easy' if net_easy > 0 else 'hard'
            proto = np.array(prototypes[proto_key])
            if proto.shape[0] == emb_array.shape[1]:  # Dimension match
                for i in range(emb_array.shape[0]):
                    emb_array[i] = (1 - ADJUSTMENT_STRENGTH) * emb_array[i] + ADJUSTMENT_STRENGTH * proto
                ctx_data['embedding'] = emb_array.tolist()
                reinforce_count += 1
            else:
                logger.warning(f"Prototype dimension mismatch for {word} ({proto.shape} vs {emb_array.shape[1]})")
        
        # Propagate to top 3 neighbors (context-specific)
        neighbors = device_word_space[word].get('neighbors', [])[:3]
        for neigh in neighbors:
            neigh = neigh.lower()
            if neigh in device_word_space:
                n_ctx = next((c for c in device_word_space[neigh]['contexts'] if c['context'] == context), None)
                if n_ctx:
                    n_progress = n_ctx.get('progress', 0.5)
                    n_ctx['progress'] = np.clip(n_progress + progress_delta * NEIGHBOR_PROPAGATION, 0, 1)
                    n_ctx['level'] = max(1, min(3, int(3 * (1 - n_ctx['progress']) + 1)))
                    # Optional: Propagate embeddings weakly (uncomment if desired)
                    # n_emb_array = np.array(n_ctx.get('embedding', []))
                    # if n_emb_array.size > 0:
                    #     for i in range(n_emb_array.shape[0]):
                    #         n_emb_array[i] = (1 - ADJUSTMENT_STRENGTH * NEIGHBOR_PROPAGATION) * n_emb_array[i] + (ADJUSTMENT_STRENGTH * NEIGHBOR_PROPAGATION) * proto
                    #     n_ctx['embedding'] = n_emb_array.tolist()
                    neighbor_reinforce_count += 1
    
    device_word_space['last_updated'] = last_interaction or datetime.now().isoformat()
    device_word_spaces[device_id] = device_word_space
    logger.info(f"🔄 Updated {device_id}: {len(agg_interactions)} agg interactions, {reinforce_count} reinforced words, {neighbor_reinforce_count} neighbors")
    return jsonify(device_word_space)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
