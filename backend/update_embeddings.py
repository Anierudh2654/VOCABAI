import sqlite3
import json
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime, timedelta
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_PATH = 'interactions.db'
BASE_JSON_PATH = 'word_space_multi_context.json'
OUTPUT_DIR = 'device_jsons'  # Save per-device JSONs here if needed
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Threshold for level change (2-3 steps)
FEEDBACK_THRESHOLD = 3
ADJUSTMENT_STRENGTH = 0.1  # For embedding averaging
NEIGHBOR_PROPAGATION = 0.1  # 10% adjustment to neighbors
PROGRESS_STEP = 0.33  # 1/3 per feedback

def load_base_wordspace():
    with open(BASE_JSON_PATH, 'r') as f:
        return json.load(f)

def get_all_logs():  # Changed: Process ALL logs (no time cutoff)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT device_id, word, context, action FROM interactions")  # All historical
    logs = c.fetchall()
    conn.close()
    logger.info(f"Retrieved {len(logs)} total interactions from DB")
    return logs

def update_device_wordspace(device_id, word_space, logs_for_device):
    # Counters per word/context
    feedback_counts = defaultdict(lambda: Counter())
    for _, word, context, action in logs_for_device:
        feedback_counts[(word, context)][action] += 1

    logger.info(f"For device {device_id}: Adjusted {len(feedback_counts)} unique word/context pairs")

    neighbors = {w: word_space[w].get('neighbors', []) for w in word_space if w != '__prototypes__'}

    for (word, context), counts in feedback_counts.items():
        if word not in word_space or context not in [ctx['context'] for ctx in word_space[word]['contexts']]:
            continue

        easy_count = counts['easy']
        hard_count = counts['hard']
        net_easy = easy_count - hard_count

        # Find context data
        ctx_data = next((c for c in word_space[word]['contexts'] if c['context'] == context), None)
        if not ctx_data:
            continue

        current_progress = ctx_data.get('progress', 0.5)
        current_level = ctx_data.get('level', 2)

        # Adjust progress
        progress_delta = net_easy * PROGRESS_STEP
        new_progress = np.clip(current_progress + progress_delta, 0, 1)
        new_level = max(1, min(3, int(3 * (1 - new_progress) + 1)))  # 1=easy (progress~1), 3=hard (progress~0)

        # Check threshold for full shift (if net_easy >= threshold)
        if abs(net_easy) >= FEEDBACK_THRESHOLD:
            if net_easy > 0:
                new_level = max(1, current_level - 1)  # Step down
            else:
                new_level = min(3, current_level + 1)  # Step up
            new_progress = 1 - ((new_level - 1) / 2)  # Align progress to level

        ctx_data['progress'] = new_progress
        ctx_data['level'] = new_level
        ctx_data['easy_count'] = easy_count  # Track for future
        ctx_data['hard_count'] = hard_count

        # Adjust embedding: Average toward prototype
        prototypes = word_space['__prototypes__']
        emb_array = np.array(ctx_data['embedding'])  # List of embeddings per sentence
        if net_easy > 0:
            proto = np.array(prototypes['easy'])
        else:
            proto = np.array(prototypes['hard'])
        # Average each sentence embedding
        for i in range(len(emb_array)):
            emb_array[i] = (1 - ADJUSTMENT_STRENGTH) * emb_array[i] + ADJUSTMENT_STRENGTH * proto
        ctx_data['embedding'] = emb_array.tolist()

        # Propagate to neighbors (top 3)
        top_neighbors = neighbors.get(word, [])[:3]
        for neigh in top_neighbors:
            if neigh in word_space:
                for n_ctx in word_space[neigh]['contexts']:
                    if n_ctx['context'] == context:  # Same context
                        n_progress = n_ctx['progress']
                        n_ctx['progress'] = np.clip(n_progress + progress_delta * NEIGHBOR_PROPAGATION, 0, 1)
                        n_ctx['level'] = max(1, min(3, int(3 * (1 - n_ctx['progress']) + 1)))

    # Don't clear logs here—keep historical for cumulative learning (clear manually if DB grows)
    return word_space

def main():
    base_ws = load_base_wordspace()
    logs = get_all_logs()
    logs_by_device = defaultdict(list)
    for log in logs:
        device_id = log[0]
        logs_by_device[device_id].append(log)

    for device_id, device_logs in logs_by_device.items():
        # Load current device space (from Flask cache or file)
        device_ws_path = os.path.join(OUTPUT_DIR, f'word_space_{device_id}.json')
        if os.path.exists(device_ws_path):
            with open(device_ws_path, 'r') as f:
                device_ws = json.load(f)
        else:
            device_ws = json.loads(json.dumps(base_ws))

        updated_ws = update_device_wordspace(device_id, device_ws, device_logs)

        # Save updated
        with open(device_ws_path, 'w') as f:
            json.dump(updated_ws, f, ensure_ascii=False)

        # Update Flask cache (simulate; in prod, call a function or restart)
        import sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from app import device_word_spaces  # Import to update cache
        device_word_spaces[device_id] = updated_ws

        logger.info(f"Updated wordspace for {device_id}: {len(device_logs)} interactions processed")

    # Clear old logs (older than 7 days, to retain history but manage size)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    cutoff = (datetime.now() - timedelta(days=7)).isoformat()
    c.execute("DELETE FROM interactions WHERE timestamp < ?", (cutoff,))
    deleted = c.rowcount
    conn.commit()
    conn.close()
    logger.info(f"Cleared {deleted} old interactions (>7 days)")

if __name__ == '__main__':
    main()