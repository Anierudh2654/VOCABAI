// Global state
let wordMeanings = new Map();
let knownWords = new Set();
let wordData = new Map(); // Precomputed data: {word: {contexts: [{context: "...", level: 1|2|3, embedding: [...], ...}], neighbors: [], examples: []}}
let deviceId = localStorage.getItem('deviceId');
if (!deviceId) {
  // Generate unique device ID (UUID or fallback)
  if (crypto && crypto.randomUUID) {
    deviceId = 'device_' + crypto.randomUUID();
  } else {
    deviceId = 'device_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
  }
  localStorage.setItem('deviceId', deviceId);
}
const BACKEND_URL = 'http://localhost:5000'; // Change for production (e.g., Heroku URL)
const CAPTION_POLL_INTERVAL = 5000; // 5s for dynamic subtitle updates
let captionPollIntervalId = null; // For caption polling only
let isRefreshing = false; // FIX: Flag to prevent duplicate refresh calls

// OPTIONAL: Load persisted knownWords (uncomment to enable persistence across reloads)
// const persistedKnown = localStorage.getItem('knownWords');
// if (persistedKnown) {
//   knownWords = new Set(JSON.parse(persistedKnown));
//   console.log(`[PERSIST] Loaded ${knownWords.size} known words from storage`);
// }

// Load word space from backend or local (runs once on init)
async function loadWordSpace() {
  if (wordData.size > 0) return; // Already loaded—embeddings static until page reload

  let data = null;

  // Try backend first (fetches updated embeddings on page load)
  try {
    console.log(`Fetching word space for device: ${deviceId}`);
    const response = await fetch(`${BACKEND_URL}/get_wordspace/${deviceId}`);
    if (response.ok) {
      data = await response.json();
      console.log(`Loaded updated word space from backend for ${Object.keys(data).length} entries`);
    }
  } catch (error) {
    console.warn('Backend fetch failed, falling back to local JSON:', error);
  }

  // Fallback to local bundled JSON if backend fails or no data
  if (!data) {
    try {
      const localUrl = chrome.runtime.getURL('word_space_multi_context.json');
      const response = await fetch(localUrl);
      if (response.ok) {
        data = await response.json();
        console.log(`Loaded local word space for ${Object.keys(data).length} entries`);
      }
    } catch (error) {
      console.error('Failed to load local JSON:', error);
      return; // No data available
    }
  }

  // Parse into Map (lowercase keys)
  for (let [word, info] of Object.entries(data)) {
    if (word === '__prototypes__') continue; // Skip prototypes
    wordData.set(word.toLowerCase(), info);
  }

  // No polling for embeddings: Changes apply only on page reload
}

// Determine if word is difficult (level 3 in any context)
function isDifficult(lowerWord) {
  const info = wordData.get(lowerWord);
  if (!info || !info.contexts) return true; // Default to difficult if no data

  // Check if level 3 (hard) in ANY context
  return info.contexts.some(ctx => ctx.level === 3);
}

// Create the vocab box UI (top-right overlay)
function createWordBox() {
  if (document.getElementById("caption-word-box")) return;

  const box = document.createElement("div");
  box.id = "caption-word-box";
  box.innerHTML = `
    <h3>Vocabulary</h3>
    <div id='word-list'></div>
    <button id='refresh-btn' style='margin-top: 10px; background: #555; color: white; border: none; padding: 5px; cursor: pointer; border-radius: 3px;'>Refresh Words</button>
  `;
  // Inline styles for box and items
  box.style.cssText = `
    position: fixed;
    top: 10px;
    right: 10px;
    background: black;
    color: white;
    padding: 10px;
    z-index: 10000;
    max-height: 400px;
    overflow-y: scroll;
    border-radius: 5px;
    font-family: Arial, sans-serif;
    min-width: 250px;
    box-shadow: 0 0 10px rgba(0,0,0,0.5);
  `;
  document.body.appendChild(box);

  // FIX: Use addEventListener for robust event handling (prevents duplicates)
  // Manual refresh button (re-extracts captions without full reload)
  const refreshBtn = document.getElementById('refresh-btn');
  refreshBtn.addEventListener('click', async () => {
    if (isRefreshing) {
      console.log('[REFRESH] Skipped duplicate refresh (debounced)');
      return; // Ignore if already refreshing
    }
    isRefreshing = true;
    console.log('Manual refresh triggered');
    // Clear wordData so loadWordSpace will re-fetch from backend
    wordData = new Map();
    try {
      await loadWordSpace(); // Await here to ensure single execution
      updateWordBox();
    } finally {
      isRefreshing = false; // Reset flag after completion
    }
  });
}

// Extract unique words from current captions (return {original, lower} for display/matching)
function extractWordsFromCaptions() {
  const captions = document.querySelectorAll(".ytp-caption-segment");
  let wordObjects = [];

  captions.forEach(caption => {
    const words = caption.innerText.split(/\s+/);
    words.forEach(original => {
      const lower = original.toLowerCase().replace(/[^a-z]/gi, "");
      if (lower) {
        wordObjects.push({ original, lower });
      }
    });
  });

  // Unique by lower (preserve first original case seen)
  const uniqueWords = new Map();
  wordObjects.forEach(({ original, lower }) => {
    if (!uniqueWords.has(lower)) {
      uniqueWords.set(lower, original);
    }
  });

  return Array.from(uniqueWords, ([lower, original]) => ({ lower, original }));
}

// Fetch meaning from dictionary API (cached)
async function getMeaning(word) {
  try {
    const res = await fetch(`https://api.dictionaryapi.dev/api/v2/entries/en/${word}`);
    if (!res.ok) return null;
    const data = await res.json();
    return data[0]?.meanings[0]?.definitions[0]?.definition || null;
  } catch {
    return null;
  }
}

// Log interaction to backend (runs on every click)
async function logInteraction(word, action) {
  try {
    const response = await fetch(`${BACKEND_URL}/log_interaction`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        device_id: deviceId,
        word: word,
        context: 'general', // Default; can infer from caption later
        action: action // 'easy' or 'hard'
      })
    });
    if (response.ok) {
      console.log(`Logged interaction: ${word} - ${action}`);
    } else {
      console.warn('Failed to log interaction:', response.status);
    }
  } catch (error) {
    console.warn('Backend log failed (offline?):', error);
    // Don't fail UI; just log to console
  }
}

// Toggle word state (known/unknown) and log
async function toggleKnown(originalWord, lowerWord, item) {  // Updated: Accept lowerWord for consistency
  const lower = lowerWord || originalWord.toLowerCase();
  const meaning = wordMeanings.get(lower);
  if (!meaning) return; // Skip if no meaning

  if (knownWords.has(lower)) {
    // Currently known: Toggle to unknown (show meaning + tick), log 'hard'
    knownWords.delete(lower);
    // OPTIONAL: Persist after delete (uncomment if enabling persistence)
    // localStorage.setItem('knownWords', JSON.stringify(Array.from(knownWords)));
    await logInteraction(lower, 'hard');
    const tickBtn = document.createElement("button");
    tickBtn.innerHTML = "✓";
    tickBtn.className = "word-button";
    tickBtn.style.cssText = "background: #555; color: white; border: none; padding: 2px 5px; margin-left: 5px; cursor: pointer; border-radius: 3px;";
    tickBtn.onclick = () => toggleKnown(originalWord, lower, item);
    item.innerHTML = `<b>${originalWord}</b>: ${meaning} `;
    item.appendChild(tickBtn);
  } else {
    // Currently unknown: Toggle to known (show word + ?), log 'easy'
    knownWords.add(lower);
    // OPTIONAL: Persist after add (uncomment if enabling persistence)
    // localStorage.setItem('knownWords', JSON.stringify(Array.from(knownWords)));
    await logInteraction(lower, 'easy');
    const questionBtn = document.createElement("button");
    questionBtn.innerHTML = "?";
    questionBtn.className = "word-button";
    questionBtn.style.cssText = "background: #555; color: white; border: none; padding: 2px 5px; margin-left: 5px; cursor: pointer; border-radius: 3px;";
    questionBtn.onclick = () => toggleKnown(originalWord, lower, item);
    item.innerHTML = `<b>${originalWord}</b> `;
    item.appendChild(questionBtn);
  }
}

// Update vocab box with words from captions (runs on load, interval, or manual refresh)
async function updateWordBox() {
  const wordList = document.getElementById("word-list");
  if (!wordList) return;

  // Only load word space if not already loaded (no re-fetch on polls)
  if (wordData.size === 0) {
    await loadWordSpace();
  }

  let wordObjects = extractWordsFromCaptions();  // Now array of {lower, original}

  // Cache meanings for new words (parallel fetch, using lower)
  const wordsToFetch = wordObjects.filter(obj => !wordMeanings.has(obj.lower));
  await Promise.all(
    wordsToFetch.map(async (obj) => {
      const meaning = await getMeaning(obj.lower);
      if (meaning) {
        wordMeanings.set(obj.lower, meaning);
      }
    })
  );

  // FIX: Initialize knownWords for easy words (treat them as known by default)
  // This ensures !isDifficult words have has(true), so ? click logs 'hard' and shows meaning
  for (let obj of wordObjects) {
    if (!obj.lower) continue;
    if (!isDifficult(obj.lower) && !knownWords.has(obj.lower)) {
      knownWords.add(obj.lower);
      console.log(`[AUTO-INIT] Added easy word "${obj.lower}" to knownWords`);
    }
  }

  wordList.innerHTML = "";

  for (let obj of wordObjects) {
    const { lower, original } = obj;
    if (!lower) continue;

    let meaning = wordMeanings.get(lower);
    if (!meaning) continue; // Skip words not in dictionary

    let item = document.createElement("div");
    item.className = "word-item";
    item.dataset.word = lower;  // Store lower for reference
    item.style.cssText = "margin: 5px 0; padding: 3px; border-bottom: 1px solid #333;";

    const isInitiallyDifficult = isDifficult(lower);
    const isCurrentlyKnown = knownWords.has(lower);

    if (isCurrentlyKnown || !isInitiallyDifficult) {
      // Show word and ? button (known/easy state)
      const questionBtn = document.createElement("button");
      questionBtn.innerHTML = "?";
      questionBtn.className = "word-button";
      questionBtn.style.cssText = "background: #555; color: white; border: none; padding: 2px 5px; margin-left: 5px; cursor: pointer; border-radius: 3px;";
      questionBtn.onclick = () => toggleKnown(original, lower, item);
      item.innerHTML = `<b>${original}</b> `;
      item.appendChild(questionBtn);
    } else {
      // Show word, meaning, and tick button (unknown/difficult state)
      const tickBtn = document.createElement("button");
      tickBtn.innerHTML = "✓";
      tickBtn.className = "word-button";
      tickBtn.style.cssText = "background: #555; color: white; border: none; padding: 2px 5px; margin-left: 5px; cursor: pointer; border-radius: 3px;";
      tickBtn.onclick = () => toggleKnown(original, lower, item);
      item.innerHTML = `<b>${original}</b>: ${meaning} `;
      item.appendChild(tickBtn);  // FIXED: Append to item, not self
    }

    wordList.appendChild(item);
  }

  console.log(`Updated vocab box with ${wordObjects.length} unique words from captions`);
}

// Initialize on page load (only for YouTube)
if (window.location.hostname === 'www.youtube.com') {
  console.log('Extension loaded on YouTube');
  console.log(`Device ID: ${deviceId}`);
  
  // Create box
  createWordBox();
  
  // Initial update (after short delay for captions to appear)
  setTimeout(async () => {
    await updateWordBox();  // First population
    // Start 5s polling for dynamic caption updates (words only; no embedding re-fetch)
    captionPollIntervalId = setInterval(updateWordBox, CAPTION_POLL_INTERVAL);
  }, 3000);  // 3s delay to let video/captions load

  // Clear interval on page unload (prevents leaks)
  window.addEventListener('beforeunload', () => {
    if (captionPollIntervalId) clearInterval(captionPollIntervalId);
    // OPTIONAL: Save knownWords on unload (uncomment if enabling persistence)
    // localStorage.setItem('knownWords', JSON.stringify(Array.from(knownWords)));
  });
}
