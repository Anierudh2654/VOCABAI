# ---------------- Colab Setup ----------------
!pip install transformers sentence-transformers datasets scikit-learn nltk --quiet

import numpy as np
import json
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter, defaultdict
from datasets import load_dataset
import nltk
from nltk.corpus import stopwords
import re
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- NLTK ----------------
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktParameters
punkt_params = PunktParameters()
sentence_splitter = PunktSentenceTokenizer(punkt_params)

def sent_tokenize(text):
    try:
        return sentence_splitter.tokenize(text)
    except:
        return text.split('. ')

# ---------------- Contextual Embedder ----------------
class ContextualWordEmbedder:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        logger.info(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def get_embedding(self, sentence):
        try:
            inputs = self.tokenizer(sentence, return_tensors='pt', padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
                embedding = outputs.last_hidden_state.mean(dim=1)
            return embedding.cpu().numpy()[0]
        except:
            return None

# ---------------- Load Wikipedia Data ----------------
def load_wiki_text(max_samples=15000):
    texts = []
    try:
        wiki_data = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train')
        texts = [t for t in wiki_data['text'][:8000] if t and len(t.strip())>20]
        logger.info(f"Loaded {len(texts)} Wikipedia sentences")
    except Exception as e:
        logger.warning(f"Failed to load Wikitext, using fallback. {e}")
        texts = ["Machine learning algorithms can process natural language effectively.",
                 "The derivative measures the rate of change of a function.",
                 "Economic theories help explain market behavior.",
                 "The football team won the championship."]*100
    return texts[:max_samples]

# ---------------- Define Human Contexts ----------------
CONTEXTS = ["math", "science", "politics", "sports", "technology", "literature", "economics", "education"]

# Keywords per context for sentence assignment (simple heuristic)
CONTEXT_KEYWORDS = {
    "math": ["derivative","integral","calculus","algebra","geometry","theorem"],
    "science": ["experiment","physics","biology","chemical","laboratory","evolution","gravity"],
    "politics": ["election","government","policy","senate","president","law"],
    "sports": ["game","match","team","score","player","tournament"],
    "technology": ["algorithm","software","hardware","computer","AI","robot"],
    "literature": ["novel","poem","author","story","literature","prose"],
    "economics": ["market","economy","trade","inflation","finance","stock"],
    "education": ["school","university","teacher","student","curriculum","learning"]
}

# ---------------- Extract word-context mapping ----------------
def extract_word_contexts(texts, min_freq=3, max_vocab=5000):
    word_context_sentences = defaultdict(lambda: defaultdict(list))
    word_freq_context = defaultdict(lambda: defaultdict(int))
    word_freq_global = Counter()
    for text in texts:
        sentences = sent_tokenize(text)
        for sentence in sentences:
            if len(sentence)<10:
                continue
            clean_sentence = re.sub(r'[^\w\s]', '', sentence.lower())
            words = [w for w in clean_sentence.split() if w.isalpha() and w not in stop_words and 2<len(w)<=15]
            for word in words:
                word_freq_global[word]+=1
                assigned_contexts = []
                for ctx, keywords in CONTEXT_KEYWORDS.items():
                    if any(kw in sentence.lower() for kw in keywords):
                        assigned_contexts.append(ctx)
                if not assigned_contexts:
                    assigned_contexts = ["general"]
                for ctx in assigned_contexts:
                    word_context_sentences[word][ctx].append(sentence[:200])
                    word_freq_context[word][ctx] += 1
    # Filter low-frequency words
    filtered_words = {w: ctxs for w, ctxs in word_context_sentences.items() if word_freq_global[w]>=min_freq}
    top_words = dict(list(filtered_words.items())[:max_vocab])
    return top_words, word_freq_context, word_freq_global

# ---------------- Difficulty Levels ----------------
def assign_difficulty(word_freq_context):
    word_levels = {}
    for word, ctx_dict in word_freq_context.items():
        word_levels[word] = {}
        for ctx, freq in ctx_dict.items():
            if freq <=2:
                lvl = 3 # Hard
            elif freq <=5:
                lvl = 2 # Medium
            else:
                lvl = 1 # Easy
            word_levels[word][ctx] = {"level": lvl, "progress": lvl*0.33, "frequency": freq}
    return word_levels

# ---------------- Generate Embeddings ----------------
def generate_embeddings(word_context_sentences, embedder, n_contexts=3):
    word_space = {}
    for i, (word, ctx_dict) in enumerate(word_context_sentences.items()):
        word_space[word] = {"contexts":[], "examples":[]}
        for ctx, sentences in ctx_dict.items():
            context_embeddings = []
            for sent in sentences[:n_contexts]:
                emb = embedder.get_embedding(sent)
                if emb is not None:
                    context_embeddings.append(emb)
            if not context_embeddings:
                continue
            # Pad if less than n_contexts
            while len(context_embeddings)<n_contexts:
                context_embeddings.append(np.mean(context_embeddings, axis=0))
            word_space[word]["contexts"].append({
                "context": ctx,
                "embedding": [e.tolist() for e in context_embeddings]
            })
            word_space[word]["examples"].extend(sentences[:3])
    return word_space

# ---------------- Compute Neighbors ----------------
def compute_neighbors(word_space, top_k=5):
    words = list(word_space.keys())
    embeddings = []
    for w in words:
        # Average embedding across contexts
        embs = [np.mean(np.array(ctx["embedding"]), axis=0) for ctx in word_space[w]["contexts"]]
        embeddings.append(np.mean(embs, axis=0))
    embeddings = np.array(embeddings)
    sims = cosine_similarity(embeddings)
    neighbors = {}
    for i, w in enumerate(words):
        sorted_idx = np.argsort(sims[i])[::-1][1:top_k+1]
        neighbors[w] = [words[j] for j in sorted_idx]
    return neighbors

# ---------------- Add Stopwords as Easy ----------------
def add_stopwords_easy(word_space):
    for sw in stop_words:
        if sw not in word_space:
            word_space[sw] = {
                "contexts": [{
                    "context": "general",
                    "embedding": [],
                    "level": 1,       # Easy
                    "progress": 0.33, # matches scaling for easy
                    "frequency": -1
                }],
                "examples": [],
                "neighbors": []
            }
    return word_space

# ---------------- Main ----------------
def main():
    embedder = ContextualWordEmbedder()
    texts = load_wiki_text()
    word_ctx_sentences, word_freq_ctx, word_freq_global = extract_word_contexts(texts)
    difficulty_levels = assign_difficulty(word_freq_ctx)
    word_space = generate_embeddings(word_ctx_sentences, embedder)
    neighbors = compute_neighbors(word_space)

    # Merge difficulty levels and neighbors
    for word, data in word_space.items():
        data["neighbors"] = neighbors.get(word, [])
        for ctx_data in data["contexts"]:
            ctx = ctx_data["context"]
            lvl_info = difficulty_levels.get(word, {}).get(ctx, {"level":2,"progress":1.0,"frequency":1})
            ctx_data.update(lvl_info)

    # Add stopwords as easy level
    word_space = add_stopwords_easy(word_space)

    # -------- Compute Prototypes --------
    easy_embeddings = []
    hard_embeddings = []
    for word, data in word_space.items():
        for ctx_data in data["contexts"]:
            if ctx_data.get("level", 2) == 1:  # Easy
                if ctx_data["embedding"]:
                    avg_emb = np.mean(np.array(ctx_data["embedding"]), axis=0)
                    easy_embeddings.append(avg_emb)
            elif ctx_data.get("level", 2) == 3:  # Hard
                if ctx_data["embedding"]:
                    avg_emb = np.mean(np.array(ctx_data["embedding"]), axis=0)
                    hard_embeddings.append(avg_emb)

    easy_prototype = np.mean(easy_embeddings, axis=0).tolist() if easy_embeddings else [0]*384
    hard_prototype = np.mean(hard_embeddings, axis=0).tolist() if hard_embeddings else [0]*384

    word_space["__prototypes__"] = {
        "easy": easy_prototype,
        "hard": hard_prototype
    }

    # -------- Save --------
    with open("word_space_multi_context.json", "w", encoding="utf-8") as f:
        json.dump(word_space, f, ensure_ascii=False)
        f.flush()

    logger.info("✅ Done. Words saved: %d (with prototypes)", len(word_space))

main()
