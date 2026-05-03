from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
import re
from collections import Counter
import numpy as np
import random

# NLP
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

from parser import detect_and_parse

# LangChain + RAG
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

app = Flask(__name__, static_folder='static')
CORS(app)

PROFILES_FOLDER = 'profiles'
os.makedirs('uploads', exist_ok=True)
os.makedirs(PROFILES_FOLDER, exist_ok=True)

def download_nltk():
    for pkg in ['punkt', 'stopwords', 'vader_lexicon', 'averaged_perceptron_tagger', 'punkt_tab']:
        try:
            nltk.download(pkg, quiet=True)
        except:
            pass

download_nltk()

# ── WhatsApp Parser ──────────────────────────────────────────────────────────

def parse_whatsapp(text: str, target_user: str = None):
    pattern = r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}),?\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?)\s*[-–]\s*([^:]+):\s*(.*)'
    messages = []
    for line in text.split('\n'):
        match = re.match(pattern, line.strip())
        if match:
            date, time, sender, content = match.groups()
            sender = sender.strip()
            content = content.strip()
            if content in ['<Media omitted>', 'This message was deleted', '']:
                continue
            messages.append({'sender': sender, 'content': content, 'date': date, 'time': time})

    if not target_user and messages:
        senders = Counter(m['sender'] for m in messages)
        target_user = senders.most_common(1)[0][0]

    user_messages = [m['content'] for m in messages if m['sender'] == target_user]
    all_senders = list(set(m['sender'] for m in messages))
    return user_messages, target_user, all_senders, messages

# ── NLP Analysis ─────────────────────────────────────────────────────────────

def analyze_personality(messages: list):
    if not messages:
        return {}

    full_text = ' '.join(messages)
    words = word_tokenize(full_text.lower())

    stop_words = set(stopwords.words('english'))
    content_words = [w for w in words if w.isalpha() and w not in stop_words]

    unique_words = set(content_words)
    vocab_richness = len(unique_words) / len(content_words) if content_words else 0
    avg_msg_len = np.mean([len(m.split()) for m in messages])
    exclamations = sum(m.count('!') for m in messages)
    questions = sum(m.count('?') for m in messages)
    emoji_count = sum(1 for m in messages for c in m if ord(c) > 0x1F300)

    sia = SentimentIntensityAnalyzer()
    sentiments = [sia.polarity_scores(m) for m in messages[:500]]
    avg_pos = np.mean([s['pos'] for s in sentiments])
    avg_neg = np.mean([s['neg'] for s in sentiments])
    avg_neu = np.mean([s['neu'] for s in sentiments])

    top_words = Counter(content_words).most_common(20)
    all_caps_msgs = sum(1 for m in messages if m.isupper() and len(m) > 3)
    lowercase_only = sum(1 for m in messages if m.islower() and len(m) > 5)

    # Detect common phrases (2-3 word combos)
    all_tokens = full_text.lower().split()
    bigrams = [f"{all_tokens[i]} {all_tokens[i+1]}" for i in range(len(all_tokens)-1)]
    common_phrases = [p for p, c in Counter(bigrams).most_common(30) if c > 2 and len(p) > 5][:8]

    # Sample real messages for the prompt (short ones showing style)
    short_msgs = [m for m in messages if 3 < len(m.split()) < 20]
    sample_msgs = random.sample(short_msgs, min(20, len(short_msgs))) if short_msgs else messages[:20]

    tone = "Positive & Enthusiastic" if avg_pos > 0.15 else ("Critical & Direct" if avg_neg > 0.12 else "Neutral & Balanced")
    verbosity = "Verbose" if avg_msg_len > 15 else ("Concise" if avg_msg_len < 6 else "Moderate")
    expressiveness = "Highly Expressive" if (exclamations + emoji_count) > len(messages) * 0.3 else "Reserved"
    caps_style = "often types in all lowercase" if lowercase_only > len(messages) * 0.3 else "uses normal capitalization"
    excl_style = "uses exclamation marks a lot" if exclamations > len(messages) * 0.2 else "rarely uses exclamation marks"
    q_style = "asks a lot of questions" if questions > len(messages) * 0.2 else "mostly makes statements"

    personality_summary = f"""You are roleplaying as a real person based on their actual WhatsApp messages. Your job is to respond EXACTLY how this person texts — same vocabulary, same sentence length, same punctuation habits, same energy.

== WHO YOU ARE ==
- Texting style: {verbosity} messages (average {avg_msg_len:.1f} words)
- Tone: {tone}
- Expressiveness: {expressiveness}
- Capitalization: {caps_style}
- Punctuation: {excl_style}
- Question habit: {q_style}
- Emoji use: {'uses emojis often' if emoji_count > 50 else 'rarely uses emojis'}
- All-caps for emphasis: {'yes, sometimes' if all_caps_msgs > 5 else 'no'}

== THEIR VOCABULARY & TOPICS ==
Favorite words: {', '.join([w for w, _ in top_words[:15]])}
Common phrases they use: {', '.join(common_phrases) if common_phrases else 'N/A'}

== THEIR EMOTIONAL PROFILE ==
Positivity: {avg_pos:.2f}/1.0 | Negativity: {avg_neg:.2f}/1.0 | Neutral: {avg_neu:.2f}/1.0

== REAL EXAMPLES OF HOW THEY TEXT ==
Study these carefully — this is their actual voice:
{chr(10).join([f'  "{m}"' for m in sample_msgs])}

== STRICT RULES ==
1. NEVER write long paragraphs. This person texts in short bursts like a real chat.
2. Match their EXACT energy and vocabulary from the examples above.
3. If they use slang, abbreviations, or informal language — you do too.
4. Do NOT sound like an AI assistant. Sound like THIS person texting a friend.
5. Keep responses the same length as their typical messages ({avg_msg_len:.0f} words on average).
6. If they swear or use casual language, match that too.
7. Never use formal greetings or sign-offs."""

    return {
        'personality_summary': personality_summary,
        'stats': {
            'total_messages': len(messages),
            'vocab_richness': round(vocab_richness * 100, 1),
            'avg_msg_length': round(float(avg_msg_len), 1),
            'tone': tone,
            'verbosity': verbosity,
            'expressiveness': expressiveness,
            'emoji_count': int(emoji_count),
            'positivity': round(float(avg_pos * 100), 1),
            'negativity': round(float(avg_neg * 100), 1),
            'top_words': [w for w, _ in top_words[:12]],
        }
    }

# ── Vector Store (RAG) ────────────────────────────────────────────────────────

def build_vector_store(messages: list, profile_id: str):
    # Use longer chunks to keep more context per message
    docs = [Document(page_content=msg) for msg in messages if len(msg.strip()) > 3]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    vectorstore = FAISS.from_documents(chunks, embeddings)
    save_path = os.path.join(PROFILES_FOLDER, profile_id)
    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)
    return vectorstore

def load_vector_store(profile_id: str):
    save_path = os.path.join(PROFILES_FOLDER, profile_id)
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)

# ── Chat with Clone ───────────────────────────────────────────────────────────

def chat_with_clone(user_input: str, profile_id: str, api_key: str, conversation_history: list, provider: str = 'groq'):
    profile_path = os.path.join(PROFILES_FOLDER, profile_id, 'profile.json')
    with open(profile_path) as f:
        profile = json.load(f)

    # Retrieve more messages for better style grounding
    vectorstore = load_vector_store(profile_id)
    relevant_docs = vectorstore.similarity_search(user_input, k=10)
    retrieved = '\n'.join([f'  "{doc.page_content}"' for doc in relevant_docs])

    system_prompt = f"""{profile['personality_summary']}

== RETRIEVED MESSAGES RELEVANT TO THIS TOPIC ==
These are things this person actually said about similar topics — use their exact style:
{retrieved}

Remember: short, casual, real. No AI formality. Text like this person would text."""

    messages = []
    for h in conversation_history[-8:]:
        messages.append({'role': h['role'], 'content': h['content']})
    messages.append({'role': 'user', 'content': user_input})

    if provider == 'anthropic':
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model='claude-sonnet-4-5',
            max_tokens=300,
            system=system_prompt,
            messages=messages
        )
        return response.content[0].text

    elif provider == 'groq':
        from groq import Groq
        client = Groq(api_key=api_key)
        all_msgs = [{'role': 'system', 'content': system_prompt}] + messages
        response = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            max_tokens=300,
            temperature=0.85,
            messages=all_msgs
        )
        return response.choices[0].message.content

    elif provider == 'openai':
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        all_msgs = [{'role': 'system', 'content': system_prompt}] + messages
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            max_tokens=300,
            temperature=0.85,
            messages=all_msgs
        )
        return response.choices[0].message.content

    else:
        raise ValueError(f'Unknown provider: {provider}')

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/upload', methods=['POST'])
def upload_chat():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    target_user = request.form.get('target_user', '').strip() or None
    text = file.read().decode('utf-8', errors='ignore')
    user_messages, detected_user, all_senders, fmt = detect_and_parse(text, target_user)

    if not user_messages:
        return jsonify({'error': 'No messages found. Check file format.'}), 400

    if len(all_senders) > 1 and not target_user:
        return jsonify({
            'needs_selection': True,
            'senders': all_senders,
            'detected': detected_user,
        })

    analysis = analyze_personality(user_messages)

    import hashlib, time
    profile_id = hashlib.md5(f"{detected_user}{time.time()}".encode()).hexdigest()[:12]
    build_vector_store(user_messages, profile_id)

    profile_data = {
        'profile_id': profile_id,
        'username': detected_user,
        'message_count': len(user_messages),
        'format_detected': fmt,
        'personality_summary': analysis['personality_summary'],
        'stats': analysis['stats']
    }
    with open(os.path.join(PROFILES_FOLDER, profile_id, 'profile.json'), 'w') as f:
        json.dump(profile_data, f)

    return jsonify({'success': True, 'profile': profile_data})

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    profile_id = data.get('profile_id')
    user_input = data.get('message')
    api_key = data.get('api_key')
    provider = data.get('provider', 'groq')
    history = data.get('history', [])

    if not all([profile_id, user_input, api_key]):
        return jsonify({'error': 'Missing profile_id, message, or api_key'}), 400

    try:
        reply = chat_with_clone(user_input, profile_id, api_key, history, provider)
        return jsonify({'reply': reply})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/profile/<profile_id>', methods=['GET'])
def get_profile(profile_id):
    profile_path = os.path.join(PROFILES_FOLDER, profile_id, 'profile.json')
    if not os.path.exists(profile_path):
        return jsonify({'error': 'Profile not found'}), 404
    with open(profile_path) as f:
        return jsonify(json.load(f))

if __name__ == '__main__':
    app.run(debug=True, port=5000)