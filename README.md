# 🤖 personality-clone-ai

> AI-powered digital twin that clones your personality from any chat history using NLP, RAG, and LLMs.

Give it your WhatsApp export, Discord logs, ChatGPT history, or just paste any text — it studies how you write and responds just like you would.

---

## ✨ Features

- **Universal Input** — Accepts WhatsApp, Telegram, Discord, ChatGPT exports, iMessage, or plain pasted text
- **NLP Analysis** — Extracts your tone, vocabulary richness, sentiment, emoji usage, and common phrases
- **RAG Pipeline** — Embeds your messages into FAISS and retrieves the most relevant ones at inference time
- **Multi-Provider LLM** — Works with Groq (free), Anthropic Claude, or OpenAI GPT
- **Personality Dashboard** — Visual stats: message count, positivity score, word cloud, trait pills
- **Live Chat UI** — 3-step dark-themed web interface with typing indicators and conversation history

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/muneeb61/personality-clone-ai.git
cd personality-clone-ai
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
python -m pip install flask flask-cors anthropic langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu sentence-transformers nltk numpy pandas scikit-learn groq
```

### 4. Run the app
```bash
python app.py
```

Open `http://localhost:5000` in your browser.

---

## 📱 How to Export Your Chat

**WhatsApp:**
1. Open any chat → Tap ⋮ → More → Export Chat
2. Choose Without Media
3. Upload the `.txt` file

**Other formats** — just paste the text directly into the app. Supports:
- Telegram, Discord, iMessage
- ChatGPT / Claude conversation exports
- Any plain text (one message per line)

---

## 🔑 API Keys

You need one of these (pick any):

| Provider | Get Key | Model Used |
|---|---|---|
| **Groq** (free) | [console.groq.com](https://console.groq.com) | llama-3.3-70b-versatile |
| **Anthropic** | [console.anthropic.com](https://console.anthropic.com) | claude-sonnet-4-5 |
| **OpenAI** | [platform.openai.com](https://platform.openai.com) | gpt-4o-mini |

Enter your key in the Chat step UI — saved locally in your browser.

---

## 🧠 How It Works

```
Any Chat Input (file or paste)
        ↓
Universal Parser (parser.py)
  detects format automatically
        ↓
Speaker Isolation
  filters your messages only
        ↓
NLP Analysis (NLTK)
  tone · vocab · sentiment · bigrams · real message sampling
        ↓
Vector Embedding (sentence-transformers)
  all-MiniLM-L6-v2
        ↓
FAISS Index (saved to disk)
        ↓
At inference: top-10 similar messages retrieved
        ↓
Persona Prompt + RAG Context → LLM → Response in your style
```

---

## 🗂️ Project Structure

```
personality-clone-ai/
├── app.py              # Flask backend — API routes, NLP, RAG, LLM routing
├── parser.py           # Universal chat format detector
├── requirements.txt
├── static/
│   └── index.html      # Full frontend (upload → analyze → chat)
├── profiles/           # Auto-created — stores FAISS indexes + profile JSON
└── uploads/            # Auto-created — temp storage
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Backend | Python 3.14, Flask, Flask-CORS |
| NLP | NLTK (VADER, tokenizer, stopwords) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | FAISS |
| Orchestration | LangChain |
| LLM | Groq / Anthropic / OpenAI |
| Frontend | HTML, CSS, JavaScript (no framework) |

---

## ⚠️ Notes

- First run downloads the embedding model (~90MB) — this is normal
- Delete the `profiles/` folder if you want to start fresh
- The more messages in your chat, the better the clone

---

## 📄 License

MIT

---

*Built as a semester project for Programming for Artificial Intelligence — BS Artificial Intelligence, The Superior University Lahore, Spring 2026.*
