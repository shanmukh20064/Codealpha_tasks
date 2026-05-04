# NovaMind — Smart Conversational Chatbot
A full-stack chatbot web application using Python Flask, NLP preprocessing, and Anthropic Claude AI.

---

## Project Structure

```
chatbot/
├── app.py                  ← Flask backend (NLP + API logic)
├── requirements.txt        ← Python dependencies
├── templates/
│   └── index.html          ← Frontend HTML (Jinja2 template)
└── static/
    ├── css/
    │   └── style.css       ← All styles
    └── js/
        └── chat.js         ← Frontend JavaScript
```

---

## Setup & Run

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your Anthropic API key
```bash
# On macOS/Linux:
export ANTHROPIC_API_KEY="your_api_key_here"

# On Windows (Command Prompt):
set ANTHROPIC_API_KEY=your_api_key_here

# On Windows (PowerShell):
$env:ANTHROPIC_API_KEY="your_api_key_here"
```
Get your API key at: https://console.anthropic.com

### 3. Run the server
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## NLP Pipeline (in app.py)

Every user message goes through this pipeline before a response is generated:

| Step | Function          | What it does                              |
|------|-------------------|-------------------------------------------|
| 1    | `normalize()`     | Converts text to lowercase                |
| 2    | `remove_punctuation()` | Strips `!`, `?`, `.`, `,`, etc.      |
| 3    | `tokenize()`      | Splits text into a list of word tokens    |
| 4    | `remove_stopwords()` | Filters out "the", "is", "a", etc.    |
| 5    | `detect_intent()` | Matches tokens to known keyword sets      |
| 6    | `call_claude()`   | AI fallback for unknown queries           |

---

## Intent Categories (Rule-based)

| Intent          | Example Phrases                          |
|-----------------|------------------------------------------|
| greeting        | hello, hi, hey, good morning             |
| how_are_you     | how are you, you doing, feeling well     |
| capabilities    | what can you do, tell me about yourself  |
| name            | what's your name, who are you            |
| bye             | goodbye, see you later, farewell         |
| thanks          | thank you, thanks, appreciate            |
| nlp_explanation | tokenization, nlp, preprocessing         |
| joke            | tell me a joke, make me laugh            |
| help            | help, how to use, guide                  |

For any other query → Claude AI is called automatically.

---

## API Endpoints

| Method | Endpoint | Description                              |
|--------|----------|------------------------------------------|
| GET    | `/`      | Serves the chat web interface            |
| POST   | `/chat`  | Processes a user message, returns reply  |
| POST   | `/clear` | Clears conversation history for session  |
| GET    | `/health`| Health check                             |

### POST /chat — Request body:
```json
{
  "message": "What is machine learning?",
  "session_id": "abc123"
}
```

### POST /chat — Response:
```json
{
  "text": "Machine learning is...",
  "source": "ai",
  "intent": "ai_response",
  "tokens": ["what", "is", "machine", "learning"],
  "filtered_tokens": ["machine", "learning"]
}
```

---

## Features

- Case-insensitive input handling
- Punctuation-tolerant natural language input
- Multi-turn conversation history (per session)
- Live NLP pipeline visualization in sidebar
- Message timestamps on every bubble
- Source badges: "Rule-based" vs "Claude AI"
- Chat statistics (total messages, AI calls, rule hits)
- Quick-prompt buttons in sidebar
- Scrollable chat with smooth animations
- Auto-resizing textarea input
- Responsive layout (sidebar hides on mobile)
