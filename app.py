"""
NovaMind Chatbot - Flask Backend
=================================
A smart chatbot using NLP preprocessing + Anthropic Claude AI.

Architecture:
  - NLP layer: tokenization, lowercasing, punctuation removal, stopword filtering
  - Rule-based layer: intent detection via keyword matching
  - AI layer: Anthropic Claude API for unknown/complex queries

Run:
  pip install flask flask-cors anthropic nltk
  python app.py
"""

import re
import random
import string
import anthropic
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# Anthropic client (uses ANTHROPIC_API_KEY env var automatically,
# or set it explicitly: anthropic.Anthropic(api_key="YOUR_KEY"))
client = anthropic.Anthropic()

# Per-session conversation history (keyed by session_id)
conversation_histories: dict[str, list] = {}

# ─────────────────────────────────────────────
# STOPWORDS
# ─────────────────────────────────────────────
STOPWORDS = {
    "i", "a", "an", "the", "is", "it", "in", "on", "at", "to", "and", "or",
    "but", "of", "for", "with", "my", "me", "do", "does", "can", "this",
    "that", "am", "are", "was", "were", "be", "been", "have", "has", "had",
    "will", "would", "should", "could", "may", "might", "shall", "so",
    "if", "then", "than", "as", "by", "from", "up", "about", "into",
    "through", "during", "before", "after", "above", "below", "between",
    "each", "here", "there", "when", "where", "why", "how", "all", "both",
    "few", "more", "most", "other", "some", "such", "no", "not", "only",
    "same", "too", "very", "just", "s", "t", "don", "they", "we", "he",
    "she", "you", "your", "his", "her", "its", "our", "their"
}

# ─────────────────────────────────────────────
# NLP MODULE
# ─────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase the input."""
    return text.lower().strip()

def remove_punctuation(text: str) -> str:
    """Remove all punctuation characters."""
    return re.sub(r"[^\w\s]", " ", text)

def tokenize(text: str) -> list[str]:
    """Split text into individual word tokens."""
    return text.split()

def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter out common stopwords that carry little semantic weight."""
    return [t for t in tokens if t not in STOPWORDS]

def get_response(user_input: str, session_id: str = "default") -> dict:
    """
    Main NLP pipeline + response router.

    Steps:
      1. Normalize (lowercase)
      2. Remove punctuation
      3. Tokenize
      4. Remove stopwords
      5. Match intent via keyword rules
      6. Fallback to Claude AI if no rule matches

    Returns:
      dict with keys: text, source, intent, tokens, filtered_tokens
    """
    # ── Step 1: Normalize ──
    normalized = normalize(user_input)

    # ── Step 2: Remove punctuation ──
    depunct = remove_punctuation(normalized)

    # ── Step 3: Tokenize ──
    tokens = tokenize(depunct)

    # ── Step 4: Remove stopwords ──
    filtered = remove_stopwords(tokens)

    # ── Step 5: Intent detection ──
    intent_match = detect_intent(filtered, normalized)

    if intent_match:
        response_text = random.choice(intent_match["responses"])
        return {
            "text": response_text,
            "source": "rule",
            "intent": intent_match["name"],
            "tokens": tokens,
            "filtered_tokens": filtered
        }

    # ── Step 6: AI fallback ──
    if not filtered:
        return {
            "text": "I'm not sure what you mean — could you rephrase that?",
            "source": "rule",
            "intent": "unknown",
            "tokens": tokens,
            "filtered_tokens": filtered
        }

    try:
        ai_reply = call_claude(user_input, session_id)
        return {
            "text": ai_reply,
            "source": "ai",
            "intent": "ai_response",
            "tokens": tokens,
            "filtered_tokens": filtered
        }
    except Exception as e:
        print(f"[Claude API Error] {e}")
        return {
            "text": "I'm having trouble connecting to my AI brain right now. Please try again in a moment.",
            "source": "rule",
            "intent": "error",
            "tokens": tokens,
            "filtered_tokens": filtered
        }


# ─────────────────────────────────────────────
# INTENT DEFINITIONS (Rule-based NLP)
# ─────────────────────────────────────────────

INTENTS = [
    {
        "name": "greeting",
        "keywords": ["hello", "hi", "hey", "howdy", "greetings", "sup",
                     "whats up", "good morning", "good afternoon", "good evening",
                     "morning", "evening", "afternoon"],
        "responses": [
            "Hello! Great to meet you. I'm NovaMind, your AI-powered assistant. How can I help you today?",
            "Hey there! 👋 I'm ready to help with any question you have.",
            "Hi! Welcome to NovaMind. I use NLP techniques to understand your messages intelligently. What can I do for you?"
        ]
    },
    {
        "name": "how_are_you",
        "keywords": ["how are you", "how do you do", "how are things", "you doing",
                     "feeling", "are you okay", "you alright", "doing well"],
        "responses": [
            "I'm doing great, thanks for asking! My NLP pipeline is running smoothly. How about you?",
            "Excellent! Processing queries and ready to help. What's on your mind?",
            "All systems go! I'm here and ready to assist you with anything you need."
        ]
    },
    {
        "name": "capabilities",
        "keywords": ["what can you do", "capabilities", "features", "help me with",
                     "what do you know", "tell me about yourself", "who are you",
                     "what are you", "abilities", "skills", "functions"],
        "responses": [
            (
                "Here's what I can do for you:\n\n"
                "🔤 **NLP Processing** — I tokenize, lowercase, and remove punctuation from every message\n"
                "🎯 **Intent Detection** — I recognize greetings, questions, commands, and more\n"
                "🤖 **AI Intelligence** — For complex queries, I use Claude AI for accurate answers\n"
                "💬 **Natural Language** — No rigid commands — just talk to me naturally!\n"
                "📜 **Chat History** — I remember our conversation context for better replies"
            )
        ]
    },
    {
        "name": "name",
        "keywords": ["your name", "who are you", "what are you called",
                     "whats your name", "call you", "name is", "called"],
        "responses": [
            "I'm NovaMind — a smart conversational chatbot combining NLP preprocessing with Claude AI.",
            "My name is NovaMind! I'm built with a Python/Flask backend and an AI-powered response engine."
        ]
    },
    {
        "name": "bye",
        "keywords": ["bye", "goodbye", "see you", "later", "take care",
                     "farewell", "quit", "exit", "cya", "good night", "night"],
        "responses": [
            "Goodbye! It was great chatting with you. Come back anytime! 👋",
            "See you later! Don't hesitate to return when you have more questions.",
            "Farewell! Have a wonderful day! 😊"
        ]
    },
    {
        "name": "thanks",
        "keywords": ["thank", "thanks", "thank you", "appreciate", "awesome",
                     "great job", "helpful", "perfect", "nice", "well done", "good job"],
        "responses": [
            "You're very welcome! Happy to help. 😊",
            "Glad I could help! Is there anything else you'd like to know?",
            "My pleasure! Feel free to ask me anything else anytime."
        ]
    },
    {
        "name": "nlp_explanation",
        "keywords": ["nlp", "natural language processing", "tokenization", "tokenize",
                     "tokenizer", "lowercase", "punctuation", "stopword",
                     "lemma", "stem", "preprocessing", "pipeline"],
        "responses": [
            (
                "Great question! Here's how my NLP pipeline works:\n\n"
                "1. **Lowercasing** — 'Hello World' → 'hello world'\n"
                "2. **Punctuation Removal** — 'How are you?' → 'how are you'\n"
                "3. **Tokenization** — 'hello world' → ['hello', 'world']\n"
                "4. **Stopword Filtering** — removes 'the', 'is', 'a', etc.\n"
                "5. **Intent Matching** — compares filtered tokens against keyword sets\n"
                "6. **AI Fallback** — unknown queries go to Claude AI\n\n"
                "This pipeline runs on every message you send!"
            )
        ]
    },
    {
        "name": "joke",
        "keywords": ["joke", "funny", "laugh", "humor", "humour",
                     "tell me something funny", "make me laugh", "comedy"],
        "responses": [
            "Why do programmers prefer dark mode?\n\nBecause light attracts bugs! 🐛",
            "A machine learning model walks into a bar.\nThe bartender asks: 'What'll it be?'\nThe model replies: 'Based on past data, probably a beer.' 🤖",
            "Why was the chatbot bad at relationships?\n\nIt kept saying 'I don't understand your input' every time feelings were involved. 😅"
        ]
    },
    {
        "name": "help",
        "keywords": ["help", "guide", "instructions", "how to use", "support",
                     "assist", "explain", "tutorial"],
        "responses": [
            (
                "Sure! Here's how to use NovaMind:\n\n"
                "• Just type any question or message naturally\n"
                "• I handle greetings, general questions, and more with built-in rules\n"
                "• For anything else, I'll call Claude AI to get you an accurate answer\n"
                "• You can ask me about coding, science, history, math — almost anything!\n\n"
                "Try asking: 'What is machine learning?' or 'Tell me a joke!'"
            )
        ]
    }
]


def detect_intent(filtered_tokens: list[str], full_text: str):
    """
    Match the user's input against known intent keyword sets.
    Checks both full-text substring matching and token overlap.
    Returns the matched intent dict or None.
    """
    for intent in INTENTS:
        # Full-text keyword check (handles multi-word phrases like "how are you")
        for kw in intent["keywords"]:
            if kw in full_text:
                return intent

        # Token-level keyword check
        for token in filtered_tokens:
            for kw in intent["keywords"]:
                if token == kw or (len(token) > 4 and token in kw):
                    return intent

    return None


# ─────────────────────────────────────────────
# CLAUDE AI LAYER
# ─────────────────────────────────────────────

def call_claude(user_message: str, session_id: str) -> str:
    """
    Send user message to Claude AI with full conversation history for context.
    Maintains per-session conversation history for multi-turn dialogue.
    """
    # Initialize history for new sessions
    if session_id not in conversation_histories:
        conversation_histories[session_id] = []

    history = conversation_histories[session_id]

    # Add the new user message
    history.append({"role": "user", "content": user_message})

    # Keep history bounded (last 20 messages = 10 turns)
    if len(history) > 20:
        history = history[-20:]
        conversation_histories[session_id] = history

    # Call Claude API
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=(
            "You are NovaMind, a smart and friendly conversational AI assistant. "
            "You are embedded in a chatbot application built with Python Flask and "
            "NLP techniques. Be concise, accurate, and helpful. Format responses "
            "with markdown where it aids clarity (bold for emphasis, bullet points "
            "for lists). Keep answers focused and under 250 words unless the topic "
            "genuinely requires more detail."
        ),
        messages=history
    )

    assistant_reply = response.content[0].text

    # Store assistant reply in history
    history.append({"role": "assistant", "content": assistant_reply})

    return assistant_reply


# ─────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main chat UI."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    POST /chat
    Body: { "message": "user text", "session_id": "abc123" }
    Returns: { "text": "...", "source": "rule|ai", "intent": "...", "tokens": [...], "filtered_tokens": [...] }
    """
    data = request.get_json()

    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field"}), 400

    user_message = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    if len(user_message) > 1000:
        return jsonify({"error": "Message too long (max 1000 chars)"}), 400

    result = get_response(user_message, session_id)
    return jsonify(result)


@app.route("/clear", methods=["POST"])
def clear_history():
    """
    POST /clear
    Body: { "session_id": "abc123" }
    Clears conversation history for the given session.
    """
    data = request.get_json()
    session_id = data.get("session_id", "default")
    conversation_histories.pop(session_id, None)
    return jsonify({"status": "cleared"})


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model": "claude-opus-4-5"})


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("NovaMind Chatbot starting on http://localhost:5000")
    app.run(debug=True, port=5000)
