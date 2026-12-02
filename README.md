# FAQ Chat Assistant

A Streamlit FAQ chatbot that finds relevant answers using TF-IDF and cosine similarity. It explains its matches and abstains when a question is outside the FAQ knowledge base.

## Features

- Natural-language question matching across FAQ categories
- Match scores, top candidate answers, and an explanation of the NLP pipeline
- A configurable similarity threshold for out-of-scope questions
- Separate FAQ search, chat feedback, and conversation controls
- Session statistics and transcript/CSV exports
- Persistent local search history with replay and individual deletion
- Runs locally without external APIs

## Requirements

- Python 3.9 or newer
- pip

## Run locally

1. Clone the repository and enter its folder:

   ```powershell
   git clone https://github.com/Shreeja-Vaishnani/Faq-Chat-Assistant.git
   cd Faq-Chat-Assistant
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux, activate it with `source .venv/bin/activate`.

3. Install dependencies and start the app:

   ```powershell
   python -m pip install -r requirements.txt
   streamlit run faq_chatbot.py
   ```

4. Open the local URL printed by Streamlit (usually <http://localhost:8501>).

## Run tests

```powershell
python -m unittest test_faq_chatbot.py
```

## How matching works

The app normalizes each question, builds unigram and bigram TF-IDF features, and ranks FAQ questions by cosine similarity. It returns the best answer only when the score meets the configured threshold; otherwise, it prompts the user to try a question covered by the FAQ. The match score is a lexical similarity measure, not a probability.

## Privacy and local data

The app does not call external APIs. Search history is saved to `faq_search_history.json` beside the application by default; that file is excluded from Git. Set `FAQ_ASSISTANT_SEARCH_HISTORY_FILE` to use a different local file path. Chat messages are held in the Streamlit session.

## Project files

| File | Purpose |
|---|---|
| `faq_chatbot.py` | Streamlit app, FAQ data, and matching logic |
| `requirements.txt` | Python package dependencies |
| `test_faq_chatbot.py` | Automated tests |
| `.gitignore` | Excludes local environments, caches, and search history |
