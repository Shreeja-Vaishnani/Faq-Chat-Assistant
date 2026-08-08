# 💬 FAQ Chat Assistant

> An intelligent FAQ chatbot built with Python, Streamlit, and TF-IDF similarity matching — designed as a professional internship project.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56+-red?style=for-the-badge&logo=streamlit)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-purple?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

## 🖼️ Preview

> Run locally and open `http://localhost:8501` to see the full UI.

---

## ✨ Features

- 🔍 **TF-IDF Similarity Matching** — finds the best FAQ answer using bigram TF-IDF + cosine similarity
- 💬 **40+ FAQs** across 6 categories
- 🎨 **Professional Purple UI** — built with custom CSS in Streamlit
- 📊 **Confidence Score** — shows how confident the bot is in each answer
- 🏷️ **Category Badges** — Technical & Non-Technical grouping
- ⚠️ **Invalid Question Detection** — prompts user with helpful suggestions
- 💡 **Suggested Questions** — clickable quick-start prompts
- 📈 **Live Stats** — FAQs loaded, questions asked, topics covered
- 🧹 **Clear Chat** — reset conversation anytime

---

## 📂 Categories

| Category | Type |
|---|---|
| 🔐 Authentication | Technical |
| 📦 Order Tracking | Technical |
| 💳 Payment Error | Technical |
| 👤 Account Management | Non-Technical |
| 🚚 Shipping | Non-Technical |
| ↩️ Returns & Support | Non-Technical |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/faq-chat-assistant.git
cd faq-chat-assistant
```

### 2. Install dependencies
```bash
pip install nltk scikit-learn streamlit
```

### 3. Run the app
```bash
streamlit run faq_chatbot.py
```

Open your browser at **http://localhost:8501**

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.9+ | Core language |
| Streamlit | Web UI framework |
| scikit-learn | TF-IDF vectorizer & cosine similarity |
| NLTK | Tokenization & stopword removal |

---

## 📁 Project Structure

```
faq-chat-assistant/
├── faq_chatbot.py   # Main application
├── README.md        # Project documentation
└── .gitignore       # Ignored files
```

---

## 🔒 Security Notes

- This project uses **no external APIs** and **no API keys**
- All processing is done **locally** on your machine
- No user data is stored or transmitted

---

## 👨‍💻 Author

Built with ❤️ as an internship project.

---

## 📄 License

This project is licensed under the MIT License.
