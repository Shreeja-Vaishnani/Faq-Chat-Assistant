from __future__ import annotations

import csv
import html
import io
import json
import os
import string
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
from uuid import uuid4

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_SEARCH_HISTORY_PATH = Path(
    os.environ.get(
        "FAQ_ASSISTANT_SEARCH_HISTORY_FILE",
        str(Path(__file__).with_name("faq_search_history.json")),
    )
)


def get_faq_search_history_path() -> Path:
    return Path(
        os.environ.get(
            "FAQ_ASSISTANT_SEARCH_HISTORY_FILE",
            str(FAQ_SEARCH_HISTORY_PATH),
        )
    )

FAQ_DATA: List[dict] = [
    {
        "category": "Authentication",
        "question": "How do I reset my account password?",
        "answer": "Go to **Account Settings > Security** and select **Reset Password**. A reset link will be sent to your registered email within a few minutes.",
    },
    {
        "category": "Authentication",
        "question": "How do I enable two-factor authentication?",
        "answer": "Open **Account Settings > Security** and enable **Two-Factor Authentication**. You will receive a code by SMS or authenticator app.",
    },
    {
        "category": "Authentication",
        "question": "How can I recover a locked account?",
        "answer": "Use the **Forgot Password** option from the login page and follow the recovery link sent to your registered email.",
    },
    {
        "category": "Authentication",
        "question": "What should I do if I do not receive the verification email?",
        "answer": "Check your spam folder, verify the email address entered, and request a new verification email from **Account Settings**.",
    },
    {
        "category": "Authentication",
        "question": "How do I change my account security questions?",
        "answer": "Go to **Account Settings > Security** and select **Update Security Questions**. Save your answers and confirm your password.",
    },
    {
        "category": "Authentication",
        "question": "Can I sign in with Google or Apple?",
        "answer": "Yes, you can use social sign-in from the login page if your account is linked to Google or Apple credentials.",
    },
    {
        "category": "Authentication",
        "question": "How do I know if someone else accessed my account?",
        "answer": "Review your login history in **Account Settings > Activity** and enable notifications for new sign-ins.",
    },
    {
        "category": "Account Management",
        "question": "How do I update my profile information?",
        "answer": "Open **Account Settings > Profile**, update your details, and click **Save Changes**.",
    },
    {
        "category": "Account Management",
        "question": "How can I change my registered email address?",
        "answer": "Visit **Account Settings > Contact Info** and update your email. A verification link will be sent to confirm the new address.",
    },
    {
        "category": "Account Management",
        "question": "How do I delete my account?",
        "answer": "Go to **Account Settings > Privacy** and choose **Delete Account**. Follow the instructions and confirm the deletion.",
    },
    {
        "category": "Account Management",
        "question": "How do I update my communication preferences?",
        "answer": "In **Account Settings > Notifications**, select the email and SMS alerts you want to enable or disable.",
    },
    {
        "category": "Account Management",
        "question": "How do I change my display name?",
        "answer": "Open **Account Settings > Profile** and edit your display name. Save the changes to update your profile.",
    },
    {
        "category": "Account Management",
        "question": "How do I manage saved payment methods?",
        "answer": "Go to **Account Settings > Payments** to remove or update stored cards and payment options.",
    },
    {
        "category": "Account Management",
        "question": "Can I share my account with someone else?",
        "answer": "For security, accounts must not be shared. Add additional users through **Account Settings > Team** if collaboration is needed.",
    },
    {
        "category": "Order Tracking",
        "question": "Where is my order confirmation email?",
        "answer": "Check your inbox and spam or junk folder. Confirmation emails usually arrive within 5 minutes. If not received, verify your email address in account settings.",
    },
    {
        "category": "Order Tracking",
        "question": "How can I track my shipment?",
        "answer": "Go to **Orders > My Orders**, select your order, and click **Track Shipment** for real-time courier updates.",
    },
    {
        "category": "Order Tracking",
        "question": "Can I cancel or change my order?",
        "answer": "You can cancel or modify your order within 30 minutes of placement. Go to **Orders > Manage > Cancel/Edit**.",
    },
    {
        "category": "Order Tracking",
        "question": "What does order status 'Processing' mean?",
        "answer": "Processing means your order is being prepared for shipment. It will move to 'Shipped' once the carrier picks it up.",
    },
    {
        "category": "Order Tracking",
        "question": "How do I get an invoice for my order?",
        "answer": "Open **Orders > Invoice** and download the PDF or send it to your email.",
    },
    {
        "category": "Order Tracking",
        "question": "Why was my order split into multiple shipments?",
        "answer": "If items ship from different warehouses, your order may arrive in multiple packages. Tracking links are provided per shipment.",
    },
    {
        "category": "Order Tracking",
        "question": "Where can I see my delivery estimate?",
        "answer": "Delivery estimates are shown on the order details page and may update once the carrier scans your package.",
    },
    {
        "category": "Order Tracking",
        "question": "How do I change my shipping address?",
        "answer": "If your order has not shipped, edit your address in **Orders > Manage**. Once shipped, contact support immediately.",
    },
    {
        "category": "Payment Error",
        "question": "Why is my payment failing?",
        "answer": "Verify your card details, available funds, and expiry date. Try another payment method or contact your bank if the issue persists.",
    },
    {
        "category": "Payment Error",
        "question": "What payment methods do you accept?",
        "answer": "We accept **Credit/Debit Cards**, **Net Banking**, **UPI**, **Wallets**, and **Cash on Delivery**.",
    },
    {
        "category": "Payment Error",
        "question": "My card was charged but the order did not go through. What should I do?",
        "answer": "Check your order status and contact support with your transaction ID. If it was declined, your bank will reverse the hold within 3-5 business days.",
    },
    {
        "category": "Payment Error",
        "question": "Can I use a voucher or discount code with my order?",
        "answer": "Yes, apply the voucher on the checkout page before placing your order. Only one code can be used per purchase.",
    },
    {
        "category": "Payment Error",
        "question": "Why was my payment flagged as suspicious?",
        "answer": "Suspicious payments may be blocked for security. Confirm your details or try another payment method.",
    },
    {
        "category": "Payment Error",
        "question": "How can I save a card for future purchases?",
        "answer": "Choose **Save this card** during checkout or add it in **Account Settings > Payments**.",
    },
    {
        "category": "Payment Error",
        "question": "Do you support international cards?",
        "answer": "Yes, we support most international Visa and MasterCard payments. Your bank may charge currency conversion fees.",
    },
    {
        "category": "Payment Error",
        "question": "Why did my payment fail after I entered the correct OTP?",
        "answer": "This may happen if your bank declined the transaction. Try again or use a different payment method.",
    },
    {
        "category": "Shipping",
        "question": "How long does shipping take?",
        "answer": "Standard shipping takes 3-5 business days. Express shipping is available in 1-2 business days for select cities.",
    },
    {
        "category": "Shipping",
        "question": "How much does shipping cost?",
        "answer": "Free shipping is available on orders above ₹499. Standard shipping costs ₹49 and express shipping costs ₹99.",
    },
    {
        "category": "Shipping",
        "question": "Can I speed up my delivery?",
        "answer": "Choose express shipping at checkout if available for your address.",
    },
    {
        "category": "Shipping",
        "question": "Can I ship to a PO box?",
        "answer": "Some products can be shipped to a PO box. Check the shipping options at checkout.",
    },
    {
        "category": "Shipping",
        "question": "What happens if my package is delayed?",
        "answer": "If a delay occurs, tracking will update automatically. Contact support if the shipment is stalled for more than 2 business days.",
    },
    {
        "category": "Shipping",
        "question": "Do you offer same-day delivery?",
        "answer": "Same-day delivery is available for select cities and products. Choose the option at checkout if eligible.",
    },
    {
        "category": "Returns & Support",
        "question": "What is your return policy?",
        "answer": "We offer a 30-day hassle-free return policy. Items must be in original condition with tags attached. Start the process in **Orders > Return Item**.",
    },
    {
        "category": "Returns & Support",
        "question": "When will I receive my refund?",
        "answer": "Refunds are processed within 5-7 business days after the returned item is received and inspected.",
    },
    {
        "category": "Returns & Support",
        "question": "Can I exchange an item instead of returning it?",
        "answer": "Exchanges depend on stock availability. Select the exchange option during the return process if available.",
    },
    {
        "category": "Returns & Support",
        "question": "How do I start a return?",
        "answer": "Open **Orders > Return Item**, choose the item, select the reason, and print the return label.",
    },
    {
        "category": "Returns & Support",
        "question": "How do I contact customer support?",
        "answer": "Reach us by email at **support@example.com**, phone at **1800-XXX-XXXX**, or via live chat on our website.",
    },
    {
        "category": "Returns & Support",
        "question": "What should I do if I received the wrong item?",
        "answer": "Report the issue in **Orders > Help** and select **Wrong Item Received** so we can send a correction quickly.",
    },
    {
        "category": "Returns & Support",
        "question": "Do you offer support for bulk orders?",
        "answer": "Yes, contact our business support team through the **Bulk Orders** page for custom pricing and fulfillment.",
    },
]

SUGGESTED_QUESTIONS = [
    "How do I reset my account password?",
    "How can I track my shipment?",
    "What is your return policy?",
    "Why is my payment failing?",
    "How do I change my shipping address?",
    "How can I recover a locked account?",
    "What payment methods do you accept?",
    "How do I update my profile information?",
]

CATEGORY_ICONS = {
    "Authentication": "🔐",
    "Order Tracking": "📦",
    "Payment Error": "💳",
    "Account Management": "👤",
    "Shipping": "🚚",
    "Returns & Support": "↩️",
}

CATEGORY_GROUPS = {
    "Authentication": "Technical",
    "Order Tracking": "Technical",
    "Payment Error": "Technical",
    "Account Management": "Non-Technical",
    "Shipping": "Non-Technical",
    "Returns & Support": "Non-Technical",
}

CATEGORY_GROUP_ICONS = {
    "Technical": "💻",
    "Non-Technical": "🧩",
}


@dataclass
class FaqChatbot:
    threshold: float = 0.25

    def __post_init__(self) -> None:
        self._stopwords = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "but",
            "by",
            "can",
            "do",
            "for",
            "from",
            "has",
            "have",
            "how",
            "i",
            "in",
            "is",
            "it",
            "me",
            "of",
            "on",
            "or",
            "should",
            "that",
            "the",
            "their",
            "to",
            "was",
            "were",
            "what",
            "when",
            "where",
            "which",
            "with",
            "you",
            "your",
        }
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self._synonyms = {
            "pwd": "password",
            "passcode": "password",
            "signin": "sign in",
            "login": "sign in",
            "track": "tracking",
            "shipment": "shipping",
            "refund": "return",
            "charged": "payment",
            "cashback": "discount",
            "bill": "invoice",
            "damaged": "wrong item",
        }
        self._questions = [item["question"] for item in FAQ_DATA]
        self._answers = [item["answer"] for item in FAQ_DATA]
        self._categories = [item["category"] for item in FAQ_DATA]
        self._matrix = self._vectorizer.fit_transform(
            [self._preprocess(question) for question in self._questions]
        )

    @property
    def vocabulary_size(self) -> int:
        return len(self._vectorizer.get_feature_names_out())

    def _normalized_tokens(self, text: str) -> List[str]:
        tokens = [
            token
            for token in text.lower().replace("-", " ").replace("/", " ").split()
            if token
        ]
        normalized = [
            token.strip(string.punctuation)
            for token in tokens
            if token.strip(string.punctuation) not in self._stopwords
        ]
        return [
            self._synonyms.get(token, token)
            for token in normalized
            if token
        ]

    def _preprocess(self, text: str) -> str:
        return " ".join(self._normalized_tokens(text))

    def get_top_matches(self, query: str, limit: int = 3) -> List[dict]:
        if not query.strip():
            return []

        vector = self._vectorizer.transform([self._preprocess(query)])
        if not vector.nnz:
            return []
        scores = cosine_similarity(vector, self._matrix).flatten()
        ranked = scores.argsort()[::-1][:limit]

        return [
            {
                "question": self._questions[int(index)],
                "answer": self._answers[int(index)],
                "category": self._categories[int(index)],
                "score": float(scores[int(index)]),
            }
            for index in ranked
        ]

    def ask(self, query: str) -> Tuple[str, float, str, bool]:
        if not query.strip():
            return "", 0.0, "", True

        matches = self.get_top_matches(query, limit=1)
        if not matches:
            return "", 0.0, "", True
        best_match = matches[0]
        best_score = best_match["score"]

        if best_score < self.threshold:
            return "", best_score, "", True

        return (
            best_match["answer"],
            best_score,
            best_match["category"],
            False,
        )

    def explain(self, query: str) -> dict:
        normalized_tokens = self._normalized_tokens(query)
        vector = self._vectorizer.transform([" ".join(normalized_tokens)])
        feature_names = self._vectorizer.get_feature_names_out()
        feature_values = vector.toarray()[0]
        active_features = sorted(
            (
                (str(feature_names[index]), float(feature_values[index]))
                for index in feature_values.nonzero()[0]
            ),
            key=lambda feature: feature[1],
            reverse=True,
        )
        matches = self.get_top_matches(query, limit=3)

        return {
            "normalized_tokens": normalized_tokens,
            "query_features": [feature for feature, _ in active_features[:6]],
            "matches": matches,
            "threshold": self.threshold,
            "vocabulary_size": len(feature_names),
        }


def get_current_time() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def similarity_color(score: float) -> str:
    if score >= 0.7:
        return "#22C55E"
    if score >= 0.4:
        return "#F59E0B"
    return "#EF4444"


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Poppins', sans-serif;
            color: #1e1b4b;
            background: #f5f3ff;
        }

        .stApp { background: linear-gradient(160deg, #f5f3ff 0%, #ede9fe 50%, #ddd6fe 100%); }

        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 100%;
        }

        .header-card {
            background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 50%, #4f46e5 100%);
            border-radius: 32px;
            padding: 36px 40px;
            box-shadow: 0 24px 60px rgba(109, 40, 217, 0.35);
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
        }

        .header-card::before {
            content: '';
            position: absolute;
            top: -60px; right: -60px;
            width: 220px; height: 220px;
            background: rgba(255,255,255,0.07);
            border-radius: 50%;
        }

        .header-card::after {
            content: '';
            position: absolute;
            bottom: -40px; left: -40px;
            width: 160px; height: 160px;
            background: rgba(255,255,255,0.05);
            border-radius: 50%;
        }

        .title-large {
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin-bottom: 0.4rem;
            color: #ffffff;
            text-shadow: 0 2px 12px rgba(0,0,0,0.15);
        }

        .subtitle {
            color: #ddd6fe;
            line-height: 1.7;
            font-size: 1rem;
            margin-bottom: 16px;
            font-weight: 400;
        }

        .highlight-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(255,255,255,0.18);
            color: #ffffff;
            border-radius: 999px;
            padding: 10px 20px;
            font-size: 0.88rem;
            border: 1px solid rgba(255,255,255,0.3);
            margin-top: 8px;
            font-weight: 500;
            backdrop-filter: blur(8px);
        }

        .message-user, .message-bot, .message-error {
            border-radius: 20px;
            padding: 18px 22px;
            margin-bottom: 16px;
            max-width: 80%;
            line-height: 1.75;
            font-size: 0.94rem;
        }

        .message-user {
            background: linear-gradient(135deg, #7c3aed, #6d28d9);
            color: white;
            margin-left: auto;
            box-shadow: 0 12px 32px rgba(109, 40, 217, 0.3);
            border-bottom-right-radius: 6px;
        }

        .message-bot {
            background: #ffffff;
            border: 1.5px solid #ddd6fe;
            color: #1e1b4b;
            box-shadow: 0 8px 24px rgba(109, 40, 217, 0.08);
            border-bottom-left-radius: 6px;
        }

        .message-error {
            background: #fff7ed;
            border: 1.5px solid #fed7aa;
            border-left: 4px solid #f97316;
            color: #7c2d12;
            border-radius: 16px;
        }

        .message-meta {
            color: #a78bfa;
            font-size: 0.75rem;
            margin-top: 10px;
            font-weight: 500;
        }

        .message-user .message-meta { color: #c4b5fd; }

        .category-tag {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #ede9fe;
            color: #6d28d9;
            border-radius: 999px;
            padding: 5px 14px;
            font-size: 0.76rem;
            margin-bottom: 10px;
            font-weight: 700;
            border: 1px solid #c4b5fd;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        }

        .confidence-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: #f5f3ff;
            border-radius: 999px;
            padding: 5px 14px;
            font-size: 0.76rem;
            color: #7c3aed;
            margin-top: 12px;
            border: 1px solid #ddd6fe;
            font-weight: 600;
        }

        .panel-card {
            background: #ffffff;
            border: 1.5px solid #ddd6fe;
            border-radius: 24px;
            padding: 24px;
            box-shadow: 0 10px 30px rgba(109, 40, 217, 0.07);
        }

        .panel-title {
            color: #4c1d95;
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
            letter-spacing: -0.01em;
        }

        .chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #ede9fe;
            border: 1px solid #c4b5fd;
            color: #6d28d9;
            border-radius: 999px;
            padding: 9px 16px;
            margin: 4px 4px 4px 0;
            cursor: pointer;
            font-size: 0.82rem;
            font-weight: 500;
            transition: all 0.2s ease;
        }

        .chip:hover {
            transform: translateY(-2px);
            background: #ddd6fe;
            box-shadow: 0 6px 16px rgba(109,40,217,0.15);
        }

        div[data-testid="stTextInput"] input {
            border-radius: 16px !important;
            border: 2px solid #ddd6fe !important;
            background: #faf5ff !important;
            color: #1e1b4b !important;
            padding: 16px 20px !important;
            font-size: 0.95rem !important;
            font-family: 'Poppins', sans-serif !important;
        }

        div[data-testid="stTextInput"] input:focus {
            outline: none !important;
            border-color: #7c3aed !important;
            box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.12) !important;
        }

        div[data-testid="stButton"] button {
            border-radius: 14px !important;
            padding: 12px 20px !important;
            font-weight: 700 !important;
            font-family: 'Poppins', sans-serif !important;
            background: linear-gradient(135deg, #7c3aed, #6d28d9) !important;
            color: white !important;
            border: none !important;
            box-shadow: 0 8px 20px rgba(109, 40, 217, 0.25) !important;
            transition: all 0.2s ease !important;
            font-size: 0.88rem !important;
        }

        div[data-testid="stButton"] button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 12px 28px rgba(109, 40, 217, 0.35) !important;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #4c1d95 0%, #3b0764 100%) !important;
        }

        section[data-testid="stSidebar"] * { color: #ede9fe !important; }

        section[data-testid="stSidebar"] div[data-testid="stButton"] button {
            background: rgba(255,255,255,0.12) !important;
            border: 1px solid rgba(255,255,255,0.2) !important;
            box-shadow: none !important;
            color: white !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
            background: rgba(255,255,255,0.22) !important;
        }

        .footer-note {
            color: #7c3aed;
            font-size: 0.83rem;
            margin-top: 1rem;
            font-weight: 500;
        }

        .stApp { background: #f3f6fa; }
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3 {
            color: #0f172a !important;
        }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
            color: #334155 !important;
        }
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
            color: #64748b !important;
        }
        .header-card {
            background: linear-gradient(120deg, #0b1220 0%, #14253a 65%, #0e3a4a 100%);
            border: 1px solid #20354b;
            border-radius: 22px;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.18);
        }
        .header-card .title-large { color: #f8fafc; }
        .header-card .subtitle { color: #cbd5e1; }
        .highlight-pill {
            background: rgba(8, 145, 178, 0.2);
            color: #cffafe;
            border-color: rgba(103, 232, 249, 0.35);
        }
        .panel-card, .message-bot {
            border-color: #dbe4ee;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        }
        .message-user {
            background: linear-gradient(135deg, #0e7490, #155e75);
            box-shadow: 0 8px 20px rgba(14, 116, 144, 0.18);
        }
        .category-tag, .confidence-pill {
            background: #ecfeff;
            color: #0e7490;
            border-color: #a5f3fc;
        }
        div[data-testid="stButton"] button {
            background: linear-gradient(135deg, #0e7490, #155e75) !important;
            box-shadow: 0 6px 16px rgba(14, 116, 144, 0.18) !important;
        }
        div[data-testid="stButton"] button p,
        div[data-testid="stFormSubmitButton"] button p {
            color: #ffffff !important;
        }
        div[data-testid="stFormSubmitButton"] button {
            background: linear-gradient(135deg, #0e7490, #155e75) !important;
            color: #ffffff !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1220 0%, #14253a 100%) !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button {
            background: rgba(255,255,255,0.12) !important;
        }
        div[data-testid="stTextInput"] input {
            background: #ffffff !important;
            border-color: #cbd5e1 !important;
        }
        div[data-testid="stTextInput"] input::placeholder {
            color: #64748b !important;
            opacity: 1;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border-color: #dbe4ee;
            border-radius: 18px;
        }
        div[data-testid="stProgress"] > div > div {
            background-color: #0891b2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_bot_message(
    content: str,
    category: str,
    score: float,
    time_label: str,
    message_index: int,
    message: dict,
) -> None:
    group_name = CATEGORY_GROUPS.get(category, "General")
    group_icon = CATEGORY_GROUP_ICONS.get(group_name, "🤖")
    similarity_pct = int(score * 100)
    if category:
        category_html = (
            f'<div class="category-tag">{group_icon} {group_name}: {category}</div>'
        )
    else:
        category_html = ""

    with st.container(border=True):
        if category_html:
            st.markdown(category_html, unsafe_allow_html=True)
        st.markdown(content)
        st.markdown(
            f'<span class="confidence-pill" style="border-color:{similarity_color(score)}; '
            f'color:{similarity_color(score)};">FAQ similarity: {similarity_pct}%</span>',
            unsafe_allow_html=True,
        )
        st.caption(time_label)
    if message.get("feedback"):
        st.caption(f"Thanks for your feedback: {message['feedback']}")
    else:
        feedback_key = f"feedback_rating_{message_index}"
        st.radio(
            "Rate this answer",
            ["👍 Helpful", "👎 Not helpful"],
            index=None,
            key=feedback_key,
            horizontal=False,
            label_visibility="collapsed",
            on_change=record_message_feedback,
            args=(message_index, feedback_key),
        )


def record_message_feedback(message_index: int, feedback_key: str) -> None:
    messages = st.session_state.messages
    selected_feedback = st.session_state.get(feedback_key)
    if (
        0 <= message_index < len(messages)
        and messages[message_index]["role"] == "bot"
        and selected_feedback
    ):
        messages[message_index]["feedback"] = (
            "Helpful" if selected_feedback == "👍 Helpful" else "Not helpful"
        )


def queue_question(question: str | None = None) -> None:
    submitted = question or st.session_state.get("user_input", "")
    submitted = submitted.strip()
    if submitted:
        st.session_state.pending_question = submitted
        st.session_state.user_input = ""


def delete_conversation_history() -> None:
    st.session_state.messages = []
    st.session_state.pending_question = ""
    st.session_state.user_input = ""
    st.session_state.confirm_delete_history = False


def load_faq_search_history() -> List[dict]:
    history_path = get_faq_search_history_path()
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return []

    if not isinstance(history, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("id"), str)
        or not isinstance(item.get("query"), str)
        or not isinstance(item.get("time"), str)
        for item in history
    ):
        return []
    return history


def save_faq_search_history(history: List[dict]) -> None:
    history_path = get_faq_search_history_path()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def record_faq_search(query: str, source: str) -> None:
    query = query.strip()
    if not query:
        return

    history = load_faq_search_history()
    history.insert(
        0,
        {
            "id": uuid4().hex,
            "query": query,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "source": source,
        },
    )
    save_faq_search_history(history)
    st.session_state.faq_search_history = history


def submit_faq_search() -> None:
    query = st.session_state.get("faq_search_input", "").strip()
    if not query:
        return

    record_faq_search(query, source="faq")
    st.session_state.faq_active_search = query


def delete_faq_search(search_id: str) -> None:
    history = load_faq_search_history()
    history = [
        item
        for item in history
        if item["id"] != search_id
    ]
    save_faq_search_history(history)
    st.session_state.faq_search_history = history


def repeat_faq_search(search_id: str) -> None:
    search = next(
        (
            item
            for item in st.session_state.faq_search_history
            if item["id"] == search_id
        ),
        None,
    )
    if search:
        if search.get("source") == "chat":
            st.session_state.pending_question = search["query"]
            st.session_state.user_input = ""
            st.session_state.faq_active_search = ""
        else:
            st.session_state.faq_search_input = search["query"]
            st.session_state.faq_active_search = search["query"]


def render_nlp_inspector(analysis: dict, response_number: int) -> None:
    if not analysis:
        return

    with st.expander(f"Inspect NLP match · response {response_number}"):
        st.caption(
            "Cosine similarity is a lexical match score, not a probability or a measure of truth."
        )
        st.write("**Normalized tokens**")
        st.code(" · ".join(analysis.get("normalized_tokens", [])) or "(none)")
        st.write("**Active TF-IDF features**")
        st.code(
            ", ".join(analysis.get("query_features", []))
            or "(no FAQ vocabulary overlap)"
        )
        st.write(
            f"**Decision threshold:** "
            f"{analysis.get('threshold', 0.0):.2f} cosine similarity"
        )
        candidates = [
            match for match in analysis.get("matches", []) if match["score"] >= 0.08
        ]
        if candidates:
            st.write("**Top FAQ candidates**")
            for match in candidates:
                st.markdown(
                    f"**{match['question']}**  \n"
                    f"{CATEGORY_ICONS.get(match['category'], '•')} {match['category']} "
                    f"· {int(match['score'] * 100)}% cosine similarity"
                )
                st.progress(max(0.0, min(match["score"], 1.0)))
        else:
            st.caption("No meaningful overlap with the FAQ vocabulary was found.")


def render_user_message(content: str, time_label: str) -> None:
    st.markdown(
        f"""
        <div class="message-user">
            <div>{html.escape(content)}</div>
            <div class="message-meta">{time_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error_message(time_label: str) -> None:
    st.markdown(
        f"""
        <div class="message-error">
            <div style="font-weight:700; margin-bottom: 8px; color:#f97316; font-size:1rem;">No reliable FAQ match</div>
            <div style="color:#7c2d12;">The current FAQ index did not find a close enough match. Try rephrasing with a product, order, account, payment, shipping, or returns keyword.</div>
            <div style="margin-top: 12px; color:#9a3412; font-size:0.88rem;">The assistant uses a threshold rather than inventing an answer.</div>
            <div class="message-meta">{time_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="panel-card" style="border:none; box-shadow:none; background:transparent; padding:0;">
            <div class="panel-title">Welcome to the FAQ retrieval assistant</div>
            <p style="color:#475569; line-height:1.75; margin:0; font-size:0.95rem;">
                Ask a natural-language question. The NLP pipeline normalizes your text, ranks the FAQ knowledge base, and only responds when the best match clears its threshold.
            </p>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:1rem; margin-top:16px;">
                <div style="padding:16px; background:#f8fafc; border:1px solid #dbe4ee; border-radius:16px;">
                    <div style="font-weight:700; color:#0e7490; margin-bottom:8px;">TECHNICAL SUPPORT</div>
                    <ul style="color:#334155; margin:8px 0 0 20px; line-height:1.9; font-size:0.92rem;">
                        <li>Authentication</li>
                        <li>Order Tracking</li>
                        <li>Payment Error</li>
                    </ul>
                </div>
                <div style="padding:16px; background:#f8fafc; border:1px solid #dbe4ee; border-radius:16px;">
                    <div style="font-weight:700; color:#0e7490; margin-bottom:8px;">CUSTOMER SUPPORT</div>
                    <ul style="color:#334155; margin:8px 0 0 20px; line-height:1.9; font-size:0.92rem;">
                        <li>Account Management</li>
                        <li>Shipping</li>
                        <li>Returns &amp; Support</li>
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat(messages: List[dict]) -> None:
    for index, message in enumerate(messages):
        if message["role"] == "user":
            render_user_message(message["content"], message["time"])
        else:
            if message.get("is_fallback"):
                render_error_message(message["time"])
            else:
                render_bot_message(
                    message["content"],
                    message.get("category", ""),
                    message.get("score", 0.0),
                    message["time"],
                    index,
                    message,
                )
            render_nlp_inspector(message.get("analysis", {}), index // 2 + 1)


def main() -> None:
    st.set_page_config(
        page_title="FAQ Assistant",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_styles()

    if "bot" not in st.session_state:
        st.session_state.bot = FaqChatbot()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    if "confirm_delete_history" not in st.session_state:
        st.session_state.confirm_delete_history = False
    persisted_search_history = load_faq_search_history()
    if "faq_search_history" not in st.session_state:
        st.session_state.faq_search_history = persisted_search_history
    else:
        session_search_history = st.session_state.faq_search_history
        st.session_state.faq_search_history = (
            persisted_search_history
            if persisted_search_history or not session_search_history
            else session_search_history
        )
    if "faq_active_search" not in st.session_state:
        st.session_state.faq_active_search = ""

    bot: FaqChatbot = st.session_state.bot
    if st.session_state.pending_question:
        query = st.session_state.pending_question
        st.session_state.pending_question = ""
        record_faq_search(query, source="chat")
        timestamp = get_current_time()
        answer, score, category, is_fallback = bot.ask(query)
        analysis = bot.explain(query)
        st.session_state.messages.extend(
            [
                {"role": "user", "content": query, "time": timestamp},
                {
                    "role": "bot",
                    "content": answer,
                    "score": score,
                    "category": category,
                    "is_fallback": is_fallback,
                    "time": timestamp,
                    "feedback": "",
                    "analysis": analysis,
                },
            ]
        )

    total_questions = sum(
        message["role"] == "user" for message in st.session_state.messages
    )
    categories_covered = len(
        {
            message.get("category")
            for message in st.session_state.messages
            if message.get("category")
        }
    )
    feedback_count = sum(
        bool(message.get("feedback"))
        for message in st.session_state.messages
        if message["role"] == "bot"
    )

    with st.sidebar:
        st.markdown("### NLP ENGINE")
        st.success("ONLINE · LOCAL RETRIEVAL")
        st.metric("FAQs available", len(FAQ_DATA))
        st.metric("Topics covered", categories_covered)
        st.metric("Questions asked", total_questions)
        st.metric("Feedback received", feedback_count)
        st.caption(f"TF-IDF vocabulary: {bot.vocabulary_size:,} features")
        st.caption(
            f"Unigram + bigram retrieval · answer threshold {bot.threshold:.2f}"
        )

        st.markdown("### Category coverage")
        category_counts = {
            category: sum(
                1
                for message in st.session_state.messages
                if message.get("category") == category
            )
            for category in sorted({faq["category"] for faq in FAQ_DATA})
        }
        for category, count in category_counts.items():
            st.caption(f"{CATEGORY_ICONS.get(category, '•')} {category}")
            st.progress(min(count / max(total_questions, 1), 1.0))

        with st.expander(
            "Find a support answer",
            expanded=bool(st.session_state.faq_active_search),
        ):
            st.caption(
                "Search the built-in FAQ questions and answers."
            )
            with st.form(key="faq_search_form", clear_on_submit=True):
                st.text_input(
                    "Find a FAQ by keyword",
                    placeholder="e.g. refund, password, shipping",
                    key="faq_search_input",
                )
                st.form_submit_button(
                    "Search FAQs",
                    on_click=submit_faq_search,
                    use_container_width=True,
                )

            active_search = st.session_state.faq_active_search
            visible_faqs = FAQ_DATA
            if active_search:
                query = active_search.casefold()
                visible_faqs = [
                    faq
                    for faq in FAQ_DATA
                    if query in faq["question"].casefold()
                    or query in faq["answer"].casefold()
                ]
                st.caption(
                    f"{len(visible_faqs)} FAQ results for '{active_search}'."
                )
            else:
                st.caption(
                    f"Browse the {len(FAQ_DATA)} built-in FAQs or search by keyword."
                )

            if not visible_faqs:
                st.caption("No FAQs matched this search.")
            for faq in visible_faqs[:5]:
                st.markdown(
                    f"**{CATEGORY_ICONS.get(faq['category'], '•')} "
                    f"{faq['question']}**"
                )
                st.caption(faq["answer"])
            if len(visible_faqs) > 5:
                st.caption(
                    f"Showing the first 5 of {len(visible_faqs)} results. "
                    "Add another keyword to narrow the list."
                )

        with st.expander(
            f"FAQ search history ({len(st.session_state.faq_search_history)})",
            expanded=bool(st.session_state.faq_search_history),
        ):
            st.caption(
                "Questions submitted in chat and searches from Find a support answer. Replay or delete an entry."
            )
            if not st.session_state.faq_search_history:
                st.caption("Your FAQ searches will appear here.")
            for search in st.session_state.faq_search_history:
                st.markdown(f"**{search['query']}**")
                st.caption(search["time"])
                replay_col, delete_col = st.columns(2)
                replay_col.button(
                    "Search again",
                    key=f"repeat_faq_search_{search['id']}",
                    on_click=repeat_faq_search,
                    args=(search["id"],),
                    use_container_width=True,
                )
                delete_col.button(
                    "Delete",
                    key=f"delete_faq_search_{search['id']}",
                    on_click=delete_faq_search,
                    args=(search["id"],),
                    use_container_width=True,
                )

        st.markdown("### Conversation exports")
        if st.session_state.messages:
            export_lines = [
                "FAQ NLP Assistant - Conversation Export",
                f"Exported: {datetime.now().strftime('%Y-%m-%d %I:%M %p')}",
                "",
            ]
            for message in st.session_state.messages:
                role = "User" if message["role"] == "user" else "Assistant"
                export_lines.append(f"[{message['time']}] {role}: {message['content']}")
                if message.get("feedback"):
                    export_lines.append(f"  Feedback: {message['feedback']}")
            conversation_text = "\n".join(export_lines)
            st.download_button(
                "Export transcript (.txt)",
                conversation_text,
                file_name="faq_nlp_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
            csv_buffer = io.StringIO()
            writer = csv.writer(csv_buffer)
            writer.writerow(
                ["Time", "Role", "Content", "Category", "Cosine similarity", "Feedback"]
            )
            for message in st.session_state.messages:
                writer.writerow(
                    [
                        message["time"],
                        message["role"],
                        message["content"],
                        message.get("category", ""),
                        message.get("score", ""),
                        message.get("feedback", ""),
                    ]
                )
            st.download_button(
                "Export analytics (.csv)",
                csv_buffer.getvalue(),
                file_name="faq_nlp_analytics.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("No conversation data to export.")

        st.markdown("### Conversation history")
        st.caption(
            "This session is not stored in a database. You can remove its messages here."
        )
        if st.session_state.messages:
            st.checkbox(
                "I understand this permanently clears this session's conversation",
                key="confirm_delete_history",
            )
            st.button(
                "Delete conversation history",
                key="delete_history",
                on_click=delete_conversation_history,
                disabled=not st.session_state.confirm_delete_history,
                use_container_width=True,
            )
        else:
            st.caption("No conversation history to delete.")

    st.markdown(
        """
        <div class="header-card">
            <div class="title-large">FAQ Assistant</div>
            <div class="subtitle">
                Explainable FAQ retrieval for account, order, payment, shipping, and returns support.
            </div>
            <div class="highlight-pill">LOCAL NLP &nbsp;·&nbsp; TF-IDF RETRIEVAL &nbsp;·&nbsp; 6 SUPPORT CATEGORIES</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.messages:
        render_chat(st.session_state.messages)
    else:
        render_welcome()

    with st.form(key="chat_form", clear_on_submit=True):
        st.text_input(
            "Ask a question",
            placeholder="For example: I was charged but my order failed",
            key="user_input",
        )
        st.form_submit_button(
            "Analyze question",
            on_click=queue_question,
            use_container_width=True,
        )

    st.markdown("**Try a sample query**")

    suggestions_columns = st.columns(2)
    with suggestions_columns[0]:
        for index, question in enumerate(SUGGESTED_QUESTIONS[:3]):
            st.button(
                question,
                key=f"suggest_{index}",
                on_click=queue_question,
                args=(question,),
                use_container_width=True,
            )
    with suggestions_columns[1]:
        for index, question in enumerate(SUGGESTED_QUESTIONS[3:], start=3):
            st.button(
                question,
                key=f"suggest_{index}",
                on_click=queue_question,
                args=(question,),
                use_container_width=True,
            )

    st.caption(
        "Tip: Try paraphrasing your question if the closest FAQ match is below the decision threshold."
    )


if __name__ == "__main__":
    main()
