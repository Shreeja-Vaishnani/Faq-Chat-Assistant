from __future__ import annotations

import string
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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


def ensure_nltk_data() -> None:
    resources = [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]

    for resource, resource_path in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource, quiet=True)


@dataclass
class FaqChatbot:
    threshold: float = 0.25

    def __post_init__(self) -> None:
        ensure_nltk_data()
        self._stopwords = set(stopwords.words("english"))
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self._questions = [item["question"] for item in FAQ_DATA]
        self._answers = [item["answer"] for item in FAQ_DATA]
        self._categories = [item["category"] for item in FAQ_DATA]
        self._matrix = self._vectorizer.fit_transform(
            [self._preprocess(question) for question in self._questions]
        )

    def _preprocess(self, text: str) -> str:
        tokens = word_tokenize(text.lower())
        normalized = [
            token
            for token in tokens
            if token not in string.punctuation and token not in self._stopwords
        ]
        return " ".join(normalized)

    def ask(self, query: str) -> Tuple[str, float, str, bool]:
        if not query.strip():
            return "", 0.0, "", True

        vector = self._vectorizer.transform([self._preprocess(query)])
        scores = cosine_similarity(vector, self._matrix).flatten()
        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        if best_score < self.threshold:
            return "", best_score, "", True

        return (
            self._answers[best_index],
            best_score,
            self._categories[best_index],
            False,
        )


def get_current_time() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def confidence_color(score: float) -> str:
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_bot_message(content: str, category: str, score: float, time_label: str) -> None:
    icon = CATEGORY_ICONS.get(category, "🤖")
    group_name = CATEGORY_GROUPS.get(category, "General")
    group_icon = CATEGORY_GROUP_ICONS.get(group_name, "🤖")
    confidence_pct = int(score * 100)
    if category:
        category_html = (
            f'<div class="category-tag">{group_icon} {group_name}: {category}</div>'
        )
    else:
        category_html = ""

    st.markdown(
        f"""
        <div class="message-bot">
            {category_html}
            <div>{content}</div>
            <div class="confidence-pill" style="border-color:{confidence_color(score)}; color:{confidence_color(score)};">
                Confidence: {confidence_pct}%
            </div>
            <div class="message-meta">{time_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_user_message(content: str, time_label: str) -> None:
    st.markdown(
        f"""
        <div class="message-user">
            <div>{content}</div>
            <div class="message-meta">{time_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error_message(time_label: str) -> None:
    st.markdown(
        f"""
        <div class="message-error">
            <div style="font-weight:700; margin-bottom: 8px; color:#f97316; font-size:1rem;">⚠️ Invalid Question</div>
            <div style="color:#7c2d12;">Please ask a valid question related to Authentication, Order Tracking, Payment Error, Account Management, Shipping, or Returns &amp; Support.</div>
            <div style="margin-top: 12px; color:#9a3412; font-size:0.88rem;">💡 Try one of the suggested questions below.</div>
            <div class="message-meta">{time_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="panel-card" style="border:none; box-shadow:none; background:transparent; padding:0;">
            <div class="panel-title">👋 Welcome to FAQ Chat Assistant</div>
            <p style="color:#6d28d9; line-height:1.75; margin:0; font-size:0.95rem;">
                Ask questions across technical and non-technical support topics. The bot will match your query to the best FAQ answer.
            </p>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:1rem; margin-top:16px;">
                <div style="padding:16px; background:#f5f3ff; border:1.5px solid #ddd6fe; border-radius:20px;">
                    <div style="font-weight:700; color:#6d28d9; margin-bottom:8px;">💻 Technical</div>
                    <ul style="color:#4c1d95; margin:8px 0 0 20px; line-height:1.9; font-size:0.92rem;">
                        <li>Authentication</li>
                        <li>Order Tracking</li>
                        <li>Payment Error</li>
                    </ul>
                </div>
                <div style="padding:16px; background:#f5f3ff; border:1.5px solid #ddd6fe; border-radius:20px;">
                    <div style="font-weight:700; color:#6d28d9; margin-bottom:8px;">🧩 Non-Technical</div>
                    <ul style="color:#4c1d95; margin:8px 0 0 20px; line-height:1.9; font-size:0.92rem;">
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
    for message in messages:
        if message["role"] == "user":
            render_user_message(message["content"], message["time"])
        elif message.get("is_fallback"):
            render_error_message(message["time"])
        else:
            render_bot_message(
                message["content"],
                message.get("category", ""),
                message.get("score", 0.0),
                message["time"],
            )


def main() -> None:
    st.set_page_config(
        page_title="FAQ Chat Assistant",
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

    bot: FaqChatbot = st.session_state.bot
    total_questions = len(st.session_state.messages) // 2
    categories_covered = len(
        {
            message.get("category")
            for message in st.session_state.messages
            if message.get("category")
        }
    )

    st.markdown(
        """
        <div class="header-card">
            <div class="title-large">💬 FAQ Chat Assistant</div>
            <div class="subtitle">
                Your intelligent support companion — ask anything about orders, payments, shipping, returns, or your account.
            </div>
            <div class="highlight-pill">✦ Smart Matching &nbsp;·&nbsp; ✦ Instant Answers &nbsp;·&nbsp; ✦ 6 Categories</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.messages:
        render_chat(st.session_state.messages)
    else:
        render_welcome()

    with st.container():
        with st.form(key="chat_form", clear_on_submit=False):
            user_input = st.text_input(
                "Ask a question",
                value="",
                placeholder="Type your question here...",
                label_visibility="collapsed",
                key="user_input",
            )
            send_button = st.form_submit_button("Send message")

            if send_button or st.session_state.pending_question:
                query = st.session_state.pending_question or user_input.strip()
                if query:
                    timestamp = get_current_time()
                    st.session_state.messages.append(
                        {"role": "user", "content": query, "time": timestamp}
                    )
                    with st.spinner("Analyzing your question…"):
                        time.sleep(0.45)
                        answer, score, category, is_fallback = bot.ask(query)

                    st.session_state.messages.append(
                        {
                            "role": "bot",
                            "content": answer if answer else "",
                            "score": score,
                            "category": category,
                            "is_fallback": is_fallback,
                            "time": timestamp,
                        }
                    )
                    st.session_state.pending_question = ""

    st.markdown(
        """
        <div class="panel-card" style="margin-top:18px;">
            <div class="panel-title">💬 Suggested Questions</div>
            <p style="color:#6d28d9; margin:0 0 12px 0; line-height:1.8; font-size:0.9rem;">
                Click any question below for an instant answer.
            </p>
        """,
        unsafe_allow_html=True,
    )

    suggestions_columns = st.columns(2)
    with suggestions_columns[0]:
        for index, question in enumerate(SUGGESTED_QUESTIONS[:3]):
            if st.button(question, key=f"suggest_{index}"):
                st.session_state.pending_question = question
    with suggestions_columns[1]:
        for index, question in enumerate(SUGGESTED_QUESTIONS[3:], start=3):
            if st.button(question, key=f"suggest_{index}"):
                st.session_state.pending_question = question

    st.markdown("</div>", unsafe_allow_html=True)

    stats_columns = st.columns([1, 1])
    with stats_columns[0]:
        st.markdown(
            """
            <div class="panel-card" style="margin-top:18px;">
                <div class="panel-title">Conversation stats</div>
                <p style="color:#475569; margin:0.45rem 0 0 0;"><strong>FAQs loaded:</strong> """
            + str(len(FAQ_DATA))
            + """</p>
                <p style="color:#475569; margin:0.45rem 0 0 0;"><strong>Questions asked:</strong> """
            + str(total_questions)
            + """</p>
                <p style="color:#475569; margin:0.45rem 0 0 0;"><strong>Topics covered:</strong> """
            + str(categories_covered)
            + """</p>
                <p style="color:#475569; margin:0.45rem 0 0 0;"><strong>Categories:</strong> 6</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with stats_columns[1]:
        if st.button("Clear chat", key="clear_chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = ""

    st.markdown(
        """
        <div class='footer-note'>
            Tip: Ask clearly and specifically for the best FAQ match. If your question is not in the FAQ set, the bot will prompt you for a valid query.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
