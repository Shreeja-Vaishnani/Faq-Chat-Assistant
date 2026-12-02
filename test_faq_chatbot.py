import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from faq_chatbot import FaqChatbot
from streamlit.testing.v1 import AppTest


class FaqChatbotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = FaqChatbot()

    def test_password_question(self):
        answer, score, category, fallback = self.bot.ask(
            "How do I reset my password?"
        )
        self.assertFalse(fallback)
        self.assertGreaterEqual(score, 0.25)
        self.assertEqual(category, "Authentication")
        self.assertIn("Reset Password", answer)

    def test_tracking_question(self):
        answer, score, category, fallback = self.bot.ask(
            "Where can I track my shipment?"
        )
        self.assertFalse(fallback)
        self.assertEqual(category, "Order Tracking")

    def test_invalid_question_is_rejected(self):
        answer, score, category, fallback = self.bot.ask(
            "What is the weather in Mumbai?"
        )
        self.assertTrue(fallback)
        self.assertEqual(answer, "")

    def test_top_matches_returns_ranked_results(self):
        matches = self.bot.get_top_matches("payment problem", limit=3)
        self.assertGreater(len(matches), 0)
        scores = [match["score"] for match in matches]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_explanation_exposes_processed_tokens_and_threshold(self):
        explanation = self.bot.explain("Can I use my login pwd?")
        self.assertIn("sign in", explanation["normalized_tokens"])
        self.assertIn("password", explanation["normalized_tokens"])
        self.assertEqual(explanation["threshold"], self.bot.threshold)
        self.assertGreater(explanation["vocabulary_size"], 0)

    def test_feedback_does_not_repeat_submitted_question(self):
        app = AppTest.from_file("faq_chatbot.py", default_timeout=20).run()
        app.text_input(key="user_input").set_value("How do I reset my password?")
        app.button(key="FormSubmitter:chat_form-Analyze question").click().run()

        self.assertEqual(len(app.session_state["messages"]), 2)
        self.assertTrue(
            any(
                "Reset Password" in element.value
                for element in app.markdown
            )
        )

        app.radio(key="feedback_rating_1").set_value("👍 Helpful").run()
        self.assertEqual(len(app.session_state["messages"]), 2)
        self.assertEqual(app.session_state["messages"][1]["feedback"], "Helpful")

    def test_delete_history_clears_session_conversation(self):
        app = AppTest.from_file("faq_chatbot.py", default_timeout=20).run()
        app.button(key="suggest_0").click().run()
        self.assertEqual(len(app.session_state["messages"]), 2)

        app.checkbox(key="confirm_delete_history").check().run()
        app.button(key="delete_history").click().run()
        self.assertEqual(app.session_state["messages"], [])

    def test_faq_search_history_deletes_and_replays_individual_searches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_file = Path(temp_dir) / "faq_search_history.json"
            with patch.dict(
                os.environ,
                {"FAQ_ASSISTANT_SEARCH_HISTORY_FILE": str(history_file)},
            ):
                app = AppTest.from_file("faq_chatbot.py", default_timeout=20).run()
                search_button = "FormSubmitter:faq_search_form-Search FAQs"

                app.text_input(key="faq_search_input").set_value("refund")
                app.button(key=search_button).click().run()
                app.text_input(key="faq_search_input").set_value("password")
                app.button(key=search_button).click().run()
                app.text_input(key="faq_search_input").set_value("shipping")
                app.button(key=search_button).click().run()

                history = app.session_state["faq_search_history"]
                self.assertEqual(
                    [entry["query"] for entry in history],
                    ["shipping", "password", "refund"],
                )
                self.assertTrue(history_file.exists())

                reloaded_app = AppTest.from_file(
                    "faq_chatbot.py", default_timeout=20
                ).run()
                reloaded_history = reloaded_app.session_state["faq_search_history"]
                self.assertEqual(
                    [entry["query"] for entry in reloaded_history],
                    ["shipping", "password", "refund"],
                )

                delete_id = reloaded_history[0]["id"]
                reloaded_app.button(
                    key=f"delete_faq_search_{delete_id}"
                ).click().run()
                self.assertEqual(
                    [
                        entry["query"]
                        for entry in reloaded_app.session_state["faq_search_history"]
                    ],
                    ["password", "refund"],
                )

                remaining_id = reloaded_app.session_state["faq_search_history"][0]["id"]
                reloaded_app.button(
                    key=f"repeat_faq_search_{remaining_id}"
                ).click().run()
                self.assertEqual(reloaded_app.session_state["faq_active_search"], "password")
                self.assertTrue(
                    any(
                        "reset my account password" in element.value.casefold()
                        for element in reloaded_app.markdown
                    )
                )

    def test_chat_questions_are_added_to_faq_search_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_file = Path(temp_dir) / "faq_search_history.json"
            with patch.dict(
                os.environ,
                {"FAQ_ASSISTANT_SEARCH_HISTORY_FILE": str(history_file)},
            ):
                app = AppTest.from_file("faq_chatbot.py", default_timeout=20).run()
                query = "How do I reset my password?"
                app.text_input(key="user_input").set_value(query)
                app.button(
                    key="FormSubmitter:chat_form-Analyze question"
                ).click().run()

                history = app.session_state["faq_search_history"]
                self.assertEqual([entry["query"] for entry in history], [query])
                self.assertTrue(history_file.exists())

                entry_id = history[0]["id"]
                app.button(key=f"repeat_faq_search_{entry_id}").click().run()
                self.assertEqual(len(app.session_state["messages"]), 4)
                self.assertEqual(
                    app.session_state["messages"][-2]["content"],
                    query,
                )


if __name__ == "__main__":
    unittest.main()
