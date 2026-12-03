import json
import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def setup_nltk():
    packages = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, pkg_name in packages:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(pkg_name, quiet=True)


setup_nltk()

LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english")) - {
    "what", "when", "where", "how", "who", "which", "can"
}
EXIT_COMMANDS = {"exit", "quit", "bye", "goodbye", "stop"}


def load_dataset(filename="dataset.json"):
    """Load the student Q&A dataset from a JSON file."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(base_dir, filename)
    if not os.path.exists(filepath):
        filepath = filename
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)


KNOWLEDGE_BASE = load_dataset("dataset.json")


def preprocess_input(text: str) -> list[str]:
    """Lowercase, clean punctuation, tokenize with NLTK, remove stopwords, and lemmatize."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = word_tokenize(cleaned)
    processed = [
        LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
    return processed


def get_bot_response(user_input: str, knowledge_base=KNOWLEDGE_BASE) -> tuple[str, bool]:
    """Match processed user tokens against dataset keywords. Returns (response, should_exit)."""
    stripped = user_input.strip()
    if not stripped:
        return (
            "Please enter a question about courses, timings, fees, or contact details (or type 'exit').",
            False,
        )

    words_in_query = set(re.findall(r"[a-z]+", stripped.lower()))
    if words_in_query & EXIT_COMMANDS:
        return (
            "Thank you for using the Student Query Chatbot. Wishing you all the best with your studies! Goodbye.",
            True,
        )

    processed_tokens = set(preprocess_input(stripped))

    best_entry = None
    best_score = 0

    for entry in knowledge_base:
        keywords = {kw.lower() for kw in entry.get("keywords", [])}
        overlap = len(processed_tokens & keywords)
        if overlap > best_score:
            best_score = overlap
            best_entry = entry

    if best_entry and best_score > 0:
        return best_entry["answer"], False

    return (
        "I couldn't find an exact match for that query. Try asking about courses, class timings, "
        "fee details, or contact information, or type 'exit' to stop.",
        False,
    )


def run_chatbot():
    """Run the interactive student query chatbot in the console."""
    print("=" * 62)
    print("        STUDENT QUERY CHATBOT (NLP & Dataset Driven)")
    print("=" * 62)
    print("Topics: Courses | Timings | Fees | Contact Information")
    print("Type 'exit' anytime to end the chat.\n")

    while True:
        try:
            user_input = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Session ended. Goodbye!")
            break

        response, should_exit = get_bot_response(user_input, KNOWLEDGE_BASE)
        print(f"Bot: {response}\n")

        if should_exit:
            break


if __name__ == "__main__":
    run_chatbot()