import re
import nltk
import streamlit as st
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


nltk.download("punkt")
nltk.download("wordnet")

def load_text(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().replace("\n", " ")

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

lemmatizer = WordNetLemmatizer()

def preprocess(text: str) -> str:
    text = normalize_text(text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if re.search(r"[a-zA-Z0-9À-ÿ\u0600-\u06FF]", t)]
    tokens = [t for t in tokens if len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def build_corpus_sentences(raw_text: str):
    sents = sent_tokenize(raw_text)
    sents = [s.strip() for s in sents if len(s.strip()) > 0]
    return sents

def get_most_relevant_sentence(query: str, sentences: list[str]) -> tuple[str, float]:
    processed_sentences = [preprocess(s) for s in sentences]
    processed_query = preprocess(query)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(processed_sentences + [processed_query])

    sims = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])

    return sentences[best_idx], best_score

def chatbot(question: str, sentences: list[str]) -> str:
    best_sentence, score = get_most_relevant_sentence(question, sentences)
    if score < 0.08:
        return "Je ne trouve pas une réponse précise dans mon fichier. Peux-tu reformuler la question ?"
    return best_sentence

def main():
    st.set_page_config(page_title="Chatbot Productivité", page_icon="🤖", layout="centered")
    st.title("🤖 Chatbot : Développement Personnel & Productivité")
    st.write("Pose une question basée sur le contenu du fichier corpus.txt.")

    try:
        raw_text = load_text("corpus.txt")
    except FileNotFoundError:
        st.error("Fichier 'corpus.txt' introuvable. Place-le dans le même dossier que app.py.")
        return

    sentences = build_corpus_sentences(raw_text)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.text_input("Votre question :", placeholder="Ex: Comment lutter contre la procrastination ?")

    col1, col2 = st.columns([1, 1])
    ask = col1.button("Envoyer")
    clear = col2.button("Effacer")

    if clear:
        st.session_state.chat_history = []

    if ask and user_input.strip():
        answer = chatbot(user_input, sentences)
        st.session_state.chat_history.append(("Vous", user_input.strip()))
        st.session_state.chat_history.append(("Chatbot", answer))

    for speaker, msg in st.session_state.chat_history:
        st.markdown(f"**{speaker}:** {msg}")

if __name__ == "__main__":
    main()