import streamlit as st
from PyPDF2 import PdfReader
from transformers import BartForConditionalGeneration, BartTokenizer
import math
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# ------------------------------
# Title
# ------------------------------
st.title("📄 AI PDF Notes Summarizer (Faster + Keywords)")
st.write("Upload your PDF lecture notes and get a summarized version instantly.")

# ------------------------------
# Sidebar: Summary & Keyword Settings
# ------------------------------
st.sidebar.title("Settings")
min_len = st.sidebar.slider("Minimum summary length", 20, 300, 50)
max_len = st.sidebar.slider("Maximum summary length", 50, 500, 150)
num_keywords = st.sidebar.slider("Number of keywords to extract", 5, 20, 10)

# ------------------------------
# Upload PDF
# ------------------------------
pdf_file = st.file_uploader("Upload your PDF", type="pdf")

if pdf_file is not None:
    # Read PDF text
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    st.subheader("Preview of extracted text")
    st.write(text[:500] + "...")  # show first 500 characters

    # ------------------------------
    # Keyword extraction using TF-IDF
    # ------------------------------
    def extract_keywords_tfidf(text, num_keywords=10):
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
        X = vectorizer.fit_transform([text])
        indices = np.argsort(vectorizer.idf_)[::-1]
        features = np.array(vectorizer.get_feature_names_out())
        top_keywords = features[indices][:num_keywords]
        return top_keywords

    st.subheader("🔑 Top Keywords / Concepts")
    keywords = extract_keywords_tfidf(text, num_keywords=num_keywords)
    st.write(keywords)

    # ------------------------------
    # Load model + tokenizer (cached)
    # ------------------------------
    @st.cache_resource
    def load_model():
        model_name = "facebook/bart-large-cnn"  # or "sshleifer/distilbart-cnn-12-6" for faster
        tokenizer = BartTokenizer.from_pretrained(model_name)
        model = BartForConditionalGeneration.from_pretrained(model_name)
        return tokenizer, model

    tokenizer, model = load_model()

    # Summarization function
    def summarize(text_chunk, max_length=max_len, min_length=min_len):
        inputs = tokenizer([text_chunk], max_length=1024, return_tensors="pt", truncation=True)
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # ------------------------------
    # Dynamic chunking based on PDF size
    # ------------------------------
    words = text.split()
    total_words = len(words)

    if total_words < 2000:
        chunk_size = 500
    elif total_words < 5000:
        chunk_size = 800
    else:
        chunk_size = 1000

    num_chunks = math.ceil(total_words / chunk_size)
    chunks = [" ".join(words[i*chunk_size:(i+1)*chunk_size]) for i in range(num_chunks)]

    # ------------------------------
    # Generate summary
    # ------------------------------
    if st.button("Generate Summary"):
        full_summary = ""
        with st.spinner("Generating summary... This may take a while for large PDFs"):
            for i, chunk in enumerate(chunks):
                st.info(f"Summarizing chunk {i+1} of {num_chunks}...")
                full_summary += summarize(chunk, max_length=max_len, min_length=min_len) + " "

        st.subheader("📝 Summary")
        st.write(full_summary)

        # ------------------------------
        # Download button
        # ------------------------------
        st.download_button(
            label="📥 Download Summary",
            data=full_summary,
            file_name="summary.txt",
            mime="text/plain"
        )