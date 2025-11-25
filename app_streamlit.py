import streamlit as st
import pandas as pd

# ---- PROJECT MODULE IMPORTS ----
from audiorecorder import audiorecorder
from summarizer import generate_summary
from nlp_tools import cluster_articles
from utils import clean_text
from keyword_tools import extract_keywords, extract_entities
from sentiment_tools import analyze_sentiment
from url_tools import extract_from_url
from audio_tools import transcribe_audio
from export_tools import export_json, export_pdf, export_docx

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI News Intelligence Dashboard",
    layout="wide",
    page_icon="🧠"
)

st.title("📰 AI-Powered News & Text Intelligence Dashboard")
st.caption("Summarize text, URLs, audio — and extract insights like sentiment, keywords, entities & clusters.")


# -------------------- SIDEBAR CONTROLS --------------------
st.sidebar.header("🛠 Controls")

input_mode = st.sidebar.radio(
    "📥 Input Type",
    ["Paste Text", "Upload File", "Website URL", "Audio Input"]
)

summary_style = st.sidebar.selectbox(
    "🎭 Summary Tone",
    [
        "Professional",
        "Simple English",
        "Bullet Points",
        "Headline Style",
        "Technical",
        "Funny",
        "Academic Formal",
        "Explain Like I'm 5"
    ]
)

model_choice = st.sidebar.selectbox(
    "🤖 Model Engine",
    ["HuggingFace", "Sumy (Offline)", "Gemini (API required)"]
)

num_clusters = st.sidebar.slider("📊 Topic Clusters", 2, 10, 3)

st.sidebar.write("---")
st.sidebar.success("Ready ✔")


# -------------------- INPUT UI --------------------
uploaded_file = None
audio_file = None
text_input = ""
url_input = ""

if input_mode == "Upload File":
    uploaded_file = st.file_uploader("📄 Upload .json file (with title/content fields)", type=["json", "txt"])

elif input_mode == "Website URL":
    url_input = st.text_input("🔗 Paste URL")
elif input_mode == "Audio Input":
    from audiorecorder import audiorecorder
    
    st.write("🎤 Click to record:")
    audio = audiorecorder("🎙 Start Recording", "🛑 Stop Recording")

    if len(audio) > 0:
        st.success("Audio recorded!")

        audio_file_path = "recorded_audio.wav"
        audio.export(audio_file_path, format="wav")  # save file

        st.audio(audio_file_path, format="audio/wav")

        extracted_text = transcribe_audio(audio_file_path)

        st.text_area("📄 Extracted Text:", extracted_text)

        # Generate summary
        if model_choice == "HuggingFace":
            result = generate_summary(extracted_text, style=summary_style)
        elif model_choice == "Sumy (Offline)":
            from summarizer import _sumy_summary
            result = _sumy_summary(extracted_text)
        else:
            result = clean_text(extracted_text)

        st.subheader("🧠 Summary Result")
        st.success(result)


else:
    text_input = st.text_area("✍ Paste your text here:", height=200)


# -------------------- RUN BUTTON --------------------
if st.button("🚀 Run Analysis"):
    st.write("---")

    result = ""  # summary storage

    # -------- WEBSITE MODE --------
    if input_mode == "Website URL" and url_input:
        st.subheader("🌍 Extracting Article...")

        article = extract_from_url(url_input)

        if article["text"].startswith("❌"):
            st.error(article["text"])
            st.stop()

        extracted_text = article["text"]
        st.success(f"📌 Article detected: {article['title']}")

        # generate summary
        if model_choice == "HuggingFace":
            result = generate_summary(extracted_text, style=summary_style)
        elif model_choice == "Sumy (Offline)":
            from summarizer import _sumy_summary
            result = _sumy_summary(extracted_text)
        else:
            result = clean_text(extracted_text)

        st.subheader("🧠 Summary Result")
        st.success(result)

    # -------- FILE UPLOAD MODE --------
    elif uploaded_file:
        df = pd.read_json(uploaded_file)
        st.success("📁 File Loaded Successfully!")

        contents = df["content"].astype(str).tolist()
        titles = df["title"].astype(str).tolist()

        st.subheader("🔍 Topic Clustering")
        st.dataframe(cluster_articles(titles, contents, n_clusters=num_clusters))

        summaries = []
        for content in contents:
            if model_choice == "HuggingFace":
                summaries.append(generate_summary(content, style=summary_style))
            elif model_choice == "Sumy (Offline)":
                from summarizer import _sumy_summary
                summaries.append(_sumy_summary(content))
            else:
                summaries.append(clean_text(content))

        df["summary"] = summaries
        st.subheader("📚 Processed Articles")
        st.dataframe(df)

        result = summaries[0]  # pick first summary for insights

    # -------- AUDIO MODE --------
    elif audio_file:
        st.subheader("🎤 Transcribing Audio...")

        with open("temp_audio.mp3", "wb") as f:
            f.write(audio_file.read())

        extracted_text = transcribe_audio("temp_audio.mp3")
        st.text_area("📄 Extracted Text:", extracted_text)

        # summarization
        if model_choice == "HuggingFace":
            result = generate_summary(extracted_text, style=summary_style)
        elif model_choice == "Sumy (Offline)":
            from summarizer import _sumy_summary
            result = _sumy_summary(extracted_text)
        else:
            result = clean_text(extracted_text)

        st.subheader("🧠 Summary Result")
        st.success(result)

    # -------- TEXT MODE --------
    elif text_input.strip():
        if model_choice == "HuggingFace":
            result = generate_summary(text_input, style=summary_style)
        elif model_choice == "Sumy (Offline)":
            from summarizer import _sumy_summary
            result = _sumy_summary(text_input)
        else:
            result = clean_text(text_input)

        st.subheader("🧠 Summary Result")
        st.success(result)

    else:
        st.error("⚠ No valid input provided.")
        st.stop()


    # -------------------- NLP INSIGHTS --------------------
    st.write("---")
    st.subheader("📊 NLP Insight Panel")

    sentiment = analyze_sentiment(result)
    st.metric("Sentiment", sentiment["label"], sentiment["score"])

    with st.expander("🔍 Sentiment Detail"):
        st.json(sentiment["raw_scores"])

    st.write("### 🔑 Keywords")
    st.write(" | ".join([f"🟦 {kw}" for kw in extract_keywords(result)]) or "⚠ No keywords found.")

    st.write("### 🏷 Named Entities")
    entities = extract_entities(result)

    if entities:
        for ent, label in entities:
            st.write(f"🔹 {ent} — ({label})")
    else:
        st.write("⚠ No entities detected.")


    # -------------------- EXPORT PANEL --------------------
    st.write("---")
    st.subheader("📁 Export Summary Report")

    export_data = {
        "Summary": result,
        "Sentiment": sentiment["label"],
        "Keywords": ", ".join(extract_keywords(result)),
        "Entities": ", ".join([f"{t}({l})" for t, l in extract_entities(result)])
    }

    col1, col2, col3 = st.columns(3)

    if col1.button("📄 Export PDF"):
        filename = export_pdf(export_data)
        st.success(f"✔ Saved as {filename}")

    if col2.button("📝 Export DOCX"):
        filename = export_docx(export_data)
        st.success(f"✔ Saved as {filename}")

    if col3.button("📦 Export JSON"):
        filename = export_json(export_data)
        st.success(f"✔ Saved as {filename}")
