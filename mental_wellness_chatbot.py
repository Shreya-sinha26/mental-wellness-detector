# mental_wellness_chatbot.py
# Single-file Streamlit app using NLTK + TextBlob + VADER for simple mental health detection.
# Save this file and run: streamlit run mental_wellness_chatbot.py

import streamlit as st
import nltk
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import math
import pandas as pd

# ---------------------------
# First-run downloads (safe & idempotent)
# ---------------------------
nltk_packages = ["punkt", "wordnet", "omw-1.4", "stopwords", "vader_lexicon"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg if pkg != "omw-1.4" else "corpora/omw-1.4")
    except LookupError:
        nltk.download(pkg)

# ---------------------------
# Setup utilities
# ---------------------------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))
vader = SentimentIntensityAnalyzer()

# Small mental-health lexicon (easy to extend)
DEPRESSION_KEYWORDS = {
    "sad", "hopeless", "worthless", "alone", "empty", "suicidal", "suicide",
    "crying", "miserable", "numb", "fatigue", "sleepless", "loss", "lost"
}
ANXIETY_KEYWORDS = {
    "anxious", "panic", "worry", "worried", "nervous", "fear", "scared", "overwhelmed",
    "tensed", "restless", "panicattack", "panic attacks"
}
STRESS_KEYWORDS = {
    "stress", "stressed", "pressure", "deadline", "burnout", "overworked", "tension",
    "exhausted", "strain", "busy", "workload","tired"
}
POSITIVE_KEYWORDS = {
    "happy", "happier", "happiness",
    "joy", "joyful", "enjoy", "enjoying",
    "excited", "exciting",
    "calm", "relaxed", "peaceful",
    "content", "satisfied",
    "good", "fine", "okay", "ok",
    "great", "amazing", "awesome",
    "grateful", "thankful",
    "hopeful", "optimistic",
    "motivated", "confident",
    "positive", "pleasant"
}

# Merge a general lexicon for counting
ALL_KEYWORDS = {
    "depression": DEPRESSION_KEYWORDS,
    "anxiety": ANXIETY_KEYWORDS,
    "stress": STRESS_KEYWORDS,
    "positive": POSITIVE_KEYWORDS,
}

# Preprocessing function
def preprocess_text(text):
    # lower, remove URLs, user handles, non-alpha (keep apostrophes)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z'\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return lemmas

# Keyword counting
def keyword_counts(lemmas):
    counts = {"depression":0, "anxiety":0, "stress":0,"positive":0}
    for t in lemmas:
        for cat, kwset in ALL_KEYWORDS.items():
            if t in kwset:
                counts[cat] += 1
    return counts

# Combine signals into a score and final label
def analyze_text(text):
    if not text or len(text.strip()) == 0:
        return {"error":"Empty input", "label":None}
    lemmas = preprocess_text(text)
    kb_counts = keyword_counts(lemmas)
 
    
    # Short text safety (avoid overclassification)
    if len(text.split()) <= 3 and sum(kb_counts.values()) == 0:
        return {
        "label": "Mild / Unclear",
        "confidence": 40,
        "explanation": {
            "reason": "Text too short to classify reliably."
        }
    }

    # TextBlob sentiment
    tb = TextBlob(text)
    polarity = tb.sentiment.polarity  # -1 .. 1
    subjectivity = tb.sentiment.subjectivity  # 0 .. 1

    # VADER sentiment (compound)
    vader_scores = vader.polarity_scores(text)
    compound = vader_scores["compound"]

    # Heuristic scoring:
    # - keyword hits weigh strongly for respective category
    # - negative polarity and low compound increment depression/anxiety scores
    # - subjectivity sometimes indicates personal feelings (increase weight)
    # Produce scores for (healthy, stress, anxiety, depression)
    depression_score = 0.0
    anxiety_score = 0.0
    stress_score = 0.0
    healthy_score = 0.0

    # Keyword contribution
    depression_score += kb_counts["depression"] * 1.5
    anxiety_score += kb_counts["anxiety"] * 1.4
    stress_score += kb_counts["stress"] * 1.2
    healthy_score += kb_counts["positive"] * 1.3
    # Balance negative bias using positive signals
    if kb_counts["positive"] > 0:
     depression_score *= 0.7
     anxiety_score *= 0.8
     stress_score *= 0.85
    

    # Improved Sentiment contributions
    if polarity < -0.5:
      depression_score += abs(polarity) * 1.5
    elif polarity < -0.2:
      anxiety_score += abs(polarity)
      stress_score += abs(polarity) * 0.8
    else:
        healthy_score += polarity * 1.5

    # Improved VADER influence
    if compound < -0.5:
       depression_score += abs(compound)
    elif compound < -0.3:
        anxiety_score += abs(compound)
    
    # Subjectivity: high subjectivity increases weight (personal feeling)
    if subjectivity > 0.6:
        depression_score *= 1.12
        anxiety_score *= 1.10
        stress_score *= 1.08

    # Length-based safety: very short posts are less confident
    length = len(text.split())
    length_factor = 1.0 if length >= 6 else (0.6 + 0.07*length)  # short reduces confidence slightly
    depression_score *= length_factor
    anxiety_score *= length_factor
    stress_score *= length_factor
    # prevent weak depression detection
    if kb_counts["depression"] == 0:
      depression_score *= 0.6

   # Normalize to compute confidence
    raw = {
        "depression": depression_score,
        "anxiety": anxiety_score,
        "stress": stress_score,
        "healthy": max(0.0, healthy_score)
    }

    # Avoid zero-sum problem: add tiny epsilon
    eps = 1e-6
    total_raw = sum(raw.values()) + eps
    normalized = {k: v/total_raw for k,v in raw.items()}

    # Choose label using thresholds and priorities
    # Priority: depression > anxiety > stress > healthy
    # But we require minimum absolute raw score to avoid false alarming
    label = "Healthy/Neutral"
    reason_list = []
    

    # final decision logic (tunable)
    if raw["depression"] >= 2.2 or normalized["depression"] > 0.55:
        label = "Depression (likely)"
        reason_list.append("High depression-keyword count or strong negative sentiment.")
    elif raw["anxiety"] >= 1.2 or normalized["anxiety"] > 0.40:
        label = "Anxiety (likely)"
        reason_list.append("Signs of worry/anxiety detected in text.")
    elif raw["stress"] >= 0.9 or normalized["stress"] > 0.35:
        label = "Stress"
        reason_list.append("Stress-related words or negative sentiment found.")
    else:
        label = "Healthy/Neutral"
        reason_list.append("No strong signals found for mental health concerns.")

    # Confidence (0..100) derived from top normalized score
    top_cat = max(normalized, key=normalized.get)
    confidence = round(float(normalized[top_cat]) * 100, 1)
    # Low confidence handling
    if confidence < 55:
       label = "Uncertain / Mixed signals"

    # Build explanation with multiple signals
    explanation = {
        "textblob_polarity": round(polarity, 3),
        "textblob_subjectivity": round(subjectivity, 3),
        "vader_compound": round(compound, 3),
        "keyword_counts": kb_counts,
        "raw_scores": {k: round(v,3) for k,v in raw.items()},
        "normalized_scores": {k: round(v,3) for k,v in normalized.items()},
        "reason": " ".join(reason_list)
    }

    return {
        "label": label,
        "confidence": confidence,
        "explanation": explanation
    }

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Mental Wellness Chatbot - Simple", layout="centered")
st.title("Mental Wellness Detector")
st.markdown(
    """
This is an educational demo that **analyzes a text post** and suggests whether it shows signs of stress, anxiety, or depression.
- **Uses:** NLTK, TextBlob, VADER, Streamlit.
- **Single-file app** — beginner friendly.

**Disclaimer:** This tool is NOT a medical diagnosis. If someone is in immediate danger, contact emergency services or a professional.
"""
)

with st.expander("🛠️ Installation & Run (short)"):
    st.code("pip install streamlit textblob nltk vaderSentiment pandas")
    st.write("Save this file as `mental_wellness_chatbot.py` and run:")
    st.code("streamlit run mental_wellness_chatbot.py")

st.write("---")

col1, col2 = st.columns([3,1])
with col1:
    st.subheader("Type or paste the user's message here")
    user_text = st.text_area("Enter post / message", height=180, placeholder="your text here")
with col2:
    st.subheader("Quick tips")
    st.write("""
- Write at least a short sentence for better accuracy.
- Use the demo responsibly; include supportive responses only.
- You can paste multiple lines (it'll treat them as one message).
""")

analyze_btn = st.button("Analyze")

# Batch CSV support (optional)
st.markdown("---")
st.subheader("Optional: Analyze multiple posts (CSV)")
st.write("CSV should have a column named `text`. Download results as CSV.")
csv_file = st.file_uploader("Upload CSV", type=["csv"])
if csv_file is not None:
    try:
        df = pd.read_csv(csv_file)
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            if st.button("Analyze CSV"):
                results = []
                for t in df["text"].astype(str).tolist():
                    res = analyze_text(t)
                    if "error" in res:
                        results.append({"text":t, "label":"Error", "confidence":0})
                    else:
                        results.append({"text":t, "label":res["label"], "confidence":res["confidence"]})
                out_df = pd.DataFrame(results)
                merged = pd.concat([df.reset_index(drop=True), out_df[["label","confidence"]]], axis=1)
                st.success("Done. Preview:")
                st.dataframe(merged.head())
                st.download_button("Download results CSV", merged.to_csv(index=False).encode('utf-8'), file_name="analysis_results.csv", mime="text/csv")
    except Exception as e:
        st.error("Error reading CSV: " + str(e))

st.write("---")
if analyze_btn:
    if not user_text or user_text.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
            result = analyze_text(user_text)
        if "error" in result:
            st.error(result["error"])
        else:
            label = result["label"]
            conf = result["confidence"]
            st.markdown(f"### Result: **{label}**  — Confidence: **{conf}%**")
            st.write("**Explanation & signals:**")
            exp = result["explanation"]
            st.write(f"- TextBlob polarity: `{exp.get('textblob_polarity', 'N/A')}`")
            st.write(f"- TextBlob subjectivity: `{exp.get('textblob_subjectivity', 'N/A')}`")
            st.write(f"- VADER compound: `{exp.get('vader_compound', 'N/A')}`")
            st.write(f"- Keyword hits: `{exp.get('keyword_counts', 'N/A')}`")
            st.write(f"- (Raw scores): `{exp.get('raw_scores', 'N/A')}`")
            st.write(f"- (Normalized scores): `{exp.get('normalized_scores', 'N/A')}`")
            st.write("**Why this label?** " + exp.get("reason","N/A"))

            st.markdown("---")
            st.subheader("Suggested supportive responses (use with care)")
            if label.startswith("Depression"):
                st.info("I’m really sorry you’re feeling this way. You’re not alone. Would you like some resources or steps to try right now? If you’re thinking about harming yourself, please contact local emergency services immediately.")
                st.write("- Encourage seeking help from a trusted person.")
                st.write("- Suggest professional help / counsellor / hotline.")
                st.write("- Small steps: short walk, drinking water, deep breathing.")
            elif label.startswith("Anxiety"):
                st.info("That sounds really stressful. Try some grounding steps and breathing exercises. If anxiety is persistent, consider talking to a mental health professional.")
                st.write("- 4-4-4 breathing: breathe 4s, hold 4s, out 4s.")
                st.write("- Write down 3 things you can see / hear / touch to ground yourself.")
            elif label == "Stress":
                st.info("This looks like stress. Consider short breaks, schedule adjustments, and talking to someone who can help manage workload.")
                st.write("- Break tasks into smaller chunks.")
                st.write("- Take short breaks, sleep, hydration.")
            else:
                st.success("No strong signals detected. Still, checking-in with someone you trust is always good if you feel low.")

            st.markdown("---")
            st.subheader("Emergency / Resource note")
            st.write("""
If there's any chance someone may harm themselves or be unsafe, contact local emergency services right away.
You can also contact local mental health helplines or university counselling centers.
""")

# Footer
st.markdown("---")
st.write("Made with ❤️  • Demo project for college. Keep it ethical and respect privacy when using real people's data.")