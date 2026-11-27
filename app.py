import re
from pathlib import Path

import joblib
import streamlit as st
import torch
import torch.nn as nn

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="IMDB RNN Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pth"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"

# =========================================================
# 2. STOPWORDS
# The notebook removes punctuation before stopword removal.
# These are the common NLTK English stopwords, without relying on NLTK.
# =========================================================
STOP_WORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs
themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or
because as until while of at by for with about against between into through
during before after above below to from up down in out on off over under
again further then once here there when where why how all any both each few
more most other some such no nor not only own same so than too very can will
just should now d ll m o re ve y ain aren couldn didn doesn hadn hasn haven
isn ma mightn mustn needn shan shouldn wasn weren won wouldn
""".split())

# =========================================================
# 3. PURE PYTHON PORTER STEMMER (classic Porter algorithm)
# No third-party stemming/NLTK dependency required.
# =========================================================
def _is_consonant(word, i):
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(word):
    sequence = "".join("c" if _is_consonant(word, i) else "v" for i in range(len(word)))
    return sequence.count("vc")


def _has_vowel(word):
    return any(not _is_consonant(word, i) for i in range(len(word)))


def _ends_double_consonant(word):
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word):
    return (
        len(word) >= 3
        and _is_consonant(word, len(word) - 3)
        and not _is_consonant(word, len(word) - 2)
        and _is_consonant(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


def porter_stem(word):
    """Classic Porter stemming algorithm, implemented using Python only."""
    if len(word) <= 2 or not word.isalpha():
        return word

    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    # Step 1b
    flag = False
    if word.endswith("eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            word = stem + "ee"
    elif word.endswith("ed") and _has_vowel(word[:-2]):
        word = word[:-2]
        flag = True
    elif word.endswith("ing") and _has_vowel(word[:-3]):
        word = word[:-3]
        flag = True

    if flag:
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _ends_double_consonant(word) and word[-1] not in "lsz":
            word = word[:-1]
        elif _measure(word) == 1 and _ends_cvc(word):
            word += "e"

    # Step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    # Step 2
    step2 = {
        "ational": "ate", "tional": "tion", "enci": "ence", "anci": "ance",
        "izer": "ize", "abli": "able", "alli": "al", "entli": "ent",
        "eli": "e", "ousli": "ous", "ization": "ize", "ation": "ate",
        "ator": "ate", "alism": "al", "iveness": "ive", "fulness": "ful",
        "ousness": "ous", "aliti": "al", "iviti": "ive", "biliti": "ble",
        "logi": "log"
    }
    for suffix in sorted(step2, key=len, reverse=True):
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 0:
                word = stem + step2[suffix]
            break

    # Step 3
    step3 = {
        "icate": "ic", "ative": "", "alize": "al", "iciti": "ic",
        "ical": "ic", "ful": "", "ness": ""
    }
    for suffix in sorted(step3, key=len, reverse=True):
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 0:
                word = stem + step3[suffix]
            break

    # Step 4
    step4 = (
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
        "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize"
    )
    for suffix in sorted(step4, key=len, reverse=True):
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 1:
                if suffix == "ion":
                    if stem.endswith("s") or stem.endswith("t"):
                        word = stem
                else:
                    word = stem
            break

    # Step 5a
    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem

    # Step 5b
    if word.endswith("ll") and _measure(word) > 1:
        word = word[:-1]

    return word

# =========================================================
# 4. PREPROCESSING - follows notebook's operation order
# lowercase -> URL -> punctuation -> HTML -> stopwords -> stemming
# =========================================================
def clean_review(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z0-9\s]", "", text)
    text = re.sub(r"<.*?>", "", text)

    tokens = text.split()

    # Notebook logic: remove stopword tokens from the text.
    for word in tokens:
        if word in STOP_WORDS:
            text = text.replace(word, "")

    tokens = text.split()
    stemmed_words = [porter_stem(token) for token in tokens]
    return " ".join(stemmed_words)

# =========================================================
# 5. RNN ARCHITECTURE - same as notebook
# =========================================================
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(
            input_size, hidden_size, num_layers, batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(
            self.num_layers, x.size(0), self.hidden_size, device=x.device
        )
        out, _ = self.rnn(x, h0)
        out = self.fc(out[:, -1, :])
        return out

# =========================================================
# 6. LOAD TRAINED MODEL + TF-IDF + LABEL ENCODER
# =========================================================
@st.cache_resource
def load_artifacts():
    required_files = [MODEL_PATH, VECTORIZER_PATH, ENCODER_PATH]
    missing = [p.name for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing project file(s): " + ", ".join(missing))

    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    input_size = len(vectorizer.get_feature_names_out())
    model = RNN(input_size=input_size, hidden_size=128, num_layers=1)

    try:
        state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except TypeError:  # compatibility with older PyTorch versions
        state_dict = torch.load(MODEL_PATH, map_location="cpu")

    model.load_state_dict(state_dict)
    model.eval()
    return model, vectorizer, label_encoder

# =========================================================
# 7. STREAMLIT UI
# =========================================================
st.title("🎬 IMDB Movie Review Sentiment Analyzer")
st.write("Enter a movie review to predict whether its sentiment is positive or negative.")
st.divider()

try:
    model, vectorizer, label_encoder = load_artifacts()
    st.success("Trained RNN model loaded successfully")
except Exception as exc:
    st.error(f"Unable to load model files: {exc}")
    st.info(
        "Place model.pth, tfidf_vectorizer.pkl and label_encoder.pkl "
        "in the same folder as app.py. These files must be exported "
        "from your trained Colab notebook."
    )
    st.stop()

review = st.text_area(
    "Enter your movie review",
    height=180,
    placeholder="Example: The movie was fantastic and the acting was brilliant..."
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        try:
            with st.spinner("Analyzing review..."):
                cleaned = clean_review(review)
                features = vectorizer.transform([cleaned]).toarray()

                if features.shape[1] != model.rnn.input_size:
                    raise ValueError(
                        f"Feature mismatch: got {features.shape[1]}, "
                        f"expected {model.rnn.input_size}. Use the same fitted TF-IDF vectorizer."
                    )

                # Notebook shape: Xb.unsqueeze(1) -> (batch, 1, 5000)
                input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(1)

                with torch.no_grad():
                    logit = model(input_tensor).reshape(-1)
                    positive_probability = torch.sigmoid(logit).item()

                predicted_id = int(positive_probability >= 0.5)
                sentiment = str(label_encoder.inverse_transform([predicted_id])[0])

                # LabelEncoder sorts classes alphabetically; verify positive class.
                classes = [str(c).lower() for c in label_encoder.classes_]
                if "positive" not in classes or "negative" not in classes:
                    raise ValueError(
                        "Expected LabelEncoder classes 'negative' and 'positive'. "
                        f"Found: {list(label_encoder.classes_)}"
                    )

                positive_id = classes.index("positive")
                negative_id = classes.index("negative")
                predicted_id = positive_id if positive_probability >= 0.5 else negative_id
                sentiment = str(label_encoder.inverse_transform([predicted_id])[0])
                confidence = (positive_probability if predicted_id == positive_id
                              else 1.0 - positive_probability) * 100

            st.divider()
            st.subheader("Prediction Result")
            if sentiment.lower() == "positive":
                st.success("😊 POSITIVE REVIEW")
            else:
                st.error("☹️ NEGATIVE REVIEW")

            st.metric("Prediction confidence", f"{confidence:.2f}%")
            st.progress(max(0.0, min(1.0, confidence / 100)))

            with st.expander("View preprocessed review"):
                st.write(cleaned)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("Deep Learning | PyTorch Simple RNN | TF-IDF | IMDB Dataset")
