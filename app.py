import streamlit as st
import pickle
import numpy as np
import pandas as pd
from fuzzywuzzy import process

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom CSS for attractive UI
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Main background */
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        /* Header */
        .app-header {
            text-align: center;
            color: white;
            padding-top: 10px;
            padding-bottom: 5px;
        }
        .app-title {
            font-size: 2.6rem;
            font-weight: 800;
            text-shadow: 1px 1px 4px rgba(0,0,0,0.4);
        }
        .app-subtitle {
            font-size: 1.1rem;
            color: #e0e0ff;
        }
        /* Cards */
        .card {
            background: #ffffff;
            border-radius: 16px;
            padding: 24px 22px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.18);
            margin-bottom: 18px;
        }
        .result-card {
            background: linear-gradient(135deg, #4caf50 0%, #2e7d32 100%);
            color: white;
            border-radius: 16px;
            padding: 18px;
            text-align: center;
            font-size: 1.3rem;
            font-weight: 700;
        }
        .chip {
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 6px 14px;
            border-radius: 20px;
            margin: 3px;
            font-size: 0.85rem;
        }
        .warning-box {
            background: #fff3cd;
            color:black;
            border-left: 4px solid #ffc107;
            padding: 14px 16px;
            border-radius: 6px;
            margin-top: 12px;
            font-size: 0.9rem;
        }
        .info-box {
            background: #e3f2fd;
            border-left: 4px solid #1976d2;
            padding: 14px 16px;
            border-radius: 6px;
            margin-top: 12px;
            font-size: 0.9rem;
        }
        .footer {
            text-align: center;
            color: #ccccff;
            font-size: 0.85rem;
            margin-top: 25px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Load model & metadata
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    rf_model = pickle.load(open("model/model.pkl", "rb"))
    label_encoder = pickle.load(open("model/label_encoder.pkl", "rb"))
    symptoms_list = pickle.load(open("model/symptoms_list.pkl", "rb"))
    diseases_list = pickle.load(open("model/diseases_list.pkl", "rb"))
    symptoms_list_processed = pickle.load(open("model/symptoms_list_processed.pkl", "rb"))
    return rf_model, label_encoder, symptoms_list, diseases_list, symptoms_list_processed

try:
    rf_model, label_encoder, symptoms_list, diseases_list, symptoms_list_processed = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Make sure you have run `save_model.py` and "
        "that the `model/` folder (with model.pkl, label_encoder.pkl, etc.) "
        "is in the same directory as this app."
    )
    st.stop()

# Reverse mapping for symptoms if needed
all_symptoms_display = sorted(symptoms_list_processed.keys())

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def build_input_vector(selected_symptoms_display):
    """
    Convert a list of symptom names (processed form) into a binary vector.
    """
    i_vector = np.zeros(len(symptoms_list_processed), dtype=int)
    for s in selected_symptoms_display:
        idx = symptoms_list_processed.get(s.lower().strip())
        if idx is not None:
            i_vector[idx] = 1
    return i_vector

def fuzzy_match_symptom(user_symptom: str, threshold: int = 70):
    """
    Fuzzy match a free-text symptom to our known symptoms.
    """
    if not user_symptom.strip():
        return None, 0
    best_match, score = process.extractOne(
        user_symptom.lower().strip(),
        list(symptoms_list_processed.keys())
    )
    if score >= threshold:
        return best_match, score
    return None, score

def predict_disease_from_symptoms(symptom_list_display):
    """
    Predict disease from a list of processed symptom names.
    """
    if not symptom_list_display:
        return None, None, None

    i_vector = build_input_vector(symptom_list_display)
    probs = rf_model.predict_proba([i_vector])[0]
    pred_encoded = np.argmax(probs)
    disease_name = diseases_list.get(pred_encoded, "Unknown")

    # top-3 diseases
    top3_idx = np.argsort(probs)[-3:][::-1]
    top3 = [(diseases_list.get(int(i), "Unknown"), float(probs[i])) for i in top3_idx]

    return disease_name, float(probs[pred_encoded]), top3

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class='app-header'>
        <div class='app-title'>🏥 Disease Prediction System</div>
        <div class='app-subtitle'>
            AI-powered prediction from symptoms • Random Forest based
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")  # small spacing

# -----------------------------------------------------------------------------
# Layout: sidebar + two main columns
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    st.markdown("Use this panel to switch input mode and tweak options.")

    input_mode = st.radio(
        "Input mode",
        ["Select from list", "Type symptoms (free text)"],
        index=0
    )

    st.markdown("---")
    st.markdown("**About the model**")
    st.caption(
        "Model: RandomForestClassifier (n_estimators=100, random_state=42) "
        "trained on 132 binary symptom features."
    )

col_left, col_right = st.columns([1.1, 1], gap="large")

# -----------------------------------------------------------------------------
# Left column: Symptom input
# -----------------------------------------------------------------------------
with col_left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📝 Enter Your Symptoms")

    selected_symptoms_display = []

    if input_mode == "Select from list":
        st.markdown(
            "Select symptoms that you are experiencing. "
            "You can search in the box and select multiple options."
        )

        # Quick-select chips via multiselect
        selected_symptoms_display = st.multiselect(
            "Choose symptoms (you can select many):",
            options=all_symptoms_display,
        )

        if selected_symptoms_display:
            st.markdown("**Selected symptoms:**")
            chips_html = "".join(
                f"<span class='chip'>{s.title()}</span>"
                for s in selected_symptoms_display
            )
            st.markdown(chips_html, unsafe_allow_html=True)

    else:
        st.markdown(
            "Type your symptoms separated by commas. "
            "Fuzzy matching will map them to the closest known symptoms."
        )
        user_text = st.text_area(
            "Example: headache, fever, joint pain",
            height=90
        )

        if st.button("Match & Add Symptoms"):
            raw_symptoms = [s.strip() for s in user_text.split(",") if s.strip()]
            matched = []
            not_found = []
            for sym in raw_symptoms:
                match, score = fuzzy_match_symptom(sym)
                if match:
                    matched.append(match)
                else:
                    not_found.append(sym)

            if matched:
                selected_symptoms_display = sorted(set(matched))
                st.success(f"Matched symptoms: {', '.join([m.title() for m in matched])}")
                chips_html = "".join(
                    f"<span class='chip'>{s.title()}</span>"
                    for s in selected_symptoms_display
                )
                st.markdown(chips_html, unsafe_allow_html=True)

            if not_found:
                st.warning(
                    "These symptoms were not recognized: "
                    + ", ".join(not_found)
                )

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Right column: Prediction result
# -----------------------------------------------------------------------------
with col_right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔍 Prediction")

    if selected_symptoms_display:
        if st.button("Predict Disease", use_container_width=True):
            disease_name, confidence, top3 = predict_disease_from_symptoms(
                selected_symptoms_display
            )

            if disease_name is None:
                st.error("Unable to predict. Please check your symptoms and try again.")
            else:
                # Main result
                st.markdown(
                    f"<div class='result-card'>Predicted Disease: {disease_name}</div>",
                    unsafe_allow_html=True,
                )

                # Confidence and reliability
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f} %",
                    )
                with col_b:
                    if confidence >= 0.8:
                        st.metric("Reliability", "High ✅")
                    elif confidence >= 0.5:
                        st.metric("Reliability", "Medium ⚠️")
                    else:
                        st.metric("Reliability", "Low ❌")

                # Top 3 possible diseases
                st.markdown("**Top 3 possible diseases:**")
                for rank, (d, p) in enumerate(top3, start=1):
                    st.progress(
                        p,
                        text=f"{rank}. {d} — {p * 100:.2f}%",
                    )
    else:
        st.info("Provide at least one symptom to get a prediction.")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Info / disclaimer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class='warning-box'>
        <b>⚠️ Medical Disclaimer</b><br>
        This application is for educational and informational purposes only.
        It is not a substitute for professional medical advice, diagnosis, or treatment.
        Always consult a qualified healthcare provider for any medical condition or concerns.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='footer'>
        Disease Prediction System • Built with ❤️ using Streamlit & Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)
