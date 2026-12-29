import html
import os
import random
import re

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Movie Genre Predictor", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_sample():
    return pd.read_csv("sample_movies.csv") if os.path.exists("sample_movies.csv") else None


def clean(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def explain(text, genre_idx, k=10):
    """Terms that contributed most to the predicted genre (tf-idf value x coefficient)."""
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    vec = tfidf.transform([text]).tocoo()
    names = tfidf.get_feature_names_out()
    impact = vec.data * clf.coef_[genre_idx, vec.col]
    df = pd.DataFrame({"term": names[vec.col], "impact": impact})
    return df.sort_values("impact", ascending=False).head(k)


def highlight(raw, terms):
    words = {t for t in terms if " " not in t}
    parts = re.split(r"([A-Za-z]+)", raw)
    out = []
    for p in parts:
        if p.lower() in words:
            out.append(f"<mark style='background:#ff4b4b55;color:inherit;"
                       f"padding:0 3px;border-radius:3px'>{html.escape(p)}</mark>")
        else:
            out.append(html.escape(p))
    return "".join(out)


model = load_model()
sample = load_sample()
genres = sorted(model.classes_)

EXAMPLES = {
    "👻 Horror": "A group of friends are hunted one by one by a masked killer in an abandoned house.",
    "😂 Comedy": "Two clumsy roommates accidentally become the owners of a failing restaurant and must fake their way through a disastrous food critic visit.",
    "🚀 Sci-Fi": "In the year 2300, a crew of astronauts discovers an alien signal near Jupiter and must decide whether to answer it before their ship runs out of fuel.",
    "🤠 Western": "A lone gunslinger rides into a dusty frontier town to confront the outlaw gang that burned his ranch.",
    "🎥 Documentary": "This film follows scientists over ten years as they study the melting glaciers of Greenland and interview local communities affected by rising seas.",
}

# ---------- session state ----------
for k, v in {"title": "", "plot": "", "rounds": 0, "you": 0, "bot": 0,
             "g_done": False, "g_idx": None, "g_model_pred": None}.items():
    st.session_state.setdefault(k, v)
if sample is not None and st.session_state.g_idx is None:
    st.session_state.g_idx = random.randrange(len(sample))


def set_example(text):
    st.session_state.title = ""
    st.session_state.plot = text


def new_round():
    st.session_state.g_idx = random.randrange(len(sample))
    st.session_state.g_done = False


def lock_in():
    row = sample.iloc[st.session_state.g_idx]
    mp = model.predict([clean(row["title"] + " " + row["description"])])[0]
    st.session_state.g_model_pred = mp
    st.session_state.g_done = True
    st.session_state.rounds += 1
    st.session_state.you += int(st.session_state.g_guess == row["genre"])
    st.session_state.bot += int(mp == row["genre"])


# ---------- sidebar ----------
with st.sidebar:
    st.header("About the model")
    st.write("TF-IDF (unigrams + bigrams) with Logistic Regression, "
             "trained on ~54k movie plots across 27 genres.")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "60.5%")
    c2.metric("Macro F1", "0.428")
    st.caption("Evaluated on a held-out test set of 54,200 movies. "
               "Class imbalance handled with balanced class weights.")

# ---------- main ----------
st.title("🎬 Movie Genre Predictor")
tab_predict, tab_game, tab_explore, tab_challenge, tab_mistakes, tab_batch, tab_perf = st.tabs(
    ["🎯 Predict", "🎮 You vs Model", "🔤 Genre Explorer", "🎭 Genre Challenge",
     "🧐 Model Mistakes", "📂 Batch", "📊 Model performance"])
# ===== Predict =====
with tab_predict:
    st.write("Paste a plot summary, or try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(label, on_click=set_example, args=(text,), use_container_width=True)

    left, right = st.columns([3, 2])
    result = None

    with left:
        st.text_input("Movie title (optional)", key="title")
        st.text_area("Plot summary", height=200, key="plot")
        go = st.button("Predict genre", type="primary")

    with right:
        if go:
            if len(st.session_state.plot.split()) < 5:
                st.warning("Please enter a longer plot summary (at least 5 words).")
            else:
                raw = st.session_state.plot
                text = clean(st.session_state.title + " " + raw)
                probs = model.predict_proba([text])[0]
                order = probs.argsort()[::-1][:3]
                st.subheader(f"Predicted: {model.classes_[order[0]].title()}")
                st.caption("Genre mix (top 3)")
                for i in order:
                    st.write(f"**{model.classes_[i]}**: {probs[i]:.1%}")
                    st.progress(float(probs[i]))
                result = {"text": text, "raw": raw, "idx": int(order[0])}
        else:
            st.info("Your prediction will appear here.")

    if result:
        st.divider()
        st.subheader("🔍 Why this prediction?")
        exp = explain(result["text"], result["idx"])
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Words and phrases that pushed the model toward this genre")
            st.bar_chart(exp.set_index("term")["impact"])
        with c2:
            st.caption("Highlighted in your plot")
            st.markdown(highlight(result["raw"], exp["term"]), unsafe_allow_html=True)

# ===== Game =====
with tab_game:
    if sample is None:
        st.warning("sample_movies.csv not found. Run the sample cell in the notebook first.")
    else:
        st.write("Read the plot, guess the genre, then see if you can beat the model!")
        m1, m2, m3 = st.columns(3)
        m1.metric("Rounds", st.session_state.rounds)
        m2.metric("You", st.session_state.you)
        m3.metric("Model", st.session_state.bot)

        row = sample.iloc[st.session_state.g_idx]
        st.subheader(row["title"])
        st.write(row["description"])
        st.selectbox("Your guess", genres, key="g_guess",
                     disabled=st.session_state.g_done)

        if not st.session_state.g_done:
            st.button("Lock in guess", on_click=lock_in, type="primary")
        else:
            truth, mp = row["genre"], st.session_state.g_model_pred
            st.markdown(f"**Actual genre:** {truth}")
            st.write(f"{'✅' if st.session_state.g_guess == truth else '❌'} "
                     f"You guessed **{st.session_state.g_guess}**")
            st.write(f"{'✅' if mp == truth else '❌'} The model guessed **{mp}**")
            st.button("Next movie ➡️", on_click=new_round)

# ===== Batch =====
with tab_batch:
    st.write("Upload a CSV with a **description** column (and optionally **title**) "
             "to predict genres for many movies at once.")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        df = pd.read_csv(up).head(5000)
        if "description" not in df.columns:
            st.error("The CSV needs a 'description' column.")
        else:
            titles = df["title"].fillna("") if "title" in df.columns else pd.Series("", index=df.index)
            texts = (titles + " " + df["description"].fillna("")).apply(clean)
            df["predicted_genre"] = model.predict(texts)
            st.dataframe(df.head(50))
            st.download_button("Download predictions",
                               df.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")

# ===== Performance =====
with tab_perf:
    st.subheader("Model comparison")
    if os.path.exists("model_comparison.csv"):
        st.dataframe(pd.read_csv("model_comparison.csv"), hide_index=True)
    st.caption("Logistic Regression had the best macro F1. "
               "Linear SVM was about 12x faster to train with similar results.")
    for file, caption in [
        ("genre_distribution.png", "Training data is heavily imbalanced"),
        ("f1_per_genre.png", "F1 score per genre"),
        ("confusion_matrix.png", "Most errors are between drama, comedy, short and documentary"),
    ]:
        if os.path.exists(file):
            st.image(file, caption=caption, use_container_width=True)
# ===== Genre Explorer =====
@st.cache_resource
def feature_names():
    return model.named_steps["tfidf"].get_feature_names_out()


with tab_explore:
    st.write("Which words and phrases does the model associate most strongly with each genre?")
    g = st.selectbox("Pick a genre", genres, index=genres.index("western"), key="explore_genre")
    gi = list(model.classes_).index(g)
    coefs = model.named_steps["clf"].coef_[gi]
    top = (pd.DataFrame({"term": feature_names(), "weight": coefs})
           .sort_values("weight", ascending=False).head(15))
    st.bar_chart(top.set_index("term")["weight"])
    st.caption("Higher weight = stronger signal for this genre. "
               "Chart bars are listed alphabetically; the table below is ranked.")
    st.dataframe(top.reset_index(drop=True), hide_index=True)

# ===== Genre Challenge =====
with tab_challenge:
    st.write("Pick a target genre and write a plot that convinces the model. "
             "Your score is the model's confidence in that genre.")
    target = st.selectbox("Target genre", genres, index=genres.index("horror"), key="ch_target")
    attempt = st.text_area("Your plot", height=150, key="ch_text",
                           placeholder="Write a short plot summary here...")
    if st.button("Score my plot", type="primary"):
        if len(attempt.split()) < 5:
            st.warning("Write at least 5 words.")
        else:
            probs = model.predict_proba([clean(attempt)])[0]
            ti = list(model.classes_).index(target)
            pred = model.classes_[probs.argmax()]
            st.metric(f"Model's confidence in '{target}'", f"{probs[ti]:.1%}")
            st.progress(float(probs[ti]))
            if pred == target:
                st.success(f"You convinced the model! It predicts **{target}**.")
            else:
                st.info(f"Not yet. The model thinks it's **{pred}** "
                        f"({probs.max():.1%}). Try adding more {target}-style words.")

# ===== Model Mistakes =====
@st.cache_data
def sample_with_preds():
    df = load_sample().copy()
    texts = (df["title"].fillna("") + " " + df["description"].fillna("")).apply(clean)
    df["predicted"] = model.predict(texts)
    return df


with tab_mistakes:
    if sample is None:
        st.warning("sample_movies.csv not found.")
    else:
        sp = sample_with_preds()
        acc = (sp["genre"] == sp["predicted"]).mean()
        st.write(f"On this sample of {len(sp)} movies the model is right "
                 f"**{acc:.0%}** of the time. Here is where it goes wrong:")
        pick = st.selectbox("Filter by true genre", ["all"] + genres, key="mist_genre")
        wrong = sp[sp["genre"] != sp["predicted"]]
        if pick != "all":
            wrong = wrong[wrong["genre"] == pick]
        st.caption(f"{len(wrong)} mistakes shown")
        for _, r in wrong.head(10).iterrows():
            with st.expander(f"{r['title']}  |  true: {r['genre']}  →  predicted: {r['predicted']}"):
                st.write(r["description"])