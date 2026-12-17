"""
Game Review Sentiment Studio: the Streamlit app for CIS3417 Coursework 2.

Page 1 (Dashboard) shows the dataset and the algorithms, with their settings and results.
Page 2 (Try it) lets anyone type a review, see the prediction and say whether it was right.

Run it with:  streamlit run app.py
The charts about tuning and learning curves read the tables saved by the notebook
(results/tables), so run the notebook first.
"""
import re
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ontology import ONTOLOGY, get_wordnet, synonyms
from sentiment_core import (ALGORITHMS, VIEWS, load_data, log_ratio, make_model,
                            positive_probability, text_to_counts, train_and_test,
                            word_contributions)

# ----------------------------------------------------------------------------------------
# Colours and style: pastel purple with stars
# ----------------------------------------------------------------------------------------
POS, NEG = "#007A14", "#8E44C7"            # green = positive, purple = negative
DEEP, ACCENT, LAV, LAV2 = "#6b3fa0", "#b48ee8", "#f3ecff", "#e6d8fb"
TABLES = Path(__file__).parent / "results" / "tables"
FEEDBACK_FILE = Path(__file__).parent / "feedback_log.csv"


st.set_page_config(page_title="Game Review Sentiment Studio", page_icon="⭐", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{font-family: Nunito, sans-serif !important;}}
.stApp {{background: #fcfaff;}}
h1, h2, h3 {{color: {DEEP} !important; font-family: Nunito, sans-serif !important;}}
h3 {{font-size: 1.15rem !important; padding-top: 0.2rem !important;}}
.brand {{background: {LAV}; border-radius: 22px; padding: 16px 22px; margin-bottom: 8px;}}
.brand b {{font-size: 1.7rem; color: {DEEP};}} .brand small {{display: block; color: #7b7088;}}
.star {{color: {ACCENT};}}
.tile {{background: {LAV}; border-radius: 18px; padding: 12px 16px;}}
.tile b {{display: block; font-size: 1.8rem; color: {DEEP}; line-height: 1.15;}}
.chip {{display: inline-block; background: {LAV}; border-radius: 999px; padding: 5px 12px; margin: 3px;}}
.met {{background: {LAV}; border-radius: 14px; padding: 8px; text-align: center;}}
.met b {{display: block; font-size: 1.4rem; color: {DEEP};}}
.cm {{display: grid; grid-template-columns: 90px 1fr 1fr; gap: 6px; text-align: center;
      align-items: center; color: #7b7088; font-size: 0.85rem;}}
.cm .v {{border-radius: 12px; padding: 14px 4px; font-size: 1.25rem; font-weight: 800;}}
.step {{padding: 4px 0 4px 36px; position: relative;}}
.step span {{position: absolute; left: 0; top: 4px; width: 26px; height: 26px; border-radius: 50%;
            background: {LAV}; color: {DEEP}; font-weight: 800; text-align: center;}}
.settings {{background: {LAV}; border-radius: 14px; padding: 8px 14px; margin: 8px 0;}}
.result {{text-align: center;}} .stars {{font-size: 2.4rem; color: {ACCENT}; letter-spacing: 4px;}}
.verdict {{font-size: 1.9rem; font-weight: 800;}}
.word {{display: inline-block; border-radius: 999px; padding: 3px 10px; margin: 3px; font-size: 0.9rem;}}
[data-testid="stVerticalBlockBorderWrapper"] {{border-radius: 20px !important; border-color: {LAV2} !important;
                                               background: white;}}
</style>""", unsafe_allow_html=True)


def chart_style(chart):
    # Shared look for every Altair chart: soft grid, Nunito labels, no frame.
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelFont="Nunito, sans-serif", titleFont="Nunito, sans-serif", gridColor="#f0eaf7", labelLimit=260, labelFontSize=12,
                            domainColor="#ddd", labelColor="#7b7088", titleColor="#7b7088")
            .configure_legend(labelFont="Nunito, sans-serif", titleFont="Nunito, sans-serif", orient="top"))


def section(title, note=""):
    st.markdown(f"## <span class='star'>✦</span> {title}", unsafe_allow_html=True)
    if note:
        st.caption(note)


def read_table(name):
    # Tables saved by the notebook; returns None if the notebook has not been run yet.
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


# ----------------------------------------------------------------------------------------
# Data and models (cached, so each model is trained only once per setting)
# ----------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading the reviews... 📚")
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Training the model... ✨")
def get_trained(name, view=None, value=None):
    return train_and_test(make_model(name, get_data(), view, value), get_data())


@st.cache_resource(show_spinner="Loading WordNet... 📖")
def get_wn():
    try:
        return get_wordnet()
    except Exception:
        return None


# The final settings chosen in the notebook, and what each algorithm does.
FINAL = {
    "Naive Bayes": ("Naive Bayes", "binary", 10),
    "SVM": ("SVM", "sublinear", 0.1),
    "Logistic Regression": ("Logistic Regression", "sublinear", 1),
    "Lexicon": ("Lexicon (improved)", None, None),
    "Stacking": ("Stacking", None, None),
}
ABOUT = {
    "Naive Bayes": (["Counts how often each word appears in positive and in negative training reviews.",
                     "Turns the counts into word probabilities for each class, smoothed by α so unseen words are not zero.",
                     "Combines the evidence of every word in a review and picks the more likely class."],
                    "Binary features (is the word present?) · α = 10"),
    "SVM": (["Describes each review with sublinear TF-IDF (1 + log count; rare words weigh more).",
             "Finds the straight boundary that separates positive from negative reviews with the widest gap.",
             "C sets how strictly it fits the training data: small C gives a simpler, smoother boundary."],
            "Sublinear TF-IDF · C = 0.1"),
    "Logistic Regression": (["Describes each review with sublinear TF-IDF.",
                             "Learns one weight per word; the weighted sum goes through a sigmoid to give a probability.",
                             "C controls regularisation: a smaller C keeps the weights small to avoid overfitting."],
                            "Sublinear TF-IDF · C = 1"),
    "Lexicon": (["Adds up the sentiment score of every word in the review.",
                 "Divides by the review length and compares the result with a cut-off learned from the data.",
                 "Improved with the training reviews: 96 wrong scores corrected and 119 missing words added."],
                "Learned cut-off · length normalisation · at least 20 reviews per changed word"),
    "Stacking": (["Three members read each review differently: NB (binary), SVM (sublinear), LR (TF-IDF + lexicon).",
                  "Each member gives its opinion, learned with 5-fold cross-validation.",
                  "A final Logistic Regression learns how much to trust each member."],
                 "Members: NB α = 10 · SVM C = 0.1 · LR C = 3 · combined by a Logistic Regression"),
}


# Short explanations of each hyperparameter, shown next to the slider in "Try other settings".
PARAM_HELP = {
    "C": "A large C fits the training data closely and risks overfitting; "
         "a small C allows some errors for a smoother boundary.",
    "alpha": "α is the smoothing: a small α trusts rare words a lot (risk of overfitting); "
             "a large α smooths more and can blur useful differences between words.",
}


VIEW_HELP = {
    "counts": "Raw word counts: a word used three times counts three times as much.",
    "binary": "Only whether each word is present: repeating a word adds nothing.",
    "tfidf": "Common words (game) weigh less, distinctive words (masterpiece) weigh more.",
    "sublinear": "Like TF-IDF, but a repeated word counts a little more, not double (1 + log count).",
    "tfidf+lexicon": "TF-IDF plus three scores from the improved lexicon (the advanced task).",
}
LEXICON_HELP = {
    "Lexicon (original)": "The lexicon as provided: sums the word scores and uses 0 as the cut-off.",
    "Lexicon (improved)": "Learned cut-off, length normalisation, 96 words re-scored and 119 added "
                          "using evidence from the training reviews.",
}
ENSEMBLE_HELP = {
    "Stacking": "A Logistic Regression learns how much to trust each member.",
    "Soft voting": "The members' probabilities are simply averaged; every member counts the same.",
}
MODEL_HELP = {
    "Naive Bayes": "Fast and simple; combines how typical each word is of each class.",
    "SVM": "My practical choice: almost the best score and quick to train.",
    "Logistic Regression": "As accurate as the SVM, and gives a real probability.",
    "Lexicon": "No learning from scratch: adds up word scores from the improved lexicon.",
    "Stacking": "Combines Naive Bayes, SVM and Logistic Regression: the highest score, but not significantly better than the SVM.",
}


def param_hint(param, chosen, final):
    # One line telling the user what their choice means compared with my final setting.
    if chosen == final:
        return f"⭐ This is my final setting ({param} = {final}), chosen by cross-validation."
    if param == "C":
        return ("⬆️ Larger C than my setting: a closer fit to the training data, more risk of overfitting."
                if chosen > final else
                "⬇️ Smaller C than my setting: a smoother boundary, more risk of underfitting.")
    return ("⬆️ More smoothing than my setting: rare words count less, more risk of underfitting."
            if chosen > final else
            "⬇️ Less smoothing than my setting: rare words count more, more risk of overfitting.")


def metrics_html(s):
    return "".join(f"<div class='met'><b>{s[k]:.3f}</b>{k}</div>"
                   for k in ["precision", "recall", "F1", "accuracy"])


def confusion_html(cm):
    # cm rows = true positive/negative, columns = predicted positive/negative.
    mx = cm.max()

    def cell(v, correct):
        bg = f"rgba(107,63,160,{0.25 + 0.75 * v / mx:.2f})" if correct else "#f6f1fc"
        col = "white" if correct and v / mx > 0.5 else DEEP
        return f"<div class='v' style='background:{bg};color:{col}'>{v:,}</div>"
    return (f"<div class='cm'><div></div><div>predicted 💚</div><div>predicted 💜</div>"
            f"<div>truly 💚</div>{cell(cm[0, 0], 1)}{cell(cm[0, 1], 0)}"
            f"<div>truly 💜</div>{cell(cm[1, 0], 0)}{cell(cm[1, 1], 1)}</div>")


# ----------------------------------------------------------------------------------------
# Header and page choice
# ----------------------------------------------------------------------------------------
st.markdown("<div class='brand' style='display:flex;justify-content:space-between;align-items:center;"
            "gap:12px;flex-wrap:wrap'><div><b>⭐ Game Review Sentiment Studio</b>"
            "<small>CIS3417 Intelligent Systems · Coursework 2 (2026–27)</small></div></div>",
            unsafe_allow_html=True)
page = st.segmented_control("Page", ["📊 Dashboard", "✍️ Try it"], default="📊 Dashboard",
                            label_visibility="collapsed", key="page") or "📊 Dashboard"
data = get_data()
X, y = data["X_train"], data["y_train"]


# ========================================================================================
# PAGE 1: DASHBOARD
# ========================================================================================
def dashboard():
    # ---------------------------- The dataset ----------------------------
    section("The dataset", "Amazon video game reviews, each stored as counts of 2,000 words. "
                           "Labels: positive or negative.")
    tiles = [(f"{len(y):,}", "training reviews"), (f"{len(data['y_test']):,}", "test reviews"),
             (f"{len(data['vocabulary']):,}", "words (features)"),
             (f"{(X == 0).mean():.1%}", "of the table is zeros")]
    for col, (big, small) in zip(st.columns(4), tiles):
        col.markdown(f"<div class='tile'><b>{big}</b>{small}</div>", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("### Positive and negative reviews")
        bal = pd.DataFrame([{"set": s, "class": c, "reviews": int((yy == v).sum())}
                            for s, yy in [("training", y), ("test", data["y_test"])]
                            for c, v in [("positive", 1), ("negative", 0)]])
        ch = alt.Chart(bal).mark_bar(cornerRadius=6).encode(
            x=alt.X("set:N", title=None, sort=["training", "test"]), xOffset="class:N",
            y=alt.Y("reviews:Q", title="reviews"),
            color=alt.Color("class:N", scale=alt.Scale(domain=["positive", "negative"], range=[POS, NEG]),
                            title=None), tooltip=["set", "class", "reviews"])
        st.altair_chart(chart_style(ch.properties(height=220)), width="stretch")
        st.caption("Both sets are almost perfectly balanced, so no re-balancing was needed.")
    with c2.container(border=True):
        st.markdown("### How long are the reviews?")
        lengths = X.sum(1)
        edges = [0, 10, 20, 30, 40, 50, 75, 100, 150, 200, np.inf]
        labels = ["0–9", "10–19", "20–29", "30–39", "40–49", "50–74", "75–99", "100–149", "150–199", "200+"]
        hist = pd.DataFrame({"words": labels, "reviews": np.histogram(lengths, bins=edges)[0]})
        ch = alt.Chart(hist).mark_bar(cornerRadius=6, color=ACCENT).encode(
            x=alt.X("words:N", sort=labels, title="vocabulary words per review"),
            y=alt.Y("reviews:Q"), tooltip=["words", "reviews"])
        st.altair_chart(chart_style(ch.properties(height=220)), width="stretch")
        st.caption(f"Median: {np.median(lengths):.0f} words per review · "
                   f"{int((lengths == 0).sum())} training and {int((data['X_test'].sum(1) == 0).sum())} "
                   "test reviews are empty.")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("### The most positive and most negative words")
        lr = log_ratio(X, y)
        frequent = (X > 0).sum(0) >= 30
        order = np.argsort(lr)
        top = [(data["vocabulary"][i], lr[i], "positive") for i in order[::-1] if frequent[i]][:8]
        bottom = [(data["vocabulary"][i], lr[i], "negative") for i in order if frequent[i]][:8]
        words = pd.DataFrame(top + bottom, columns=["word", "log-ratio", "leans"])
        ch = alt.Chart(words).mark_bar(cornerRadius=5).encode(
            y=alt.Y("word:N", sort=alt.EncodingSortField("log-ratio", order="descending"), title=None,
                    axis=alt.Axis(labelOverlap=False)),
            x=alt.X("log-ratio:Q", title="← negative     positive →"),
            color=alt.Color("leans:N", scale=alt.Scale(domain=["positive", "negative"], range=[POS, NEG]),
                            legend=None), tooltip=["word", alt.Tooltip("log-ratio:Q", format=".2f")])
        st.altair_chart(chart_style(ch.properties(height=360)), width="stretch")
        st.caption("Smoothed log-ratio from the training reviews (words in at least 30 reviews). "
                   "Some are game names (materia, starcraft): a sign of topic bias.")
    with c2.container(border=True):
        st.markdown("### How I handled the data")
        st.markdown("".join(f"<span class='chip'>{c}</span>" for c in [
            "🔍 checked: no test review is copied from training", "🕳️ kept the empty reviews",
            "🧱 used the 2,000 given words (no word order)", "🎯 tuned on training only, tested once"]),
            unsafe_allow_html=True)
        st.markdown("### Four ways to describe a review")
        t9 = read_table("T9_improvement_experiments.csv")
        if t9 is not None:
            t9 = t9[t9.view != "tfidf+lexicon"].copy()
            t9["start"] = 0.8  # bars start at the left edge of the axis
            t9["option"] = t9.model.str.replace("Logistic Regression", "LR").str.replace("Naive Bayes", "NB") \
                + " · " + t9.view + np.where(t9.chosen == "yes", " ★", "")
            ch = alt.Chart(t9).mark_bar(cornerRadius=5).encode(
                y=alt.Y("option:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("start:Q", scale=alt.Scale(domain=[0.8, 0.86]), title="weighted F1 (repeated CV)"),
                x2="F1 mean (3x5 CV):Q",
                color=alt.condition(alt.datum.chosen == "yes", alt.value(DEEP), alt.value(ACCENT)),
                tooltip=["model", "view", alt.Tooltip("F1 mean (3x5 CV):Q", format=".4f")])
            st.altair_chart(chart_style(ch.properties(height=250)), width="stretch")
            st.caption("counts · binary (present or not) · TF-IDF · sublinear TF-IDF. ★ = chosen view.")
        else:
            st.info("Run the notebook first to see this chart.")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("### Making the lexicon better, step by step")
        t2 = read_table("T2_lexicon_steps.csv")
        if t2 is not None:
            t2["step"] = t2.version.str.replace("+ ", "", regex=False).str.replace(" (improved)", "", regex=False)
            t2["last"] = t2.index == t2.index[-1]
            t2["start"] = 0.5
            ch = alt.Chart(t2).mark_bar(cornerRadius=5).encode(
                y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("start:Q", title="weighted F1 (CV)", scale=alt.Scale(domain=[0.5, 0.8])),
                x2="f1_weighted mean:Q",
                color=alt.condition(alt.datum.last, alt.value(DEEP), alt.value(ACCENT)),
                tooltip=["step", alt.Tooltip("f1_weighted mean:Q", format=".3f")])
            st.altair_chart(chart_style(ch.properties(height=230)), width="stretch")
        in_lex = sum(w in data["lexicon"] for w in data["vocabulary"])
        st.caption(f"The lexicon covers {in_lex:,} of the 2,000 words but missed key ones (best, love). "
                   "Evidence from the training reviews fixed most of the gap.")
    with c2.container(border=True):
        st.markdown("### How much does more data help?")
        t6 = read_table("T6_learning_curves.csv")
        if t6 is not None:
            t6 = t6.replace({"model": {"Logistic Regression": "LR", "Naive Bayes": "NB"}})
            colours = alt.Scale(domain=["NB", "SVM", "LR"], range=["#257de0", "#f47230", "#00b894"])
            base = alt.Chart(t6).encode(
                x=alt.X("training reviews:Q", scale=alt.Scale(domain=[300, 4300], zero=False),
                        axis=alt.Axis(values=sorted(t6["training reviews"].unique().tolist()))),
                y=alt.Y("CV F1 mean:Q", scale=alt.Scale(domain=[0.75, 0.86]), title="weighted F1 (CV)"),
                color=alt.Color("model:N", scale=colours, legend=None))
            lines = base.mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
                strokeDash=alt.StrokeDash("model:N", scale=alt.Scale(domain=["NB", "SVM", "LR"],
                                                                     range=[[1, 0], [8, 4], [2, 3]]), legend=None),
                tooltip=["model", "training reviews", alt.Tooltip("CV F1 mean:Q", format=".3f")])
            # A name at the end of each line, so no legend is needed.
            last = int(t6["training reviews"].max())
            ends = [base.transform_filter((alt.datum["training reviews"] == last) & (alt.datum.model == m))
                    .mark_text(align="left", dx=10, dy=dy, fontSize=13, fontWeight="bold").encode(text="model:N")
                    for m, dy in [("NB", 0), ("SVM", 9), ("LR", -9)]]
            st.altair_chart(chart_style(alt.layer(lines, *ends).properties(height=380)), width="stretch")
            st.caption("F1 rises quickly up to about 1,600 reviews, then the gains slow down: more data would help only a little. The limit comes mainly from the bag-of-words format (no word order or negation).")

    # ---------------------------- The algorithms ----------------------------
    section("The algorithms", "Pick an algorithm to see how it works, its settings and its results "
                              "on the 4,999 test reviews.")
    algo = st.pills("Algorithm", list(FINAL), default="SVM", label_visibility="collapsed") or "SVM"
    name, view, value = FINAL[algo]
    steps, settings = ABOUT[algo]

    left, right = st.columns([1.1, 1])
    with left.container(border=True):
        st.markdown(f"### How {algo} works")
        st.markdown("".join(f"<div class='step'><span>{i}</span>{s}</div>" for i, s in enumerate(steps, 1)),
                    unsafe_allow_html=True)
        st.markdown(f"<div class='settings'>⚙️ <b>Settings:</b> {settings}</div>", unsafe_allow_html=True)
        t12 = read_table("T12_test_by_parameter.csv")
        if algo in ALGORITHMS and t12 is not None:
            param = ALGORITHMS[algo]["param"]
            curve = t12[t12.model == algo][[param, "CV F1 (training)", "test F1"]].melt(
                param, var_name="measured on", value_name="F1")
            st.markdown(f"### Changing {param}: cross-validation vs test set")
            base = alt.Chart(curve).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X(f"{param}:Q", scale=alt.Scale(type="log")),
                y=alt.Y("F1:Q", scale=alt.Scale(zero=False), title="weighted F1"),
                color=alt.Color("measured on:N", scale=alt.Scale(range=[DEEP, ACCENT]), title=None),
                strokeDash="measured on:N", tooltip=[param, "measured on", alt.Tooltip("F1:Q", format=".4f")])
            rule = alt.Chart(pd.DataFrame({param: [value]})).mark_rule(color=ACCENT, strokeDash=[4, 4]).encode(x=f"{param}:Q")
            st.altair_chart(chart_style((base + rule).properties(height=210)), width="stretch")
            st.caption(f"★ The dashed line is the value chosen by cross-validation ({param} = {value}). "
                       "Too small a value underfits and too large a value overfits.")
        elif algo == "Lexicon":
            t2 = read_table("T2_lexicon_steps.csv")
            if t2 is not None:
                st.markdown("### Making the lexicon better, step by step")
                t2["step"] = t2.version.str.replace("+ ", "", regex=False).str.replace(" (improved)", "", regex=False)
                t2["last"] = t2.index == t2.index[-1]
                t2["start"] = 0.5
                ch = alt.Chart(t2).mark_bar(cornerRadius=5).encode(
                    y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                    x=alt.X("start:Q", title="weighted F1 (CV)", scale=alt.Scale(domain=[0.5, 0.8])),
                    x2="f1_weighted mean:Q",
                    color=alt.condition(alt.datum.last, alt.value(DEEP), alt.value(ACCENT)),
                    tooltip=["step", alt.Tooltip("f1_weighted mean:Q", format=".3f")])
                text = ch.mark_text(align="left", dx=4, color=DEEP).encode(
                    x="f1_weighted mean:Q", text=alt.Text("f1_weighted mean:Q", format=".3f"))
                st.altair_chart(chart_style((ch + text).properties(height=230)), width="stretch")
                st.caption("Each step was added on top of the previous one. Adding the missing words "
                           "(such as best and love) gave the largest gain.")
        elif algo == "Stacking":
            gain = read_table("T9b_ensembles_vs_best_single.csv")
            if gain is not None:
                st.markdown("### Stacking and soft voting compared with the SVM")
                g = gain.rename(columns={"F1 mean (3x5 CV)": "F1", "p-value (corrected t-test)": "p"}).copy()
                g["option"] = g.option.str.replace(" (different views)", "", regex=False) \
                                      .str.replace(" (sublinear)", "", regex=False)
                g["label"] = [f"{f:.4f}" if pd.isna(pv) else f"{f:.4f} (p = {pv:.2f})" for f, pv in zip(g.F1, g.p)]
                g["start"] = 0.84
                g["svm"] = g.option == "SVM"
                ch = alt.Chart(g).mark_bar(cornerRadius=5).encode(
                    y=alt.Y("option:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                    x=alt.X("start:Q", title="weighted F1 (repeated CV)", scale=alt.Scale(domain=[0.84, 0.856])),
                    x2="F1:Q",
                    color=alt.condition(alt.datum.svm, alt.value(DEEP), alt.value(ACCENT)),
                    tooltip=["option", alt.Tooltip("F1:Q", format=".4f"), "folds better",
                             alt.Tooltip("p:Q", format=".3f")])
                text = ch.mark_text(align="left", dx=4, color=DEEP).encode(x="F1:Q", text="label:N")
                st.altair_chart(chart_style((ch + text).properties(height=170)), width="stretch")
                st.caption("Both ensembles beat the SVM in only 7 of 15 folds and the gain is not "
                           "significant, so the faster SVM was chosen as the best algorithm. "
                           "Why the members disagree is shown under Going further.")
    with right.container(border=True):
        _, scores, per_class, cm = get_trained(name, view, value)
        st.markdown("### Results on the test set")
        st.markdown(f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px'>"
                    f"{metrics_html(scores)}</div>", unsafe_allow_html=True)
        st.markdown("### Confusion matrix")
        st.markdown(confusion_html(cm), unsafe_allow_html=True)
        st.caption(f"{cm[0, 1] + cm[1, 0]:,} of 4,999 test reviews misclassified · "
                   f"training took {scores['train time (s)']:.2f} s")

        # User choice: try other settings for this algorithm.
        with st.expander("🎛️ Try other settings"):
            if algo in ALGORITHMS:
                a = ALGORITHMS[algo]
                v_col, p_col = st.columns(2)
                u_view = v_col.selectbox("Describe reviews as", a["views"], index=a["views"].index(view),
                                         format_func=lambda v: f"{v}: {VIEWS[v]}", key=f"v_{algo}",
                                         help="How each review is turned into numbers before the model reads it.")
                v_col.caption(f"ℹ️ {VIEW_HELP[u_view]}  \n" + ("⭐ This is my final view." if u_view == view
                              else f"My final view is {view}; compare the scores below."))
                u_value = p_col.select_slider(f"{a['param']}", a["values"], value=value, key=f"p_{algo}",
                                              help=PARAM_HELP[a["param"]])
                st.caption(f"ℹ️ {PARAM_HELP[a['param']]}  \n{param_hint(a['param'], u_value, value)}")
                _, s2, _, cm2 = get_trained(algo, u_view, u_value)
                st.markdown(f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px'>"
                            f"{metrics_html(s2)}</div>", unsafe_allow_html=True)
                st.write("")
                st.markdown(confusion_html(cm2), unsafe_allow_html=True)
                diff = s2["F1"] - scores["F1"]
                st.caption(f"F1 {diff:+.3f} compared with my final setting.")
            elif algo == "Lexicon":
                version = st.radio("Lexicon version", ["Lexicon (original)", "Lexicon (improved)"],
                                   index=1, horizontal=True)
                st.caption(f"ℹ️ {LEXICON_HELP[version]}")
                _, s2, _, cm2 = get_trained(version)
                st.markdown(f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px'>"
                            f"{metrics_html(s2)}</div>", unsafe_allow_html=True)
                st.write("")
                st.markdown(confusion_html(cm2), unsafe_allow_html=True)
            else:
                ens = st.radio("Ensemble type", ["Stacking", "Soft voting"], horizontal=True)
                st.caption(f"ℹ️ {ENSEMBLE_HELP[ens]}")
                _, s2, _, cm2 = get_trained(ens)
                st.markdown(f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px'>"
                            f"{metrics_html(s2)}</div>", unsafe_allow_html=True)
                st.write("")
                st.markdown(confusion_html(cm2), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("### All algorithms side by side")
        rows = []
        for label, n in [("Stacking", "Stacking"), ("Soft voting", "Soft voting"), ("SVM", "SVM"),
                         ("Logistic Regression", "Logistic Regression"), ("Naive Bayes", "Naive Bayes"),
                         ("Lexicon (improved)", "Lexicon (improved)"), ("Lexicon (original)", "Lexicon (original)")]:
            v, p = (FINAL[n][1], FINAL[n][2]) if n in FINAL else (None, None)
            rows.append({"model": label, "F1": get_trained(n, v, p)[1]["F1"]})
        allm = pd.DataFrame(rows).sort_values("F1", ascending=False)
        allm["start"] = 0.5
        allm["kind"] = np.where(allm.model == "Stacking", "best", np.where(allm.model.str.startswith("Lexicon"), "lexicon", "ml"))
        ch = alt.Chart(allm).mark_bar(cornerRadius=6).encode(
            y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
            x=alt.X("start:Q", scale=alt.Scale(domain=[0.5, 0.9]), title="weighted F1 on the test set"), x2="F1:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "ml", "lexicon"], range=[DEEP, ACCENT, LAV2]),
                            legend=None), tooltip=["model", alt.Tooltip("F1:Q", format=".4f")])
        text = ch.mark_text(align="left", dx=4, color=DEEP).encode(x="F1:Q", text=alt.Text("F1:Q", format=".3f"))
        st.altair_chart(chart_style((ch + text).properties(height=230)), width="stretch")
        st.caption("Stacking scored highest, but the difference from SVM and Logistic Regression is not "
                   "significant (McNemar's test). The SVM is the practical choice: almost the same score, "
                   "about 14 times faster to train.")

    # ---------------------------- Going further ----------------------------
    section("Going further", "Extra experiments from the notebook: are the differences real, does "
                             "combining models help, and do synonyms or a game ontology add anything?")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("### Are the differences real? (McNemar's test)")
        mcn = read_table("T5c_mcnemar.csv")
        if mcn is not None:
            mcn["pair"] = (mcn["model A"].str.replace(" (different views)", "", regex=False) + " vs "
                           + mcn["model B"])
            long = pd.concat([
                pd.DataFrame({"pair": mcn.pair, "reviews": -mcn["only A right"], "who": "only the first is right"}),
                pd.DataFrame({"pair": mcn.pair, "reviews": mcn["only B right"], "who": "only the second is right"})])
            ch = alt.Chart(long).mark_bar(cornerRadius=4).encode(
                y=alt.Y("pair:N", sort=list(mcn.pair), title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("reviews:Q", title="← only the first model right    only the second model right →",
                        axis=alt.Axis(labelExpr="abs(datum.value)")),
                color=alt.Color("who:N", scale=alt.Scale(range=[DEEP, ACCENT]), legend=None),
                tooltip=["pair", alt.Tooltip("reviews:Q", format="d")])
            st.altair_chart(chart_style(ch.properties(height=220)), width="stretch")
            verdicts = " · ".join(f"{p}: {'✔ significant' if v == 'yes' else '✘ not significant'}"
                                  for p, v in zip(mcn.pair, mcn["significant (p < 0.05)"]))
            st.caption("Equal bars mean neither model is really better. " + verdicts)
        else:
            st.info("Run the notebook first to see this chart.")
    with c2.container(border=True):
        st.markdown("### Does combining the models help?")
        div = read_table("T4b_diversity.csv")
        if div is not None:
            long = div.melt("team", ["reviews where members disagree (%)", "all three wrong (%)"],
                            var_name="measure", value_name="%")
            long["measure"] = long.measure.str.replace(" (%)", "", regex=False)
            ch = alt.Chart(long).mark_bar(cornerRadius=5).encode(
                x=alt.X("measure:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="team:N",
                y=alt.Y("%:Q", title="% of training reviews"),
                color=alt.Color("team:N", scale=alt.Scale(range=[ACCENT, DEEP]), title=None),
                tooltip=["team", "measure", "%"])
            text = ch.mark_text(dy=-8, color=DEEP).encode(text=alt.Text("%:Q", format=".1f"))
            st.altair_chart(chart_style((ch + text).properties(height=220)), width="stretch")
            gain = read_table("T9b_ensembles_vs_best_single.csv")
            extra = ""
            if gain is not None and len(gain) > 1:
                g = gain.iloc[1:]
                extra = (f" Even so, the ensembles beat the best single model by only "
                         f"{g['difference vs best single model'].min():.3f}–{g['difference vs best single model'].max():.3f} "
                         f"(p ≈ {g['p-value (corrected t-test)'].min():.2f}): not a real gain.")
            st.caption("Giving each model a different view made them disagree more and share fewer "
                       "mistakes." + extra)

    with st.container(border=True):
        st.markdown("### Synonyms and the game ontology: what changed the score?")
        rows = []
        t10b, t10c = read_table("T10b_lexicon_synonym_filling.csv"), read_table("T10c_synonym_expansion.csv")
        t11b, t11c = read_table("T11b_topic_entity_removal.csv"), read_table("T11c_aspect_features.csv")
        if t10b is not None:
            r = t10b[t10b["how missing words are filled"] == "synonyms (all senses)"].iloc[0]
            rows.append(("Lexicon: fill missing words with synonyms", r["difference vs no filling"]))
        if t10c is not None:
            for _, r in t10c[t10c["synonyms from"] == "all senses"].iterrows():
                rows.append((f"{r['model'].replace('Logistic Regression', 'LR')}: share counts between synonyms",
                             r["difference vs sublinear"]))
        if t11b is not None:
            r = t11b.iloc[1]
            rows.append(("SVM: remove platform and title words", r["change"]))
            rows.append(("SVM: remove 108 random words (control)", r["change (random words)"]))
        if t11c is not None:
            rows.append(("SVM: add game-aspect counts", t11c.iloc[0]["difference"]))
        if rows:
            eff = pd.DataFrame(rows, columns=["experiment", "change in F1"])
            eff["effect"] = np.where(eff["change in F1"] > 0, "helped", "hurt")
            ch = alt.Chart(eff).mark_bar(cornerRadius=5).encode(
                y=alt.Y("experiment:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("change in F1:Q", title="change in weighted F1 (repeated cross-validation)"),
                color=alt.Color("effect:N", scale=alt.Scale(domain=["helped", "hurt"], range=[POS, NEG]),
                                legend=None),
                tooltip=["experiment", alt.Tooltip("change in F1:Q", format="+.4f")])
            pos_text = ch.transform_filter(alt.datum["change in F1"] > 0).mark_text(
                align="left", dx=4, color=POS).encode(text=alt.Text("change in F1:Q", format="+.3f"))
            neg_text = ch.transform_filter(alt.datum["change in F1"] <= 0).mark_text(
                align="right", dx=-4, color=NEG).encode(text=alt.Text("change in F1:Q", format="+.3f"))
            st.altair_chart(chart_style(alt.layer(ch, pos_text, neg_text).properties(height=230)
                                        .resolve_scale(color="independent")), width="stretch")
            st.caption("Synonyms helped the lexicon a little without any labels, but hurt the models: "
                       "WordNet ignores context (it lists awful as a synonym of amazing). Removing platform "
                       "and title words hurt about three times more than removing random words, a sign of "
                       "topic bias. Counting game aspects added nothing: a bag of words cannot tell what was "
                       "praised and what was criticised.")
        else:
            st.info("Run the notebook first to see this chart.")


# ========================================================================================
# PAGE 2: TRY IT
# ========================================================================================
def review_to_counts(text, use_synonyms):
    # Turns a review into word counts. A word outside the 2,000-word vocabulary can borrow the
    # count of its WordNet synonyms that are in it (for example, sluggish -> slow, dull).
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    vocabulary = data["vocabulary"]
    x = text_to_counts(text, vocabulary)
    mapped = {}
    wn = get_wn() if use_synonyms else None
    if wn is not None:
        index = {w: i for i, w in enumerate(vocabulary)}
        for token in set(re.findall(r"\b\w\w+\b", text.lower())):
            if token not in index and token not in ENGLISH_STOP_WORDS:
                found = sorted(s for s in synonyms(token, wn) if s in index)
                if found:
                    mapped[token] = found
                    for s in found:
                        x[index[s]] += 1 / len(found)
    return x, mapped


def save_feedback(review, model, predicted, correct):
    # Keeps a record of every check, so the feedback can be analysed later.
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "model": model,
                         "review": review, "predicted": predicted, "user says correct": correct}])
    row.to_csv(FEEDBACK_FILE, mode="a", header=not FEEDBACK_FILE.exists(), index=False)


def try_it():
    section("Try the system", "Write any video game review. The system decides if it is positive or "
                              "negative, then you tell it whether it was right.")
    examples = {
        "🌟 Happy gamer": "Best game I have played all year. The story is amazing and the controls are smooth. So much fun with friends!",
        "😤 Disappointed": "Boring and repetitive. The camera is terrible, the levels are short and it was a waste of money.",
        "🤔 Mixed feelings": "The graphics look great and I wanted to love it, but the gameplay gets dull after a few hours.",
    }
    st.session_state.setdefault("tally", {})
    left, right = st.columns([1.1, 1])
    with left.container(border=True):
        for col, (label, text) in zip(st.columns(3), examples.items()):
            if col.button(label, width="stretch"):
                st.session_state["review"] = text
        review = st.text_area("Your review", key="review", height=150,
                              placeholder="e.g. The story is amazing and the controls feel great! (try 'sluggish')")
        model_name = st.selectbox("Which model should read it?", list(FINAL), index=1, key="try_model")
        st.caption(f"ℹ️ {MODEL_HELP[model_name]}")
        use_syn = st.toggle("🔁 Help with unknown words (WordNet synonyms)", value=True,
                            help="A word outside the 2,000-word vocabulary (e.g. sluggish) borrows "
                                 "the count of its synonyms that are in it (slow, dull).")

    with right.container(border=True):
        if not review.strip():
            st.markdown("<div class='result' style='padding:50px 0;color:#7b7088'>⭐<br>Your result "
                        "will appear here.</div>", unsafe_allow_html=True)
            return
        x, mapped = review_to_counts(review, use_syn)
        if x.sum() == 0:
            st.markdown("<div class='result' style='padding:40px 0'>🙈 None of these words are in the "
                        "2,000-word vocabulary.<br>Try writing a little more!</div>", unsafe_allow_html=True)
            return
        name, view, value = FINAL[model_name]
        model = get_trained(name, view, value)[0]
        p = positive_probability(model, x)
        positive = model.predict(x.reshape(1, -1))[0] == 1
        n_stars = max(1, int(round(1 + 4 * p)))
        verdict = (f"<div class='verdict' style='color:{POS}'>Positive 💚</div>" if positive
                   else f"<div class='verdict' style='color:{NEG}'>Negative 💜</div>")
        sure = p if positive else 1 - p
        st.markdown(f"<div class='result'><div class='stars'>{'★' * n_stars}{'☆' * (5 - n_stars)}</div>"
                    f"{verdict}<div style='color:#7b7088'>{sure:.0%} sure · read by {model_name}</div></div>",
                    unsafe_allow_html=True)
        if mapped:
            st.caption("🔁 Synonyms used: " + "; ".join(f"{w} → {', '.join(v)}" for w, v in mapped.items()))
        contrib = word_contributions(model, x, data["vocabulary"])
        if contrib is not None and len(contrib):
            st.markdown("<div class='result'><b style='color:#6b3fa0'>Words that made the difference</b><br>" +
                        "".join(f"<span class='word' style='background:{'#e3f4e6' if v > 0 else '#f1e6fb'};"
                                f"color:{POS if v > 0 else NEG}'>{w} {'↑' if v > 0 else '↓'}</span>"
                                for w, v in contrib.head(8).itertuples(index=False)) + "</div>",
                        unsafe_allow_html=True)

        # Feedback: was the prediction right?
        key = (review, model_name)
        st.markdown("<div class='result'><b>Was this right?</b></div>", unsafe_allow_html=True)
        if st.session_state.get("answered") == key:
            st.success("🌟 Thank you! Your answer was saved.")
        else:
            yes, no = st.columns(2)
            for col, label, ok in [(yes, "✅ Yes, right", True), (no, "❌ No, wrong", False)]:
                if col.button(label, width="stretch", key=f"fb_{ok}"):
                    t = st.session_state["tally"].setdefault(model_name, [0, 0])
                    t[0 if ok else 1] += 1
                    save_feedback(review, model_name, "positive" if positive else "negative", ok)
                    st.session_state["answered"] = key
                    st.rerun()

    with st.container(border=True):
        st.markdown("### ⭐ Your checks so far")
        tally = st.session_state["tally"]
        if not tally:
            st.caption("✦ After each result, tell the system if it was right. Your checks are counted here "
                       "and saved to feedback_log.csv. ✦")
        else:
            st.dataframe(pd.DataFrame([{"model": m, "right": r, "wrong": w,
                                        "accuracy on your reviews": f"{r / (r + w):.0%}"}
                                       for m, (r, w) in tally.items()]),
                         hide_index=True, width="stretch")


if page == "📊 Dashboard":
    dashboard()
else:
    try_it()
