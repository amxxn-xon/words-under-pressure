# ============================================================
# WORDS UNDER PRESSURE: CRISIS TALK CLASSIFIER
# Can a machine tell crisis talk from normal talk in cockpit voice
# recorder (CVR) transcripts, from the words alone?
#
# Written by Muhammed Ameen KP
# MA Computational Linguistics, EFLU Hyderabad
# MACLINGE 583 Introduction to Machine Learning, Dr. Iram Ali Ahmad
# End semester project, December 2026
#
# A note from me before you read the code... I kept this as one
# script on purpose, so you can read it top to bottom like the slides.
# Every section starts with a short note in my own words about what
# it does and why I did it that way, and the small comments explain
# the lines themselves.
#
# Data   Noort, Reader and Gillespie (2021a), Data in Brief 39, 107602
#        (CC BY licence), file data_raw/mmc2.csv
# Run    python crisis_talk_classifier.py
#        (set APPLY_HAND_CHECK=1 to rerun with my hand checked onsets)
# Code   https://github.com/amxxn-xon/words-under-pressure
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------
# Ameen: These are all the tools I use. pandas and numpy for the tables, matplotlib for the figures,
#        wordfreq for how common a word is, and scikit-learn for every model we did in class.

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to files instead of opening windows
import matplotlib.pyplot as plt

from wordfreq import zipf_frequency        # how common a word is (1-7 scale)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, adjusted_rand_score
)
from scipy.stats import wilcoxon

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
# Set APPLY_HAND_CHECK=1 to rerun everything with my hand-checked onsets
# (results then go to outputs_handcheck/ so the main results stay as they are)
APPLY_HAND_CHECK = os.environ.get("APPLY_HAND_CHECK") == "1"
OUT = ROOT / ("outputs_handcheck" if APPLY_HAND_CHECK else "outputs")
DATA_OUT = OUT if APPLY_HAND_CHECK else ROOT / "data"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)

LOG = open(OUT / "run_log.txt", "w", encoding="utf-8")


def say(*parts):
    """Print to the screen and to outputs/run_log.txt."""
    text = " ".join(str(p) for p in parts)
    print(text)
    LOG.write(text + "\n")


def heading(title):
    say("\n================ " + title + " ================\n")


# ------------------------------------------------------------
# 2. LOAD THE CVR DATASET
# ------------------------------------------------------------
# Ameen: I load the CVR corpus exactly as the authors published it, nothing edited by hand. Every row
#        is one line of a transcript, be it a crew turn, an ATC call or a background sound.

raw = pd.read_csv(ROOT / "data_raw" / "mmc2.csv", low_memory=False)

heading("DATASET")
say("Rows in the published file:", len(raw))
say("Accident flights:", raw["case_id"].nunique())

# Codes from the dataset's SPSS file (mmc4.sav)
ROW_CONVERSATION = 1                       # 1 = conversation, 2 = background sound, 4 = note ...
CREW = [1, 2, 3, 9, 11]                    # captain, first officer, flight engineer,
                                           # flight crew (unclear), extra person on the flight deck
DETERIORATING = [-1, -2]                   # hazard status: -1 deteriorating, -2 fatal


# ------------------------------------------------------------
# 3. KEEP ONLY WHAT THE FLIGHT CREW SAID
# ------------------------------------------------------------
# Ameen: Basically I only keep what the flight crew said. ATC and the automatic warnings (terrain,
#        pull up etc.) are not stressed people, so they would only confuse the model.

crew = raw[(raw["coding_row_type"] == ROW_CONVERSATION) &
           (raw["coding_speaker"].isin(CREW))].copy()

crew["message"] = crew["cvr_message"].fillna("").astype(str)
crew["turn"] = crew.groupby("case_id").cumcount()          # 0, 1, 2 ... within each flight
crew["n_turns"] = crew.groupby("case_id")["turn"].transform("max") + 1

concern = crew["coding_safety_concern"].fillna("").astype(str).str.strip().str.lower()
crew["raises_hazard"] = ~concern.isin(["nan", "none", ""])
crew["deteriorating"] = crew["coding_hazard_status"].isin(DETERIORATING)

say("Speech turns (all speakers):", int((raw["coding_row_type"] == ROW_CONVERSATION).sum()))
say("Crew speech turns:", len(crew), "in", crew["case_id"].nunique(), "flights")
say("Crew turns that raise a hazard:", int(crew["raises_hazard"].sum()))


# ------------------------------------------------------------
# 4. MARK WHERE EACH CRISIS STARTS (THE ONSET)
# ------------------------------------------------------------
# Ameen: This is the most important decision in the whole project to be honest. The crisis starts at
#        the first hazard the authors coded as getting worse, not the first hazard of any kind,
#        because those come way too early (traffic in sight etc.).
# Onset = the first crew turn whose hazard the dataset's authors
# coded as "deteriorating" or "fatal": the moment the crew first
# show they see things getting worse.

onset = crew[crew["deteriorating"]].groupby("case_id")["turn"].min()

# My hand check of the rule (data/onset_check.csv)
# I read 15 random flights from the usable ones and marked each onset as right (0),
# moved it by some turns (+2 = two turns later, -5 = five turns earlier) or "x" when I couldn't tell
check_file = ROOT / "data" / "onset_check.csv"
check_result = None
if check_file.exists():
    checks = pd.read_csv(check_file, dtype={"mark": str})
    judged = checks[checks["mark"] != "x"].copy()
    judged["offset"] = judged["mark"].astype(int)
    check_result = dict(
        checked=len(checks), judged=len(judged), unsure=len(checks) - len(judged),
        agree=int((judged["offset"] == 0).sum()), moved=int((judged["offset"] != 0).sum()),
        within_2=int((judged["offset"].abs() <= 2).sum()),
        later=int((judged["offset"] > 0).sum()), earlier=int((judged["offset"] < 0).sum()),
        mean_abs_offset=round(float(judged["offset"].abs().mean()), 2),
        applied=APPLY_HAND_CHECK)
    if APPLY_HAND_CHECK:
        for _, row in judged.iterrows():
            onset[row["case_id"]] = int(row["auto_onset"] + row["offset"])

n_turns = crew.groupby("case_id")["n_turns"].first()
unaware = sorted(set(n_turns.index) - set(onset.index))

heading("CRISIS ONSET")
say("Flights with an onset:", len(onset))
if check_result:
    say("Hand check:", check_result["checked"], "flights,", check_result["judged"], "judged |",
        "rule exact in", check_result["agree"], "| within 2 turns in", check_result["within_2"], "|",
        "unclear", check_result["unsure"], "| onsets moved in this run:", APPLY_HAND_CHECK)
say("Flights where the crew never saw it coming (UNAWARE):", len(unaware))
share = onset / n_turns.loc[onset.index]
say("Onset position (share of the transcript): median", round(share.median(), 2),
    "| quartiles", share.quantile([0.25, 0.75]).round(2).tolist())
first_hazard = crew[crew["raises_hazard"]].groupby("case_id")["turn"].min()
share_first = first_hazard / n_turns.loc[first_hazard.index]
say("For comparison, the first hazard of any kind comes a median",
    round(share_first.median(), 2), "of the way in")


# ------------------------------------------------------------
# 5. CHOOSE FLIGHTS AND LABEL EVERY TURN
# ------------------------------------------------------------
# Ameen: I keep flights with at least ten crew turns on both sides of the onset and leave out the
#        last ten turns, since a warning is only useful before the final moments. Then every turn
#        gets its label, NORMAL or CRISIS.

MIN_SIDE = 10          # at least 10 crew turns before and after the onset
FINAL = 10             # the last 10 turns of each recording are left out

crew["onset"] = crew["case_id"].map(onset)
crew["phase"] = np.where(crew["turn"] >= crew["onset"], "CRISIS", "NORMAL")
crew["is_final"] = crew["turn"] >= crew["n_turns"] - FINAL

before = onset
after = n_turns.loc[onset.index] - FINAL - onset
usable = sorted(before[(before >= MIN_SIDE) & (after >= MIN_SIDE)].index)

heading("FLIGHTS USED")
say("Usable flights (>= 10 crew turns before and after the onset, final 10 turns left out):",
    len(usable))


# ------------------------------------------------------------
# 6. TEXT HELPERS
# ------------------------------------------------------------
# Ameen: Small helpers to clean the messages. The transcribers' notes in brackets go away, but I keep
#        * (a word they couldn't hear) and # (a swear word) because those are data for me.
# Transcript symbols (NTSB style): * = unintelligible word,
# # = expletive, (( )) = transcriber's note, ... = pause, -- = cut off

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")

HEDGES = ["maybe", "perhaps", "i think", "i guess", "i believe", "probably", "might",
          "could", "should we", "do you want", "you want to", "would you", "kind of",
          "sort of", "i don't know", "suppose", "you think", "better", "let's"]

FILLERS = {"uh", "um", "ah", "er", "uhh", "umm", "hm", "hmm", "oh"}

PHRASEOLOGY = {"roger", "wilco", "affirmative", "negative", "standby", "check", "checked",
               "set", "cleared", "flaps", "gear", "heading", "altitude", "feet", "knots",
               "runway", "tower", "approach", "v1", "rotate", "positive", "rate", "climb",
               "descend", "maintain", "squawk", "say", "again", "over", "out", "copy"}

# Obvious emergency words, removed in the "no-cheat" test
EMERGENCY_WORDS = {"mayday", "emergency", "pull", "terrain", "stall", "stalling", "fire",
                   "smoke", "engine", "engines", "crash", "sink", "god", "jesus", "help",
                   "brace", "fuel", "low", "warning", "power", "lost", "failure", "fail",
                   "hydraulics", "hydraulic", "trouble", "problem", "dead", "die"}


def clean_text(text):
    """Remove transcriber notes like ((sound of click)) or [laughter] and lowercase."""
    text = re.sub(r"\(\(.*?\)\)", " ", text)                    # ((transcriber note))
    text = re.sub(r"\[.*?\]", " ", text)                          # [editorial note]
    text = re.sub(r"\((?:sound|laugh)[^)]*\)", " ", text, flags=re.I)  # (sound of laughter)
    return text.lower()


def words(text, drop=frozenset()):
    """Real words only (no symbols), optionally dropping some words."""
    return [w for w in WORD.findall(clean_text(text)) if w not in drop]


def mattr(tokens, window=10):
    """Moving-average type-token ratio (Covington & McFall, 2010)."""
    if len(tokens) == 0:
        return np.nan
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    ratios = [len(set(tokens[i:i + window])) / window
              for i in range(len(tokens) - window + 1)]
    return float(np.mean(ratios))


# ------------------------------------------------------------
# 7. FRILLS FEATURES FOR A BLOCK OF CREW TURNS
# ------------------------------------------------------------
# Ameen: Here each block of ten turns becomes eleven numbers, mostly the FRILLS cues from my lemma
#        lock idea (frequency, repetition, indirectness, lexical diversity, length). MATTR is the
#        moving average type token ratio, which is fair to short blocks.
# F frequency  R repetition  I indirectness  L lexical diversity
# L length and fragments  (S surprisal needs a language model: future work)

FEATURES = ["frequency", "repetition", "hedges", "questions", "diversity",
            "words_per_turn", "broken_turns", "fillers", "exclamations",
            "expletives", "phraseology"]


def block_features(messages, drop=frozenset()):
    turn_words = [words(m, drop) for m in messages]
    all_words = [w for t in turn_words for w in t]
    n_words = max(len(all_words), 1)

    # F: mean Zipf frequency of the words used
    zipfs = [zipf_frequency(w, "en") for w in all_words]
    frequency = float(np.mean(zipfs)) if zipfs else np.nan

    # R: share of words already said in the same turn or the turn before
    repeated, prev = 0, set()
    for t in turn_words:
        seen = set()
        for w in t:
            if w in seen or w in prev:
                repeated += 1
            seen.add(w)
        prev = set(t)
    repetition = repeated / n_words

    # I: hedges per word, and share of turns that are questions
    joined = " " + " ".join(" ".join(t) for t in turn_words) + " "
    hedges = sum(joined.count(" " + h + " ") for h in HEDGES) / n_words
    questions = np.mean(["?" in m for m in messages])

    # L: lexical diversity and length
    diversity = mattr(all_words)
    words_per_turn = float(np.mean([len(t) for t in turn_words]))

    # Fragments and retrieval trouble
    broken_turns = np.mean([("--" in m) or ("..." in m) for m in messages])
    fillers = sum(w in FILLERS for w in all_words) / n_words

    # Stress markers and standard radio phrases
    exclamations = np.mean(["!" in m for m in messages])
    expletives = sum(m.count("#") for m in messages) / n_words
    phraseology = sum(w in PHRASEOLOGY for w in all_words) / n_words

    return dict(frequency=frequency, repetition=repetition, hedges=hedges,
                questions=questions, diversity=diversity, words_per_turn=words_per_turn,
                broken_turns=broken_turns, fillers=fillers, exclamations=exclamations,
                expletives=expletives, phraseology=phraseology,
                text=" ".join(" ".join(t) for t in turn_words), n_words=len(all_words))


BLOCK_SIZE = 10        # crew turns per block (5 turns, about 30 words, proved too noisy)


def make_blocks(no_cheat=False, size=BLOCK_SIZE):
    """Cut each usable flight into blocks of crew turns, never across the onset."""
    rows = []
    for case in usable:
        f = crew[(crew["case_id"] == case) & (~crew["is_final"])]
        if no_cheat:
            f = f[~f["raises_hazard"]]            # drop turns that state a hazard
        drop = EMERGENCY_WORDS if no_cheat else frozenset()
        for phase, part in f.groupby("phase", sort=False):
            msgs = part["message"].tolist()
            turns = part["turn"].tolist()
            for i in range(0, len(msgs) - size + 1, size):
                feats = block_features(msgs[i:i + size], drop)
                feats.update(case_id=case, phase=phase, first_turn=turns[i],
                             turns_from_onset=turns[i] - onset[case])
                rows.append(feats)
    b = pd.DataFrame(rows)
    b = b[b["n_words"] >= 5].dropna(subset=FEATURES).reset_index(drop=True)
    b["y"] = (b["phase"] == "CRISIS").astype(int)
    return b


blocks = make_blocks()
small_blocks = make_blocks(size=5)
blocks.to_csv(DATA_OUT / "blocks.csv", index=False)

heading("DATASET FOR MACHINE LEARNING")
say("Blocks of", BLOCK_SIZE, "crew turns:", len(blocks), "from", blocks["case_id"].nunique(), "flights")
say("NORMAL blocks:", int((blocks["y"] == 0).sum()), "| CRISIS blocks:", int((blocks["y"] == 1).sum()))


# ------------------------------------------------------------
# 8. DATASET ANALYSIS: DOES LANGUAGE CHANGE THE LEMMA LOCK WAY?
# ------------------------------------------------------------
# Ameen: Before any model I compare each flight with itself, its crisis blocks against its own normal
#        blocks. The Wilcoxon signed rank test tells me if the change is bigger than chance (it is a
#        paired test, so every flight is its own control).
# Each flight is compared with itself: mean in CRISIS minus mean in NORMAL.

PREDICTED = {"frequency": "+", "repetition": "+", "hedges": "-", "diversity": "-",
             "words_per_turn": "-", "broken_turns": "+", "fillers": "+",
             "questions": "?", "exclamations": "+", "expletives": "+", "phraseology": "?"}

heading("WITHIN-FLIGHT CHANGE (CRISIS minus NORMAL)")
per_flight = blocks.groupby(["case_id", "phase"])[FEATURES].mean().unstack("phase")
change_rows = []
for feat in FEATURES:
    diff = (per_flight[(feat, "CRISIS")] - per_flight[(feat, "NORMAL")]).dropna()
    p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    up = (diff > 0).mean()
    change_rows.append(dict(feature=feat, lemma_lock_predicts=PREDICTED[feat],
                            normal_mean=per_flight[(feat, "NORMAL")].mean(),
                            crisis_mean=per_flight[(feat, "CRISIS")].mean(),
                            median_change=diff.median(), flights_up=up, p_wilcoxon=p))
change = pd.DataFrame(change_rows)
say(change.round(3).to_string(index=False))
change.to_csv(OUT / "within_flight_change.csv", index=False)


# ------------------------------------------------------------
# 9. FEATURES (X), TARGET (y) AND FLIGHT GROUPS
# ------------------------------------------------------------
# Ameen: X is the eleven features, y is the label (1 = CRISIS) and groups is the flight id. The groups
#        are what keep a flight from being in training and testing at the same time.

X = blocks[FEATURES]
y = blocks["y"]
groups = blocks["case_id"]

# Leave-flight-out testing: 5 folds, each flight is in exactly one test fold
cv = GroupKFold(n_splits=5)
splits = list(cv.split(X, y, groups))


# ------------------------------------------------------------
# 10. THE MODELS
# ------------------------------------------------------------
# Ameen: The baseline is logistic regression because I can read its weights, the random forest is
#        there to compare, and the TF IDF models read the words themselves. A random guess is the
#        floor every model has to beat.

models = {
    "Random guess (floor)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
    "Logistic Regression (baseline)": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=1),
}

content_models = {
    "TF-IDF + Logistic Regression (words)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "TF-IDF + Naive Bayes (words)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", MultinomialNB())]),
}


def evaluate(name, model, Xdata, ydata, cv_splits):
    """Predict every block with a model that never saw its flight."""
    prob = cross_val_predict(model, Xdata, ydata, cv=cv_splits, method="predict_proba")[:, 1]
    pred = (prob >= 0.5).astype(int)
    return dict(Model=name,
                Accuracy=accuracy_score(ydata, pred),
                Precision=precision_score(ydata, pred, zero_division=0),
                Recall=recall_score(ydata, pred, zero_division=0),
                F1=f1_score(ydata, pred, zero_division=0),
                PR_AUC=average_precision_score(ydata, prob)), prob


heading("MODEL PERFORMANCE (leave-flight-out, 5 folds)")
results, probs = [], {}
for name, model in models.items():
    r, probs[name] = evaluate(name, model, X, y, splits)
    results.append(r)
for name, model in content_models.items():
    r, probs[name] = evaluate(name, model, blocks["text"], y, splits)
    results.append(r)
results = pd.DataFrame(results)
say(results.round(3).to_string(index=False))
results.to_csv(OUT / "model_results.csv", index=False)


# ------------------------------------------------------------
# 11. THE NO-CHEAT TEST
# ------------------------------------------------------------
# Ameen: My no cheat test. I take out every turn that names a hazard and the obvious emergency words
#        (mayday, stall, fire etc.) and run the models again, to see what is left.
# Remove turns that state a hazard and obvious emergency words.
# If the model still works, it is HOW the crew talk, not WHAT about.

heading("NO-CHEAT TEST")
nc = make_blocks(no_cheat=True)
nc_splits = list(GroupKFold(n_splits=5).split(nc[FEATURES], nc["y"], nc["case_id"]))
say("No-cheat blocks:", len(nc), "| NORMAL", int((nc["y"] == 0).sum()), "| CRISIS", int((nc["y"] == 1).sum()))
nc_results = []
for name in ["Random guess (floor)", "Logistic Regression (baseline)", "Random Forest"]:
    r, _ = evaluate(name, models[name], nc[FEATURES], nc["y"], nc_splits)
    nc_results.append(r)
r, _ = evaluate("TF-IDF + Logistic Regression (words)",
                content_models["TF-IDF + Logistic Regression (words)"], nc["text"], nc["y"], nc_splits)
nc_results.append(r)
nc_results = pd.DataFrame(nc_results)
say(nc_results.round(3).to_string(index=False))
nc_results.to_csv(OUT / "no_cheat_results.csv", index=False)

say("\nFor comparison, the first design used blocks of 5 crew turns:")
sm_splits = list(GroupKFold(n_splits=5).split(small_blocks[FEATURES], small_blocks["y"], small_blocks["case_id"]))
for name in ["Logistic Regression (baseline)", "Random Forest"]:
    r, _ = evaluate(name, models[name], small_blocks[FEATURES], small_blocks["y"], sm_splits)
    say(f"  5-turn blocks, {name}: F1 {r['F1']:.3f} | PR-AUC {r['PR_AUC']:.3f}")

say("\nWords the no-cheat TF-IDF model leans on most:")
tf = content_models["TF-IDF + Logistic Regression (words)"].fit(nc["text"], nc["y"])
vocab = tf.named_steps["tfidf"].get_feature_names_out()
w = tf.named_steps["model"].coef_[0]
say("  CRISIS:", ", ".join(vocab[np.argsort(w)[::-1][:15]]))
say("  NORMAL:", ", ".join(vocab[np.argsort(w)[:15]]))


# ------------------------------------------------------------
# 12. WHAT THE BASELINE LEARNED (COEFFICIENTS)
# ------------------------------------------------------------
# Ameen: What the baseline actually learned. A positive weight pushes a block towards CRISIS and a
#        negative one towards NORMAL (the features are standardised, so the weights compare).

heading("LOGISTIC REGRESSION COEFFICIENTS (standardised)")
logreg = models["Logistic Regression (baseline)"].fit(X, y)
coef = pd.DataFrame({"Feature": FEATURES,
                     "Coefficient": logreg.named_steps["model"].coef_[0]})
coef = coef.sort_values("Coefficient", key=abs, ascending=False)
say(coef.round(3).to_string(index=False))
say("Positive = pushes towards CRISIS; negative = pushes towards NORMAL")
coef.to_csv(OUT / "coefficients.csv", index=False)

heading("RANDOM FOREST FEATURE IMPORTANCE")
rf = models["Random Forest"].fit(X, y)
importance = pd.DataFrame({"Feature": FEATURES, "Importance": rf.feature_importances_})
importance = importance.sort_values("Importance", ascending=False)
say(importance.round(3).to_string(index=False))
importance.to_csv(OUT / "rf_importance.csv", index=False)


# ------------------------------------------------------------
# 13. FORWARD FEATURE SELECTION (LECTURE 21: WRAPPER METHOD)
# ------------------------------------------------------------
# Ameen: Forward selection from lecture 21. I add the most useful feature one at a time and watch the
#        leave flight out PR AUC, to find the smallest strong set.

heading("FORWARD SELECTION (which cues matter, in order)")
order, chosen, remaining = [], [], list(FEATURES)
base_lr = Pipeline([("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
for step in range(len(FEATURES)):
    best = None
    for feat in remaining:
        cols = chosen + [feat]
        prob = cross_val_predict(base_lr, X[cols], y, cv=splits, method="predict_proba")[:, 1]
        score = average_precision_score(y, prob)
        if best is None or score > best[1]:
            best = (feat, score)
    chosen.append(best[0])
    remaining.remove(best[0])
    order.append(dict(step=step + 1, added=best[0], PR_AUC=best[1]))
order = pd.DataFrame(order)
say(order.round(3).to_string(index=False))
order.to_csv(OUT / "forward_selection.csv", index=False)


# ------------------------------------------------------------
# 14. UNSUPERVISED VIEW: K-MEANS AND PCA (LECTURES 18-19 AND 21)
# ------------------------------------------------------------
# Ameen: No labels at all here. K means with two clusters and PCA down to two dimensions, just to see
#        if crisis and normal talk separate on their own (they don't, really).

heading("K-MEANS (k = 2) WITHOUT LABELS")
Xs = StandardScaler().fit_transform(X)
km = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE).fit(Xs)
blocks["cluster"] = km.labels_
say(pd.crosstab(blocks["cluster"], blocks["phase"]).to_string())
say("Adjusted Rand index (0 = chance, 1 = perfect match with phases):",
    round(adjusted_rand_score(blocks["y"], km.labels_), 3))
pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
pcs = pca.transform(Xs)
say("Variance explained by 2 components:", round(pca.explained_variance_ratio_.sum(), 3))


# ------------------------------------------------------------
# 15. ERROR ANALYSIS
# ------------------------------------------------------------
# Ameen: Where does the baseline go wrong? I check accuracy by how far a block is from the onset.

heading("ERROR ANALYSIS (Logistic Regression baseline)")
blocks["prob"] = probs["Logistic Regression (baseline)"]
blocks["pred"] = (blocks["prob"] >= 0.5).astype(int)
blocks["correct"] = blocks["pred"] == blocks["y"]

cm = confusion_matrix(y, blocks["pred"])
say("Confusion matrix [rows = true NORMAL, CRISIS; columns = predicted]:")
say(cm)

bins = pd.cut(blocks["turns_from_onset"], [-1000, -30, -10, 0, 10, 30, 1000],
              labels=["30+ before", "10-30 before", "0-10 before", "0-10 after",
                      "10-30 after", "30+ after"], right=False)
by_dist = blocks.groupby(bins, observed=True)["correct"].agg(["mean", "size"])
say("Accuracy by distance from the onset:")
say(by_dist.round(3).to_string())

flight_acc = blocks.groupby("case_id")["correct"].mean().sort_values()
say("Per-flight accuracy: median", round(flight_acc.median(), 3),
    "| worst five:", flight_acc.head(5).round(2).to_dict())

# The best model's confusion matrix (Lecture 9): the error rates the simulation uses
BEST = "TF-IDF + Logistic Regression (words)"
cm_best = confusion_matrix(y, (probs[BEST] >= 0.5).astype(int))
say("Confusion matrix, best model (TF-IDF words) [rows = true NORMAL, CRISIS; columns = predicted]:")
say(cm_best)


# ------------------------------------------------------------
# 16. CONTROL: FLIGHTS WHERE THE CREW NEVER SAW IT COMING
# ------------------------------------------------------------
# Ameen: The twelve flights where the crew never saw it coming. If the model flagged these a lot, it
#        would be reading something other than the crew's awareness of danger.
# Lemma lock predicts no crisis-like language here.

heading("UNAWARE FLIGHTS")
un_rows = []
for case in unaware:
    f = crew[(crew["case_id"] == case) & (~crew["is_final"])]
    msgs = f["message"].tolist()
    for i in range(0, len(msgs) - BLOCK_SIZE + 1, BLOCK_SIZE):
        feats = block_features(msgs[i:i + BLOCK_SIZE])
        if feats["n_words"] >= 5:
            un_rows.append(feats)
un = pd.DataFrame(un_rows).dropna(subset=FEATURES)
if len(un):
    un_prob = logreg.predict_proba(un[FEATURES])[:, 1]
    say("Blocks:", len(un), "| share flagged as CRISIS:", round((un_prob >= 0.5).mean(), 3))
    say("For comparison, NORMAL blocks flagged in accident flights:",
        round(blocks.loc[blocks["y"] == 0, "pred"].mean(), 3))


# ------------------------------------------------------------
# 17. MONTE CARLO "SIMULATED AIRLINE" (A SMALL WHAT-IF, BEYOND THE LECTURES)
# ------------------------------------------------------------
# Ameen: A small what if, beyond the lectures. I pretend an airline flies 100,000 flights with my best
#        model as an alarm and count how many alarms would be real. Emergencies on 1 in 1,000
#        flights is my own assumption, not a real statistic.
# Lab scores hide the false-alarm problem when emergencies are rare.

heading("MONTE CARLO SIMULATED AIRLINE")
rng = np.random.default_rng(RANDOM_STATE)
# Use the best model we have (TF-IDF words): even its error rates give the problem away
best_pred = (probs[BEST] >= 0.5).astype(int)
normal_flag = best_pred[blocks["y"].to_numpy() == 0]
crisis_flag = best_pred[blocks["y"].to_numpy() == 1]
say("Per-block false-alarm rate:", round(normal_flag.mean(), 3), "| per-block hit rate:", round(crisis_flag.mean(), 3))
FLIGHTS, BLOCKS_PER_FLIGHT, RUNS, ALARM_RUN = 100_000, 20, 200, 3
mc = []
for rate in [1 / 1_000, 1 / 10_000]:
    false_alarms, caught, real_share = [], [], []
    for _ in range(RUNS):
        # bootstrap the model's error rates, so results come as ranges
        fpr = rng.choice(normal_flag, len(normal_flag)).mean()
        tpr = rng.choice(crisis_flag, len(crisis_flag)).mean()
        n_emerg = rng.binomial(FLIGHTS, rate)
        # alarm = 3 flagged blocks in a row somewhere in the flight
        p_run_normal = 1 - (1 - fpr ** ALARM_RUN) ** (BLOCKS_PER_FLIGHT - ALARM_RUN + 1)
        p_run_crisis = 1 - (1 - tpr ** ALARM_RUN) ** (BLOCKS_PER_FLIGHT - ALARM_RUN + 1)
        fa = rng.binomial(FLIGHTS - n_emerg, p_run_normal)
        hit = rng.binomial(n_emerg, p_run_crisis)
        false_alarms.append(fa / FLIGHTS * 1000)
        caught.append(hit / max(n_emerg, 1))
        real_share.append(hit / max(hit + fa, 1))
    mc.append(dict(emergency_rate=f"1 in {round(1 / rate):,}",
                   false_alarms_per_1000_flights=np.median(false_alarms),
                   emergencies_caught=np.median(caught),
                   alarms_that_are_real=np.median(real_share)))
mc = pd.DataFrame(mc)
say(mc.round(4).to_string(index=False))
mc.to_csv(OUT / "monte_carlo.csv", index=False)


# ------------------------------------------------------------
# 18. FIGURES
# ------------------------------------------------------------
# Ameen: All the figures for the slides and the report get saved into outputs/figures.

NAVY, AMBER, SLATE, INK = "#2E5A6B", "#6B1D2F", "#66625E", "#19191B"   # slide palette: teal = NORMAL, oxblood = CRISIS
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Carlito", "DejaVu Sans"],      # Carlito has Calibri's letter widths, the slides' body font
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SLATE,
                     "xtick.color": INK, "ytick.color": INK,
                     "legend.frameon": False, "savefig.transparent": True})   # figures sit on any background

# 18a. Model comparison (PR-AUC and F1)
fig, ax = plt.subplots(figsize=(9, 5))
names = results["Model"].str.replace(" (", "\n(", regex=False)
xpos = np.arange(len(results))
ax.bar(xpos - 0.2, results["F1"], 0.4, label="F1", color=NAVY)
ax.bar(xpos + 0.2, results["PR_AUC"], 0.4, label="PR-AUC", color=AMBER)
ax.set_xticks(xpos)
ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Leave-flight-out scores")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "model_comparison.png", dpi=200)
plt.close(fig)

# 18b. Within-flight change for the core features
core = ["frequency", "repetition", "diversity", "words_per_turn", "hedges", "broken_turns"]
fig, axes = plt.subplots(1, len(core), figsize=(14, 4))
for ax, feat in zip(axes, core):
    vals = [per_flight[(feat, "NORMAL")], per_flight[(feat, "CRISIS")]]
    for a, b in zip(*vals):
        ax.plot([0, 1], [a, b], color=SLATE, alpha=0.25, linewidth=1)
    ax.plot([0, 1], [vals[0].median(), vals[1].median()], color=AMBER, linewidth=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Crisis"])
    ax.set_title(feat.replace("_", " "), fontsize=15, fontweight="bold", color=NAVY)
    ax.tick_params(labelsize=12)
fig.suptitle("Each grey line is one flight; the dark red line is the median", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "within_flight_change.png", dpi=200)
plt.close(fig)

# 18c. Logistic regression coefficients
fig, ax = plt.subplots(figsize=(7, 5))
c2 = coef.sort_values("Coefficient")
ax.barh(c2["Feature"].str.replace("_", " "), c2["Coefficient"],
        color=[AMBER if v > 0 else NAVY for v in c2["Coefficient"]])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Coefficient (standardised)   ← normal | crisis →")
ax.set_title("What the baseline learned")
fig.tight_layout()
fig.savefig(FIG / "coefficients.png", dpi=200)
plt.close(fig)

# 18d. Forward selection curve
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(order["step"], order["PR_AUC"], marker="o", color=NAVY)
for _, r in order.iterrows():
    ax.annotate(r["added"].replace("_", " "), (r["step"], r["PR_AUC"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, rotation=30)
ax.set_xlabel("Number of features")
ax.set_ylabel("PR-AUC")
ax.set_title("Forward selection")
fig.tight_layout()
fig.savefig(FIG / "forward_selection.png", dpi=200)
plt.close(fig)

# 18e. PCA scatter coloured by phase
fig, ax = plt.subplots(figsize=(7, 5.5))
for ph, col in [("NORMAL", NAVY), ("CRISIS", AMBER)]:
    m = blocks["phase"] == ph
    ax.scatter(pcs[m, 0], pcs[m, 1], s=14, alpha=0.45, color=col, label=ph)
ax.set_xlabel("Principal component 1", fontsize=13)
ax.set_ylabel("Principal component 2", fontsize=13)
ax.set_title("Blocks in two dimensions (PCA)", fontsize=14, color=NAVY)
ax.legend(fontsize=12, markerscale=2)
fig.tight_layout()
fig.savefig(FIG / "pca.png", dpi=200)
plt.close(fig)

# 18f. Accuracy by distance from onset
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(range(len(by_dist)), by_dist["mean"], color=[NAVY] * 3 + [AMBER] * 3)
ax.set_xticks(range(len(by_dist)))
ax.set_xticklabels(by_dist.index.astype(str), fontsize=10)
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.set_title("Where the baseline goes wrong: distance from the onset")
fig.tight_layout()
fig.savefig(FIG / "error_by_distance.png", dpi=200)
plt.close(fig)

# 18g. Confusion matrix
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(cm_best, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("linen_teal", ["#FAF8F5", NAVY]))
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm_best[i, j], ha="center", va="center", fontsize=14,
                color="white" if cm_best[i, j] > cm_best.max() / 2 else INK)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Normal", "Crisis"])
ax.set_yticks([0, 1])
ax.set_yticklabels(["Normal", "Crisis"])
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Best model (TF-IDF words): confusion matrix")
fig.tight_layout()
fig.savefig(FIG / "confusion_matrix.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------
# 19. KEY NUMBERS FOR THE SLIDES AND REPORT
# ------------------------------------------------------------
# Ameen: Every number I quote in the slides and the report comes from summary.json, so nothing
#        is typed in by hand.

import json
summary = dict(
    rows=len(raw), flights=int(raw["case_id"].nunique()),
    speech_turns=int((raw["coding_row_type"] == ROW_CONVERSATION).sum()),
    crew_turns=len(crew), crew_flights=int(crew["case_id"].nunique()),
    hazard_turns=int(crew["raises_hazard"].sum()),
    onset_flights=len(onset), unaware_flights=len(unaware),
    onset_median_share=round(float(share.median()), 2),
    usable_flights=len(usable), blocks=len(blocks), hand_check=check_result,
    normal_blocks=int((blocks["y"] == 0).sum()), crisis_blocks=int((blocks["y"] == 1).sum()),
    nocheat_blocks=len(nc), confusion=cm.tolist(),
    unaware_blocks=int(len(un)), unaware_flagged=round(float((un_prob >= 0.5).mean()), 3),
    normal_flagged=round(float(blocks.loc[blocks["y"] == 0, "pred"].mean()), 3),
    kmeans_ari=round(float(adjusted_rand_score(blocks["y"], km.labels_)), 3),
    pca_var=round(float(pca.explained_variance_ratio_.sum()), 3),
    by_distance={str(k): [round(float(v["mean"]), 3), int(v["size"])] for k, v in by_dist.iterrows()},
    confusion_best=cm_best.tolist(),
    nocheat_words_crisis=list(vocab[np.argsort(w)[::-1][:15]]),
    nocheat_words_normal=list(vocab[np.argsort(w)[:15]]),
    monte_carlo=mc.to_dict("records"),
    first_hazard_median_share=round(float(share_first.median()), 2),
    decades={str(int(k)): int(v) for k, v in
             (raw.drop_duplicates("case_id")["coding_year"].dropna() // 10 * 10).value_counts().sort_index().items()},
    kmeans_crosstab={str(k): {str(kk): int(vv) for kk, vv in v.items()}
                     for k, v in pd.crosstab(blocks["cluster"], blocks["phase"]).iterrows()},
)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
if check_result and not APPLY_HAND_CHECK:
    json.dump(check_result, open(ROOT / "data" / "check_result.json", "w"), indent=1)

heading("DONE")
say("Figures saved in", FIG)
LOG.close()
