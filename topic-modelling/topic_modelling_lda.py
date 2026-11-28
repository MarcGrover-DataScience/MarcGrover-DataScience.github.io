"""
=====================================================================================
TOPIC MODELLING WITH LATENT DIRICHLET ALLOCATION (LDA): THE 20 NEWSGROUPS CORPUS
=====================================================================================

BUSINESS SCENARIO
-----------------
A community platform holds a large, unlabelled archive of member posts. Its community
team wants to know what members actually discuss, which themes dominate, and which parts
of the archive can be relied on, so that it can plan content and moderation. Nobody has
tagged the posts, so the themes have to be DISCOVERED, not assigned from a fixed list.
(Contrast with the Zero-Shot Classification project, where the categories are known in
advance and a pretrained transformer assigns them.)

The 20 Newsgroups corpus (about 19,000 Usenet posts from 1993-94) stands in for the
archive. The newsgroup each post came from is HELD BACK during modelling and used only
afterwards, as an independent check on whether the discovered themes mean anything.

WHAT THE SCRIPT DOES
--------------------
    Section 3   Load the corpus and inspect it                          chart 01
    Section 4   Clean the text and build the vocabulary
    Section 5   Choose the number of topics K (coherence, 3 seeds)       chart 02
    Section 6   Fit the final 25-topic model; test each topic's reproducibility
    Section 7   Label the topics, group them into themes                charts 03, 04
    Section 8   Compare themes with newsgroups; show one post in detail charts 05, 06
    Section 9   Build an interactive pyLDAvis explorer (optional)       07 (HTML)
    Section 10  Numerical checks behind the explorer

HOW TO RUN
----------
    python topic_modelling_lda.py
Everything is written to the "outputs" folder. A full run took about 14 minutes on a
CPU-only laptop (the K sweep in Section 5 is about 10 of those minutes; set RUN_K_SWEEP
to False to skip it). The first run downloads the dataset (about 14 MB) and two small
NLTK resources.

REPRODUCIBILITY
---------------
Every random process uses a fixed seed, so repeated runs give identical results.
The figures quoted in the write-up were produced with:
    Python 3.12.10, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1,
    matplotlib 3.11.2, seaborn 0.13.2, nltk 3.10.4, gensim 4.4.0, pyLDAvis 3.4.1
scikit-learn should stay below version 1.10: pyLDAvis's metric-MDS map uses a parameter
that scikit-learn removes in 1.10.

A NOTE ON INPUT: COUNTS, NOT TF-IDF
-----------------------------------
LDA is a generative model of word COUNTS: it assumes each document was produced by
drawing words from topic-specific distributions. Its input must therefore be the integer
count of each word in each document. TF-IDF weights are not counts, and feeding them to
LDA breaks the model's assumptions, so they are not used. Common words are controlled
through stop-word removal and a vocabulary filter instead.

DATA SOURCE
-----------
20 Newsgroups (collected by Ken Lang), bundled with scikit-learn:
https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset
"""

# =====================================================================================
# SECTION 1: IMPORTS AND CONFIGURATION
# =====================================================================================

import re
import textwrap
import time
import warnings
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from gensim.utils import simple_preprocess
from matplotlib.patches import Patch
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from sklearn.datasets import fetch_20newsgroups

# One seed is used wherever randomness appears, so every run gives the same output
RANDOM_SEED = 42

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Switches for the slower or optional parts ---
RUN_K_SWEEP = True      # Section 5, about 11 minutes. If False, K = NUM_TOPICS is used as given.
RUN_PYLDAVIS = True     # Section 9, optional (it depends on a library that can lag behind numpy)

# --- Preprocessing (Section 4) ---
MIN_TOKEN_LENGTH, MAX_TOKEN_LENGTH = 3, 15   # letters per token: shorter is noise, longer is encoded text
MIN_TOKENS_AFTER_CLEANING = 10               # LDA cannot estimate a topic mix from fewer content words
PROSE_CHECK_MIN_TOKENS = 500                 # long documents with very few stop words are not prose
MIN_STOP_WORD_SHARE = 0.10
VOCAB_NO_BELOW = 20                          # words in fewer documents are too rare to form associations
VOCAB_NO_ABOVE = 0.5                         # words in over half of all documents cannot separate topics

# Conversational filler and address fragments that carry no topical meaning. The list grew
# in steps, each justified by the most frequent words or topic words of the previous run.
CUSTOM_STOP_WORDS = {
    "would", "could", "also", "one", "two", "get", "got", "like", "know", "think",
    "going", "say", "said", "make", "want", "see", "use", "thing", "really", "even",
    "much", "many", "well", "just", "thanks", "thank", "anyone", "please",
    "take", "come", "look", "give", "find", "need", "try", "call", "mean", "way",
    "may", "good", "first", "new", "include", "post", "edu", "com",
}

# The verb pass of the lemmatiser turns some words into a different word ("bit" became
# "bite", "ground" became "grind", "united" became "unite"). These keep their noun form.
LEMMA_PROTECTED = {"bit", "ground", "united"}

# --- LDA settings (Sections 5 and 6) ---
K_VALUES = [5, 10, 15, 20, 25, 30]
RANDOM_SEEDS = [42, 43, 44]   # three seeds per K: the first gives the primary model
NUM_TOPICS = 25               # chosen on interpretability: coherence could not separate K = 10 to 30
SWEEP_PASSES = 10             # passes over the corpus in the K sweep
FINAL_PASSES = 20             # more passes for the model that will be interpreted
ITERATIONS = 100              # inference steps per document within each pass
CHUNKSIZE = 2000
ALPHA = "auto"                # priors learned from the data, allowing some topics to be commoner
ETA = "auto"
COHERENCE_TOPN = 10
COHERENCE_PROCESSES = 1       # gensim multiprocessing is unreliable on Windows
REPRODUCIBLE_THRESHOLD = 0.70 # cosine similarity needed for a topic to count as reproduced

# ---------------------------------------------------------------------------------
# Topic labels and tiers. A label is a person's reading of a topic's top words, not a
# fact about the data. Tiers record how far each topic can be trusted:
#   Tier 1  Reproduced: its closest topic in BOTH comparison seeds has similarity >= 0.70.
#   Tier 2  Real theme, boundaries vary: the other seeds find the same subject, but
#           merged with another theme or blended with generic words.
#   Tier 3  Not reproduced: the other seeds' closest topics are unrelated or diffuse.
# Tier 1 is a rule; the line between Tiers 2 and 3 is a judgement, made by reading the
# diagnostic listing in Section 6.
# ---------------------------------------------------------------------------------
TOPIC_DEFINITIONS = {
    0: ("Programming and file fragments", 3),
    1: ("General discussion (generic)", 1),
    2: ("Books, quotations and text", 3),
    3: ("Health and social statistics", 1),
    4: ("Personal narrative (generic)", 2),
    5: ("Windows, X and software", 1),
    6: ("Guns, law and crime", 2),
    7: ("Christianity and the church", 1),
    8: ("US government and politics", 2),
    9: ("Space and NASA", 1),
    10: ("Ice hockey & NHL", 1),
    11: ("Email, mailing lists and news", 1),
    12: ("Medicine and drugs", 2),
    13: ("Miscellaneous (no clear theme)", 3),
    14: ("Markets, money and insurance", 3),
    15: ("Armenian-Turkish history", 1),
    16: ("Israel and the Middle East", 1),
    17: ("Baseball and sport talk", 2),
    18: ("Engineering and systems (mixed)", 3),
    19: ("Atheism, belief and argument", 1),
    20: ("Computer hardware", 1),
    21: ("Items for sale", 2),
    22: ("Encryption and privacy", 1),
    23: ("Image files and graphics", 1),
    24: ("Cars and motorcycles", 2),
}

# Topics REPORTED together as one theme. The two sport topics were grouped because the
# newsgroup check (Section 8) showed that both sport newsgroups load on both topics, and
# the split between sports is not needed for this project's goals. The model is unchanged:
# a theme's probability is the sum of its member topics' probabilities. This was a post-hoc
# presentation choice, made after seeing the newsgroup comparison. The grouped theme is
# given Tier 1 by judgement (T10 reproduced at 0.83, and in one other seed the closest
# match to T17 was a single general sport topic at 0.74).
THEME_GROUPS = {
    "Sport (hockey, baseball, general)": {"topics": [10, 17], "tier": 1},
}

TIER_NAMES = {
    1: "Tier 1: reproduced",
    2: "Tier 2: real theme, boundaries vary",
    3: "Tier 3: not reproduced",
}
# Okabe-Ito colours, distinguishable with the common forms of colour-blindness. Text
# versions are darker so labels stay readable on white.
TIER_COLOURS = {1: "#0072B2", 2: "#E69F00", 3: "#999999"}
TEXT_COLOURS = {1: "#0072B2", 2: "#B36B00", 3: "#666666"}

# --- Newsgroup comparison and example post (Section 8) ---
LOG2_LIFT_MIN, LOG2_LIFT_MAX = -3, 4   # heatmap colour range: 0.125 times to 16 times
ANNOTATE_MIN_LIFT = 2.0
EXAMPLE_MIN_TOKENS, EXAMPLE_MAX_TOKENS = 60, 150
EXAMPLE_MIN_TOP_SHARE, EXAMPLE_MIN_SECOND_SHARE = 0.25, 0.20
EXAMPLE_MIN_UNIQUE_RATIO = 0.5          # screens out repetitive posts
N_CANDIDATES_LISTED = 10
# Row 945 is a comp.graphics post about JPEG viewers and video drivers, shared between the
# image-file and hardware themes. None would pick the best-ranked candidate instead. Posts
# come from open newsgroups: read any post before publishing it.
EXAMPLE_ROW = 945
EXAMPLE_TEXT_CHARACTERS = 900
EXAMPLE_THEMES_SHOWN = 8

# --- Explorer and numerical checks (Sections 9 and 10) ---
MAP_METHODS = ["pcoa", "mmds"]          # pcoa fails on the current numpy, so mmds is the fallback
PAIRS_TO_CHECK = [
    (10, 17, "the two sport topics"), (5, 23, "Windows/software and image files"),
    (0, 20, "programming fragments and computer hardware"),
    (0, 5, "programming fragments and Windows/software"),
    (0, 23, "programming fragments and image files"),
    (5, 20, "Windows/software and computer hardware"),
    (7, 19, "Christianity and atheism/argument"),
]
RELEVANCE_TOPICS = [1, 10, 17]          # generic discussion and the two sport topics
LAMBDA_VALUES = [1.0, 0.6, 0.3]

sns.set_theme(style="whitegrid")

# NLTK data is downloaded once and cached; repeat calls are instant
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
NLTK_STOP_WORDS = set(stopwords.words("english"))
STOP_WORDS = NLTK_STOP_WORDS | CUSTOM_STOP_WORDS
_lemmatiser = WordNetLemmatizer()


# =====================================================================================
# SECTION 2: SMALL SHARED HELPERS
# =====================================================================================

def banner(title):
    """Print a visible header so the console output is easy to scan."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def topic_name(topic_id):
    return f"T{topic_id:02d} {TOPIC_DEFINITIONS[topic_id][0]}"


def tier_legend_handles(colours=None):
    colours = colours or TIER_COLOURS
    return [Patch(facecolor=colours[tier], label=TIER_NAMES[tier]) for tier in TIER_NAMES]


def save_figure(fig, filename, dpi=130):
    """Save a chart under its numbered filename and close it, so figures do not pile up."""
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart: {path}")


# =====================================================================================
# SECTION 3: LOAD AND INSPECT THE CORPUS
# =====================================================================================

# A "word" for length statistics is a run of letters, closer to how Section 4 treats text
WORD_PATTERN = re.compile(r"[A-Za-z]+")


def load_corpus():
    """
    Load all 18,846 documents (the train and test splits combined).

    LDA is unsupervised, so there is no held-out evaluation in the supervised sense, and
    the full corpus gives the model the most text to learn from. Headers, footers and
    quoted replies are removed: they hold email addresses, server names and quoted text,
    and left in they would make the model cluster posts by author or routing instead of
    by what they discuss, a well-known pitfall with this dataset.
    """
    raw = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                             random_state=RANDOM_SEED)
    corpus = pd.DataFrame({
        "text": raw.data,
        # Newsgroup labels are kept alongside, but only used in Section 8
        "newsgroup": [raw.target_names[i] for i in raw.target],
    })
    corpus.index.name = "doc_id"
    return corpus


def plot_length_distribution(corpus):
    """Chart 01: document lengths, on a linear scale (bulk) and a log scale (full range)."""
    median_length = corpus["n_words"].median()
    p99 = corpus["n_words"].quantile(0.99)
    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: clipped at the 99th percentile, because the longest documents would otherwise
    # squash the rest against the axis
    sns.histplot(data=corpus[corpus["n_words"] <= p99], x="n_words", bins=50,
                 ax=ax_linear, color="#4C72B0")
    ax_linear.axvline(median_length, color="#C44E52", linestyle="--",
                      label=f"Median: {median_length:.0f} words")
    ax_linear.set_title(f"Bulk of documents (up to the 99th percentile, {p99:.0f} words)")
    ax_linear.set_xlabel("Words per document")
    ax_linear.set_ylabel("Number of documents")
    ax_linear.legend()

    # Right: all non-empty documents on a log axis, which suits right-skewed data. Empty
    # documents cannot be placed on a log axis, so they are counted in the title instead.
    non_empty = corpus[corpus["n_words"] > 0]
    sns.histplot(data=non_empty, x="n_words", bins=50, log_scale=True, ax=ax_log, color="#55A868")
    ax_log.axvline(median_length, color="#C44E52", linestyle="--",
                   label=f"Median: {median_length:.0f} words")
    ax_log.set_title(f"All non-empty documents, log scale ({len(corpus) - len(non_empty)} empty excluded)")
    ax_log.set_xlabel("Words per document (log scale)")
    ax_log.set_ylabel("Number of documents")
    ax_log.legend()

    fig.suptitle("20 Newsgroups: document length distribution", fontsize=14)
    fig.tight_layout()
    save_figure(fig, "01_document_length_distribution.png", dpi=150)


def inspect_corpus(corpus):
    """Describe the corpus before any decision about it is made."""
    banner("SECTION 3: THE CORPUS")
    counts = corpus["newsgroup"].value_counts().sort_index()
    print(f"Documents: {len(corpus):,} in {len(counts)} newsgroups "
          f"(smallest {counts.min()}, largest {counts.max()})")

    corpus["n_words"] = corpus["text"].apply(lambda text: len(WORD_PATTERN.findall(text)))
    # Percentiles describe a right-skewed length distribution better than the mean alone
    print("\nWords per document:")
    print(corpus["n_words"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(1).to_string())
    print("\nDocuments shorter than a given number of words:")
    for threshold in [1, 10, 20, 50]:
        n_short = int((corpus["n_words"] < threshold).sum())
        print(f"  fewer than {threshold:>2}: {n_short:>6,} ({100 * n_short / len(corpus):.1f}%)")

    has_text = corpus[corpus["n_words"] > 0]
    print(f"\nExact duplicate documents (excluding empty ones): {int(has_text['text'].duplicated().sum())}")
    plot_length_distribution(corpus)


# =====================================================================================
# SECTION 4: PREPROCESSING AND VOCABULARY
# =====================================================================================

attrition = []                  # (step, documents remaining), for the attrition table
LEMMA_LOG = {}                  # word -> (form after noun pass, final lemma), for the audit
RAW_TOKEN_COUNTS = Counter()    # how often each word occurs before lemmatising


def log_step(label, n_remaining):
    """Record and print the number of documents remaining after a step."""
    attrition.append((label, n_remaining))
    if len(attrition) == 1:
        print(f"{label}: {n_remaining:,}")
    else:
        print(f"{label}: {n_remaining:,} remaining ({attrition[-2][1] - n_remaining:,} removed)")


def remove_duplicates(corpus):
    """
    Remove exact duplicate documents, keeping the first. Duplicates (typically posts
    cross-posted to several newsgroups) would give some themes extra weight. Documents with
    no letters are excluded from the check, because they are all "duplicates" of each
    other; the length filter removes them later.
    """
    has_letters = corpus["text"].str.contains("[A-Za-z]", regex=True)
    is_duplicate = pd.Series(False, index=corpus.index)
    is_duplicate.loc[has_letters] = corpus.loc[has_letters, "text"].duplicated(keep="first")
    return corpus.loc[~is_duplicate].copy()


@lru_cache(maxsize=None)
def lemmatise(token):
    """
    Reduce a word to its dictionary form with WordNet: first as a noun ("topics" ->
    "topic"), then as a verb ("running" -> "run"). Two passes handle most plurals and verb
    endings without a part-of-speech tagger, which keeps the project light. The verb pass
    can turn a noun-like word into a different verb ("bit" -> "bite"), so the words in
    LEMMA_PROTECTED skip it. lru_cache lemmatises each distinct word once, not once per
    occurrence, which makes the step many times faster.
    """
    noun_lemma = _lemmatiser.lemmatize(token, pos="n")
    final_lemma = noun_lemma if noun_lemma in LEMMA_PROTECTED else _lemmatiser.lemmatize(noun_lemma, pos="v")
    LEMMA_LOG[token] = (noun_lemma, final_lemma)
    return final_lemma


def clean_text(text):
    """
    Convert one document to cleaned tokens. Returns (tokens, number of raw tokens,
    stop-word share of the raw tokens); the last two identify long documents that are not
    prose.
    """
    # Lowercases, keeps letters only, strips accents and applies the length limits, so
    # numbers, punctuation and address-like fragments disappear here
    raw_tokens = simple_preprocess(text, deacc=True, min_len=MIN_TOKEN_LENGTH, max_len=MAX_TOKEN_LENGTH)
    n_raw = len(raw_tokens)

    # The share uses the NLTK list only, so it measures how much the text resembles
    # ordinary English and is not affected by the custom list
    n_stop = sum(1 for token in raw_tokens if token in NLTK_STOP_WORDS)
    stop_share = n_stop / n_raw if n_raw else 0.0

    # Stop words go BEFORE lemmatising: otherwise the lemmatiser can turn one into a form
    # that no longer matches the list ("has" -> "ha"), which would survive as noise
    tokens = [token for token in raw_tokens if token not in STOP_WORDS]
    RAW_TOKEN_COUNTS.update(tokens)
    tokens = [lemmatise(token) for token in tokens]
    # A second pass catches stop words that only appear AFTER lemmatising ("got" -> "get")
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) >= MIN_TOKEN_LENGTH]
    return tokens, n_raw, stop_share


def audit_lemmatisation(top_n=40):
    """Print the most frequent words changed by the verb pass, to spot damaging conversions."""
    print("\nLemma audit: most frequent words changed by the verb pass")
    changed = [(w, final) for w, (noun, final) in LEMMA_LOG.items() if noun != final]
    changed.sort(key=lambda item: RAW_TOKEN_COUNTS[item[0]], reverse=True)
    for word, final in changed[:top_n]:
        print(f"  {word:<14} -> {final:<14} ({RAW_TOKEN_COUNTS[word]:,} occurrences)")
    print(f"  ({len(changed):,} distinct words changed in total; top {min(top_n, len(changed))} shown)")


def remove_non_prose(corpus):
    """
    Drop long documents that look like data rather than prose. Prose contains a healthy
    share of stop words; pasted code, tables and encoded data contain almost none. This
    matters because every word token counts towards the topic estimates, so a single
    30,000-token data dump could outweigh hundreds of real posts. The flagged documents
    are tables, vote tallies, code and encoded files, so the filter is described as
    "long documents with very few stop words", not only as encoded data.
    """
    corpus["non_prose"] = ((corpus["n_raw_tokens"] >= PROSE_CHECK_MIN_TOKENS)
                           & (corpus["stop_share"] < MIN_STOP_WORD_SHARE))
    long_docs = corpus[corpus["n_raw_tokens"] >= PROSE_CHECK_MIN_TOKENS]
    print(f"Documents with at least {PROSE_CHECK_MIN_TOKENS} raw tokens: {len(long_docs):,}; "
          f"median stop-word share {long_docs['stop_share'].median():.2f} "
          f"(flagging threshold: below {MIN_STOP_WORD_SHARE:.2f})")
    print(f"Documents flagged as non-prose: {int(corpus['non_prose'].sum())}")
    # Only metadata is printed, not the text: the posts come from open newsgroups, and some
    # contain strong language or contested opinions that should not appear in shared output
    for doc_id, row in corpus[corpus["non_prose"]].head(5).iterrows():
        print(f"  doc {doc_id} | {row['newsgroup']} | {row['n_raw_tokens']:,} tokens | "
              f"stop share {row['stop_share']:.2f}")
    return corpus.loc[~corpus["non_prose"]].copy()


def remove_short_documents(corpus):
    """Drop documents with too few content words AFTER cleaning (stop-word removal shrinks them)."""
    print("Documents with fewer than a given number of cleaned tokens:")
    for threshold in [1, 5, 10, 15, 20]:
        n_short = int((corpus["n_tokens"] < threshold).sum())
        print(f"  fewer than {threshold:>2}: {n_short:>6,} ({100 * n_short / len(corpus):.1f}%)")
    return corpus.loc[corpus["n_tokens"] >= MIN_TOKENS_AFTER_CLEANING].copy()


def build_vocabulary(docs):
    """
    Build the gensim Dictionary and filter extreme words, then trim every document's
    tokens to the surviving vocabulary, so the same lists feed both the bag-of-words
    counts and the coherence calculation consistently.
    """
    dictionary = Dictionary(docs["tokens"])
    n_before = len(dictionary)
    # keep_n=None disables gensim's default cap of 100,000 words: only the two thresholds apply
    dictionary.filter_extremes(no_below=VOCAB_NO_BELOW, no_above=VOCAB_NO_ABOVE, keep_n=None)
    dictionary.compactify()
    print(f"Vocabulary: {n_before:,} distinct words before filtering, {len(dictionary):,} after")

    vocabulary = set(dictionary.token2id)
    docs["tokens"] = docs["tokens"].apply(lambda tokens: [t for t in tokens if t in vocabulary])
    docs["n_tokens"] = docs["tokens"].apply(len)
    # LDA cannot use an empty document
    return docs.loc[docs["n_tokens"] > 0].copy(), dictionary


def preprocess(corpus):
    """
    Run the whole cleaning pipeline and return the documents, the vocabulary, the token
    lists, and the bag-of-words counts that LDA is fitted to.
    """
    banner("SECTION 4: PREPROCESSING")
    original_counts = corpus["newsgroup"].value_counts()
    log_step("Documents loaded", len(corpus))

    docs = remove_duplicates(corpus)
    log_step("After removing exact duplicates", len(docs))

    results = [clean_text(text) for text in docs["text"]]
    docs["tokens"] = [r[0] for r in results]
    docs["n_raw_tokens"] = [r[1] for r in results]
    docs["stop_share"] = [r[2] for r in results]
    docs["n_tokens"] = docs["tokens"].apply(len)
    audit_lemmatisation()

    docs = remove_non_prose(docs)
    log_step("After removing long non-prose documents", len(docs))

    docs = remove_short_documents(docs)
    log_step(f"After removing documents under {MIN_TOKENS_AFTER_CLEANING} cleaned tokens", len(docs))

    docs, dictionary = build_vocabulary(docs)
    log_step("After removing documents emptied by the vocabulary filter", len(docs))

    # Raw counts per document: the input LDA is designed for (not TF-IDF)
    texts = docs["tokens"].tolist()
    bow_corpus = [dictionary.doc2bow(tokens) for tokens in texts]

    banner("PREPROCESSING SUMMARY")
    total_tokens = sum(count for document in bow_corpus for _, count in document)
    print(f"Documents: {len(docs):,} | Vocabulary: {len(dictionary):,} | Tokens: {total_tokens:,}")
    print("Tokens per document:")
    print(docs["n_tokens"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(1).to_string())

    # Retention by newsgroup shows whether any group lost far more than the rest, which
    # would matter when topics are compared with newsgroups in Section 8
    table = pd.DataFrame({"original": original_counts, "retained": docs["newsgroup"].value_counts()}).fillna(0).astype(int)
    table["retained_%"] = (100 * table["retained"] / table["original"]).round(1)
    print("\nDocuments retained per newsgroup:")
    print(table.to_string())

    # If conversational filler still dominated these, the stop-word list would need revising
    counts = Counter(token for tokens in texts for token in tokens)
    print("\n30 most frequent words: " + ", ".join(f"{w} ({n:,})" for w, n in counts.most_common(30)))
    return docs, dictionary, texts, bow_corpus



# =====================================================================================
# SECTION 5: CHOOSING THE NUMBER OF TOPICS (K)
# =====================================================================================
# LDA needs K in advance, and there is no single correct value. Each K is fitted with three
# seeds and compared on (1) c_v coherence, how strongly a topic's top words occur together
# in the same documents; (2) stability, how similar the topics are from one seed to the
# next; and (3) reading the topics. Perplexity is not used: it correlates poorly with how
# interpretable topics are to people, and tends to improve as K grows.

def fit_lda(num_topics, seed, passes, bow_corpus, dictionary):
    """Fit one LDA model. Settings are identical for every K and seed, so comparisons are fair."""
    return LdaModel(
        corpus=bow_corpus, id2word=dictionary, num_topics=num_topics,
        alpha=ALPHA, eta=ETA, passes=passes, iterations=ITERATIONS, chunksize=CHUNKSIZE,
        eval_every=None,        # skips gensim's periodic perplexity calculation, which is not used
        random_state=seed)


def topic_coherence(model, texts, dictionary):
    """One c_v score per topic; the model's score is their mean."""
    coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                                     coherence="c_v", topn=COHERENCE_TOPN,
                                     processes=COHERENCE_PROCESSES)
    return np.array(coherence_model.get_coherence_per_topic())


def normalised_topics(model):
    """
    The (topics x words) matrix of word probabilities, each row scaled to unit length, so
    that the dot product of two rows is their cosine similarity.
    """
    topics = model.get_topics()
    return topics / np.linalg.norm(topics, axis=1, keepdims=True)


def topic_stability(models):
    """
    How similar are the topics found by different seeds at the same K? Topics are matched
    one-to-one between each pair of models (Hungarian algorithm) by the cosine similarity
    of their word distributions, and the matched similarities are averaged. Topics are
    matched by content, not number, because LDA's numbering is arbitrary.
    """
    scores = []
    for model_a, model_b in combinations(models, 2):
        similarity = normalised_topics(model_a) @ normalised_topics(model_b).T
        rows, columns = linear_sum_assignment(-similarity)   # negated: find the HIGHEST total
        scores.append(similarity[rows, columns].mean())
    return float(np.mean(scores))


def run_k_sweep(texts, bow_corpus, dictionary):
    """
    Fit and score every combination of K and seed. The seed is the OUTER loop, so a
    complete curve across K exists after the first third of the run.
    """
    runs, done = [], 0
    total = len(RANDOM_SEEDS) * len(K_VALUES)
    sweep_start = time.perf_counter()
    for seed in RANDOM_SEEDS:
        for k in K_VALUES:
            done += 1
            print(f"Fitting K = {k}, seed = {seed} ({done} of {total})...")
            fit_start = time.perf_counter()
            model = fit_lda(k, seed, SWEEP_PASSES, bow_corpus, dictionary)
            fit_seconds = time.perf_counter() - fit_start
            coherence_start = time.perf_counter()
            per_topic = topic_coherence(model, texts, dictionary)
            runs.append({"k": k, "seed": seed, "model": model, "per_topic": list(per_topic),
                         "mean_cv": float(per_topic.mean()), "fit_seconds": fit_seconds,
                         "coherence_seconds": time.perf_counter() - coherence_start})
            elapsed = time.perf_counter() - sweep_start
            print(f"  mean c_v = {per_topic.mean():.3f} | fit {fit_seconds:.0f}s | "
                  f"elapsed {elapsed / 60:.1f} min | roughly {elapsed / done * (total - done) / 60:.1f} min remaining")
    return runs


def summarise_sweep(runs):
    """One row per K: mean coherence, the spread between seeds, and topic stability."""
    pd.DataFrame([{"K": r["k"], "seed": r["seed"], "mean_c_v": r["mean_cv"],
                   "min_topic_c_v": min(r["per_topic"]), "max_topic_c_v": max(r["per_topic"]),
                   "fit_seconds": round(r["fit_seconds"])} for r in runs]
                 ).to_csv(OUTPUT_DIR / "k_sweep_runs.csv", index=False)

    rows = []
    for k in K_VALUES:
        k_runs = [r for r in runs if r["k"] == k]
        means = [r["mean_cv"] for r in k_runs]
        rows.append({"K": k, "mean_c_v": np.mean(means), "seed_min": min(means),
                     "seed_max": max(means), "seed_spread": max(means) - min(means),
                     "topic_stability": topic_stability([r["model"] for r in k_runs])})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "k_sweep_summary.csv", index=False)

    banner("COHERENCE AND STABILITY BY K (three seeds each)")
    print("mean_c_v: average over seeds | seed_min / seed_max / seed_spread: range across seeds")
    print("topic_stability: average matched cosine similarity of topics between seeds")
    print(summary.round(3).to_string(index=False))
    return summary


def format_topics(run, n_words=10):
    """Each topic as 'T<id> (c_v): top words', from most to least coherent."""
    order = np.argsort(run["per_topic"])[::-1]
    return [f"  T{int(t):02d} (c_v {run['per_topic'][t]:.2f}): "
            f"{', '.join(w for w, _ in run['model'].show_topic(int(t), topn=n_words))}" for t in order]


def save_sweep_topic_words(runs):
    """Write the topics of every K (first seed) to a text file, for reading while choosing K."""
    path = OUTPUT_DIR / "topic_words_by_k.txt"
    with open(path, "w", encoding="utf-8") as file:   # utf-8: the Windows default can fail
        for run in (r for r in runs if r["seed"] == RANDOM_SEEDS[0]):
            file.write(f"K = {run['k']}, seed {run['seed']} (mean c_v {run['mean_cv']:.3f})\n")
            file.write("\n".join(format_topics(run)) + "\n\n")
    print(f"Saved: {path}")


def plot_coherence(runs, summary):
    """
    Chart 02. Left: each model's mean coherence by seed, with the average. The scatter at
    each K is the run-to-run noise, the yardstick for deciding whether two K really differ.
    Right: every individual topic's coherence (first seed), because a mean can hide a few
    very poor catch-all topics behind several good ones.
    """
    fig, (ax_seeds, ax_topics) = plt.subplots(1, 2, figsize=(14, 6))
    rng = np.random.default_rng(RANDOM_SEEDS[0])

    for seed in RANDOM_SEEDS:
        seed_runs = [r for r in runs if r["seed"] == seed]
        ax_seeds.scatter([r["k"] for r in seed_runs], [r["mean_cv"] for r in seed_runs],
                         alpha=0.6, s=45, label=f"Seed {seed}")
    ax_seeds.plot(summary["K"], summary["mean_c_v"], color="black", linewidth=2, marker="o",
                  label="Average across seeds")
    ax_seeds.set_xticks(K_VALUES)
    ax_seeds.set_xlabel("Number of topics (K)")
    ax_seeds.set_ylabel("Mean c_v coherence (higher is better)")
    ax_seeds.set_title("Mean coherence per model, by seed")
    ax_seeds.legend(loc="lower right")

    first = [r for r in runs if r["seed"] == RANDOM_SEEDS[0]]
    for run in first:
        jitter = rng.uniform(-0.8, 0.8, size=len(run["per_topic"]))   # horizontal jitter
        ax_topics.scatter(run["k"] + jitter, run["per_topic"], color="#4C72B0", alpha=0.4, s=25,
                          label="Individual topic" if run is first[0] else None)
    ax_topics.plot([r["k"] for r in first], [r["mean_cv"] for r in first], color="#C44E52",
                   marker="o", linewidth=2, label="Mean coherence")
    ax_topics.set_xticks(K_VALUES)
    ax_topics.set_xlabel("Number of topics (K)")
    ax_topics.set_ylabel("c_v coherence (higher is better)")
    ax_topics.set_title(f"Coherence of individual topics (seed {RANDOM_SEEDS[0]})")
    ax_topics.legend(loc="upper left")   # upper left: the lower right holds data points

    fig.suptitle("LDA topic coherence by number of topics (20 Newsgroups)", fontsize=14)
    fig.tight_layout()
    save_figure(fig, "02_coherence_by_k.png", dpi=150)


def choose_k(texts, bow_corpus, dictionary):
    """Run the K sweep (if switched on) and report. K itself is set by NUM_TOPICS."""
    banner("SECTION 5: CHOOSING K")
    if not RUN_K_SWEEP:
        print(f"RUN_K_SWEEP is False: skipping the sweep and using K = {NUM_TOPICS}.")
        return []
    runs = run_k_sweep(texts, bow_corpus, dictionary)
    summary = summarise_sweep(runs)
    save_sweep_topic_words(runs)
    plot_coherence(runs, summary)
    print("\nHow K = 25 was chosen: from K = 10 to 30 the differences in mean coherence are as")
    print("small as the differences between seeds, so coherence cannot separate them. K = 25 was")
    print("chosen by reading the topics: it separates themes that smaller values merge.")
    return runs


# =====================================================================================
# SECTION 6: THE FINAL MODEL AND PER-TOPIC REPRODUCIBILITY
# =====================================================================================
# The first seed's model is the PRIMARY model, whose topics are described and charted in
# the rest of the script. The other two seeds only test it: a topic that no other run finds
# is a weaker finding than one that every run finds.

def topic_reproducibility(primary, others):
    """
    For each primary topic, the most similar topic in each other model (cosine similarity
    of word distributions), and that topic's number. The MOST SIMILAR topic is used, not a
    forced one-to-one pairing, because the question is "does a topic like this appear in
    the other run?", and a forced pairing would penalise a topic that another run happened
    to split in two. Returns two arrays of shape (other models, topics).
    """
    primary_topics = normalised_topics(primary)
    similarities, indices = [], []
    for other in others:
        similarity = primary_topics @ normalised_topics(other).T
        similarities.append(similarity.max(axis=1))
        indices.append(similarity.argmax(axis=1))
    return np.vstack(similarities), np.vstack(indices)


def document_topic_matrix(model, bow_corpus):
    """
    Every document's topic mixture. model.inference returns unnormalised topic weights;
    dividing by each row's total gives probabilities that sum to one.
    """
    gamma, _ = model.inference(bow_corpus)
    return gamma / gamma.sum(axis=1, keepdims=True)


def build_topic_table(primary, coherence, reproducibility, theta, n_words=15):
    """One row per topic: quality, reproducibility, prevalence and top words."""
    dominant = theta.argmax(axis=1)
    table = pd.DataFrame([{
        "topic": t,
        "c_v": coherence[t],
        # A topic is only as reproducible as the weaker of its two checks
        "reproducibility": reproducibility[:, t].min(),
        # Prevalence two ways: average share of a document, and documents where it is largest
        "mean_share": theta[:, t].mean(),
        "dominant_in_docs": int((dominant == t).sum()),
        "top_words": ", ".join(w for w, _ in primary.show_topic(t, topn=n_words)),
    } for t in range(NUM_TOPICS)])
    table.to_csv(OUTPUT_DIR / "final_topics.csv", index=False)
    return table


def describe_unreproduced_topics(primary, others, reproducibility, match_index):
    """
    For every topic below the reproducibility threshold, show what each other seed found
    in its place. A low score can mean two different things: the THEME EXISTS but is drawn
    differently (the closest topic has the same subject, or merges two themes, which the
    "also the closest match of" note reveals), or the topic is NOT REPRODUCED (the closest
    topic is unrelated). The Tier 2 / Tier 3 judgement in TOPIC_DEFINITIONS rests on this.
    """
    seeds = RANDOM_SEEDS[1:]
    weakest = reproducibility.min(axis=0)
    flagged = [t for t in range(NUM_TOPICS) if weakest[t] < REPRODUCIBLE_THRESHOLD]
    lines = [f"TOPICS BELOW {REPRODUCIBLE_THRESHOLD:.2f} REPRODUCIBILITY: what the other seeds found instead"]
    for topic_id in flagged:
        words = ", ".join(w for w, _ in primary.show_topic(topic_id, topn=8))
        lines.append(f"\nT{topic_id:02d} (reproducibility {weakest[topic_id]:.2f}): {words}")
        for row, (seed, other) in enumerate(zip(seeds, others)):
            matched = int(match_index[row, topic_id])
            shared = [f"T{t:02d}" for t in range(NUM_TOPICS) if t != topic_id and match_index[row, t] == matched]
            note = f" | also the closest match of {', '.join(shared)}" if shared else ""
            lines.append(f"    seed {seed}: closest is its T{matched:02d} "
                         f"(similarity {reproducibility[row, topic_id]:.2f}){note}")
            lines.append("        " + ", ".join(w for w, _ in other.show_topic(matched, topn=10)))
    (OUTPUT_DIR / "unreproduced_topic_matches.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {OUTPUT_DIR / 'unreproduced_topic_matches.txt'} ({len(flagged)} topics listed)")


def fit_final_model(texts, bow_corpus, dictionary, sweep_runs):
    """
    Fit the K = NUM_TOPICS models (more passes than in the sweep, since this is the model
    that will be interpreted), then test the primary model's topics against the others.
    Returns the primary model, the topic table, and each document's topic mixture.
    """
    banner(f"SECTION 6: THE FINAL MODEL (K = {NUM_TOPICS}, {FINAL_PASSES} passes, {len(RANDOM_SEEDS)} seeds)")
    models, coherences = [], []
    for seed in RANDOM_SEEDS:
        start = time.perf_counter()
        model = fit_lda(NUM_TOPICS, seed, FINAL_PASSES, bow_corpus, dictionary)
        per_topic = topic_coherence(model, texts, dictionary)
        models.append(model)
        coherences.append(per_topic)
        earlier = next((r["mean_cv"] for r in sweep_runs if r["k"] == NUM_TOPICS and r["seed"] == seed), None)
        compare = f" (sweep, {SWEEP_PASSES} passes: {earlier:.3f})" if earlier is not None else ""
        print(f"  seed {seed}: mean c_v = {per_topic.mean():.3f}{compare} ({time.perf_counter() - start:.0f} seconds)")

    primary, others = models[0], models[1:]
    reproducibility, match_index = topic_reproducibility(primary, others)
    theta = document_topic_matrix(primary, bow_corpus)
    table = build_topic_table(primary, coherences[0], reproducibility, theta)

    banner("THE 25 TOPICS (primary model)")
    print("c_v: coherence | repro: similarity to the closest topic in the weaker of the two other")
    print("seeds | share: average share of a document | docs: documents where it is the largest")
    for _, row in table.iterrows():
        flag = "" if row["reproducibility"] >= REPRODUCIBLE_THRESHOLD else "  <- low reproducibility"
        print(f"\nT{int(row['topic']):02d} | c_v {row['c_v']:.2f} | repro {row['reproducibility']:.2f} | "
              f"share {100 * row['mean_share']:.1f}% | docs {int(row['dominant_in_docs']):,}{flag}")
        print("     " + ", ".join(row["top_words"].split(", ")[:12]))

    banner("MODEL SUMMARY")
    print(f"Topics reproduced (similarity >= {REPRODUCIBLE_THRESHOLD:.2f} in both other seeds): "
          f"{int((table['reproducibility'] >= REPRODUCIBLE_THRESHOLD).sum())} of {NUM_TOPICS}")
    print(f"Reproducibility quartiles: {table['reproducibility'].quantile(0.25):.2f} / "
          f"{table['reproducibility'].median():.2f} / {table['reproducibility'].quantile(0.75):.2f}")
    print(f"Overall one-to-one stability: {topic_stability(models):.3f}")
    print(f"Correlation between coherence and reproducibility: {table['c_v'].corr(table['reproducibility']):.2f}")
    largest = theta.max(axis=1)
    # Short documents and learned priors flatten the mixtures, so this is a soft indication
    print(f"Median largest topic probability: {np.median(largest):.2f}; "
          f"documents where no topic reaches 50%: {100 * (largest < 0.5).mean():.1f}%")

    describe_unreproduced_topics(primary, others, reproducibility, match_index)
    primary.save(str(OUTPUT_DIR / "lda_final.model"))
    return primary, table, theta




# =====================================================================================
# SECTION 7: LABELS, THEMES AND THE TOPIC CHARTS
# =====================================================================================
# The model has 25 TOPICS, and chart 03 shows all of them as fitted. For reporting, the two
# sport topics are added together into one THEME (see THEME_GROUPS), so charts 04 to 06 use
# 24 themes. A theme's probability in a document is the sum of its members' probabilities,
# which is valid because a document's topic probabilities add up to one.

def validate_configuration():
    """Fail early, with a clear message, if the labels or groups are inconsistent."""
    if set(TOPIC_DEFINITIONS) != set(range(NUM_TOPICS)):
        raise ValueError(f"TOPIC_DEFINITIONS must cover topics 0 to {NUM_TOPICS - 1}.")
    if not all(tier in TIER_NAMES for _, tier in TOPIC_DEFINITIONS.values()):
        raise ValueError("Every tier must be 1, 2 or 3.")
    used = []
    for label, spec in THEME_GROUPS.items():
        if len(spec["topics"]) < 2 or spec["tier"] not in TIER_NAMES:
            raise ValueError(f"The group '{label}' needs at least two topics and a tier of 1, 2 or 3.")
        used.extend(spec["topics"])
    if len(used) != len(set(used)) or not set(used) <= set(range(NUM_TOPICS)):
        raise ValueError("Each grouped topic must exist and belong to only one group.")


def build_topic_summary(table):
    """Attach labels and tiers; order topics by tier (most trustworthy first), then prevalence."""
    table = table.copy()
    table["label"] = table["topic"].map(lambda t: TOPIC_DEFINITIONS[t][0])
    table["tier"] = table["topic"].map(lambda t: TOPIC_DEFINITIONS[t][1])
    order = table.sort_values(["tier", "mean_share"], ascending=[True, False]).index
    table["display_rank"] = pd.Series(range(len(order)), index=order)
    table = table.sort_values("display_rank").reset_index(drop=True)
    table.to_csv(OUTPUT_DIR / "topic_summary.csv", index=False)
    return table


def build_theme_table(theta):
    """
    Combine grouped topics into themes. Returns the theme table and the documents x themes
    probability matrix, both in display order (by tier, then prevalence).

    The "largest component" count is recalculated among themes, not added up from topic
    counts: a document where two sport topics are each below the generic topic, but
    together above it, now counts as a sport document.
    """
    grouped = {t for spec in THEME_GROUPS.values() for t in spec["topics"]}
    themes = [{"label": label, "tier": spec["tier"], "members": sorted(spec["topics"])}
              for label, spec in THEME_GROUPS.items()]
    themes += [{"label": TOPIC_DEFINITIONS[t][0], "tier": TOPIC_DEFINITIONS[t][1], "members": [t]}
               for t in range(NUM_TOPICS) if t not in grouped]

    theme_theta = np.column_stack([theta[:, theme["members"]].sum(axis=1) for theme in themes])
    dominant = theme_theta.argmax(axis=1)
    table = pd.DataFrame([{
        "label": theme["label"],
        "name": "+".join(f"T{m:02d}" for m in theme["members"]) + " " + theme["label"],
        "tier": theme["tier"],
        "members": ";".join(str(m) for m in theme["members"]),
        "mean_share": float(theme_theta[:, i].mean()),
        "dominant_in_docs": int((dominant == i).sum()),
    } for i, theme in enumerate(themes)])

    order = table.sort_values(["tier", "mean_share"], ascending=[True, False]).index.to_numpy()
    table = table.loc[order].reset_index(drop=True)
    table.to_csv(OUTPUT_DIR / "theme_summary.csv", index=False)
    return table, theme_theta[:, order]


def print_label_tables(topics, themes):
    banner("THE 25 TOPICS (ordered by tier, then share of the average document)")
    for _, row in topics.iterrows():
        print(f"T{int(row['topic']):02d} | tier {int(row['tier'])} | {row['label']:<34} | "
              f"repro {row['reproducibility']:.2f} | c_v {row['c_v']:.2f} | "
              f"share {100 * row['mean_share']:4.1f}% | docs {int(row['dominant_in_docs']):>5,}")
    banner(f"THE {len(themes)} THEMES USED IN CHARTS 04 TO 06 (grouped topics combined)")
    for _, row in themes.iterrows():
        print(f"{row['name']:<52} | tier {int(row['tier'])} | share {100 * row['mean_share']:4.1f}% | "
              f"largest in {int(row['dominant_in_docs']):>5,} docs")
    print("\nBy tier (themes):")
    for tier, name in TIER_NAMES.items():
        subset = themes[themes["tier"] == tier]
        print(f"  {name}: {len(subset)} themes, {100 * subset['mean_share'].sum():.1f}% of the average "
              f"document, largest component in {int(subset['dominant_in_docs'].sum()):,} documents")


def plot_topic_words(model, topics):
    """
    Chart 03: the ten most probable words of every one of the 25 topics, exactly as the
    model produced them. Panels are ordered by tier then prevalence and coloured by the
    topic's own tier. Each panel has its own scale: probabilities differ widely between
    topics, and a shared scale would shrink the bars of diffuse topics to nothing.
    """
    group_members = {t: sorted(spec["topics"]) for spec in THEME_GROUPS.values() for t in spec["topics"]}
    fig, axes = plt.subplots(5, 5, figsize=(20, 22))
    for ax, (_, row) in zip(axes.ravel(), topics.iterrows()):
        topic_id = int(row["topic"])
        words, probabilities = zip(*model.show_topic(topic_id, topn=10))
        ax.barh(range(len(words)), probabilities, color=TIER_COLOURS[int(row["tier"])])
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=10)
        ax.invert_yaxis()   # most probable word at the top
        ax.tick_params(axis="x", labelsize=8)
        title = textwrap.fill(f"T{topic_id:02d}: {row['label']}", width=30)
        title += f"\nrepro {row['reproducibility']:.2f} | c_v {row['c_v']:.2f}"
        if topic_id in group_members:
            others = [f"T{m:02d}" for m in group_members[topic_id] if m != topic_id]
            title += f"\n(reported with {', '.join(others)} as one theme)"
        ax.set_title(title, fontsize=10)

    fig.suptitle("Top words of each of the 25 topics (20 Newsgroups, LDA)", fontsize=16, y=0.995)
    fig.legend(handles=tier_legend_handles(), loc="lower center", ncol=3, fontsize=12, frameon=False)
    fig.text(0.5, 0.027, "Bar length = probability of the word within the topic (each panel has its own "
             "scale). repro = similarity to the closest topic in the other seeds; c_v = coherence.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    save_figure(fig, "03_topic_word_bars.png", dpi=110)


def plot_prevalence(themes):
    """
    Chart 04. Left: the average share of a document assigned to each theme, which respects
    LDA's mixed-membership idea. Right: the documents in which the theme is the LARGEST
    component, the hard-assignment view, shown for contrast. The two can differ a lot.
    """
    positions = np.arange(len(themes))
    colours = [TIER_COLOURS[int(t)] for t in themes["tier"]]
    fig, (ax_share, ax_docs) = plt.subplots(1, 2, figsize=(15, 10), sharey=True)
    ax_share.barh(positions, 100 * themes["mean_share"], color=colours)
    ax_docs.barh(positions, themes["dominant_in_docs"], color=colours)
    for y, share in zip(positions, 100 * themes["mean_share"]):
        ax_share.text(share + 0.2, y, f"{share:.1f}%", va="center", fontsize=8)
    for y, count in zip(positions, themes["dominant_in_docs"]):
        ax_docs.text(count + 40, y, f"{int(count):,}", va="center", fontsize=8)

    ax_share.set_yticks(positions)
    ax_share.set_yticklabels(themes["name"], fontsize=9)
    ax_share.invert_yaxis()   # inverts both axes, because the y axis is shared
    ax_share.set_xlabel("Average share of a document (%)")
    ax_share.set_title("Share of the average document")
    ax_docs.set_xlabel("Number of documents")
    ax_docs.set_title("Documents where the theme is the largest component")
    ax_share.margins(x=0.12)
    ax_docs.margins(x=0.12)

    tiers = themes["tier"].tolist()
    for i in range(1, len(tiers)):
        if tiers[i] != tiers[i - 1]:
            for ax in (ax_share, ax_docs):
                ax.axhline(i - 0.5, color="grey", linestyle=":", linewidth=1)   # tier separators

    fig.suptitle(f"Theme prevalence in the 20 Newsgroups corpus ({len(themes)} themes, "
                 "ordered by tier, then prevalence)", fontsize=14)
    fig.legend(handles=tier_legend_handles(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    save_figure(fig, "04_topic_prevalence.png", dpi=150)


# =====================================================================================
# SECTION 8: CHECKING THE THEMES AGAINST THE NEWSGROUPS
# =====================================================================================
# LDA never saw the newsgroup labels, so they are an independent check. The comparison uses
# the AVERAGE THEME SHARE within each newsgroup, not a hard "which theme wins" assignment:
# LDA's central idea is that documents are blends of themes, and a hard assignment is
# dominated by the generic discussion theme (the console prints both views so the effect is
# visible). The raw average share is still dominated by that generic theme, so the heatmap
# shows LIFT = (theme's share in the newsgroup) / (theme's share overall): 1 means no
# different from the corpus as a whole, 8 means eight times as common.

def compute_matrices(docs, theme_theta, names):
    """Average theme share and lift for every newsgroup (each row of shares sums to 1)."""
    newsgroups = sorted(docs["newsgroup"].unique())
    overall = theme_theta.mean(axis=0)
    share = pd.DataFrame({g: theme_theta[(docs["newsgroup"] == g).to_numpy()].mean(axis=0)
                          for g in newsgroups}).T
    share.columns = names
    lift = share / overall
    share.to_csv(OUTPUT_DIR / "newsgroup_theme_share.csv")
    lift.to_csv(OUTPUT_DIR / "newsgroup_theme_lift.csv")
    return share, lift


def print_newsgroup_tables(docs, theme_theta, share, lift, names, generic):
    """Soft view (top 3 themes by lift) against hard view (most common largest theme)."""
    banner("NEWSGROUPS: soft view (top 3 themes by lift) versus hard view (most common largest theme)")
    dominant = theme_theta.argmax(axis=1)
    n_generic_wins = 0
    for newsgroup in share.index:
        mask = (docs["newsgroup"] == newsgroup).to_numpy()
        soft = "; ".join(f"{name} {value:.1f}x ({100 * share.loc[newsgroup, name]:.0f}%)"
                         for name, value in lift.loc[newsgroup].nlargest(3).items())
        counts = np.bincount(dominant[mask], minlength=len(names))
        hard = int(counts.argmax())
        n_generic_wins += hard in generic
        print(f"\n{newsgroup} ({mask.sum()} documents)\n   soft: {soft}\n"
              f"   hard: {names[hard]} is the largest component of {100 * counts[hard] / mask.sum():.0f}% of documents")
    print(f"\nA generic theme is the most common largest component in {n_generic_wins} of "
          f"{len(share)} newsgroups under the hard view.")

    banner("THEMES: the newsgroup each theme is most associated with")
    print("(concentration = share of the theme's total weight that comes from that newsgroup)")
    for index, name in enumerate(names):
        best = lift[name].idxmax()
        mask = (docs["newsgroup"] == best).to_numpy()
        print(f"  {name:<46} -> {best:<26} lift {lift.loc[best, name]:5.1f}x | "
              f"concentration {100 * theme_theta[mask, index].sum() / theme_theta[:, index].sum():4.1f}%")


def plot_heatmap(lift, tiers):
    """
    Chart 05: lift for every newsgroup (rows) and theme (columns), on a log2 scale so that
    "twice as common" and "half as common" are equally far from neutral. Red = more common
    in that newsgroup, blue = less common, white = no different; the generic themes should
    be near white throughout. Colours are capped; the printed numbers show the true lift.
    """
    log_lift = np.log2(lift.clip(lower=2.0 ** LOG2_LIFT_MIN))
    annotations = lift.map(lambda v: f"{v:.1f}" if v >= ANNOTATE_MIN_LIFT else "")
    fig, ax = plt.subplots(figsize=(18, 11))
    sns.heatmap(log_lift, cmap="vlag", center=0, vmin=LOG2_LIFT_MIN, vmax=LOG2_LIFT_MAX,
                annot=annotations, fmt="", annot_kws={"fontsize": 7}, linewidths=0.4,
                linecolor="white", ax=ax,
                cbar_kws={"label": "Lift: theme share in the newsgroup / theme share overall "
                                   "(log scale; capped at 16x)", "shrink": 0.7})
    ticks = list(range(LOG2_LIFT_MIN, LOG2_LIFT_MAX + 1))
    colourbar = ax.collections[0].colorbar
    colourbar.set_ticks(ticks)
    colourbar.set_ticklabels([f"{2.0 ** t:g}x" for t in ticks])   # show lift, not the log values

    ax.set_xticklabels(list(lift.columns), rotation=55, ha="right", rotation_mode="anchor", fontsize=9)
    for tick, tier in zip(ax.get_xticklabels(), tiers):
        tick.set_color(TEXT_COLOURS[tier])
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=10, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Heavy lines between newsgroup families (alt, comp, misc, ...) and between theme tiers
    prefixes = [name.split(".")[0] for name in lift.index]
    for row in range(1, len(prefixes)):
        if prefixes[row] != prefixes[row - 1]:
            ax.hlines(row, *ax.get_xlim(), colors="black", linewidth=1.3)
    for column in range(1, len(tiers)):
        if tiers[column] != tiers[column - 1]:
            ax.vlines(column, *ax.get_ylim(), colors="black", linewidth=1.3)

    ax.set_title("Which themes characterise which newsgroups? "
                 f"(numbers shown where lift is {ANNOTATE_MIN_LIFT:g}x or more)", fontsize=14, pad=14)
    fig.legend(handles=tier_legend_handles(TEXT_COLOURS), loc="lower center", ncol=3, frameon=False,
               title="Theme label colour")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, "05_topic_vs_newsgroup_heatmap.png")


def find_example_candidates(docs, theme_theta, names, tiers, generic):
    """
    Posts genuinely shared between two SUBJECT themes (neither generic nor Tier 3, so the
    example illustrates themes we trust), ranked by how evenly the two largest share the
    post. Repetitive posts are screened out, and because the sport topics form one theme,
    a post about sport cannot qualify by splitting between them.
    """
    subject = [i for i in range(len(names)) if i not in generic and tiers[i] != 3]
    subject_theta = theme_theta[:, subject]
    order = np.argsort(subject_theta, axis=1)[:, ::-1]
    rows = np.arange(len(theme_theta))
    first, second = subject_theta[rows, order[:, 0]], subject_theta[rows, order[:, 1]]
    unique_ratio = docs["tokens"].apply(lambda t: len(set(t)) / len(t) if len(t) else 0.0).to_numpy()

    eligible = ((docs["n_tokens"] >= EXAMPLE_MIN_TOKENS) & (docs["n_tokens"] <= EXAMPLE_MAX_TOKENS)
                & (first >= EXAMPLE_MIN_TOP_SHARE) & (second >= EXAMPLE_MIN_SECOND_SHARE)
                & (unique_ratio >= EXAMPLE_MIN_UNIQUE_RATIO)).to_numpy()
    candidates = pd.DataFrame({
        "row": np.flatnonzero(eligible),
        "theme_a": np.array(subject)[order[eligible, 0]], "share_a": first[eligible],
        "theme_b": np.array(subject)[order[eligible, 1]], "share_b": second[eligible]})
    candidates["balance"] = candidates[["share_a", "share_b"]].min(axis=1)
    candidates = candidates.sort_values("balance", ascending=False).reset_index(drop=True)

    banner(f"EXAMPLE DOCUMENT: {len(candidates)} candidates; the best {N_CANDIDATES_LISTED} are listed")
    print("(to use another, set EXAMPLE_ROW in Section 1 to its row number)")
    for position, candidate in candidates.head(N_CANDIDATES_LISTED).iterrows():
        doc = docs.iloc[int(candidate["row"])]
        print(f"[{position}] row {int(candidate['row'])} | {doc['newsgroup']} | {doc['n_tokens']} tokens | "
              f"{names[int(candidate['theme_a'])]} {candidate['share_a']:.2f} + "
              f"{names[int(candidate['theme_b'])]} {candidate['share_b']:.2f}")
    return candidates


def plot_example(docs, theme_theta, names, tiers, candidates):
    """Chart 06: the text of one post beside its theme mixture."""
    if EXAMPLE_ROW is not None:
        row = int(EXAMPLE_ROW)
    elif len(candidates) > 0:
        row = int(candidates.loc[0, "row"])
    else:
        print("No suitable example document found: relax the thresholds in Section 1.")
        return
    doc, mixture = docs.iloc[row], theme_theta[row]

    # The largest themes are drawn individually; the remainder is combined into one bar
    order = np.argsort(mixture)[::-1]
    shown = order[:EXAMPLE_THEMES_SHOWN]
    bar_names = [names[int(i)] for i in shown] + [f"All other themes ({len(order) - len(shown)})"]
    values = list(mixture[shown]) + [mixture[order[EXAMPLE_THEMES_SHOWN:]].sum()]
    colours = [TIER_COLOURS[tiers[int(i)]] for i in shown] + ["#D9D9D9"]

    fig, (ax_text, ax_bars) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1.05, 1]})
    text = " ".join(doc["text"].split())
    if len(text) > EXAMPLE_TEXT_CHARACTERS:
        text = text[:EXAMPLE_TEXT_CHARACTERS].rsplit(" ", 1)[0] + " ..."
    ax_text.axis("off")
    ax_text.text(0, 1, f"A post from {doc['newsgroup']}", fontsize=13, fontweight="bold", va="top")
    ax_text.text(0, 0.94, textwrap.fill(text, width=90), fontsize=10, va="top", linespacing=1.4)
    ax_text.text(0, 0.0, f"{doc['n_tokens']} word tokens after cleaning", fontsize=9, color="#555555", va="bottom")

    positions = np.arange(len(values))
    ax_bars.barh(positions, [100 * v for v in values], color=colours)
    for y, value in zip(positions, values):
        ax_bars.text(100 * value + 0.5, y, f"{100 * value:.0f}%", va="center", fontsize=9)
    ax_bars.set_yticks(positions)
    ax_bars.set_yticklabels(bar_names, fontsize=10)
    ax_bars.invert_yaxis()
    ax_bars.set_xlabel("Share of the post assigned to the theme (%)")
    ax_bars.set_title("The post's theme mixture")
    ax_bars.margins(x=0.1)

    fig.suptitle("Documents are mixtures of themes, not members of one cluster", fontsize=15)
    fig.legend(handles=tier_legend_handles(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save_figure(fig, "06_example_document_topic_mixture.png")
    print(f"(document row {row})")


# =====================================================================================
# SECTION 9: INTERACTIVE EXPLORER (pyLDAvis), OPTIONAL
# =====================================================================================
# The explorer shows the model's 25 topics as circles on a two-dimensional map, with
# clickable word lists and a lambda slider that re-ranks words from "frequent in the topic"
# (lambda = 1) towards "distinctive to the topic". The map's axes are a projection of
# between-topic distances: proximity is indicative, not exact (Section 10 gives the actual
# distances). The default 'pcoa' projection fails on the current numpy with a "complex128 is
# not JSON serializable" error, so metric MDS ('mmds') is the fallback. The saved page loads
# two JavaScript files from public servers, so it needs an internet connection to display.

def create_explorer(model, bow_corpus, dictionary):
    banner("SECTION 9: INTERACTIVE EXPLORER (pyLDAvis)")
    try:
        import pyLDAvis
        import pyLDAvis.gensim_models as gensim_vis
    except Exception as error:   # optional dependency: report clearly, do not crash
        print(f"pyLDAvis could not be imported ({type(error).__name__}: {error}); skipping.")
        return

    for method in MAP_METHODS:
        print(f"Trying the '{method}' map method...")
        try:
            # sort_topics=False keeps the model's own topic order, so numbers match T numbers;
            # n_jobs=1 avoids worker processes (unreliable on Windows). The saved topic
            # mixtures are not passed in: pyLDAvis fails on a plain numpy array of them.
            options = dict(mds=method, sort_topics=False, n_jobs=1, R=30)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)   # scikit-learn MDS notices
                try:
                    visualisation = gensim_vis.prepare(model, bow_corpus, dictionary, start_index=0, **options)
                except TypeError:   # older pyLDAvis has no start_index: topics are numbered from 1
                    visualisation = gensim_vis.prepare(model, bow_corpus, dictionary, **options)
            # The failure of 'pcoa' only appears at this conversion step, so the HTML is built
            # as text BEFORE any file is written, which avoids leaving an empty file behind
            html = pyLDAvis.prepared_data_to_html(visualisation)
        except Exception as error:
            print(f"  '{method}' failed: {type(error).__name__}: {error}")
            continue

        path = OUTPUT_DIR / "07_pyLDAvis_topics.html"
        path.write_text(html, encoding="utf-8")
        print(f"  '{method}' worked. Saved {path} ({path.stat().st_size / 1024:,.0f} KB).")

        theme_of = {t: label for label, spec in THEME_GROUPS.items() for t in spec["topics"]}
        coordinates = visualisation.topic_coordinates
        displayed = (coordinates["topics"].tolist() if "topics" in coordinates.columns
                     else list(range(1, NUM_TOPICS + 1)))
        key = pd.DataFrame({
            "explorer_number": displayed,
            "topic": [f"T{t:02d}" for t in range(NUM_TOPICS)],
            "label": [TOPIC_DEFINITIONS[t][0] for t in range(NUM_TOPICS)],
            "tier": [TOPIC_DEFINITIONS[t][1] for t in range(NUM_TOPICS)],
            "reported_theme": [theme_of.get(t, TOPIC_DEFINITIONS[t][0]) for t in range(NUM_TOPICS)]})
        key.to_csv(OUTPUT_DIR / "pyldavis_topic_key.csv", index=False)
        print(f"  Topic key saved; the explorer numbers topics from {displayed[0]}.")
        return
    print("Neither map method worked, so no explorer was produced. Nothing else is affected.")


# =====================================================================================
# SECTION 10: NUMERICAL CHECKS BEHIND THE EXPLORER
# =====================================================================================
# Visual impressions from a 2D map are easy to over-read, so two checks put numbers behind
# them. (1) The Jensen-Shannon distance between topics' word distributions (the measure the
# map is based on): it says which topics USE SIMILAR VOCABULARY, not which are similar in
# meaning or viewpoint. (2) Word relevance at several lambda values, as in the slider:
#     relevance = lambda * log p(word|topic) + (1 - lambda) * log [ p(word|topic) / p(word) ]

def check_topic_distances(model):
    banner("SECTION 10: TOPIC DISTANCES AND WORD RELEVANCE")
    topics = model.get_topics()
    distances = np.zeros((NUM_TOPICS, NUM_TOPICS))
    for a, b in combinations(range(NUM_TOPICS), 2):
        distances[a, b] = distances[b, a] = jensenshannon(topics[a], topics[b], base=2)
    labels = [f"T{t:02d}" for t in range(NUM_TOPICS)]
    pd.DataFrame(distances, index=labels, columns=labels).to_csv(OUTPUT_DIR / "topic_distance_matrix.csv")

    print("Nearest neighbours by vocabulary (distance 0 = identical, 1 = no words in common):")
    for t in range(NUM_TOPICS):
        nearest = [n for n in np.argsort(distances[t]) if n != t][:3]
        print(f"  {topic_name(t):<40} -> " + "; ".join(f"T{n:02d} ({distances[t, n]:.2f})" for n in nearest))

    mean_distance = distances.sum(axis=1) / (NUM_TOPICS - 1)
    ranked = np.argsort(mean_distance)
    print("\nMean distance to all other topics:")
    print("  Lowest (most overlap) : " + "; ".join(f"T{t:02d} ({mean_distance[t]:.2f})" for t in ranked[:5]))
    print("  Highest (most distinct): " + "; ".join(f"T{t:02d} ({mean_distance[t]:.2f})" for t in ranked[::-1][:5]))

    median = np.median(distances[np.triu_indices(NUM_TOPICS, k=1)])
    print(f"\nPairs examined in the explorer (median distance between any two topics: {median:.2f}):")
    for a, b, description in PAIRS_TO_CHECK:
        rank_b = int((distances[a] < distances[a, b]).sum())   # 1 = the other topic is the nearest
        rank_a = int((distances[b] < distances[b, a]).sum())
        print(f"  {topic_name(a)} <-> {topic_name(b)} ({description}): distance {distances[a, b]:.2f} | "
              f"T{b:02d} is T{a:02d}'s neighbour number {rank_b}, T{a:02d} is T{b:02d}'s number {rank_a}")


def check_word_relevance(model, dictionary, bow_corpus):
    print("\nTop words by relevance at different lambda values (as in the explorer's slider):")
    counts = np.zeros(len(dictionary))
    for document in bow_corpus:
        for word_id, count in document:
            counts[word_id] += count
    p_word = counts / counts.sum()   # overall probability of each word in the corpus
    topics = model.get_topics()

    for topic_id in RELEVANCE_TOPICS:
        print(f"\n{topic_name(topic_id)}")
        previous, previous_lambda = None, None
        for lam in LAMBDA_VALUES:
            relevance = lam * np.log(topics[topic_id]) + (1 - lam) * np.log(topics[topic_id] / p_word)
            words = [dictionary[int(i)] for i in np.argsort(relevance)[::-1][:10]]
            note = "" if previous is None else f"  [{len(set(words) & set(previous))} of 10 shared with lambda {previous_lambda}]"
            print(f"   lambda {lam:.1f}: {', '.join(words)}{note}")
            previous, previous_lambda = words, lam


# =====================================================================================
# SECTION 11: MAIN
# =====================================================================================

def main():
    start = time.perf_counter()
    validate_configuration()   # fail early if the labels or groups have been edited incorrectly

    corpus = load_corpus()
    inspect_corpus(corpus)
    docs, dictionary, texts, bow_corpus = preprocess(corpus)
    sweep_runs = choose_k(texts, bow_corpus, dictionary)
    model, table, theta = fit_final_model(texts, bow_corpus, dictionary, sweep_runs)

    banner("SECTION 7: LABELS, THEMES AND THE TOPIC CHARTS")
    topics = build_topic_summary(table)
    themes, theme_theta = build_theme_table(theta)
    print_label_tables(topics, themes)
    plot_topic_words(model, topics)
    plot_prevalence(themes)

    banner("SECTION 8: THEMES AGAINST NEWSGROUPS")
    names = themes["name"].tolist()
    tiers = themes["tier"].astype(int).tolist()
    # Generic themes are those whose label says so, so the check follows any relabelling
    generic = {i for i, label in enumerate(themes["label"]) if "(generic)" in label}
    share, lift = compute_matrices(docs, theme_theta, names)
    print_newsgroup_tables(docs, theme_theta, share, lift, names, generic)
    plot_heatmap(lift, tiers)
    candidates = find_example_candidates(docs, theme_theta, names, tiers, generic)
    plot_example(docs, theme_theta, names, tiers, candidates)

    if RUN_PYLDAVIS:
        create_explorer(model, bow_corpus, dictionary)
    check_topic_distances(model)
    check_word_relevance(model, dictionary, bow_corpus)

    banner(f"COMPLETE in {(time.perf_counter() - start) / 60:.1f} minutes. Outputs are in '{OUTPUT_DIR}'.")


# The main guard is required on Windows whenever multiprocessing might be involved
if __name__ == "__main__":
    main()
