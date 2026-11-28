---

layout: default

title: Message Topic Identification (LDA Topic Modelling)

permalink: /topic-modelling/

---

# This project is in development

## Goals and objectives:

The business objective is to show how topic modelling can help a community team discover what its members actually discuss, without anyone defining the themes in advance, and, just as importantly, to show how far the themes a model finds can be trusted.

A community platform holds a large archive of member posts. Nobody has tagged them, and the team does not know in advance which themes matter. It has to decide what content to commission, where to focus moderation effort and which themes to track over time, so it needs a short, readable list of the themes in the archive, an idea of how much of the conversation each accounts for, and an honest account of which of them it can rely on. This project uses the 20 Newsgroups corpus, 18,846 Usenet posts from 1993–94, as a stand-in for that archive. The newsgroup each post was written in is held back during modelling and used only afterwards, as an independent check on whether the discovered themes mean anything.

The [Zero-Shot Classification](https://marcgrover-datascience.github.io/zero-shot-classification/) project takes the opposite starting point. There the categories (five book genres) were fixed in advance, and the skill demonstrated was evaluating pretrained transformer models against them, which reached 38.89% and 36.11% accuracy on a 200-book sample. Here no categories are given, nothing is pretrained, and the model is trained from scratch on a CPU-only laptop. It is also the first classical NLP project in the portfolio: Latent Dirichlet Allocation (LDA) predates transformer models by well over a decade, and is still widely used when the goal is to discover structure, not to assign known labels. The analysis asks four questions:

- **What themes does an unlabelled archive contain, and how much of the conversation does each account for?**
- **How many themes should there be?** There is no single correct answer, so the project shows how to choose a number and how to defend the choice.
- **Which of the discovered themes can be trusted?** A model started from a different random seed finds slightly different topics, and a theme that only one run finds is a weaker finding than one that every run finds. The newsgroup labels provide a second, independent check.
- **What does it mean for a document to be a mixture of themes?** The [K-Means Clustering](https://marcgrover-datascience.github.io/k-means-clustering/) project assigns every observation to exactly one cluster (91.90% agreement with the true wheat varieties at K = 3), and the [DBSCAN and Gaussian Mixture Models](https://marcgrover-datascience.github.io/dbscan-gaussian/) project added soft memberships and noise labels. LDA goes a step further by letting a single document draw on several themes at once.

A decision-maker would use the results in three ways: to draw up a shortlist of themes to track and plan content around; to size how much of the conversation each theme represents, including how much is general chatter that no content plan can address; and to see which themes are firm enough to act on and which need human review first.

Success criteria were set before any model was fitted, as the [Data Science Workflow](https://marcgrover-datascience.github.io/data-science-workflow/) page prescribes. Topic models have no accuracy to maximise, so the project is judged on two things: whether the discovered themes line up with the held-back newsgroups, and whether they reappear when the model is refitted from different random seeds. The three-tier reading of reproducibility used in the Results was developed after the first diagnostics, and is presented as a judgement.

The [Ethics in Applied Data Science](https://marcgrover-datascience.github.io/data-science-ethics/) page provides the wider context. Topic modelling summarises language, and it does not establish who holds which view. A topic label is a person's reading of a list of words, not a fact about the data, and a theme missing from the output is not a theme missing from the conversation. The project therefore documents the limits of the data (1990s Usenet represents no current community, and short posts give unreliable mixtures), keeps every step reproducible with fixed random seeds, and reports the weaker results alongside the stronger ones.

As with the rest of this portfolio, the aim is not business-grade performance. The value lies in the methodology: how to prepare text for LDA, how to choose and test a model when there is no right answer to score against, and how to describe the result honestly.

## Application:  

Latent Dirichlet Allocation is a probabilistic model of how documents are written. It assumes there is a fixed number of topics, K. Each **topic** is a probability distribution over the vocabulary, so a "space" topic gives high probability to words such as *orbit*, *launch* and *nasa*. Each **document** is a mixture of topics, so a post can be 40% about image files and 36% about computer hardware. The model imagines a document being written by choosing a mixture of topics and then, for each word, choosing a topic from that mixture and a word from that topic. Training works backwards: from the observed word counts it estimates the topics and mixtures most likely to have produced them, using Dirichlet distributions as priors that keep the mixtures sensible.

Three practical points shape how LDA is used:

- **The input is raw word counts.** LDA is a model of word counts, so TF-IDF weights, which are not counts, break its assumptions. Word order is ignored.
- **K must be chosen in advance.** There is no single correct value. Topic coherence (how often a topic's top words occur together in the same documents) helps to compare models, but it is not decisive, and reading the topics is part of the method.
- **Topics are unlabelled word lists.** Naming a topic is human interpretation.

The techniques can be seen as a ladder of assumptions about what a group is:

- **K-Means**: every observation belongs to exactly one cluster.
- **Gaussian Mixture Models**: membership is a probability, but each observation is still assumed to have come from a single component.
- **LDA**: each document is a blend of several topics, and each word within it is attributed to one of them.
- **Zero-shot classification**: the categories are named in advance and a pretrained model assigns text to them. The two approaches complement each other, since LDA can suggest a category scheme that a zero-shot model then applies.

Topic modelling is used across many sectors. Practical examples showing where it provides clear business value include:

🛍️ **Retail and Customer Experience**:

**Review and feedback analysis**: Retailers model thousands of product reviews or survey comments to find recurring themes such as delivery problems, sizing complaints or packaging concerns, and to track how each theme's share changes after a change of supplier or policy.

**Support ticket discovery**: Service teams find the themes in free-text tickets that the existing category list does not capture, which can then become new routing queues.

🏦 **Financial Services and Compliance**:

**Complaint narratives**: Firms model the free text of customer complaints to see which issues are growing, and to check that the categories used for regulatory reporting match what customers are actually writing about.

**Regulatory change monitoring**: Compliance teams summarise large volumes of regulatory publications into themes so that analysts can see which areas are attracting new guidance.

🏥 **Healthcare and Research**:

**Literature surveillance**: Research teams model abstracts to map the themes in a fast-growing field and spot emerging topics without reading every paper.

**Patient feedback**: Providers model free-text feedback to find service themes that scores alone do not reveal, with the themes reviewed by staff before any action is taken.

⚖️ **Legal and Public Sector**:

**Document review**: Legal teams use topic models to organise large document collections during disclosure, helping reviewers find clusters of related material faster.

**Consultation responses**: Public bodies summarise thousands of free-text responses to a consultation into themes, with the weighting of each theme made explicit and open to challenge.


## Methodology:  

### 1. Dataset

The **20 Newsgroups** corpus, originally collected by Ken Lang and bundled with scikit-learn ([scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)): 18,846 Usenet posts from 1993–94 across 20 newsgroups (628 to 999 posts each), covering computing, sport, science, religion and politics. The train and test splits are combined, since LDA is unsupervised and the full corpus gives the model the most text to learn from. Headers, footers and quoted replies are removed, because they contain email addresses, server names and quoted text, and left in they would make the model group posts by author or routing instead of by what they discuss.

Known issues shape the analysis. Posts are short (median 83 words, and 31.3% have fewer than 50), 535 contain no letters at all, and 57 are exact duplicates. The text is conversational and often opinionated, much of it is informal, and the newsgroups overlap (several cover computing, and several religion or politics). The newsgroup labels are used only in the final check.

### 2. Preprocessing and vocabulary

Each post is lowercased, reduced to letters only (3 to 15 per word), stripped of stop words and lemmatised. The vocabulary is then filtered, and the result is converted to raw word counts. Documents are removed at three points: exact duplicates, long documents with very few stop words (tables, code listings and encoded files, which would carry disproportionate weight because every word counts towards the topic estimates), and documents left with fewer than 10 content words after cleaning. The vocabulary keeps words that appear in at least 20 documents and in no more than half of them.

### 3. Choosing the number of topics

K = 5, 10, 15, 20, 25 and 30 were each fitted with three random seeds and compared on three kinds of evidence: **c_v coherence**, **stability** (how similar the topics found by different seeds are, measured by matching topics between runs using the cosine similarity of their word distributions), and **reading the topics**. Perplexity is not used because it correlates poorly with how interpretable topics are to people.

### 4. The final model, reproducibility and labelling

The final model uses the chosen K with more training passes. Two further models with different seeds then test it: for every topic, the most similar topic in each of the other models is found, and a topic is called *reproduced* if that similarity is at least 0.70 in both. Reading what the other seeds found in place of each weaker topic separates a real theme drawn differently from a topic that appears to be an artefact of one run, giving three tiers. Each topic is then given a short plain-English label, and two topics that proved to cover the same theme are reported together (see Key decisions).

### 5. Checking against the newsgroups

Every post's mix of themes is averaged within each newsgroup, and each theme's share in a newsgroup is divided by its share in the whole corpus. This ratio, called *lift*, shows how much more common a theme is in a newsgroup than overall. An interactive pyLDAvis explorer and a table of distances between topics provide a further view of how the topics relate.

### 6. Key methodological decisions

- **Counts, not TF-IDF.** LDA models word counts, so common words are handled by stop-word removal and the vocabulary filter instead.
- **Preprocessing was refined iteratively.** The most frequent words after the first run were generic verbs and fragments of email addresses, so the stop-word list was extended in steps, and each addition was justified by the previous output. A lemmatisation artefact was found and fixed: "bit" had become "bite" and "ground" had become "grind". This is the iteration the [Data Science Workflow](https://marcgrover-datascience.github.io/data-science-workflow/) page describes.
- **The length filter applies after cleaning.** Stop-word removal shrinks documents, so a 20-word post may have only 8 content words left.
- **K was chosen by interpretability, not by score.** The reasoning is given in the Results, because coherence could not separate the candidates.
- **Mixtures are averaged, not assigned.** A hard "which theme wins" assignment would be dominated by general chatter, so the newsgroup comparison uses average shares.
- **Two sport topics are reported as one theme.** The grouping was made after seeing the newsgroup comparison, so it is a post-hoc presentation choice, and the model itself is unchanged.
- **Everything is reproducible.** All random processes use fixed seeds, the library versions are recorded in the script, and the full analysis runs on a CPU-only laptop in about 14 minutes (about 30 minutes when the machine is under load), giving identical results on every run.

## Results:

*The corpus is 1990s Usenet text, so the posts, and some of the topic words shown below, include strong language and contested subjects. Both are reported as the data presents them.*

**The Corpus and Preprocessing**

Posts are short and strongly right-skewed: the median is 83 words and the mean 194.4, with a 99th percentile of 1,780 words and a maximum of 38,598. On a log scale the distribution is roughly symmetric.

![01_document_length_distribution](https://marcgrover-datascience.github.io/topic-modelling/01_document_length_distribution.png)

*Figure 1: Document length, on a linear scale (left, clipped at the 99th percentile) and a log scale (right)*

| Step                                                    | Documents remaining |
| ------------------------------------------------------- | ------------------- |
| Posts loaded                                            | 18,846              |
| After removing 57 exact duplicates                      | 18,789              |
| After removing 42 long non-prose documents              | 18,747              |
| After removing 2,445 documents under 10 cleaned tokens  | **16,302** (86.5%)  |

## Conclusions:

Conclusions from the project findings and results.

## Next steps:  

Next steps based on current results and conclusions from above and suggested follow-up actions, analysis etc.

## Python code:
You can view the full Python script used for the analysis here: 
[View the Python Script](/topic_modelling_lda.py)
