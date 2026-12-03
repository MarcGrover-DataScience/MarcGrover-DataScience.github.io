---

layout: default

title: Discovering Themes in Unlabelled Text (LDA Topic Modelling)

permalink: /topic-modelling/

---

## Goals and objectives:

The business objective is to show how topic modelling can help a community team discover what its members actually discuss, without anyone defining the themes in advance, and, just as importantly, to show how far the themes a model finds can be trusted.

A community platform holds a large archive of member posts. Nobody has tagged them, and the team does not know in advance which themes matter. Its decisions about what content to commission, where to focus moderation effort and which themes to track over time would benefit from an exploratory map of the archive: a short, readable list of the themes it contains, an approximate idea of how much of the conversation each accounts for, and an honest account of which of them are firm enough to rely on. This project uses the 20 Newsgroups corpus, 18,846 Usenet posts from 1993–94, as a stand-in for that archive. The newsgroup each post was written in is held back during modelling and used only afterwards, as an independent check on whether the discovered themes align with known structure in the corpus.

**Key findings:** The final model found 25 topics, but when it was refitted from two further random seeds, only **13 of the 25 were reproduced** reliably. Those 13 account for 68.8% of the average document, although 23.6 points of that is general discussion rather than a subject. The model never saw the newsgroup labels, yet every newsgroup aligns with at least one discovered theme at 4.2 times its corpus-wide share or more. A single model run would have presented all 25 topics with equal apparent authority. Testing reproducibility is what shows which themes can be relied on.

The [Zero-Shot Classification](https://marcgrover-datascience.github.io/zero-shot-classification/) project takes the opposite starting point. There the categories (five book genres) were fixed in advance, and the skill demonstrated was evaluating pretrained transformer models against them, which reached 38.89% and 36.11% accuracy on a 200-book sample. Here no categories are given, nothing is pretrained, and the model is trained from scratch on a CPU-only laptop. It is also the first classical NLP project in the portfolio: Latent Dirichlet Allocation (LDA) predates transformer models by well over a decade, and is still widely used when the goal is to discover structure, not to assign known labels. The analysis asks four questions:

- **What themes does an unlabelled archive contain, and how much of the conversation does each account for?**
- **How many themes should there be?** There is no single correct answer, so the project shows how to choose a number and how to defend the choice.
- **Which of the discovered themes can be trusted?** A model started from a different random seed finds slightly different topics, and a theme that only one run finds is a weaker finding than one that every run finds. The newsgroup labels provide a second, independent check.
- **What does it mean for a document to be a mixture of themes?** The [K-Means Clustering](https://marcgrover-datascience.github.io/k-means-clustering/) project assigns every observation to exactly one cluster (91.90% agreement with the true wheat varieties at K = 3), and the [DBSCAN and Gaussian Mixture Models](https://marcgrover-datascience.github.io/dbscan-gaussian/) project added soft memberships and noise labels. LDA goes a step further by letting a single document draw on several themes at once.

A decision-maker would use the results as exploratory decision support, not as an automated measure:

* to draw up a shortlist of themes to track, plan content around and review further  
* to gauge approximately how much of the conversation each theme represents, including how much is general chatter that no content plan can address  
* to see which themes are firm enough to act on and which need human review first  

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

Each post is lowercased, reduced to letters only (3 to 15 per word), stripped of stop words and lemmatised. The vocabulary is then filtered, and the result is converted to raw word counts. Documents are removed at three points: 
* exact duplicates  
* long documents with very few stop words (tables, code listings and encoded files, which would carry disproportionate weight because every word counts towards the topic estimates)  
* documents left with fewer than 10 content words after cleaning  

The vocabulary keeps words that appear in at least 20 documents and in no more than half of them.

### 3. Choosing the number of topics

**Why seeds and passes matter.** LDA cannot calculate the best set of topics directly. It starts from a random initial guess and refines it repeatedly, and each refinement sweep through the documents is a *pass*. The random starting point is set by a *seed*: the same seed always produces the same model, but a different seed starts the search elsewhere and can settle on a different, roughly equally good solution. For example, one run might merge two related subjects that another keeps separate. More passes refine the solution a run is already heading towards, but rarely move it to a different one. Fitting several seeds therefore shows which topics are robust features of the data and which depend on where the search began.

K = 5, 10, 15, 20, 25 and 30 were each fitted with three random seeds and compared on three kinds of evidence, each answering a different question:

- **c_v coherence: do a topic's top words belong together?** Coherence measures whether a topic's most probable words tend to appear in the same passages of text across the corpus. A topic led by *nasa, orbit, launch, spacecraft* scores well, because posts that use one of these words often use the others. A topic led by *nasa, recipe, insurance, church* would score poorly, because those words rarely appear together. A high score suggests a topic that a person can interpret, but it does not show that the topic is useful, correctly labelled or stable.
- **Stability: does the topic come back?** Each topic is a probability distribution over the vocabulary, so two topics can be compared using the cosine similarity of those distributions (1 means identical, 0 means no words in common). A topic led by *space, nasa, orbit, launch* found by one seed would score highly against a topic led by *nasa, orbit, shuttle, launch* from another seed, and low against one led by *government, law, gun, state*. Stability for a value of K is the average similarity between each topic and its closest match in the other seeds' models.
- **Reading the topics: is the level of detail useful?** Two models can both be coherent and stable while dividing the archive at different levels of detail, so the word lists themselves are inspected.

Perplexity is not used because it correlates poorly with how interpretable topics are to people.

### 4. The final model, reproducibility and labelling

The final model uses the chosen K with more training passes. Two further models with different seeds then test it: for every topic, the most similar topic in each of the other models is found, and a topic is called *reproduced* if that similarity is at least 0.70 in both. There is no standard threshold at which two topics count as the same, so 0.70 is a practical choice for this project, checked by reading the matched word lists. Reading what the other seeds found in place of each weaker topic separates a real theme drawn differently from a topic that appears to be an artefact of one run, giving three tiers. Only the first tier is set by the numerical rule; the other two are judgements. Each topic is then given a short plain-English label, and two topics that proved to cover the same theme are reported together (see Key decisions).

### 5. Checking against the newsgroups

Every post's mix of themes is averaged within each newsgroup, and each theme's share in a newsgroup is divided by its share in the whole corpus. This ratio, called *lift*, shows how much more common a theme is in a newsgroup than overall. The newsgroups are supporting evidence, not ground truth: a newsgroup records where a post was published, whereas a topic describes a recurring pattern of vocabulary. Strong lift supports the interpretation of a topic, but cannot show that its boundaries or label are the only correct ones. An interactive pyLDAvis explorer and a table of distances between topics provide a further view of how the topics relate.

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

The vocabulary falls from 63,386 distinct words to 6,020 after filtering, giving 1,259,663 tokens. The median document has just 36 content words after cleaning, which matters later, because short documents give unreliable topic mixtures. Retention is similar across newsgroups, from 80.2% (rec.motorcycles) to 92.3% (soc.religion.christian), so no newsgroup was disproportionately lost.

**Choosing the Number of Topics**

| K  | Mean c_v coherence (3 seeds) | Range across seeds | Topic stability |
| -- | ---------------------------- | ------------------ | --------------- |
| 5  | 0.557                        | 0.548 to 0.574     | 0.884           |
| 10 | 0.638                        | 0.613 to 0.670     | 0.777           |
| 15 | 0.640                        | 0.619 to 0.671     | 0.671           |
| 20 | 0.632                        | 0.621 to 0.639     | 0.601           |
| 25 | **0.655**                    | 0.636 to 0.672     | 0.629           |
| 30 | 0.646                        | 0.638 to 0.654     | 0.593           |

![02_coherence_by_k](https://marcgrover-datascience.github.io/topic-modelling/02_coherence_by_k.png)

*Figure 2: Mean coherence by number of topics, by seed (left), and the coherence of each individual topic for the first seed (right)*

Coherence rises from 0.557 at K = 5 to 0.638 at K = 10 and then stays within 0.632 to 0.655, a range of 0.023, which is no larger than the 0.016 to 0.057 spread between seeds at a single K. **Coherence therefore cannot separate K = 10 to 30**, and a single seed would have misled: seeds 42 and 43 rank K = 25 highest, but seed 44 ranks K = 15 (0.671) and K = 10 (0.670) above K = 25 (0.636). Stability falls as K rises, from 0.884 at K = 5 to about 0.6 from K = 20.

K = 25 was chosen by reading the topics. At K = 15 (seed 42) one topic combined Armenian–Turkish history with guns and FBI vocabulary, and another combined for-sale posts with email and cars. At K = 25 these separate, along with devotional religion and atheism-and-argument. The cost is lower stability and more weak topics, which the next section measures topic by topic.

**The Final Model and Its Reproducibility**

The final K = 25 model was fitted with 20 passes on three seeds (mean coherence 0.663, 0.678 and 0.647, against 0.658, 0.672 and 0.636 at 10 passes). More passes raised coherence for every seed, but by less than the differences between seeds, so where the search starts matters more than how long it runs. For each topic in the first model, the most similar topic in each of the other two was found. **13 of the 25 topics were reproduced** (similarity of at least 0.70 in both), the quartiles of the reproducibility scores were 0.50, 0.73 and 0.83, and coherence and reproducibility were correlated at 0.68. Reading what the other seeds found in place of each of the 12 weaker topics gave three tiers. **Only Tier 1 is determined by the numerical rule; the line between Tiers 2 and 3 is a judgement made by reading the word lists.** Reporting the two sport topics (see below) as one theme gives 24 themes:

| Tier                                  | Topics | Themes | Share of the average document | Largest component in | What it means                                                                                                  |
| ------------------------------------- | ------ | ------ | ----------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------- |
| Tier 1: reproduced (rule)             | 13     | 13     | 68.8%                         | 12,959 documents     | Found by every seed (for example space 0.90, image files 0.92, Armenian–Turkish history 0.91)                   |
| Tier 2: real theme, boundaries vary (judgement) | 7      | 6      | 19.5%                         | 2,424 documents      | The other seeds find the same subject, but merged with another theme or blended with generic words              |
| Tier 3: not reproduced (judgement)    | 5      | 5      | 11.7%                         | 919 documents        | The other seeds' closest topics are unrelated or diffuse, so the topic looks like an artefact of one run       |

Much of the weakness is concentrated rather than spread. One seed, for example, merged four of the primary topics (markets, engineering, for-sale and cars) into a single mixed topic, so much of the weak reproducibility comes from one seed drawing a different split, not from four independent failures.

![03_topic_word_bars](https://marcgrover-datascience.github.io/topic-modelling/03_topic_word_bars.png)

*Figure 3: The ten most probable words of each of the 25 topics, coloured by tier, with reproducibility and coherence in each title*

![04_topic_prevalence](https://marcgrover-datascience.github.io/topic-modelling/04_topic_prevalence.png)

*Figure 4: The share of the average document taken by each theme (left), and the number of documents in which it is the largest component (right)*

Two findings stand out.

- **The largest theme is not a subject.** General discussion (people, time, seem, something, point, might) takes 23.6% of the average document and is the largest component in 5,116 of the 16,302 documents (31.4%). Even when words are re-ranked to favour distinctive ones, its most relevant words remain conversational hedges (*seem, something, might, sure, anything, wrong, actually*). Together with the second generic theme, personal narrative (4.7%), about 28% of the average document is conversation that no content plan could address.
- **Documents really are mixtures.** The median document's largest topic has a probability of only 0.39, and in 78.8% of documents no topic reaches 50%. Short documents and learned priors flatten the mixtures, so this should be read as an indication, not a measurement.

![06_example_document_topic_mixture](https://marcgrover-datascience.github.io/topic-modelling/06_example_document_topic_mixture.png)

*Figure 5: One post, shared between image files (40%) and computer hardware (36%), with some general discussion (17%)*

**Checking the Themes Against the Newsgroups**

![05_topic_vs_newsgroup_heatmap](https://marcgrover-datascience.github.io/topic-modelling/05_topic_vs_newsgroup_heatmap.png)

*Figure 6: Lift (a theme's share in a newsgroup divided by its share in the whole corpus) for each newsgroup and theme*

The model never saw the newsgroup labels, yet **every newsgroup has at least one theme with a lift of 4.2 or more**:

| Newsgroup              | Strongest theme                     | Lift  | Share of the newsgroup's posts |
| ---------------------- | ----------------------------------- | ----- | ------------------------------ |
| sci.crypt              | Encryption and privacy              | 12.3x | 28%                            |
| talk.politics.mideast  | Armenian–Turkish history            | 11.6x | 12%                            |
| sci.space              | Space and NASA                      | 9.9x  | 22%                            |
| soc.religion.christian | Christianity and the church         | 9.1x  | 29%                            |
| sci.med                | Medicine and drugs                  | 7.9x  | 17%                            |
| comp.graphics          | Image files and graphics            | 7.6x  | 25%                            |
| misc.forsale           | Items for sale                      | 6.6x  | 25%                            |
| rec.sport.hockey       | Sport (hockey, baseball, general)   | 5.4x  | 46%                            |
| comp.sys.mac.hardware  | Computer hardware                   | 4.7x  | 30%                            |
| talk.politics.misc     | US government and politics          | 4.2x  | 12%                            |

Over half of the weight of the encryption (65.7%), Armenian–Turkish history (60.0%), space (52.8%) and Christianity (51.3%) topics comes from a single newsgroup. Three themes are tied to no newsgroup at all (general discussion 6.1%, email and mailing lists 10.8%, personal narrative 9.3%, close to the 5% an even spread would give), which is what a register of writing, as opposed to a subject, looks like.

- **The soft view recovers what the hard view loses.** Assigning each post to its largest theme makes general discussion the most common label in **8 of the 20 newsgroups** (alt.atheism 59% of posts, talk.politics.misc 52%, talk.politics.guns 50%, talk.religion.misc 50% and sci.med 47%, for example), even though sci.med's average-share view gives medicine a lift of 7.9.
- **Related newsgroups share themes.** The Mac and PC hardware newsgroups both load on computer hardware (4.7x and 5.6x), Windows and X on the same software theme (4.8x and 6.5x), and cars and motorcycles on one theme (6.6x and 5.3x), so the model recovers fewer distinct thematic areas than there are newsgroups.
- **Tier 3 is not the same as meaningless.** The engineering and systems topic did not reproduce across seeds, but it is tied to sci.electronics at 4.9x. Reproducibility and external alignment measure different things.

**Grouping the Sport Topics**

Two topics (ice hockey and NHL; baseball and sport talk) were reported together as one theme. The baseball newsgroup loads on both (5.1x and 4.8x), and the hockey topic loads on hockey at 9.8x and baseball at 5.1x, because its vocabulary includes general sport words (game, team, play, player, win, season). After grouping, the combined theme is the largest component of 76% of hockey posts and 69% of baseball posts, where before the baseball newsgroup was dominated by general discussion (37%). The grouping was decided after seeing this comparison, so it is a post-hoc presentation choice. The model's relevance ranking suggests it discards a real distinction, with NHL cities (*detroit, vancouver*) distinctive to one topic and pitching terms (*pitch, bat, catcher*) to the other, which this project simply does not need.

**The Interactive Explorer and the Distances Between Topics**

An interactive pyLDAvis explorer of the 25 topics is available here: [07_pyLDAvis_topics.html](https://marcgrover-datascience.github.io/topic-modelling/07_pyLDAvis_topics.html) (an internet connection is needed to display it). pyLDAvis's default map projection failed on the current numpy version with a numerical error, so metric multidimensional scaling was used instead. A map is a two-dimensional projection, so the distances between topics were also calculated directly (Jensen–Shannon distance, where the median pair is 0.92):

- The closest pair is Windows and software with image files (0.74), which overlap on the map.
- The two religion topics, Christianity and atheism, are mutual second-nearest neighbours (0.83), closer than the map suggests.
- The two sport topics are 0.91 apart. The baseball topic is nearer the generic topics (0.79 and 0.81) than to hockey, since its most frequent words (year, last, time, back, day) are generic.
- Programming fragments and computer hardware appear close on the map but are 0.92 apart (the median), although both are near the software and image-file topics. The map is a guide to the structure, and the numbers are the check.


## Conclusions:

For the community team, the model turns an unlabelled archive into a shortlist of 24 themes with an honest indication of how far each can be trusted.

- **A firm base to plan from.** 13 themes, accounting for 68.8% of the average document, were found by every random seed and line up strongly with the newsgroups. But 23.6 points of that figure is general discussion, so the subject themes that can be planned around account for about 45% of what members write. They include sport, computer hardware, software, image files, space, religion, encryption and the Middle East.
- **A middle group to use with care.** Six Tier 2 themes (19.5%) are real subjects that the model draws with different boundaries from run to run, such as cars, items for sale and medicine. They are good candidates for human review before any decision rests on them.
- **A group not to act on.** Five Tier 3 themes (11.7%) did not reproduce, and are better read as the model's residue than as findings.
- **Roughly a third of the conversation is not a subject.** General discussion is the largest component in 31.4% of posts, and about 28% of the average document is generic conversation. A content plan built on topic shares needs to treat that share as chat, not as demand for a subject.

The project also demonstrates what the technique can and cannot do. LDA discovered structure without being told what to look for, and its mixed-membership view kept general chatter from swamping the subject themes, as it does under a hard one-theme-per-post assignment. But no score could choose the number of topics, and a single fit would have overstated how many themes are firm. Testing reproducibility, and reading what the other seeds found, is the part of the method that makes the result honest.

The overlap between related newsgroups echoes the [Zero-Shot Classification](https://marcgrover-datascience.github.io/zero-shot-classification/) project, where 93% of the Science Fiction books were also tagged Fantasy: in both projects, a category scheme fixed in advance did not match how the content is actually distributed. Discovered themes, once reviewed by people, could define the categories that a zero-shot model then applies at scale.

**Limitations and ethical considerations.** In line with the [Ethics in Applied Data Science](https://marcgrover-datascience.github.io/data-science-ethics/) page:

- **The data is narrow.** It is a single corpus of 1993–94 Usenet posts, which represents no current community. The topics describe this archive and say nothing general about how people discuss these subjects.
- **Short documents limit the results.** The median post has 36 content words after cleaning, which flattens the mixtures and probably contributes to the weaker topics.
- **Several results are judgements.** The number of topics, the tiers, the labels and the grouping of the sport topics are all interpretation. The grouping was decided after seeing the newsgroup comparison.
- **The checks are partial.** The newsgroup labels are coarse and overlapping, so alignment with them supports the topics without proving them, only three seeds were used, and no human evaluation of topic quality was carried out.
- **Prevalence is not opinion.** A topic's share says what is written about, not who holds which view, and the technique should summarise a body of text, not characterise individual people.

## Next steps:

The script reproduces the analysis, but a real deployment would need much more. Realistic extensions include:

- **More robust topics.** Fit many more seeds and combine the results into consensus topics, so that the reproducibility test becomes part of the model and not only a check on it. Comparing with Non-negative Matrix Factorisation on TF-IDF weights, a classical alternative, would show how much of the structure is specific to LDA.
- **Better handling of short text.** Combine short posts by thread or author before modelling, and test whether common phrases (bigrams) improve the topics. Both are cheap to try and speak directly to the main limitation.
- **Human evaluation.** Ask reviewers to label topics independently and to spot an intruder word in each, which measures whether the labels and coherence scores agree with human judgement.
- **Monitoring themes over time.** A real archive has timestamps. Fitting the model to successive periods, and monitoring how theme shares change, would turn the shortlist into a tracking tool, using the drift-monitoring ideas from the [MLOps](https://marcgrover-datascience.github.io/mlops/) project. The corpus used here has no usable dates once its headers are removed, so this cannot be demonstrated on it.
- **A modern comparison.** Embedding posts with a pretrained transformer and clustering the embeddings would give a contrast with the classical approach on the same data, at a higher computational cost, which on a CPU-only laptop would need a smaller sample.
- **Governance in production.** A live system would need data-protection review, rules on retention, human review of themes before they drive any decision, and checks that quieter communities are not drowned out by the dominant themes. None of that can be reproduced in a portfolio script.


## Python code:
You can view the full Python script used for the analysis here: 
[View the Python Script](/topic_modelling_lda.py)
