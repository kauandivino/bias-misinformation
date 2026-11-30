# Source/provenance bias, dataset bias and lack of generalization in fake news / misinformation detectors (English-language literature)

Verification legend used throughout:
- **[V-full]**: numbers read directly from the paper's full text in this session (PDF/HTML extracted).
- **[V-abs]**: verified from the abstract or landing page (ACL Anthology, arXiv, publisher, repository) in this session.
- **[PK]**: bibliographic details from prior knowledge, *not re-fetched in this session*. The DOI is given, but the report writer should treat these as "likely correct, unverified here".

Corrections to the assignment's candidate list (found during verification):
- "Hidden Biases in Unreliable News Detection Datasets" (EACL 2021) is by **Xiang Zhou, Heba Elfardy, Christos Christodoulopoulos, Thomas Butler, Mohit Bansal** (Amazon/UNC), *not* Zhou, Elejalde, Zafarani — [arXiv 2104.10130](https://arxiv.org/abs/2104.10130). (The Zhou & Zafarani pair wrote a separate fake-news survey, which is not this paper.)
- SheepDog is by **Jiaying Wu, Jiafeng Guo, Bryan Hooi** (KDD 2024), not only Wu & Hooi — [arXiv 2310.10830](https://arxiv.org/abs/2310.10830).
- I found no fake-news debiasing method called "CLIMB". The closest causal methods are listed under Q5.

---

## Q1. Which papers show performance collapse under source-/publisher-disjoint, temporal or cross-dataset evaluation?

### Takeaway
Many independent studies (2019–2026) find the same thing. Models scoring 85–99% under random splits drop by about 10–35 points (accuracy, F1 or AUC) once train and test share no publisher, time period, event or dataset. The largest drops are in models that rely on tokens and site identity: TF-IDF, word2vec, BERT/RoBERTa. Hand-crafted stylistic features and social or propagation features degrade less, though they still degrade.

### Cited Findings

**Publisher/site-disjoint splits**
- **Zhou, Elfardy, Christodoulopoulos, Butler & Bansal (2021).** "Hidden Biases in Unreliable News Detection Datasets." *Proc. EACL 2021* (main), ACL Anthology 2021.eacl-main.211; arXiv:2104.10130. [V-full] — [arXiv](https://arxiv.org/abs/2104.10130); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Datasets: NELA-GT-2018, with site-level labels taken from Media Bias/Fact Check (MBFC) and assigned to every article of a site; FakeNewsNet (603K items, article-level labels from PolitiFact/GossipCop); r/Fakeddit (1.06M Reddit posts, site-level labels). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Accuracy, random split vs. source-disjoint split on NELA (mean of 5 runs):
    - LR on title: 77.45 → 67.18 (±4.13).
    - RoBERTa on title: 85.22 → 70.40 (±4.28).
    - RoBERTa on title+article: **96.94 → 80.36 (±11.91)**.
    - The authors conclude that the models are "just memorizing the site identities" and "bypassing the real task". — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Random-label probe: the site→label mapping was randomly permuted, so labels no longer track reliability. RoBERTa title+article still reached **95.04%** accuracy (vs. 96.94% with gold labels); LR title 66.29 vs. 77.45. This shows the models learn site identity, not reliability. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Under source splits the standard deviation exceeds 10 points for RoBERTa title+article. Sites with fewer than 100 articles are predicted worse. Test sites that are more similar to same-label training sites get higher accuracy. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Training on NELA-GT-2018 and testing on each month of NELA-GT-2019 showed no clear correlation between accuracy and time gap. The authors still recommend date-disjoint splits and caution that the tested gap is only about 2 years. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
- **Bozarth & Budak (2020).** "Toward a Better Performance Evaluation Framework for Fake News Classification." *Proc. ICWSM 2020*, 14(1): 60–71. DOI [10.1609/icwsm.v14i1.7279](https://doi.org/10.1609/icwsm.v14i1.7279). [V-full] — [NSF PAR full text](https://par.nsf.gov/servlets/purl/10206971); [dblp](https://dblp.org/rec/conf/icwsm/BozarthB20.html)
  - The authors reviewed 23 fake news classifiers and re-ran several of them under three evaluation "archetypes":
    - **basic**: 5-fold 80/20 split.
    - **forecast**: train before a date *t*, test after it, for 10 random dates.
    - **bydomains**: train on 90% of domains, test on the unseen 10%, repeated 10 times.
  - On NELA-GT, the RDEL classifier's AUC is **0.97 under basic but 0.72 under bydomains**. BTC shows a similar pattern, and both do worse in forecast than in basic. — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
  - This drop happened even though site-name tokens such as "daily beast" and "nytimes" had been removed. The authors attribute it to residual house-style tokens; for example, the NYT custom of writing "Mr." before the President's name. — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
  - The NELA stylistic/psycholinguistic classifier was more stable: AUC 0.80 (basic), 0.73 (bydomains) and 0.82 (forecast) on Election-2016. The classifiers using social/relational signals (CSI, HOAX) also had more comparable AUCs across archetypes. — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
  - Dataset effect: BTC's average AUC under basic is 0.78 on Election-2016 but 0.96 on NELA-GT. The authors explain this by topical homogeneity: Election-2016 focuses on Trump and Clinton, so fake and mainstream content is more similar. — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
- **Horne, Nørregaard & Adalı (2019).** "Robust Fake News Detection Over Time and Attack." *ACM Transactions on Intelligent Systems and Technology (TIST)* 11(1), Article 7, 23 pp., Dec 2019. DOI [10.1145/3363818](https://doi.org/10.1145/3363818). [V-full] — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
  - Setup: NELA-GT-2018 (194 sources, 10 months of 2018), with *distant (source-level) labels* from NewsGuard and Open Sources. Classes are mainstream (M), unreliable (UR) and biased (B). — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
  - Unseen sources: ROC AUC for M vs UR is 0.94 on seen sources and **0.86 on not-seen sources**; for M vs B it is 0.87 seen and 0.81 not-seen. The authors call this drop "not drastic". — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
  - Over time, with all features, AUC falls from 0.94 to 0.87 (M vs UR) and from 0.87 to 0.83 (M vs B). Some feature groups drop by up to 20 AUC points over 10 months (M vs UR). — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
  - Caveat: this study uses hand-crafted content and style features, which are more robust than token models. It is the "more optimistic" data point in the literature.
- **Przybyła (2020).** "Capturing the Style of Fake News." *Proc. AAAI 2020*, 34(01): 490–497. DOI [10.1609/aaai.v34i01.5386](https://doi.org/10.1609/aaai.v34i01.5386). [V-abs] — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
  - Builds a corpus of 103,219 documents from 223 sources, labelled at source level by media experts. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
  - Shows that general-purpose text classifiers "despite seemingly good performance when evaluated simplistically, in fact overfit to sources of documents in training data". — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
  - Proposes evaluation on unseen sources and unseen topics. Its stylometric and neural models, focused on sensational/affective vocabulary, keep high accuracy in those settings. Exact numbers were not extracted in this session. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/5386)

**Cross-dataset / cross-domain evaluation**
- **Janicka, Pszona & Wawer (2019).** "Cross-Domain Failures of Fake News Detection." *Computación y Sistemas* 23(3): 1089–1097. DOI [10.13053/CyS-23-3-3281](https://doi.org/10.13053/CyS-23-3-3281). [V-abs] — [journal page](https://cys.cic.ipn.mx/ojs/index.php/CyS/article/view/3281); [Biblat](https://biblat.unam.mx/fr/revista/computacion-y-sistemas/articulo/cross-domain-failures-of-fake-news-detection)
  - Tested four English-language fake news corpora in-domain and cross-domain; cross-domain performance dropped by **about 20%**. — [Unpaywall/abstract](https://unpaywall.org/10.13053%2FCYS-23-3-3281)
  - The features that indicate fake news differ between domains, and the authors interpret high in-domain accuracy as overfitting. — [Biblat](https://biblat.unam.mx/fr/revista/computacion-y-sistemas/articulo/cross-domain-failures-of-fake-news-detection)
  - Follow-up: Pszona, Janicka, Wojdyga & Wawer, "Towards universal methods for fake news detection," *Natural Language Engineering* (2022). — [Cambridge](https://www.cambridge.org/core/journals/natural-language-engineering/article/abs/towards-universal-methods-for-fake-news-detection/FF94A4D35C06FE4AF774750DBED98F5B)
- **Hoy & Koulouri (2022).** "Exploring the Generalisability of Fake News Detection Models." *2022 IEEE International Conference on Big Data (Big Data)*, Osaka, pp. 5731–5740. [V-abs via the authors' Brunel thesis/repository; no arXiv version found] — [Brunel preprint](https://bura.brunel.ac.uk/bitstream/2438/25909/1/FullText.pdf); [Brunel thesis](https://bura.brunel.ac.uk/handle/2438/31048)
  - Per the authors' 2025 follow-up, the 2022 paper used four political news datasets and observed **roughly a 30% accuracy drop** across datasets. LIME analysis showed that token representations are more sensitive to topical bias than stylistic features. — [arXiv 2502.20299](https://arxiv.org/html/2502.20299v1)
- **Hoy & Koulouri (2025).** "An Exploration of Features to Improve the Generalisability of Fake News Detection Models." *Expert Systems with Applications* (2025); arXiv:2502.20299; DOI 10.1016/j.eswa.2025.126949 (as listed on arXiv). [V-full HTML] — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
  - Training data: NELA 2020-21 with publisher-level ("coarse") labels from 168 sources. External test: a Facebook URL dataset labelled at article level by a third-party fact-checker. — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
  - Token representations (BoW, TF-IDF, BERT): K-fold accuracy averages about 0.93, but cross-dataset accuracy drops by about 0.28 on average. The best models reach about 0.68–0.70. — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
  - Fine-tuned LLaMA-3.2-1B scores 1.00 in-distribution but **0.71** cross-dataset (recall 0.47). — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
  - Stylistic features: K-fold about 0.90, with a drop of about 24% cross-dataset; the best reach 0.73–0.75. The authors attribute the token-model failure to topical biases introduced by publisher-based labels. — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
  - The same paper summarizes other reports of generalization drops (secondary citations, not verified here): Alnabhan & Branco 2024 (about 99% holdout, roughly 30% drop across datasets); Gautam & Jerripothula 2020 (39% drop from political to celebrity news). — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
- **Pérez-Rosas, Kleinberg, Lefevre & Mihalcea (2018).** "Automatic Detection of Fake News." *Proc. COLING 2018*, pp. 3391–3401. ACL Anthology C18-1287. [V-abs] — [ACL Anthology](https://aclanthology.org/C18-1287/)
  - Introduces FakeNewsAMT and Celebrity datasets covering seven domains; detectors reach up to 76% accuracy. — [ACL Anthology](https://aclanthology.org/C18-1287/)
  - The paper's cross-domain experiments (training on one dataset or domain, testing on another) are widely cited as early evidence of degradation. I did not extract the exact numbers this session (see Gaps).
- **Silva, Luo, Karunasekera & Leckie (2021).** "Embracing Domain Differences in Fake News: Cross-domain Fake News Detection using Multi-modal Data." arXiv:2102.06314. [V-abs]
  - The arXiv page does not list a venue. I believe it was published at AAAI 2021 (vol. 35, no. 1), but that is unverified here.
  - Finds that news from different domains differs significantly in word usage and propagation patterns, and that performance "generally drops" on unseen or rarely seen domains. Proposes joint preservation of domain-specific and cross-domain knowledge, plus domain-coverage-maximizing selection of items for annotation. — [arXiv](https://arxiv.org/abs/2102.06314)

**Temporal / chronological and event splits (rumour detection)**
- **Mu, Bontcheva & Aletras (2023).** "It's about Time: Rethinking Evaluation on Rumor Detection Benchmarks using Chronological Splits." *Findings of ACL: EACL 2023*, pp. 736–743. DOI [10.18653/v1/2023.findings-eacl.55](https://doi.org/10.18653/v1/2023.findings-eacl.55); arXiv:2302.03147. [V-full] — [ACL Anthology](https://aclanthology.org/2023.findings-eacl.55/); [arXiv PDF](https://arxiv.org/pdf/2302.03147)
  - Macro-F1 under random 5-fold splits vs. chronological splits (Table 4):

    | Dataset | LR | BERT | BERT+ |
    |---|---|---|---|
    | Twitter15 | 85.0 → 56.4 (standard), 41.4 (stratified) | 87.9 → 52.9 / 52.8 | 90.4 → 57.4 / 55.2 |
    | Twitter16 | 89.3 → 48.7 (stratified) | 91.5 → 47.2 | 89.3 → 45.1 |
    | PHEME | 80.9 → 63.9 | 84.8 → 73.7 | 85.0 → 71.6 |
    | Weibo | 90.1 → 77.9 | 91.2 → 87.5 | 92.5 → 88.5 |

    — [arXiv PDF](https://arxiv.org/pdf/2302.03147)
  - Under leave-one-event-out on PHEME, macro-F1 is LR 63.2, BERT 70.7 and BERT+ 71.4. — [arXiv PDF](https://arxiv.org/pdf/2302.03147)
  - Random splits put near-duplicate posts in train and test. The authors' examples include identical "#ferguson" posts in PHEME. They attribute the gap to temporal concept drift and topical overlap. — [arXiv PDF](https://arxiv.org/pdf/2302.03147)
- **Pelrine, Danovitch & Rabbany (2021).** "The Surprising Performance of Simple Baselines for Misinformation Detection." arXiv:2104.06952. [V-abs]
  - The arXiv page lists only a preprint. I believe it was published in *Proc. The Web Conference (WWW) 2021*, but have not verified this.
  - Fine-tuned transformers match or beat more complex SOTA models. — [arXiv](https://arxiv.org/abs/2104.06952)
  - Leakage example: classifying Twitter16 tweets using **only the first three digits of the tweet ID**, which encode the posting date, achieves state-of-the-art results. — [arXiv](https://arxiv.org/abs/2104.06952)
- **Kochkina, Hossain, Logan, Arana-Catania, Procter, Zubiaga, Singh, He & Liakata (2023).** "Evaluating the generalisability of neural rumour verification models." *Information Processing & Management* 60(1): 103116. DOI [10.1016/j.ipm.2022.103116](https://doi.org/10.1016/j.ipm.2022.103116). [V-abs] — [WRAP](https://wrap.warwick.ac.uk/171888/)
  - Releases COVID-RV, a dataset matching the established benchmarks' format but differing in topic and time. — [WRAP](https://wrap.warwick.ac.uk/171888/)
  - Finds "a dramatic drop in performance when testing models on a different dataset from that used for training" for models that report above 90% accuracy in-dataset. Numbers were not extracted (see Gaps). — [WRAP](https://wrap.warwick.ac.uk/171888/)
- A related follow-up by Mu et al., "Examining the Limitations of Computational Rumor Detection Models Trained on Static Datasets" (LREC-COLING 2024; arXiv:2309.11576), was surfaced but not read. — [arXiv](https://arxiv.org/pdf/2309.11576)

**Audits of the ISOT/Kaggle "Fake and Real News" corpus**
- **Verma (2026).** "What Does 99% Accuracy Measure? A Reproducible Audit of Shortcut Learning in a Widely Used Fake News Corpus." arXiv:2609.25006 (submitted 26 Jul 2026). Single-author preprint, not peer-reviewed. [V-abs] — [arXiv](https://arxiv.org/abs/2609.25006)
  - Leakage channels:
    - The `subject` metadata field alone gives **F1 = 1.000**, because the classes have disjoint subjects.
    - A newswire source tag appears in **99.2%** of real articles.
    - 6,251 duplicates contaminate 19.4% of a naive test split.
  - Linear model under a topic-disjoint split: deployed F1 falls from **0.9905 to 0.8067**.
  - DistilBERT loses 12.9 average-precision points topic-disjoint (vs. 5.2 for the linear model), so higher-capacity models exploit the shortcut more.
  - Transfer to LIAR: ROC-AUC 0.54–0.57 for all models, none beating the majority baseline.
  - — [arXiv](https://arxiv.org/abs/2609.25006)

### Inferences
- The size of the drop depends on how much the signal can be decoded from the source. In Zhou et al., the RoBERTa title+article model (most capacity, most text) has the largest gap: 16.6 points on average, with ±11.9 variance across splits. Hand-crafted style features degrade least: Horne et al. report 8 AUC points, and the NELA classifier in Bozarth & Budak about 7.
- Random-split numbers on site-labelled corpora (NELA-GT, ISOT/Kaggle, Fakeddit) should be read as upper bounds that partly measure *publisher identification*. The random-label probe in Zhou et al., which keeps 95% accuracy with permuted labels, is the most direct evidence.
- Small social-media rumour benchmarks (Twitter15/16) appear to be the most inflated: random-split macro-F1 is about 85–92, and chronological macro-F1 about 45–57, close to chance for 2-class balanced data.

### Gaps
- Exact cross-domain numbers for Pérez-Rosas et al. (2018), Silva et al. (2021) and Kochkina et al. (2023) were not extracted; only the PDFs contain them.
- Rashkin et al. (2017) evaluated on held-out publishers in their satire/hoax/propaganda corpus, but the landing page did not confirm the split design or give numbers. — [ACL Anthology D17-1317](https://aclanthology.org/D17-1317/)
- The Hoy & Koulouri (2022) BigData numbers are known only through their 2025 follow-up (about 30% drop); the IEEE Xplore DOI was not retrieved.
- "Huang et al. temporal/entity biases" could not be matched to a specific paper. The candidate most likely meant is Hu, Sheng, Cao et al., "Learn over Past, Evolve for Future: Forecasting Temporal Trends for Fake News Detection" (ACL 2023 Industry Track) [PK, unverified].
- Raza & Ding, "Fake news detection based on news content and social contexts: a transformer-based approach," *Int. J. Data Science and Analytics* 13: 335–362 (2022), DOI 10.1007/s41060-021-00302-z [PK, unverified]. It addresses concept drift and early detection, but I did not verify any generalization numbers.

---

## Q2. Source-level labeling and why it creates provenance shortcuts (NELA-GT, FakeNewsCorpus, ISOT/Kaggle, LIAR, FakeNewsNet)

### Takeaway
Most large English corpora label each article with its publisher's reputation, known as "distant" or "weak" supervision (MBFC, NewsGuard, OpenSources). Some also collect the fake and real classes from different pipelines, for example fact-checker-debunked items vs. mainstream wire copy. Either way, publisher identity, house style, boilerplate, metadata fields and collection time become near-perfect predictors of the label. Article-level fact-checked datasets (LIAR, FakeNewsNet) avoid the publisher-label problem but bring speaker, topic, celebrity and sampling biases instead.

### Cited Findings
- **The mechanism.** Article-level labels exist only through a few fact-checking sites (PolitiFact, GossipCop) and are costly. Site-level labels (e.g., MBFC) are assigned to all articles of a site. These weak labels "are not always accurate." Example: a factual Daily Mail article on the Roy Moore lawsuit is labelled unreliable because MBFC rates the Daily Mail "Low" in factual reporting, even though it closely matches same-day BBC coverage. — [Zhou et al. 2021, ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
- **NELA-GT.** Horne et al. explicitly adopt distant labeling: "if an article comes from a source that is deemed unreliable, we label that article as unreliable". They argue this is cheap and allows timely retraining, which is the pro-weak-supervision position. — [Horne et al. 2019, NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
  - NELA-GT-2018: Nørregaard, Horne & Adalı, "NELA-GT-2018: A Large Multi-Labelled News Dataset for the Study of Misinformation in News Articles," *ICWSM 2019*, 13: 630–638, DOI [10.1609/icwsm.v13i01.3261](https://doi.org/10.1609/icwsm.v13i01.3261) [PK].
  - Later versions (NELA-GT-2019/2020/2021/2022, Gruppi, Horne & Adalı, arXiv) follow the same source-label design [PK].
- **Removing site names does not remove the source signal.** In Bozarth & Budak, AUC still fell from 0.97 to 0.72 on unseen domains after site-name tokens were removed. Residual house-style tokens carry the domain identity. — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
- **Site-label datasets let models learn arbitrary mappings.** Models reach 95% accuracy on NELA with *randomly permuted* site labels. — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
- **ISOT / Kaggle "Fake and Real News".**
  - The dataset: Ahmed, Traoré & Saad (2017), "Detection of Online Fake News Using N-Gram Analysis and Machine Learning Techniques," ISDDC 2017, LNCS 10618, Springer, DOI 10.1007/978-3-319-69155-8_9 [PK]. The real class was crawled from Reuters.com and the fake class from sites flagged by PolitiFact/Wikipedia [PK].
  - Verma (2026) measures the artifacts:
    - A newswire source tag appears in 99.2% of real articles. The abstract does not name the wire service; the Reuters dateline is the known folklore explanation, consistent with real articles being Reuters copy.
    - `subject` metadata alone gives F1 = 1.000.
    - There is a 19.4% duplicate contamination of test splits.
    - Even after removing the three leakage channels, F1 stays at 0.9814, meaning residual source and topic separability remain.
    - — [arXiv 2609.25006](https://arxiv.org/abs/2609.25006)
  - Hoy & Koulouri note that Kaggle-style datasets often overlap with each other, which may inflate reported performance. — [arXiv 2502.20299](https://arxiv.org/html/2502.20299v1)
- **LIAR.** Wang (2017), "'Liar, Liar Pants on Fire': A New Benchmark Dataset for Fake News Detection," *ACL 2017* (short), DOI [10.18653/v1/P17-2067](https://doi.org/10.18653/v1/P17-2067) [bibliography PK; numbers V-full].
  - Metadata includes speaker, job, party, state, context and a "credit history" of counts of a speaker's past ratings.
  - Original test accuracy (6-class):

    | Input | Test accuracy |
    |---|---|
    | Text-only CNN | 0.270 |
    | Text + speaker | 0.248 |
    | Text + history | 0.241 |
    | Text + all metadata | 0.274 |

    — [ar5iv 1705.00648](https://ar5iv.labs.arxiv.org/html/1705.00648)
  - Later work argues that because PolitiFact does not sample statements randomly, metadata such as credit history lets models "learn sampling bias that can aid classification in this dataset, but will not generalize well to the real world." Attributed via search snippet to Pelrine et al., "Towards Reliable Misinformation Mitigation: Generalization, Uncertainty, and GPT-4," arXiv:2305.14928 (EMNLP 2023) [moderately verified]. — [arXiv 2305.14928](https://arxiv.org/pdf/2305.14928)
  - LIAR is also coded inconsistently across papers, for example by merging validation and test, or by loader errors that leave 1,267 test items instead of 1,283. Source: a 2021 University of Malta study, "To trust a LIAR? Does machine learning really classify fine-grained fake news statements" [authors not verified]. — [UM OAR PDF](https://www.um.edu.mt/library/oar/bitstream/123456789/103177/1/To%20trust%20a%20LIAR%20does%20machine%20learning%20really%20classify%20fine%20grained%20fake%20news%20statements%202021.pdf)
- **FakeNewsNet (PolitiFact/GossipCop).** The dataset: Shu, Mahudeswaran, Wang, Lee & Liu, *Big Data* 8(3): 171–188 (2020), DOI 10.1089/big.2020.0062 [PK].
  - A title-only bag-of-words LR reaches about 78% accuracy vs. 81% for BERT on title+article. — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - The most salient "unreliable" features are celebrity names (e.g., "jenner", "pitt", "brad"), and the "reliable" features are stop or neutral words. This reflects GossipCop's celebrity-gossip composition and a clickbait-title vs. sober-title contrast. — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
- **r/Fakeddit.** Labels are subreddit/site-level. A text-only BoW LR (86.91%) slightly beats the reported BERT-based model (86.44%). — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - The dataset: Nakamura, Levy & Wang, "r/Fakeddit," *LREC 2020* [PK].
- **Weak supervision from the source.** Baly, Karadzhov, Alexandrov, Glass & Nakov (2018), "Predicting Factuality of Reporting and Bias of News Media Sources," *EMNLP 2018*, pp. 3528–3539, DOI [10.18653/v1/D18-1389](https://doi.org/10.18653/v1/D18-1389). [V-abs] — [ACL Anthology](https://aclanthology.org/D18-1389/)
  - Predicts outlet-level factuality and bias (with MBFC labels) from articles, Wikipedia, Twitter, URL structure and web traffic, explicitly framed as a prior for fact-checking. — [ACL Anthology](https://aclanthology.org/D18-1389/)
  - This is the principled version of what article classifiers on site-labelled data do implicitly. The MBFC dataset size (about 1,066 media) is [PK, unverified].
- **Dataset surveys.** Murayama (2021), "Dataset of Fake News Detection and Fact Verification: A Survey," arXiv:2111.03299. [V-abs] — [arXiv](https://arxiv.org/abs/2111.03299v1)
  - Catalogues 118 datasets across fake news detection, fact verification and other tasks, and discusses construction challenges. — [arXiv](https://arxiv.org/abs/2111.03299v1)
  - Note: the PDF's ACM reference block lists 2020 while arXiv dates it November 2021. — [search summary](https://ar5iv.labs.arxiv.org/html/2111.03299)
  - Also relevant: Torabi Asr & Taboada (2019), "Big Data and quality data for fake news and misinformation detection," *Big Data & Society* 6(1), DOI 10.1177/2053951719843310 [PK], which critiques label quality and topic imbalance in fake news datasets.

### Inferences
- There are two distinct provenance shortcuts that the report should name separately:
  - **(a) Label-by-source.** All of a publisher's articles share one label, so identifying the publisher identifies the label (NELA-GT, FakeNewsCorpus, Fakeddit).
  - **(b) Class-by-pipeline.** The two classes come from different collection pipelines, for example ISOT's Reuters real class vs. web-crawled fake class, or FakeNewsNet's fact-checker-sourced items. Any pipeline artifact then separates the classes: datelines, metadata fields, duplicate structure, topical domain, collection dates.
- Article-level fact-checked corpora are not shortcut-free. The selection of *which* claims get fact-checked creates speaker and topic priors (LIAR) and domain priors (GossipCop celebrities).
- FakeNewsCorpus (Szpakowski, GitHub, OpenSources-based labels) is a site-labelled corpus in the same family [PK]. I found no paper-level quantitative audit of it in this session.

### Gaps
- I did not find a peer-reviewed paper that quantifies the "Reuters" dateline artifact in ISOT by name. Verma (2026) quantifies a "newswire source tag" (99.2% of real articles) but is a non-peer-reviewed preprint.
- No direct quantitative evidence was found for test-label leakage via LIAR's credit-history counts. The literature found speaks of sampling bias and speaker memorization rather than strict leakage.
- No FakeNewsCorpus-specific audit was found.

---

## Q3. Types of shortcuts documented

### Takeaway
The documented shortcuts are:
- publisher identity and house style, including when the outlet name is scrubbed;
- metadata fields (subject, tweet ID/date);
- duplicates;
- clickbait and celebrity title tokens;
- named entities whose label prior shifts over time;
- topic, event and domain;
- stylistic markers that adversaries can mimic, such as exclamation marks, all-caps and sensational vocabulary;
- political-lean and site-size proxies that produce disparate error rates.

### Cited Findings
- **Publisher identity and house style.** Models memorize site identities. — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Residual site tokens such as the NYT's "Mr." usage keep the domain decodable after names are removed. — [Bozarth & Budak 2020](https://par.nsf.gov/servlets/purl/10206971)
  - Classifiers may "recognise a document's source by its name" and copy that source's labels. — [Przybyła 2020](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
- **Metadata fields.** ISOT's `subject` field gives F1 = 1.000. — [Verma 2026](https://arxiv.org/abs/2609.25006)
  - The first 3 digits of the tweet ID (which encode posting time) give SOTA on Twitter16. — [Pelrine et al. 2021](https://arxiv.org/abs/2104.06952)
- **Duplicates and near-duplicates across splits.** 19.4% of ISOT's naive test split is duplicated. — [Verma 2026](https://arxiv.org/abs/2609.25006)
  - Identical or near-identical posts appear in train and test of Twitter15/16, PHEME and Weibo under random splits. — [Mu et al. 2023](https://arxiv.org/pdf/2302.03147)
- **Title/clickbait and celebrity tokens.** In FakeNewsNet, celebrity names are the top "unreliable" features and a title-only BoW nearly matches BERT. — [Zhou et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.10130)
- **Entity bias.** In the ENDEF authors' data, 97% of 2010–2017 news mentioning "Donald Trump" is real, vs. 33% in 2018. Models trained on the past therefore learn "Trump → real" and fail on the future. — [Zhu et al. 2022](https://arxiv.org/abs/2204.09484)
- **Topic/event/domain bias.** Domains differ significantly in word usage and propagation patterns. — [Silva et al. 2021](https://arxiv.org/abs/2102.06314)
  - Topical overlap between random train and test sets inflates rumour detection scores. — [Mu et al. 2023](https://arxiv.org/pdf/2302.03147)
  - Under topic-disjoint splits, ISOT deployed F1 falls to 0.81. — [Verma 2026](https://arxiv.org/abs/2609.25006)
  - Event-specific features are the motivation of EANN (see Q5).
- **Temporal bias / concept drift.** Content-feature models decay slowly but steadily (AUC 0.94 → 0.87 over 10 months). — [Horne et al. 2019](https://par.nsf.gov/servlets/purl/10166364)
  - Chronological splits cut rumour macro-F1 by up to about 40 points. — [Mu et al. 2023](https://arxiv.org/pdf/2302.03147)
  - Classifiers perform worse on articles published after scandals; the mean false-positive-rate difference vs. baseline dates is 10.0%. — [Bozarth & Budak 2020](https://par.nsf.gov/servlets/purl/10206971)
- **Stylistic markers.** Exclamation marks and all-caps words rank highly as predictive features across datasets. — [Hoy & Koulouri 2025](https://arxiv.org/html/2502.20299v1)
  - The style-based stylometric model "focuses on sensational and affective vocabulary". — [Przybyła 2020](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
  - Style is attackable: LLM rewriting of fake news into trustworthy-outlet style reduces SOTA text detectors' F1 by **up to 38%**. — [Wu, Guo & Hooi 2024](https://arxiv.org/abs/2310.10830)
  - Earlier work questioning whether deception leaves a robust stylistic trace: Gröndahl & Asokan (2019), "Text Analysis in Adversarial Settings: Does Deception Leave a Stylistic Trace?", *ACM Computing Surveys* 52(3), Art. 45, DOI 10.1145/3310331 [PK].
- **Political-lean and site-size proxies (fairness side-effects of the source shortcut).** On unseen domains, all classifiers have significantly higher false-positive rates for conservative-leaning credible sites (NELA was the exception after p-value adjustment). All except HOAX have significantly higher FPR for small-traffic sites, i.e. "small but legitimate news sites" get flagged as fake. — [Bozarth & Budak 2020](https://par.nsf.gov/servlets/purl/10206971)
- **Label-collection bias (fake from fact-checkers vs. true from mainstream).** In ISOT the real class carries a newswire tag in 99.2% of cases. — [Verma 2026](https://arxiv.org/abs/2609.25006)
  - In LIAR, PolitiFact's non-random selection creates exploitable sampling bias. — [Pelrine et al. 2023](https://arxiv.org/pdf/2305.14928)
- **Platform bias.** Social and propagation features (CSI, HOAX) were more stable across evaluation archetypes than text features. — [Bozarth & Budak 2020](https://par.nsf.gov/servlets/purl/10206971)
  - Domain-specific propagation patterns differ across domains. — [Silva et al. 2021](https://arxiv.org/abs/2102.06314)

### Inferences
- Shortcuts sit on a continuum from "pure leakage" (metadata fields, IDs, duplicates) to "spurious but semantically meaningful correlates" (entities, topics, style). Removing leakage restores only a little honesty: on ISOT, F1 goes from 0.9935 to 0.9814. The deeper confound is source and topic separability.
- Fixing one shortcut can expose another. Style features generalize better across sources (Bozarth & Budak; Horne et al.; Hoy & Koulouri) but are exactly what adversaries can mimic (SheepDog). Robustness to publisher shift and robustness to adversarial style are in tension.

### Gaps
- Platform bias (e.g., Twitter vs. Weibo vs. Reddit) as a *confound* in mixed-platform corpora was not quantified in any source read this session.
- Length as a shortcut was not quantified in any source read this session.

---

## Q4. Evaluation protocols proposed

### Takeaway
Across the literature the recommended protocols are:
- source/publisher-disjoint splits;
- temporal (forecast/chronological) splits;
- event- or topic-disjoint splits (leave-one-event-out);
- cross-dataset or leave-one-dataset-out testing, preferably on article-level, fact-checked external sets;
- diagnostics such as BoW, title-only and metadata-only baselines, random-label probes, salient-feature inspection and duplicate checks.

### Cited Findings
- **Zhou et al. (2021)** checklist (Table 1): — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10130)
  - Collect from diverse sources, topics and time periods, with article-level labels where possible.
  - Run simple BoW baselines and inspect salient words as bias probes.
  - Release train/dev/test splits with non-overlapping sources and dates.
  - Report performance on low-resource sources.
  - Test on complementary datasets.
- **Bozarth & Budak (2020)** formalize three archetypes and argue for systematic benchmarking with fairness-aware error analysis by site ideology, size and age: — [NSF PAR](https://par.nsf.gov/servlets/purl/10206971)
  - *basic*: 5-fold;
  - *forecast*: 10 random cutoff dates;
  - *bydomains*: 90/10 domain-disjoint, ×10.
- **Mu et al. (2023)** propose standard and stratified chronological splits, and use leave-one-event-out on PHEME. They recommend rumour models "should always be evaluated using chronological splits". — [arXiv PDF](https://arxiv.org/pdf/2302.03147); [ACL Anthology](https://aclanthology.org/2023.findings-eacl.55/)
- **Horne et al. (2019)** evaluate:
  - month-by-month decay;
  - held-out sources;
  - simulated attacks by news producers (evasion, poison and blocking attacks), finding that online and incremental models can recover.
  - — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
- **Przybyła (2020)** evaluates on unseen topics and unseen sources. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/5386)
- **Kochkina et al. (2023)** use cross-dataset evaluation over three rumour benchmarks plus the new COVID-RV, which has a different topic and time. — [WRAP](https://wrap.warwick.ac.uk/171888/)
- **Pelrine et al. (2021)** provide a tool to detect leakage of the tweet-ID type and recommend checking datasets for confounders. — [arXiv](https://arxiv.org/abs/2104.06952)
- **Verma (2026)** proposes cheap diagnostics: metadata-only, small-sample and topic-disjoint baselines. — [arXiv](https://arxiv.org/abs/2609.25006)
- **Hoy & Koulouri (2025)** train on publisher-labelled NELA and test on an independently fact-checked, article-level Facebook URL set, i.e. a cross-label-granularity external validation. — [arXiv HTML](https://arxiv.org/html/2502.20299v1)

### Inferences
- A defensible minimal protocol combines a source-disjoint *and* time-disjoint split with at least one external, article-level test set, and always reports a metadata-only and a BoW/title-only baseline. Random-label (permuted source-label) probes are a strong, cheap check specific to site-labelled data.
- Variance across source-disjoint folds is large (±12 points for RoBERTa in Zhou et al.), so multiple random source partitions should be reported, as Bozarth & Budak do with 10 repetitions.

### Gaps
- I found no community-standard benchmark with *official* publisher-disjoint splits for English fake news. Zhou et al. release splits for NELA via their project page (github.io/unreliable_news), but adoption was not measured.

---

## Q5. Mitigation approaches specific to fake news

### Takeaway
Fake-news-specific debiasing methods fall into five families:
- **adversarial removal** of event or domain information (EANN);
- **multi-domain / mixture-of-experts** models (MDFEND, Silva et al.);
- **causal debiasing** that subtracts the direct effect of entities, or of psycholinguistic/image confounders (ENDEF, CCD, FNDCD);
- **style-agnostic training** with LLM-generated style variants (SheepDog);
- **confounder-aware feature selection or reweighting** (PSM, confidence-based reweighting).

Most were evaluated on in-house or Chinese (Weibo) data. Few were tested under the strict publisher-disjoint protocol of Q1.

### Cited Findings
- **Event-adversarial.** Wang, Ma, Jin, Yuan, Xun, Jha, Su & Gao (2018), "EANN: Event Adversarial Neural Networks for Multi-Modal Fake News Detection," *KDD 2018*, pp. 849–857, DOI [10.1145/3219819.3219903](https://doi.org/10.1145/3219819.3219903) [PK].
  - An event discriminator with gradient reversal removes event-specific features, so the representation transfers to new events. Evaluated on Twitter (MediaEval) and Weibo [PK].
- **Multi-domain.** Nan, Cao, Zhu, Wang & Li (2021), "MDFEND: Multi-domain Fake News Detection," *CIKM 2021*, pp. 3343–3347, DOI [10.1145/3459637.3482139](https://doi.org/10.1145/3459637.3482139); arXiv:2201.00987. [V-abs] — [arXiv](https://arxiv.org/abs/2201.00987v1); [GitHub](https://www.github.com/kennqiang/MDFEND-Weibo21)
  - Introduces Weibo21 (4,488 fake and 4,640 real items across 9 domains); a domain gate mixes expert representations. — [arXiv](https://arxiv.org/abs/2201.00987v1)
  - The dataset is Chinese, so it is relevant only as method.
- **Cross-domain multimodal.** Silva et al. (2021) jointly preserve domain-specific and cross-domain knowledge, and actively select unlabelled items to maximize domain coverage. — [arXiv](https://arxiv.org/abs/2102.06314)
- **Entity debiasing (causal).** Zhu, Sheng, Cao, Li, Wang & Zhuang (2022), "Generalizing to the Future: Mitigating Entity Bias in Fake News Detection," *SIGIR 2022*, DOI 10.1145/3477495.3531816; arXiv:2204.09484. [V-abs] — [arXiv](https://arxiv.org/abs/2204.09484)
  - ENDEF models the causal contributions of entities and content during training and removes the entities' direct effect at inference. — [arXiv](https://arxiv.org/abs/2204.09484)
  - Evaluated on English and Chinese data with future (temporal) test sets, plus an online test. The abstract gives no numeric gains. — [arXiv](https://arxiv.org/abs/2204.09484)
- **Causal intervention / counterfactual reasoning (multimodal).** Chen et al. (2023), "Causal Intervention and Counterfactual Reasoning for Multi-modal Fake News Detection" (CCD), *ACL 2023*, ACL Anthology 2023.acl-long.37. [V-abs via search summary] — [ACL Anthology](https://aclanthology.org/2023.acl-long.37)
  - Uses backdoor adjustment against a psycholinguistic confounder, and counterfactual reasoning to remove image-only bias. — [ACL Anthology](https://aclanthology.org/2023.acl-long.37)
  - Full author list not verified.
- **Causal debiasing for unseen domains.** Gong et al. (2025), "Unseen Fake News Detection Through Casual [sic] Debiasing" (FNDCD), arXiv:2503.04160. [V-search snippet only] — [arXiv](https://arxiv.org/abs/2503.04160v1)
  - Reweights by classification confidence and regularizes propagation structure to reduce domain-specific bias, tested on non-overlapping news domains. — [arXiv](https://arxiv.org/abs/2503.04160v1)
- **Deconfounded multimodal reasoning.** "Deconfounded Reasoning for Multimodal Fake News Detection via Causal Intervention" (CIMDD), arXiv:2504.09163. [search snippet only; authors not verified] — [arXiv](https://arxiv.org/html/2504.09163v1)
- **Style-agnostic training.** Wu, Guo & Hooi (2024), "Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks" (SheepDog), *KDD 2024*, DOI 10.1145/3637528.3671977; arXiv:2310.10830. [V-abs] — [arXiv](https://arxiv.org/abs/2310.10830)
  - LLM-generated reframings of each article in diverse styles, plus a style-agnostic training objective and LLM-derived content-focused veracity explanations. — [arXiv](https://arxiv.org/abs/2310.10830)
  - Motivated by an F1 drop of up to 38% under style attacks. SheepDog's exact gains were not extracted. — [arXiv](https://arxiv.org/abs/2310.10830)
  - This is LLM-era; cross-reference to the colleague covering LLM detectors.
- **Propensity score matching / confounder-aware feature selection.** Ni, Guo, Li & Jiang (2020), "Improving Generalizability of Fake News Detection Methods using Propensity Score Matching," arXiv:2002.00838 (preprint; no venue listed). [V-abs] — [arXiv](https://arxiv.org/abs/2002.00838)
  - Selects features via PSM to reduce confounding. Generalizes "significantly better" than frequency-based feature selection across LR, RF and SVM; no numbers given in the abstract. — [arXiv](https://arxiv.org/abs/2002.00838)
- **Robust feature choice.** Hoy & Koulouri (2025) show that a reduced set of 33 stylistic/social-monetisation features improves cross-dataset accuracy (0.75 → 0.76) while lowering K-fold accuracy (0.94 → 0.91). This is an explicit trade-off of in-distribution score for robustness. — [arXiv HTML](https://arxiv.org/html/2502.20299v1)
- **Online/continual learning with weak labels.** Horne et al. (2019) show online models trained on cheaply refreshed source-level labels can recover from attacks and drift. They argue source-level labels "require" timeliness more than article-level precision. — [NSF PAR](https://par.nsf.gov/servlets/purl/10166364)
- **Few-shot and topic-informed embeddings.** For rumours, Kochkina et al. test few-shot learning and updating embeddings with the vocabulary of an unseen rumour as generalization aids. — [WRAP](https://wrap.warwick.ac.uk/171888/)

### Inferences
- Most mitigation papers target *event, domain, entity or style* shift, not *publisher* shift as defined by Zhou et al. or Bozarth & Budak. I found no mitigation method in this session that reports results under a strict publisher-disjoint split of a site-labelled English corpus (e.g., NELA-GT). This is a notable gap the report can highlight.
- The causal methods (ENDEF, CCD) share one recipe: model the shortcut path (entity, image, psycholinguistic cue) explicitly and subtract its direct effect at inference. That recipe could in principle be applied to a "publisher" or "source-style" node.

### Gaps
- "CLIMB" (suggested in the brief) could not be found as a fake-news causal method; it may be a misremembered name.
- Quantitative gains for EANN, ENDEF, SheepDog and MDFEND were not extracted in this session.
- I found no study comparing these mitigations head-to-head under publisher-disjoint evaluation.
- Further related methods were not verified here: M3FEND (Zhu et al., TKDE 2022); "Zoom Out and Observe: News Environment Perception for Fake News Detection" (Sheng et al., ACL 2022); and domain-adaptive RL (Mosallanezhad et al., WWW 2022). All [PK].
