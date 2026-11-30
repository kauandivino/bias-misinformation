# Conceptual foundations: shortcut learning, dataset artifacts and spurious correlations (framing for provenance/source bias in fake news detectors)

Verification convention used in these notes:
- **[V]**: bibliographic details and/or numbers checked in this session against the primary page (arXiv, ACL Anthology, JMLR, PMLR, publisher, or the paper's PDF).
- **[R]**: recalled from prior knowledge and consistent with search snippets, but the specific detail (page range, DOI suffix, number) was **not** opened in this session. Check before citing in the thesis.
- "Preprint" is stated explicitly when no peer-reviewed venue was found.

---

## 1. Definitions: shortcut learning, Clever Hans predictors, spurious correlations, dataset bias, underspecification

### Takeaway
"Shortcut learning" (Geirhos et al., 2020) is the umbrella term: a model learns a decision rule that works on the i.i.d. benchmark but does not transfer to harder or real-world conditions. Clever Hans predictors (Lapuschkin et al., 2019) are shortcut models diagnosed through explanation methods. Spurious correlations are the statistical *mechanism* (a feature correlated with the label in the training distribution but not causally or stably related to it). Dataset bias (Torralba & Efros, 2011) is the *source*: every dataset has a recognizable "signature", strong enough that a classifier can tell which dataset an image came from. Underspecification (D'Amour et al., 2020/2022) is the *learning-theoretic reason* that held-out accuracy cannot separate a shortcut solution from the intended one. "The model learns the dataset's origin rather than the task" is the intersection of all five.

### Cited Findings
**Geirhos et al. 2020: shortcut learning [V]**
- Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge, Felix A. Wichmann. "Shortcut learning in deep neural networks." *Nature Machine Intelligence* 2, 665–673 (2020). DOI: 10.1038/s42256-020-00257-z. arXiv:2004.07780. Perspective article. Volume/pages are [R]; DOI and authors are [V]. — [arXiv](https://arxiv.org/abs/2004.07780)
- Core definition (verbatim from the abstract): "Shortcuts are decision rules that perform well on standard benchmarks but fail to transfer to more challenging testing conditions, such as real-world scenarios." — [arXiv](https://arxiv.org/abs/2004.07780)
- The authors argue that many deep learning failures are symptoms of this one problem. They connect it to similar phenomena in comparative psychology, education and linguistics, and recommend out-of-distribution (o.o.d.) testing as the standard for benchmarking. — [arXiv](https://arxiv.org/abs/2004.07780)
- [R] From the paper body: (a) the taxonomy of decision rules separates uninformative features, overfitting features, shortcut features (which solve the i.i.d. test set but not o.o.d. sets) and intended features (which solve both); (b) the examples include cows recognised by grassy backgrounds (Beery et al., 2018, "Recognition in Terra Incognita", ECCV) and the pneumonia/hospital-token case (Zech et al., 2018); (c) the paper argues that shortcuts arise because a dataset and loss admit many solutions and optimisation favours the "easiest" one (a principle-of-least-effort framing). — [Nature MI DOI](https://doi.org/10.1038/s42256-020-00257-z)

**Lapuschkin et al. 2019: Clever Hans predictors [V]**
- Sebastian Lapuschkin, Stephan Wäldchen, Alexander Binder, Grégoire Montavon, Wojciech Samek, Klaus-Robert Müller. "Unmasking Clever Hans predictors and assessing what machines really learn." *Nature Communications* 10, 1096 (2019). DOI: 10.1038/s41467-019-08987-4. arXiv:1902.10178. Full author list is [R]. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6411769); [ar5iv](https://ar5iv.arxiv.org/html/1902.10178)
- **This is a provenance artifact in the literal sense.** A Fisher-vector classifier trained on PASCAL VOC 2007 recognised the "horse" class largely from a *source/copyright tag* (watermark) that appears in about one fifth of the horse images. The images were crawled from Flickr. Removing the tag significantly weakened the FV decision. Pasting the tag onto a car image flipped the prediction from "car" to "horse". A fine-tuned DNN did not show this reliance and focused on the horse and rider. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6411769); [ar5iv](https://ar5iv.arxiv.org/html/1902.10178)
- The paper introduces Spectral Relevance Analysis (SpRAy), which clusters LRP heatmaps to find Clever Hans strategies semi-automatically across a whole dataset. [R] for the method details. — [ar5iv](https://ar5iv.arxiv.org/html/1902.10178)
- The name comes from "Clever Hans", the early-1900s horse that seemed to do arithmetic but was reading its questioner's unintentional cues. [R] (historical background, Pfungst 1907).

**Torralba & Efros 2011: dataset bias and "Name That Dataset" [V, read from the PDF]**
- Antonio Torralba, Alexei A. Efros. "Unbiased look at dataset bias." *CVPR 2011*, pp. 1521–1528. DOI: 10.1109/CVPR.2011.5995347. — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- Name That Dataset: the authors sampled 1,000 training images from each of 12 popular recognition datasets and trained a 12-way linear SVM, testing on 300 images per dataset (20 repeats). The best classifier reached **39% accuracy (chance 1/12 = 8%)**, with "no evidence of saturation as more training data is added". — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- Even on *object crops* of cars from 5 datasets, the classifier still told the datasets apart at **61% (chance 20%)**. Bias therefore survives even when you control for scene type. — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- Cross-dataset generalisation: for "car" classification, average performance when training and testing on the same dataset was **53.4%, dropping to 27.5%** when testing on other datasets. The authors note this drop "would make a method ranking first in the PASCAL competition become one of the worst". — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- Negative-set bias experiment: for SUN09, LabelMe and PASCAL, replacing the test negatives with negatives pooled from other datasets caused about a **20% decrease** in detection performance. — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- Taxonomy of dataset bias (a direct ancestor of "provenance bias"):
  - **Selection bias**: datasets prefer particular kinds of images, e.g. those returned by keyword search.
  - **Capture bias**: photographers frame objects in similar ways.
  - **Category/label bias**: categories are poorly defined and labellers disagree.
  - **Negative-set bias**: the dataset's idea of "the rest of the world" is unrepresentative.
  The authors stress that this happens "even though most datasets are collected from the same source — the Internet". — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)

**D'Amour et al.: underspecification [V]**
- Alexander D'Amour, Katherine Heller, Dan Moldovan, et al. (40 authors on the arXiv listing). "Underspecification Presents Challenges for Credibility in Modern Machine Learning." *Journal of Machine Learning Research* 23(226):1–61, 2022. Preprint: arXiv:2011.03395 (Nov 2020). — [JMLR](https://jmlr.org/papers/v23/20-1335.html); [arXiv](https://arxiv.org/abs/2011.03395)
- Definition: an ML pipeline is underspecified when it "can return many predictors with equivalently strong held-out performance in the training domain". Those predictors can behave very differently in deployment. The authors present this as a failure mode distinct from plain train/deployment domain mismatch. — [arXiv](https://arxiv.org/abs/2011.03395)
- The phenomenon is demonstrated across computer vision, medical imaging, NLP, clinical EHR prediction and genomics (polygenic risk scores). — [JMLR](https://jmlr.org/papers/v23/20-1335.html); [Google Research blog](https://research.google/blog/how-underspecification-presents-challenges-for-machine-learning/)

**Medical-imaging analogues where the model learns the data source (useful parallels for provenance bias)**
- Zech, Badgeley, Liu, Costa, Titano, Oermann. "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study." *PLOS Medicine* 15(11): e1002683 (2018). DOI: 10.1371/journal.pmed.1002683. arXiv:1807.00431. [V] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/)
  - CNNs identified the **source hospital system for 99.95% of NIH radiographs and 99.98% of Mount Sinai radiographs**. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/)
  - Pneumonia prevalence differed across sites (34.2% at Mount Sinai, much lower at NIH and IU). Sorting images by hospital system alone therefore gave an **AUC of 0.861** for pneumonia. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/)
  - External performance was worse than internal performance in 3 of 5 natural comparisons. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/)
- DeGrave, Janizek, Lee. "AI for radiographic COVID-19 detection selects shortcuts over signal." *Nature Machine Intelligence* 3, 610–619 (2021). DOI: 10.1038/s42256-021-00338-7. Preprint: medRxiv 10.1101/2020.09.13.20193565. [V for bibliography] — [medRxiv](https://www.medrxiv.org/content/10.1101/2020.09.13.20193565v2.full)
  - Per the preprint, COVID-positive images came from a different repository (GitHub-COVID, collected from publication figures and similar sources) than the negatives. Models then exploited source-specific shortcuts such as text markers and laterality tokens [R for the specific shortcut types] and generalised poorly to new hospital systems. The authors contrast this with a better-matched dataset in which positives and negatives came from similar sources (PadChest + BIMCV-COVID-19+). — [medRxiv](https://www.medrxiv.org/content/10.1101/2020.09.13.20193565v2.full)

**Recent unifying taxonomies (2024–2025)**
- Steinmann, D. et al. (8 authors, TU Darmstadt and collaborators). "Navigating Shortcuts, Spurious Correlations, and Confounders: From Origins via Detection to Mitigation." arXiv:2412.05152 (Dec 2024). **Preprint; no venue found.** The paper proposes a unified taxonomy and formal definition of shortcuts that links bias, causality and security. It notes that the terms "shortcut", "spurious correlation" and "Clever Hans" are generally used informally. — [arXiv](https://arxiv.org/abs/2412.05152v1)
- Ye, W., et al. "Spurious Correlations in Machine Learning: A Survey." arXiv:2402.12715. Later versions carry the title "The Clever Hans Mirage: A Comprehensive Survey on Spurious Correlations in Machine Learning"; v4 is dated Oct 2025. **Preprint; venue not confirmed.** It presents itself as a comprehensive survey with a formal definition of spurious correlations, a taxonomy of methods, datasets and metrics. — [arXiv v3 HTML](https://arxiv.org/html/2402.12715v3)

### Inferences
- For the thesis, a clean conceptual chain is: **dataset bias** (data-generating/collection process) → **spurious correlation** (feature ↔ label association specific to the training distribution) → **underspecification** (i.i.d. validation cannot tell solutions apart) → **shortcut learning / Clever Hans behaviour** (the model picks the spurious solution) → **o.o.d. failure**. In fake news detection, the "provenance" feature is the publisher, the site or the dataset of origin. When labels are assigned per source (an entire site labelled "unreliable"), source identity is perfectly correlated with the label by construction.
- Lapuschkin's PASCAL horse watermark and Zech's hospital token are the closest canonical analogues to provenance bias. In both, the signal that identifies the *origin* of the sample (a copyright tag, a hospital marker) is what the model learned. These are strong opening examples for the literature review.
- Torralba & Efros's point that datasets differ "even though they come from the same source (the Internet)" carries over directly to news corpora scraped from different outlets and fact-checkers.

### Gaps
- I did not open the full Geirhos et al. text in this session. The taxonomy of decision rules and the list of examples are [R] and should be checked against the published PDF.
- I did not verify the exact Lapuschkin author list or the SpRAy algorithm details beyond the abstract and secondary summaries.
- No peer-reviewed venue was found for Steinmann et al. (2024) or Ye et al. (2024/2025). Cite them as preprints.

---

## 2. Landmark NLP evidence: annotation artifacts, hypothesis-only baselines, HANS, competency problems, contrast sets, CheckList, Dataset Cartography, AFLite, CAD, Niven & Kao, surveys

### Takeaway
From 2018 to 2021 NLP produced a coherent body of evidence that high benchmark scores often reflect artifacts of how the data was *created*, not task competence. Partial-input baselines solve a large fraction of NLI. Syntactic heuristics break on targeted challenge sets. Argument-comprehension "near-human" BERT collapses to chance once cues are balanced. Several kinds of response followed: diagnostics (contrast sets, CheckList, cartography, competency-problem statistics), data fixes (AFLite, counterfactual augmentation), and later surveys extending this to LLMs (Du et al., CACM 2024; Yuan et al., EMNLP 2024).

### Cited Findings
**Gururangan et al. 2018: annotation artifacts [V]**
- Suchin Gururangan, Swabha Swayamdipta, Omer Levy, Roy Schwartz, Samuel R. Bowman, Noah A. Smith. "Annotation Artifacts in Natural Language Inference Data." *NAACL-HLT 2018*, Vol. 2 (Short Papers), pp. 107–112. DOI: 10.18653/v1/N18-2017. — [ACL Anthology](https://aclanthology.org/N18-2017/)
- A classifier that sees only the hypothesis predicts the label correctly about **67% of the time on SNLI and 53% on MultiNLI**, against a 33% three-class chance level. Negation and vagueness correlate strongly with particular labels. The authors conclude that NLI success "has been overestimated". — [ACL Anthology](https://aclanthology.org/N18-2017/)
- [R] Specific cues: negation words (*nobody, no, never, nothing*) signal contradiction; generic words (*animal, outdoors, instrument*) signal entailment; modifiers and purpose clauses (*tall, first, sad, because*) signal neutral; hypothesis length also correlates with the label. These artifacts come from crowd-worker writing strategies, i.e. the *data-creation process*.

**Poliak et al. 2018: hypothesis-only baselines [V]**
- Adam Poliak, Jason Naradowsky, Aparajita Haldar, Rachel Rudinger, Benjamin Van Durme. "Hypothesis Only Baselines in Natural Language Inference." *\*SEM 2018*, pp. 180–191. DOI: 10.18653/v1/S18-2023. — [ACL Anthology](https://aclanthology.org/S18-2023/)
- Across **10 NLI datasets**, a hypothesis-only model significantly beat the majority-class baseline on "a number of" them, showing that "statistical irregularities may allow a model to perform NLI in some datasets" without the premise. — [ACL Anthology](https://aclanthology.org/S18-2023/)
- [R] The commonly cited figures are hypothesis-only SNLI accuracy of about 69% and beating the majority baseline on 6 of the 10 datasets. Not verified in this session.

**McCoy, Pavlick & Linzen 2019: HANS [V]**
- R. Thomas McCoy, Ellie Pavlick, Tal Linzen. "Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference." *ACL 2019*, pp. 3428–3448. DOI: 10.18653/v1/P19-1334. arXiv:1902.01007. — [ACL Anthology](https://aclanthology.org/P19-1334/)
- Three heuristics: **lexical overlap** (all hypothesis words appear in the premise → entailment), **subsequence**, and **constituent**. Models trained on MNLI, BERT included, "perform very poorly on HANS". On the non-entailment subsets, accuracy is far below chance, "barely exceeding 0% in most cases". Example: "The doctor was paid by the actor" does not entail "The doctor paid the actor". — [ACL Anthology](https://aclanthology.org/P19-1334/); [arXiv PDF](https://arxiv.org/pdf/1902.01007)

**Niven & Kao 2019: BERT and argument comprehension [V]**
- Timothy Niven, Hung-Yu Kao. "Probing Neural Network Comprehension of Natural Language Arguments." *ACL 2019*, pp. 4658–4664. DOI: 10.18653/v1/P19-1459. — [ACL Anthology](https://aclanthology.org/P19-1459/)
- BERT reached a **peak of 77%** on the Argument Reasoning Comprehension Task, only 3 points below the average untrained human baseline. The authors show this is "entirely accounted for by exploitation of spurious statistical cues". On an adversarial dataset that balances the cues, "all models achieve random accuracy". — [ACL Anthology](https://aclanthology.org/P19-1459/)
- [R] The dominant cue was the presence of "not" in the warrant. Maximum accuracy on the adversarial set was about 53%.

**Gardner et al. 2020: contrast sets [V]**
- Matt Gardner, Yoav Artzi, Victoria Basmov, et al. (26 authors). "Evaluating Models' Local Decision Boundaries via Contrast Sets." *Findings of EMNLP 2020*, pp. 1307–1323. DOI: 10.18653/v1/2020.findings-emnlp.117. — [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.117/)
- Dataset authors manually perturbed test instances in small but label-changing ways for **10 datasets** (e.g. DROP, UD parsing, IMDb). Performance on the contrast sets was substantially lower, **"up to 25% in some cases"**, even though the sets are not explicitly adversarial. — [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.117/)

**Gardner et al. 2021: competency problems [V]**
- Matt Gardner, William Merrill, Jesse Dodge, Matthew Peters, Alexis Ross, Sameer Singh, Noah A. Smith. "Competency Problems: On Finding and Removing Artifacts in Language Data." *EMNLP 2021*, pp. 1801–1813. DOI: 10.18653/v1/2021.emnlp-main.135. — [ACL Anthology](https://aclanthology.org/2021.emnlp-main.135/)
- For "competency problems" (complex language understanding tasks), **"all simple feature correlations are spurious"**. A single feature (e.g. the word "amazing") should not by itself carry information about the label, because context (negation, sarcasm, metaphor) can always flip it. — [ACL Anthology](https://aclanthology.org/2021.emnlp-main.135/)
- [R] The paper proposes a statistical test (a per-feature z-test of p(y|x_i) against the uniform/marginal label distribution) to flag artifact features. It finds many such features in SNLI and other datasets, and argues that local edits during annotation help but cannot fully remove the artifacts.

**Ribeiro et al. 2020: CheckList [V]**
- Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin, Sameer Singh. "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList." *ACL 2020* (Best Overall Paper), pp. 4902–4912. DOI: 10.18653/v1/2020.acl-main.442. — [ACL Anthology](https://aclanthology.org/2020.acl-main.442/)
- A task-agnostic behavioural testing method (a matrix of capabilities × test types) that found critical failures in commercial and state-of-the-art models on three tasks. In a user study, practitioners using CheckList "created twice as many tests, and found almost three times as many bugs". — [ACL Anthology](https://aclanthology.org/2020.acl-main.442/)
- [R] The test types are the Minimum Functionality Test (MFT), Invariance test (INV; label should not change under a perturbation) and Directional Expectation test (DIR). INV tests map naturally onto provenance checks: changing the source or outlet name should not change the veracity label.

**Swayamdipta et al. 2020: Dataset Cartography [V]**
- Swabha Swayamdipta, Roy Schwartz, Nicholas Lourie, Yizhong Wang, Hannaneh Hajishirzi, Noah A. Smith, Yejin Choi. "Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics." *EMNLP 2020*, pp. 9275–9293. DOI: 10.18653/v1/2020.emnlp-main.746. — [ACL Anthology](https://aclanthology.org/2020.emnlp-main.746/)
- "Data maps" use per-example **confidence** (mean probability of the true label across epochs) and **variability** (its standard deviation), both taken from a single training run. These define three regions:
  - **Easy-to-learn**: the most populous region; important for optimisation.
  - **Ambiguous**: contributes most to o.o.d. generalisation.
  - **Hard-to-learn**: often labelling errors.
  Experiments covered 4 datasets. — [ACL Anthology](https://aclanthology.org/2020.emnlp-main.746/)

**Le Bras et al. 2020: AFLite / adversarial filtering [V]**
- Ronan Le Bras, Swabha Swayamdipta, Chandra Bhagavatula, Rowan Zellers, Matthew E. Peters, Ashish Sabharwal, Yejin Choi. "Adversarial Filters of Dataset Biases." *ICML 2020* (PMLR 119; page range [R]: 1078–1088). arXiv:2002.04108. — [arXiv](https://arxiv.org/abs/2002.04108)
- AFLite iteratively removes instances that are easily predicted by simple linear models on pre-computed embeddings. After filtering, **SNLI accuracy drops from 92% to 62%** while human performance stays high, and models trained on filtered data generalise better o.o.d. The paper gives a theoretical justification for the filtering. — [arXiv](https://arxiv.org/abs/2002.04108)

**Kaushik, Hovy & Lipton 2020: counterfactually augmented data (CAD) [V]**
- Divyansh Kaushik, Eduard Hovy, Zachary C. Lipton. "Learning the Difference that Makes a Difference with Counterfactually-Augmented Data." *ICLR 2020*. arXiv:1909.12434. — [arXiv](https://arxiv.org/abs/1909.12434)
- Humans minimally revised documents so that they match a counterfactual label, for sentiment (IMDb) and NLI. Classifiers trained on the original data "fail on their counterfactually-revised counterparts and vice versa". Models trained on the combined data are less sensitive to spurious features such as **mentions of genre**. — [arXiv](https://arxiv.org/abs/1909.12434)

**Surveys**
- Du, Mengnan; He, Fengxiang; Zou, Na; Tao, Dacheng; Hu, Xia. "Shortcut Learning of Large Language Models in Natural Language Understanding." *Communications of the ACM* 67(1):110–120, January 2024 (published online 21 Dec 2023). DOI: 10.1145/3596490. arXiv:2208.11857. Review article covering how shortcuts are identified, why they arise, mitigation and open directions. [V] — [CACM](https://cacm.acm.org/magazines/2024/1/278890-shortcut-learning-of-large-language-models-in-natural-language-understanding/fulltext); [arXiv](https://arxiv.org/abs/2208.11857)
  - Note: the assignment cites it as "CACM 2023". The issue date is Jan 2024 and the online date is Dec 2023. Cite it as 2024 (CACM 67(1)), or "2023/2024" with a note.
- Yuan, Yu; Zhao, Lili; Zhang, Kai; Zheng, Guangting; Liu, Qi. "Do LLMs Overcome Shortcut Learning? An Evaluation of Shortcut Challenges in Large Language Models." *EMNLP 2024*, pp. 12188–12200. DOI: 10.18653/v1/2024.emnlp-main.679. arXiv:2410.13343. [V] — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.679/)
  - The paper introduces "Shortcut Suite" (6 shortcut types, 5 metrics, 4 prompting strategies). Main findings:
    - LLMs capture spurious correlations between input text and labels.
    - **Larger LLMs are *more* likely to use shortcuts under zero-/few-shot prompting.**
    - Chain-of-thought prompting reduces shortcut reliance the most.
    - Few-shot prompting generally underperforms zero-shot.
    - Models are overconfident on shortcut-laden data. — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.679/)
- "Wang et al." surveys, [R] for venue and DOI. These are the two most likely candidates for the "Wang et al. surveys" in the assignment; neither was opened in this session:
  - Xuezhi Wang, Haohan Wang, Diyi Yang. "Measure and Improve Robustness in NLP Models: A Survey." *NAACL 2022*. DOI 10.18653/v1/2022.naacl-main.339 [R].
  - Tianlu Wang, Rohit Sridhar, Diyi Yang, Xuezhi Wang. "Identifying and Mitigating Spurious Correlations for Improving Robustness in NLP Models." *Findings of NAACL 2022*. DOI 10.18653/v1/2022.findings-naacl.130 [R].

### Inferences
- The NLI artifact story is the best NLP template for provenance bias. Gururangan et al. show that the *way data was produced* (crowd workers writing hypotheses per label) leaves label-predictive traces that a partial-input baseline can exploit. The provenance counterpart is a **"source-only" or "style-only" baseline**: how well can veracity be predicted from features that identify only the outlet, platform or collection pipeline (URL domain, boilerplate, formatting, dates), without any claim content? This is a direct transfer of the hypothesis-only methodology.
- The competency-problem argument (Gardner et al., 2021) gives a normative criterion: if fake news detection is a competency problem about *claim veracity*, then any single feature that predicts the label on its own, publisher identity included, is by definition spurious.
- CheckList INV tests and contrast sets give a ready protocol: swap or mask the source, and measure flip rates.
- Yuan et al. (2024) suggest that moving to LLM-based detectors does not remove shortcut reliance and may increase it with scale. This is relevant if the thesis evaluates LLM detectors.

### Gaps
- I did not verify exact per-dataset numbers for Poliak et al. (only "a number of" the 10 datasets is confirmed) or the specific Niven & Kao cue words and adversarial accuracy.
- The "Wang et al. surveys" reference in the assignment is ambiguous. The two NAACL 2022 papers above are the likely candidates but were not opened.
- I did not check AFLite's PMLR page range.

---

## 3. Distribution shift and domain generalisation framing: shift types, WILDS, group DRO, IRM, domain-adversarial training

### Takeaway
Provenance bias can be formalised as a **distribution shift between training sources and deployment sources**. The source/domain variable acts as a confounder that induces a spurious P(y | source-features). The standard toolkit has four parts:
- **Shift taxonomies**: covariate, label/prior and concept shift.
- **Benchmarks of real shifts**: WILDS.
- **Worst-group objectives**: group DRO.
- **Invariance objectives**: IRM and domain-adversarial training (DANN/gradient reversal). These directly try to make representations uninformative about the domain, or source.

### Cited Findings
**Shift taxonomy [R for exact pages; standard references]**
- Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., Herrera, F. "A unifying view on dataset shift in classification." *Pattern Recognition* 45(1):521–530 (2012). DOI: 10.1016/j.patcog.2011.06.019. [R] It defines:
  - **covariate shift**: P(x) changes while P(y|x) stays fixed;
  - **prior probability (label) shift**: P(y) changes while P(x|y) stays fixed;
  - **concept shift**: P(y|x) changes, or P(x|y) changes;
  - "other" shifts, including sample selection bias. — [DOI](https://doi.org/10.1016/j.patcog.2011.06.019)
- Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., Lawrence, N. D. (eds.). *Dataset Shift in Machine Learning*. MIT Press, 2009. [R] Classic edited volume.
- [R] Yang, Y., Zhang, H., Katabi, D., Ghassemi, M. "Change is Hard: A Closer Look at Subpopulation Shift." *ICML 2023*. arXiv:2302.12254. It splits subpopulation shift into **spurious correlations, attribute imbalance, class imbalance and attribute generalisation**. Useful because provenance bias is mainly the "spurious correlation" type: source is an attribute correlated with the label. — [arXiv](https://arxiv.org/abs/2302.12254)

**WILDS (Koh et al. 2021) [V for content; venue R]**
- Pang Wei Koh, Shiori Sagawa, Henrik Marklund, et al. (23 authors). "WILDS: A Benchmark of in-the-Wild Distribution Shifts." *ICML 2021*, PMLR 139:5637–5664 [R for venue/pages; the arXiv page lists only the preprint]. arXiv:2012.07421. — [arXiv](https://arxiv.org/abs/2012.07421); [PMLR](https://proceedings.mlr.press/v139/koh21a.html)
- A curated benchmark of **10 datasets** with real shifts: across hospitals for tumour identification, across camera traps for wildlife monitoring, and across time and location in satellite imaging and poverty mapping. On every dataset, "standard training yields substantially lower out-of-distribution than in-distribution performance", and the gap persists with existing robustness methods. — [arXiv](https://arxiv.org/abs/2012.07421)
- [R] Text datasets in WILDS: **CivilComments-wilds** (toxicity, with subpopulation shift over demographic identity mentions) and **Amazon-wilds** (reviews, with domain shift across reviewers). The benchmark distinguishes *domain generalisation* from *subpopulation shift*. This is the right vocabulary for the "train on sources A, test on unseen source B" protocol.

**Group DRO (Sagawa et al. 2020) [V]**
- Shiori Sagawa, Pang Wei Koh, Tatsunori B. Hashimoto, Percy Liang. "Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization." *ICLR 2020*. arXiv:1911.08731. — [arXiv](https://arxiv.org/abs/1911.08731)
- The method minimises the *worst-group* loss over predefined groups (label × spurious attribute). With strong regularisation (a large L2 penalty or early stopping), it gives **10–40 percentage-point improvements in worst-group accuracy** on one NLI task and two image tasks, while keeping average accuracy high. Without regularisation (vanishing training loss), group DRO is no better than ERM. — [arXiv](https://arxiv.org/abs/1911.08731)
- [R] The datasets are Waterbirds (bird type × background), CelebA (hair colour × gender) and MultiNLI (label × presence of negation words). The MultiNLI groups reuse the Gururangan negation artifact.

**IRM (Arjovsky et al. 2019) [R; preprint]**
- Martin Arjovsky, Léon Bottou, Ishaan Gulrajani, David Lopez-Paz. "Invariant Risk Minimization." arXiv:1907.02893 (2019). **Preprint, never published at a peer-reviewed venue, but very highly cited.** It learns a representation such that the same optimal classifier on top of it is shared across all training environments, so it relies on features with a stable (invariant) relation to y. The toy example is "Colored MNIST", where colour is spuriously correlated with the label and the correlation flips at test time. — [arXiv](https://arxiv.org/abs/1907.02893)
- [R] Caveat literature: Gulrajani & Lopez-Paz, "In Search of Lost Domain Generalization," *ICLR 2021* (arXiv:2007.01434). Under careful model selection (DomainBed), ERM matches or beats most domain-generalisation algorithms. Rosenfeld, Ravikumar & Risteski, "The Risks of Invariant Risk Minimization," *ICLR 2021*, show failure modes of IRM.

**Domain-adversarial training / gradient reversal (Ganin et al.) [R]**
- Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, François Laviolette, Mario Marchand, Victor Lempitsky. "Domain-Adversarial Training of Neural Networks." *JMLR* 17(59):1–35, 2016. arXiv:1505.07818. Earlier conference version: Ganin & Lempitsky, "Unsupervised Domain Adaptation by Backpropagation," *ICML 2015*. — [JMLR](https://jmlr.org/papers/v17/15-239.html)
- Mechanism: a domain classifier is attached to the feature extractor through a **gradient reversal layer** (identity on the forward pass, gradient multiplied by −λ on the backward pass). The features are then trained to be predictive of the label while *indistinguishable across domains*. This is motivated by the Ben-David et al. domain-adaptation bound (target error ≤ source error + H-divergence + λ). — [JMLR](https://jmlr.org/papers/v17/15-239.html)
- [R] Important caveat for provenance removal: Elazar & Goldberg, "Adversarial Removal of Demographic Attributes from Text Data," *EMNLP 2018* (DOI 10.18653/v1/D18-1002). After adversarial training, the protected attribute could still be recovered from the representations by a post-hoc classifier well above chance. Adversarial "unlearning" of the source may therefore be incomplete. — [ACL Anthology](https://aclanthology.org/D18-1002/)

### Inferences
- In provenance terms, the cleanest framing is to treat **each source, outlet or dataset as an "environment" or "domain"**:
  - leave-one-source-out evaluation is domain generalisation (WILDS-style);
  - per-(label × source) groups make a group DRO / worst-group evaluation;
  - DANN with a source-classifier head is a direct attempt to make representations source-agnostic;
  - IRM treats sources as environments.
- When labels are assigned at source level, P(y | source) is close to deterministic. A shift to new sources is then partly *concept shift* from the model's point of view: features that were label-predictive in training lose that relation. It is not only covariate shift.

### Gaps
- I did not open the WILDS PMLR page or Ganin JMLR page in this session. Venue and page details for these are [R], although they are standard and widely cited.
- I did not retrieve exact Waterbirds/CelebA/MultiNLI worst-group numbers for group DRO; only the "10–40 pp" abstract claim is verified.

---

## 4. "Dataset identification" / "Name That Dataset" experiments: vision and NLP

### Takeaway
The dataset-classification experiment is the most direct operationalisation of "the model can learn the origin". In vision it went from 39% (12-way, 2011, hand-crafted features) to 84.7% (3-way, YFCC/CC/DataComp, 2024/2025) for modern networks, even on very large and diverse web-scale datasets. In NLP, recent work shows that LLM pretraining corpora (all derived from CommonCrawl) and conversational datasets are also highly separable by a classifier, and that these "fingerprints" pass into models trained on them. Medical imaging gives the clearest harm case: near-perfect hospital-of-origin identification, with prevalence differences that turn origin into a label proxy.

### Cited Findings
- **Torralba & Efros 2011 (vision)**:
  - 12-way linear SVM on hand-crafted features: **39% vs 8% chance**.
  - Object crops of cars: **61% vs 20% chance**.
  - Cross-dataset "car" classification drop: **53.4% → 27.5%**.
  [V] — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- **Liu & He (vision, revisited) [V]**: Zhuang Liu, Kaiming He. "A Decade's Battle on Dataset Bias: Are We There Yet?" *ICLR 2025* (Oral). arXiv:2403.08632. — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/66772e6aa61e54ae16443ae1d78a7319-Abstract-Conference.html); [arXiv](https://arxiv.org/abs/2403.08632)
  - Modern networks classify held-out images into YFCC vs CC vs DataComp with **84.7% accuracy** (3-way, chance 33%). These datasets were built to be large, diverse and "in the wild". — [arXiv](https://arxiv.org/abs/2403.08632)
  - The learned dataset classifier captures semantic, transferable features that "cannot be simply explained by memorization". — [arXiv](https://arxiv.org/abs/2403.08632)
  - [Secondary, unverified] Two figures appear only in third-party summaries: self-supervised MAE features reach about 78.4% on dataset classification under linear probing, and humans reach only about 45.4%. Check them in the paper's tables. — [liner.com review](https://liner.com/review/a-decades-battle-on-dataset-bias-are-we-there-yet)
- [R] Follow-up: Boya Zeng, Yida Yin, Zhuang Liu, "Understanding Bias in Large-Scale Visual Datasets," *NeurIPS 2024* (arXiv:2412.01876 [R]). It decomposes which image properties (semantics, colour, structure, frequency) let a classifier identify the dataset. Not opened in this session.
- **Medical imaging**: CNNs identified the hospital system for **99.95% (NIH) and 99.98% (Mount Sinai)** of radiographs; hospital identity alone gave a pneumonia AUC of 0.861 (Zech et al., 2018, *PLOS Medicine*). [V] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/)
- [R] Also in medical imaging: "'Name that manufacturer'. Relating image acquisition bias with task complexity when training deep learning models: experiments on head CT" (arXiv:2008.08525). This adapts the Name That Dataset idea to scanner manufacturer. It surfaced in search but was not opened. — [arXiv](https://arxiv.org/pdf/2008.08525)
- **NLP: LLM pretraining corpora [V for bibliography and abstract]**: Youssef Mansour, Reinhard Heckel. "Measuring Fingerprints of Web-filtered Text Datasets and Fingerprint Propagation Through Training." arXiv:2412.02857 (v1 Dec 2024; v3 Nov 2025). **NeurIPS 2025 (Spotlight)**, per the arXiv listing. — [arXiv](https://arxiv.org/abs/2412.02857)
  - Classifiers can tell which dataset a single text sequence came from, among C4, RefinedWeb, DolmaCC, RedPajama-V2, FineWeb and DCLM-Baseline. They do so "surprisingly well" and better than humans, **even though all six are derived from CommonCrawl**. — [arXiv](https://arxiv.org/abs/2412.02857)
  - The fingerprints come from small differences in filtering and processing pipelines. They show up in formatting, vocabulary and content distributions, and they can hurt cross-dataset generalisation. — [arXiv](https://arxiv.org/abs/2412.02857)
  - The fingerprints **propagate**: a classifier trained on the original datasets can classify text *generated* by models trained on them, which can reveal pretraining mixture proportions. — [arXiv](https://arxiv.org/abs/2412.02857)
  - [Unverified attribution] A search snippet reported **98.25%** accuracy for 6-way classification of the RedPajama-1T sources (C4, CommonCrawl, ArXiv, GitHub, Wikipedia, StackExchange) with a fine-tuned 160M-parameter transformer. It probably comes from this paper, but this was not confirmed in its text. — [arXiv PDF](https://arxiv.org/pdf/2412.02857)
- **NLP: conversational datasets [preprint, from search snippet only]**: "Dataset Signatures in Human-LLM Interactions and User Modeling," arXiv:2610.05534 (Oct 2026). A linear probe on frozen Qwen2.5-7B representations predicts which dataset a conversation came from with **62.8–86.8% accuracy (chance 50%)**, largely from user-side text. Authors and venue were not checked. — [arXiv PDF](https://arxiv.org/pdf/2610.05534)
- **NLP: indirect evidence of dataset-specific signatures**:
  - CAD (Kaushik et al., 2020): originals and revised counterparts are mutually non-transferable. [V] — [arXiv](https://arxiv.org/abs/1909.12434)
  - Hypothesis-only baselines differ across 10 NLI datasets, so each data-creation protocol leaves its own artifact profile (Poliak et al., 2018). [V] — [ACL Anthology](https://aclanthology.org/S18-2023/)

### Inferences
- A "Name That Source/Dataset" experiment is a cheap, highly interpretable diagnostic for the thesis. Train a classifier to predict the *dataset of origin*, or the *publisher*, from the text alone. High accuracy shows that origin is recoverable. If origin is also correlated with the veracity label, then shortcut learning is *possible*. It is not proven until an intervention shows the detector actually relies on it (masking, counterfactual source swaps, cross-source evaluation).
- Mansour & Heckel's result is especially relevant: corpora scraped from the *same* web source still carry pipeline fingerprints. Fake news datasets built by different teams (different scrapers, cleaning steps and time windows) should be expected to carry such fingerprints too.

### Gaps
- I found no canonical peer-reviewed NLP paper that runs the Torralba-Efros 12-way game on *task* benchmarks (e.g. sentiment or NLI datasets). The closest are the pretraining-corpus fingerprint work and cross-dataset NLI generalisation studies (e.g. Talman & Chatzikyriakidis 2019, BlackboxNLP [R], not verified). Fake-news-specific dataset-identification evidence falls under the adjacent research thread and is not covered here.
- The figures from Liu & He for MAE linear probing and human accuracy are from secondary summaries only.
- Authorship and venue of arXiv:2610.05534 were not verified.

---

## 5. Generic debiasing methods: product-of-experts / bias-only models, residual fitting, confidence regularisation, self-debiasing, reweighting, JTT, last-layer retraining

### Takeaway
There are two families:
1. **Known-bias methods.** A bias-only model is built from the known spurious feature (e.g. hypothesis-only, lexical overlap, or in our case *source-only*) and used to downweight or ensemble away its predictions. Examples: product-of-experts, learned-mixin(+H), DRiFt, example reweighting, confidence regularisation.
2. **Unknown-bias methods.** The model's own early errors or a shallow model stand in for the bias. Examples: self-debiasing, JTT, and DFR as a cheap last-layer fix.
A recurring trade-off is that o.o.d./challenge-set gains can cost in-distribution accuracy.

### Cited Findings
- **Clark, Yatskar & Zettlemoyer 2019 [V]**: "Don't Take the Easy Way Out: Ensemble Based Methods for Avoiding Known Dataset Biases." *EMNLP-IJCNLP 2019*, pp. 4069–4082. DOI: 10.18653/v1/D19-1418. — [ACL Anthology](https://aclanthology.org/D19-1418/)
  - Two stages: train a naive model that uses *only* the dataset biases, then train a robust model *in an ensemble* with it, so the robust model learns patterns that generalise. Robustness improved in all settings on 5 datasets with o.o.d. test sets, including **+12 points on a changing-priors VQA dataset and +9 points on an adversarial QA test set**. — [ACL Anthology](https://aclanthology.org/D19-1418/)
  - [R] Methods: bias product (product-of-experts), *learned-mixin*, and *learned-mixin + H* (with an entropy penalty). One of the 5 settings is MNLI → HANS, using a hypothesis–premise lexical-overlap bias model.
- **He, Zha & Wang 2019 [V]**: He He, Sheng Zha, Haohan Wang. "Unlearn Dataset Bias in Natural Language Inference by Fitting the Residual." *DeepLo Workshop @ EMNLP-IJCNLP 2019*, pp. 132–142. DOI: 10.18653/v1/D19-6115. — [ACL Anthology](https://aclanthology.org/D19-6115/)
  - Frames dataset bias as distribution shift. DRiFt trains a biased model on known bias features, then fits the debiased model to the *residual*. This gave significant gains on two challenge sets for three NLI models trained on SNLI/MNLI. — [ACL Anthology](https://aclanthology.org/D19-6115/)
- **Utama, Moosavi & Gurevych 2020a [V]**: "Towards Debiasing NLU Models from Unknown Biases." *EMNLP 2020*, pp. 7597–7610. DOI: 10.18653/v1/2020.emnlp-main.613. — [ACL Anthology](https://aclanthology.org/2020.emnlp-main.613/)
  - A self-debiasing framework that stops models from mainly using biases "without knowing them in advance". It complements existing methods and keeps their challenge-set gains. — [ACL Anthology](https://aclanthology.org/2020.emnlp-main.613/)
  - [R] It uses a "shallow" model, trained on a small subset or for few epochs, as a proxy for the bias.
- **Utama, Moosavi & Gurevych 2020b [R]**: "Mind the Trade-off: Debiasing NLU Models without Degrading the In-distribution Performance." *ACL 2020*. DOI 10.18653/v1/2020.acl-main.770 [R]. Confidence regularisation: the model is distilled from a teacher whose confidence is scaled down on examples the bias model finds easy, which keeps in-distribution accuracy while improving HANS. Not opened. — [ACL Anthology](https://aclanthology.org/2020.acl-main.770/)
- **Karimi Mahabadi, Belinkov & Henderson 2020 [R]**: "End-to-End Bias Mitigation by Modelling Biases in Corpora." *ACL 2020*. DOI 10.18653/v1/2020.acl-main.769 [R]. Product-of-experts and debiased focal loss with a bias-only branch. Not opened. — [ACL Anthology](https://aclanthology.org/2020.acl-main.769/)
- **Example reweighting [R]**: in the same literature (e.g. Schuster et al., "Towards Debiasing Fact Verification Models," *EMNLP-IJCNLP 2019*), each training example is weighted by 1 − p_bias(y_gold | x). It is usually reported alongside PoE as a baseline. Schuster et al. is especially relevant: it showed **claim-only** biases in FEVER and built a symmetric test set. — [ACL Anthology](https://aclanthology.org/D19-1341/)
- **JTT (Liu et al. 2021) [V]**: Evan Zheran Liu, Behzad Haghgoo, Annie S. Chen, Aditi Raghunathan, Pang Wei Koh, Shiori Sagawa, Percy Liang, Chelsea Finn. "Just Train Twice: Improving Group Robustness without Training Group Information." *ICML 2021*. arXiv:2107.09044. — [arXiv](https://arxiv.org/abs/2107.09044)
  - Train ERM for a few epochs, then train a second model that **upweights the examples the first model misclassified**. Across 4 image and NLP tasks with spurious correlations, JTT **closes 75% of the worst-group accuracy gap between ERM and group DRO**, needing group labels only on a small validation set. — [arXiv](https://arxiv.org/abs/2107.09044)
- [R] **DFR**: Kirichenko, Izmailov, Wilson, "Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations," *ICLR 2023* (arXiv:2204.02937). Core features are often already learned even under ERM, and retraining only the last layer on a small group-balanced set recovers worst-group accuracy. Not opened. — [arXiv](https://arxiv.org/abs/2204.02937)
- Group DRO (Sagawa et al., 2020), covered in section 3, is the "oracle" group-label method that JTT and DFR approximate. [V] — [arXiv](https://arxiv.org/abs/1911.08731)

### Inferences
- For provenance bias the "known bias" case is natural: a **source-only model** (publisher/domain features, or a classifier trained to predict the dataset of origin) plays the bias expert. PoE, learned-mixin, DRiFt and reweighting then apply directly. Group DRO, JTT or DFR can use (label × source) groups. DANN/gradient reversal removes source information from the representation.
- Schuster et al. (2019) on FEVER claim-only bias is a bridge paper between generic NLI artifacts and fact-checking. The thesis should cite it as the first fact-verification instance of the hypothesis-only phenomenon. It probably overlaps with the adjacent research thread.
- Utama et al.'s "trade-off" framing is useful for setting expectations: debiasing against source cues may lower in-distribution scores on source-confounded benchmarks. That drop is *evidence* that the benchmark rewarded the shortcut, not necessarily a defect of the method.

### Gaps
- I did not verify the HANS numbers for learned-mixin, DRiFt or confidence regularisation in this session. Pull them from the papers' tables before quoting.
- I did not open the Mahabadi et al., Utama 2020b, Schuster et al. 2019 or DFR pages, so their DOIs/venues are [R].

---

## 6. Taxonomies of data bias relevant to provenance: selection/collection bias, Suresh & Guttag (2021), Mehrabi et al. (2021)

### Takeaway
Provenance bias is best placed as a combination of **selection/sampling (representation) bias** and **measurement/label bias** introduced at data *collection*, which then becomes a learning and evaluation problem downstream. Suresh & Guttag (2021) give the life-cycle framework; Mehrabi et al. (2021) give the catalogue; Torralba & Efros (2011) give the computer-vision-specific ancestor (selection, capture, label, negative-set bias).

### Cited Findings
- **Suresh & Guttag 2021 [V for bibliography]**: Harini Suresh, John Guttag. "A Framework for Understanding Sources of Harm throughout the Machine Learning Life Cycle." *EAAMO '21 (Equity and Access in Algorithms, Mechanisms, and Optimization)*, Oct 2021. DOI: 10.1145/3465416.3483305. arXiv:1901.10002. — [arXiv](https://arxiv.org/abs/1901.10002); [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.10002)
  - The published version identifies **seven** sources of harm across data collection, development and deployment. An earlier arXiv version had six categories. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.10002)
  - [R] The seven are:
    - **historical bias**: the world as it is encodes harms;
    - **representation bias**: the sampled population under-represents part of the use population, including through sampling method;
    - **measurement bias**: the proxies chosen for features or labels are noisy or differ across groups;
    - **aggregation bias**;
    - **learning bias**;
    - **evaluation bias**: benchmark populations are unrepresentative;
    - **deployment bias**.
    Check the names against the paper.
- **Mehrabi et al. 2021 [R for details]**: Ninareh Mehrabi, Fred Morstatter, Nripsuta Saxena, Kristina Lerman, Aram Galstyan. "A Survey on Bias and Fairness in Machine Learning." *ACM Computing Surveys* 54(6), Article 115 (2021). DOI: 10.1145/3457607. arXiv:1908.09635. — [arXiv](https://arxiv.org/abs/1908.09635)
  - [R] It catalogues more than 20 bias types and organises them around the data → algorithm → user feedback loop. Types relevant to provenance include measurement, omitted-variable, representation, aggregation, sampling, population, temporal, popularity and longitudinal-data-fallacy biases.
- **Torralba & Efros 2011 [V]**: selection, capture, category/label and negative-set bias (detailed in section 1). — [PDF](https://people.csail.mit.edu/torralba/publications/datasets_cvpr11.pdf)
- [R] NLP-specific frameworks, not opened in this session:
  - Shah, Schwartz & Hovy, "Predictive Biases in Natural Language Processing Models: A Conceptual Framework and Overview," *ACL 2020* (DOI 10.18653/v1/2020.acl-main.468). Origins of bias: label bias, selection bias, over-amplification and semantic bias.
  - Hovy & Prabhumoye, "Five sources of bias in natural language processing," *Language and Linguistics Compass* 15(8), 2021 (data, annotation, input representations, models, research design).
  "Selection bias" in Shah et al. (training population ≠ target population) maps directly onto choosing news *sources* for a dataset.

### Inferences
- Mapping provenance bias onto the taxonomies:
  - **Selection/representation bias**: which outlets and platforms are sampled for each class. For example, "fake" items come from a handful of sites and "real" items from mainstream outlets.
  - **Measurement/label bias**: labels are assigned per *source* (site-level reliability lists) instead of per *article*, so the label is literally a function of provenance.
  - **Evaluation bias**: random train/test splits put the same sources in both, which inflates scores. Source-disjoint splits fix this.
  - **Capture bias (Torralba)**: outlet-specific formatting and boilerplate, the textual counterpart of the PASCAL watermark.
  - Together these produce **spurious correlations** that **underspecified** models turn into **shortcuts**.
- This mapping lets the thesis present provenance bias as a *data-collection* harm in the Suresh & Guttag sense, not only a modelling quirk.

### Gaps
- I did not verify the exact names of the seven Suresh & Guttag categories or the full list of Mehrabi et al.'s bias types in this session. Both are [R] and should be checked against the PDFs before being quoted as lists.
- I did not open the Shah et al. (2020) and Hovy & Prabhumoye (2021) papers.
