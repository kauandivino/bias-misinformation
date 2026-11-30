# Diagnostic methods: did a misinformation classifier learn the task, or a provenance shortcut? ("Evaluation beyond the metric")

> **How sure each citation is.** **[V]** means I checked the paper this session (web search or fetch of arXiv, ACL Anthology, IJCAI, AAAI or ICLR pages). **[M]** means a standard, widely cited paper that I cite from memory with its canonical identifiers. I am confident in these, but the report writer should spot-check DOIs and arXiv IDs. **[?]** means I am unsure of some bibliographic detail (venue, ID or DOI), and the entry should be checked before it goes into the final report.
> "Provenance shortcut" here means the model predicts the label from cues that identify *where the text came from*. Examples are outlet, site, dataset, platform, collection period, boilerplate, and the style of the source. It is not predicting from the veracity of the content.

---

## 1. Out-of-distribution evaluation designs (leave-one-source/dataset-out, source-disjoint, temporal, cross-platform) and measuring the generalization gap

### Takeaway
The basic diagnostic is a held-out split along the suspected confound: source-disjoint, time-disjoint, dataset-disjoint, or platform-disjoint. If accuracy is high on a random split and drops sharply on that held-out split, that is evidence of a provenance shortcut. In misinformation detection, source-disjoint splits typically cost more than 10 accuracy points (Zhou et al. 2021). Cross-dataset transfer can collapse entirely and be asymmetric between directions (Haroon 2026).

### Cited Findings
**Misinformation-specific evidence**
- **Zhou, Elfardy, Christodoulopoulos, Butler & Bansal (2021), "Hidden Biases in Unreliable News Detection Datasets", EACL 2021, pp. 2482–2492, DOI 10.18653/v1/2021.eacl-main.211, arXiv 2104.10130 [V].**
  - Selection bias during collection creates artifacts. News outlet and publication time act as confounders that make the task look easier than it is.
  - Models that score high on random/overlapping splits lose more than 10% accuracy when no sources are shared between train and test.
  - The authors recommend clean, non-overlapping site and date splits, and including a simple model as a difficulty/bias probe when building datasets.
  - Sources: [ACL Anthology](https://aclanthology.org/2021.eacl-main.211), [arXiv](https://arxiv.org/abs/2104.10130), [EACL virtual page](https://www.virtual2021.eacl.org/paper_main.956.html)
- **Bozarth & Budak (2020), "Toward a Better Performance Evaluation Framework for Fake News Classification", ICWSM 14:60–71, DOI 10.1609/icwsm.v14i1.7279 [V].**
  - They reviewed 23 fake-news classifiers and found that many papers lack comprehensive evaluation and error analysis.
  - Performance varies considerably by dataset, by "evaluation archetype" (the split design), and by metric.
  - Classifiers show potential bias against small and conservative-leaning credible sites, a source-level failure that aggregate accuracy hides.
  - Performance varies with external events and topics.
  - Sources: [AAAI OJS](https://ojs.aaai.org/index.php/ICWSM/article/view/7279), [NSF PAR full text](https://par.nsf.gov/servlets/purl/10206971)
- **Haroon (2026), "When Benchmarks Mislead: Shortcut Learning, Length Confounds, and the Limits of Cross-Dataset Generalization in Multilingual Fake News and Sarcasm Detection", arXiv 2607.14131 [V]** (preprint, single author, no venue listed).
  - Setup: zero-shot cross-dataset transfer with XLM-R against TF-IDF+LR/SVM, covering WELFake↔ISOT (English), Ax-to-Grind↔Notri-Fact (Urdu), and sarcasm.
  - In Ax-to-Grind, fake articles average about 3.4 times as many words as real ones.
  - Ax-to-Grind→Notri-Fact transfer collapses to macro-F1 = 0.005, while the reverse direction reaches F1 = 0.771.
  - It proposes a diagnostic protocol: class-conditional length analysis, bidirectional transfer asymmetry, and inspection of predicted-label collapse.
  - Its search snippet says ISOT's real articles all come from Reuters, while its fake articles come from flagged sites. A model can therefore learn the outlet as the "real" marker.
  - Source: [arXiv](https://arxiv.org/abs/2607.14131)
- **Zhu, Sheng, Cao, Li, Wang & Zhuang (2022), "Generalizing to the Future: Mitigating Entity Bias in Fake News Detection" (ENDEF), SIGIR 2022, arXiv 2204.09484** [V for title/venue/content; author list from memory **[?]**, verify].
  - It is a temporal-split diagnosis of an entity shortcut: 97% of 2010–2017 items mentioning "Donald Trump" were real, but only 33% in 2018.
  - Models trained on the past therefore misclassify the future.
  - The fix is causal: model the entity and content effects separately, then remove the entity's direct effect at inference.
  - Sources: [arXiv](https://arxiv.org/abs/2204.09484), [FaKnow docs](https://faknow.readthedocs.io/en/latest/user_guide/model/content_based/ENDEF.html)
- **Murayama, Wakamiya & Aramaki (2021), "Mitigation of Diachronic Bias in Fake News Detection Dataset", W-NUT 2021, arXiv 2108.12601** [V title/ID via search; authors/venue **[?]**]. It addresses the temporal (diachronic) bias of entities and phrases specific to a period. Source: [arXiv](https://arxiv.org/abs/2108.12601)
- **Horne, Nørregaard & Adalı (2019), "Robust Fake News Detection Over Time and Attack", ACM TIST 11(1), DOI 10.1145/3363818 [M].** It evaluates news-reliability classifiers on temporally later data and under adversarial attack. It is an early temporal-shift evaluation for misinformation. [DOI](https://doi.org/10.1145/3363818)
- **Hasan, Roy & Nafis (2025), "Generalization Gaps in Political Fake News Detection: An Empirical Study on the LIAR Dataset", arXiv 2512.18533 [V]** (preprint).
  - Tree ensembles exceed 99% train accuracy but drop to about 25% test accuracy, which the authors attribute to lexical memorization.
  - Linear SVM (0.624 accuracy) roughly matches RoBERTa (0.620).
  - Fine-grained weighted F1 stays at or below 0.32.
  - Source: [arXiv](https://arxiv.org/abs/2512.18533)
- **Su, Cardie & Nakov (2024), "Adapting Fake News Detection to the Era of Large Language Models", Findings of NAACL 2024, arXiv 2311.04917** [M; venue **[?]**].
  - It covers train/test shifts between human-written and machine-generated/paraphrased real and fake news.
  - Detectors trained on human-written data show a bias toward flagging machine-generated text as fake. This is a "generator provenance" shortcut.
  - Source: [arXiv](https://arxiv.org/abs/2311.04917)
- **Pérez-Rosas, Kleinberg, Lefevre & Mihalcea (2018), "Automatic Detection of Fake News", COLING 2018, arXiv 1708.07104 [M].** It reports cross-domain (cross-topic) experiments showing performance drops when training and test domains differ. [ACL Anthology](https://aclanthology.org/C18-1287)
- **Cross-domain and cross-platform designs [?]** (verify IDs before citing):
  - Silva et al. (2021), "Embracing Domain Differences in Fake News: Cross-domain Fake News Detection using Multi-modal Data", AAAI 2021, [arXiv 2102.06314](https://arxiv.org/abs/2102.06314).
  - Nan et al. (2021), "MDFEND: Multi-domain Fake News Detection", CIKM 2021, [arXiv 2201.00987](https://arxiv.org/abs/2201.00987).
  - Both treat the domain as a shift axis and report per-domain results.

**General methodology for OOD splits and gap measurement**
- **Hupkes et al. (2023), "A taxonomy and review of generalization research in NLP", Nature Machine Intelligence 5:1161–1174, DOI 10.1038/s42256-023-00729-y, arXiv 2210.03050 [M].** It classifies generalization studies by motivation, generalization type, shift type (covariate, label, full), shift locus (train–test, finetune–test, etc.), and shift source (natural, synthetic, generated). It is useful for describing *which* shift a provenance split induces. [arXiv](https://arxiv.org/abs/2210.03050)
- **Koh et al. (2021), "WILDS: A Benchmark of in-the-Wild Distribution Shifts", ICML 2021, arXiv 2012.07421 [M].**
  - It standardizes domain-disjoint splits (OOD test domains) and reports the ID–OOD gap.
  - It recommends comparing an OOD test set against an ID test set drawn from the training domains, so that domain shift is separated from finite-sample effects.
  - Includes CivilComments (text, subgroup shift) and Amazon (user shift).
  - Source: [arXiv](https://arxiv.org/abs/2012.07421)
- **Gulrajani & Lopez-Paz (2021), "In Search of Lost Domain Generalization" (DomainBed), ICLR 2021, arXiv 2007.01434 [M].** It shows that leave-one-domain-out results depend heavily on the model-selection protocol (training-domain validation vs. oracle). Careful ERM matches most DG methods. Lesson: the gap is only meaningful when hyperparameters are not tuned on the held-out source. [arXiv](https://arxiv.org/abs/2007.01434)
- **Hendrycks, Liu, Wallace, Dziedzic, Krishnan & Song (2020), "Pretrained Transformers Improve Out-of-Distribution Robustness", ACL 2020, DOI 10.18653/v1/2020.acl-main.244 [M].** It builds OOD splits from naturally shifted dataset pairs, such as different review sources. Pretrained transformers shrink but do not close the ID–OOD gap. [ACL Anthology](https://aclanthology.org/2020.acl-main.244)
- **Yang et al. (2023), "GLUE-X: Evaluating NLU Models from an Out-of-distribution Generalization Perspective", Findings of ACL 2023, arXiv 2211.08073** [M; venue **[?]**]. It is a cross-dataset OOD benchmark for NLU and reports substantial ID–OOD drops across many models. [arXiv](https://arxiv.org/abs/2211.08073)
- **Taori et al. (2020), "Measuring Robustness to Natural Distribution Shifts in Image Classification", NeurIPS 2020, arXiv 2007.00644 [M]** defines *effective robustness*: OOD accuracy above what a baseline ID→OOD linear fit predicts. **Miller et al. (2021), "Accuracy on the Line", ICML 2021, arXiv 2107.04649 [M]** shows that ID and OOD accuracy are often strongly linearly correlated (probit scale) across models. Gap-as-difference should therefore be read against this trend. A model can have a large raw gap yet be "on the line". Sources: [Taori](https://arxiv.org/abs/2007.00644), [Miller](https://arxiv.org/abs/2107.04649)

### Inferences
- A complete protocol for provenance diagnosis has four parts:
  - (a) random split vs. source-disjoint split (group k-fold by outlet);
  - (b) leave-one-dataset-out across several corpora, reported for both transfer directions, since asymmetry is itself diagnostic;
  - (c) a temporal split (train ≤ t, test > t);
  - (d) a cross-platform split where data allow (e.g., news articles → tweets).
- Report the gap in three ways: absolute (ID − OOD), relative ((ID − OOD)/ID), and effective robustness against a baseline fit across several models.
- Select hyperparameters only on training-source validation, following DomainBed.
- Shrinking the source-disjoint gap is necessary but not sufficient. A model can still exploit cues shared by *all* reliable outlets, such as wire-service style. Sections 2–5 address this.

### Gaps
- No verified, standardized "generalization gap" metric is specific to misinformation. Papers report raw drops inconsistently.
- I could not verify a canonical leave-one-event-out rumour study (PHEME tradition, e.g., Zubiaga et al.) within the budget. A Kochkina et al. ECIR 2023 rumour-generalisability study and Hoy & Koulouri (2022, IEEE BigData) "Exploring the generalisability of fake news detection models" are likely relevant but **unverified**.
- Cross-platform transfer (articles ↔ social posts) is rarely evaluated as a dedicated split. I found no strong primary source.

---

## 2. Probing representations for provenance (diagnostic classifiers, control tasks, INLP/amnesic probing, LEACE)

### Takeaway
Linear and MLP probes can test whether a detector's representations encode source or dataset identity. Control tasks or MDL are needed to separate what the representation encodes from what the probe memorizes. Concept-erasure methods (INLP, R-LACE, LEACE) plus *amnesic* evaluation turn the probe into a causal test: remove the source information and check whether veracity accuracy collapses. Probes are correlational and can be unreliable, so negative and positive results both need care.

### Cited Findings
- **Belinkov (2022), "Probing Classifiers: Promises, Shortcomings, and Advances", Computational Linguistics 48(1):207–219, DOI 10.1162/coli_a_00422, arXiv 2102.12452 [M].** This is the standard survey. Main critiques:
  - Probe accuracy ≠ use by the model, i.e., correlational vs. causal.
  - The choice of probe complexity matters.
  - Baselines and controls are needed.
  - It recommends causal interventions (amnesic probing, counterfactual representations).
  - Source: [ACL Anthology](https://aclanthology.org/2022.cl-1.7)
- **Hewitt & Liang (2019), "Designing and Interpreting Probes with Control Tasks", EMNLP-IJCNLP 2019, DOI 10.18653/v1/D19-1275, arXiv 1909.03368 [M].** It defines *selectivity* = probe accuracy on the linguistic task minus accuracy on a control task that assigns random but consistent labels to word types. High-capacity probes can reach high accuracy on control tasks too. Report selectivity, not raw accuracy. [ACL Anthology](https://aclanthology.org/D19-1275)
- **Voita & Titov (2020), "Information-Theoretic Probing with Minimum Description Length", EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.14, arXiv 2003.12298 [M].** It replaces accuracy with codelength, which captures how *easily* a property can be extracted. It is more stable across probe hyperparameters than accuracy. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.14)
- **Elazar & Goldberg (2018), "Adversarial Removal of Demographic Attributes from Text Data", EMNLP 2018, DOI 10.18653/v1/D18-1002 [M].** After adversarial training to remove an attribute, a post-hoc probe can still recover it well above chance. This warns that adversarial "source-blind" training may not remove provenance information. [ACL Anthology](https://aclanthology.org/D18-1002)
- **Ravfogel, Elazar, Gonen, Twiton & Goldberg (2020), "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection" (INLP), ACL 2020, DOI 10.18653/v1/2020.acl-main.647, arXiv 2004.07667 [M].** It repeatedly trains linear classifiers for a protected attribute and projects representations onto their nullspace until the attribute is linearly unpredictable. [ACL Anthology](https://aclanthology.org/2020.acl-main.647)
- **Elazar, Ravfogel, Jacovi & Goldberg (2021), "Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals", TACL 9:160–175, DOI 10.1162/tacl_a_00359, arXiv 2006.00995 [M].** It removes a property with INLP and measures the change in the *model's own task behavior*. A property can be highly decodable yet unused, and vice versa. It includes control removals of random directions of equal rank. [ACL Anthology](https://aclanthology.org/2021.tacl-1.10)
- **Ravfogel, Twiton, Goldberg & Cotterell (2022), "Linear Adversarial Concept Erasure" (R-LACE), ICML 2022, arXiv 2201.12091 [M].** It is a minimax rank-k projection that removes a concept more efficiently than INLP. [arXiv](https://arxiv.org/abs/2201.12091)
- **Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff & Biderman (2023), "LEACE: Perfect Linear Concept Erasure in Closed Form", NeurIPS 2023, arXiv 2306.03819 [M].**
  - It gives a closed-form erasure that provably prevents *all* linear classifiers from detecting the concept while changing representations as little as possible (least-squares).
  - "Concept scrubbing" applies it at every layer of an LM.
  - Guarantees are *linear only*: nonlinear probes may still recover the concept.
  - Source: [arXiv](https://arxiv.org/abs/2306.03819)
- **Kumar, Tan & Sharma (2022), "Probing Classifiers are Unreliable for Concept Removal and Detection", NeurIPS 2022, arXiv 2207.04153** [M; authors **[?]**]. When the concept is correlated with the main-task label (exactly the provenance↔label case), probe-based removal can also remove task-relevant features, or fail to remove the concept. [arXiv](https://arxiv.org/abs/2207.04153)
- **Liu & He (2025), "A Decade's Battle on Dataset Bias: Are We There Yet?", ICLR 2025 (oral), arXiv 2403.08632 [V].**
  - This is the modern revival of "Name That Dataset". A network identifies which of three large web datasets (YFCC, CC, DataComp) an image came from with 84.7% held-out accuracy.
  - A linear probe on self-supervised MAE features reaches about 78.4%.
  - The learned features transfer, so the result is not mere memorization.
  - The approach carries over to text: probe whether frozen embeddings predict source/dataset.
  - Sources: [arXiv](https://arxiv.org/abs/2403.08632), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/66772e6aa61e54ae16443ae1d78a7319-Abstract-Conference.html)
- **Torralba & Efros (2011), "Unbiased Look at Dataset Bias", CVPR 2011, DOI 10.1109/CVPR.2011.5995347 [M].** The original "Name That Dataset" game: classifiers identify the source dataset of an image well above chance, and cross-dataset generalization drops. [IEEE DOI](https://doi.org/10.1109/CVPR.2011.5995347)
- **Baly, Karadzhov, Alexandrov, Glass & Nakov (2018), "Predicting Factuality of Reporting and Bias of News Media Sources", EMNLP 2018, DOI 10.18653/v1/D18-1389 [M].** It shows that source-level factuality and bias are predictable from a source's articles and metadata. This confirms text carries outlet-level signal, which is useful as a positive control for a source probe. [ACL Anthology](https://aclanthology.org/D18-1389)

### Inferences
- A "provenance probe" protocol for a misinformation detector:
  1. Freeze the fine-tuned encoder. Train linear (and small MLP) probes to predict outlet ID, dataset ID, and collection year. Report selectivity against a control task (random consistent labels per outlet) and/or MDL.
  2. Compare with probes on the *pre-trained*, not fine-tuned, encoder. If fine-tuning *increases* provenance decodability, the model may have amplified the shortcut.
  3. Erase source with LEACE or INLP and re-evaluate veracity accuracy (amnesic test). Include equal-rank random-direction controls.
  4. Because source and label are correlated, follow Kumar et al.: erasure that drops accuracy may be removing genuine content signal. Interpret it alongside the source-disjoint results from Section 1.
- I found no verified paper that applies LEACE/INLP/amnesic probing specifically to source identity in fake-news detectors. This looks like an open methodological niche (see Gaps).

### Gaps
- No verified study probes fine-tuned fake-news detectors for outlet/dataset identity using control tasks or LEACE. Searches did not surface one, but this is not proof of absence.
- Nonlinear erasure has weaker guarantees, and no standard exists for applying it to provenance.

---

## 3. Feature attribution and explainability (LIME, SHAP, IG, attention debate, Clever Hans/SpRAy, explainable fake-news detection)

### Takeaway
Attributions are useful for *generating hypotheses* about shortcuts, such as URL tokens, "$", outlet names, datelines like "(Reuters)", and named entities. Their reliability for *detecting unknown* shortcuts is limited. Methods disagree with each other, and benchmark protocols with planted shortcuts show many popular configurations fail. Attributions should be validated with faithfulness tests (ERASER-style deletion) or synthetic-shortcut protocols before conclusions are drawn.

### Cited Findings
**Core methods**
- **Ribeiro, Singh & Guestrin (2016), "'Why Should I Trust You?': Explaining the Predictions of Any Classifier" (LIME), KDD 2016, DOI 10.1145/2939672.2939778, arXiv 1602.04938 [M].**
  - Local surrogate linear models on perturbed inputs.
  - The original paper includes a text example in which a classifier for the 20 Newsgroups dataset relied on header/e-mail artifacts, an early "provenance shortcut" exposed by explanation.
  - Source: [arXiv](https://arxiv.org/abs/1602.04938)
- **Lundberg & Lee (2017), "A Unified Approach to Interpreting Model Predictions" (SHAP), NeurIPS 2017, arXiv 1705.07874 [M].** Shapley-value additive attributions. KernelSHAP is model-agnostic. [arXiv](https://arxiv.org/abs/1705.07874)
- **Sundararajan, Taly & Yan (2017), "Axiomatic Attribution for Deep Networks" (Integrated Gradients), ICML 2017, arXiv 1703.01365 [M].** Path integral of gradients from a baseline. It satisfies sensitivity and implementation invariance. Results depend on the baseline choice. [arXiv](https://arxiv.org/abs/1703.01365)
- **Jain & Wallace (2019), "Attention is not Explanation", NAACL 2019, DOI 10.18653/v1/N19-1357 [M].** Attention weights correlate weakly with gradient/leave-one-out importance, and alternative attention distributions can yield the same predictions. [ACL Anthology](https://aclanthology.org/N19-1357)
- **Wiegreffe & Pinter (2019), "Attention is not not Explanation", EMNLP-IJCNLP 2019, DOI 10.18653/v1/D19-1002 [M].** A rebuttal: whether attention counts as explanation depends on the definition. It proposes tests (uniform-weights baseline, variance across seeds, diagnostic MLP, adversarial training) and shows that adversarial attention distributions do not perform equally well when trained end-to-end. [ACL Anthology](https://aclanthology.org/D19-1002)
- **DeYoung et al. (2020), "ERASER: A Benchmark to Evaluate Rationalized NLP Models", ACL 2020, DOI 10.18653/v1/2020.acl-main.408 [M].** It defines *comprehensiveness* (the drop when the rationale is removed) and *sufficiency* (performance when only the rationale is kept) as faithfulness metrics. [ACL Anthology](https://aclanthology.org/2020.acl-main.408)
- **Adebayo et al. (2018), "Sanity Checks for Saliency Maps", NeurIPS 2018, arXiv 1810.03292 [M].** Some saliency methods are nearly invariant to model-parameter or label randomization, so they cannot be explaining the model. [arXiv](https://arxiv.org/abs/1810.03292)

**Detecting shortcuts with attributions**
- **Lapuschkin, Wäldchen, Binder, Montavon, Samek & Müller (2019), "Unmasking Clever Hans predictors and assessing what machines really learn", Nature Communications 10:1096, DOI 10.1038/s41467-019-08987-4, arXiv 1902.10178 [M].**
  - It introduces *Spectral Relevance Analysis (SpRAy)*: spectral clustering of LRP heatmaps across a dataset to find clusters of prediction strategies.
  - It found a PASCAL VOC "horse" classifier relying on a source-tag/copyright watermark. That is literally a provenance shortcut.
  - Source: [Nature Comms](https://doi.org/10.1038/s41467-019-08987-4)
- **Bastings, Ebert, Zablotskaia, Sandholm & Filippova (2022), "'Will You Find These Shortcuts?' A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification", EMNLP 2022, pp. 976–991, arXiv 2111.07367 [V].**
  - Planted synthetic shortcuts create ground truth.
  - Several popular salience configurations perform poorly even on simple shortcuts.
  - On BERT, Gradient L2 beat Gradient×Input, IG and LIME on precision@k.
  - The authors recommend running the protocol per task and model.
  - Sources: [ACL Anthology](https://aclanthology.org/2022.emnlp-main.64), [Google Research blog](https://research.google/blog/will-you-find-these-shortcuts/)
- **Adebayo, Muelly, Abelson & Kim (2022), "Post hoc Explanations may be Ineffective for Detecting Unknown Spurious Correlation", ICLR 2022 [?]** (OpenReview ID unverified). Feature attributions, concept methods and training-point ranking often failed to reveal *unknown* spurious signals planted in training data, though they did better when the shortcut was known and visible. [OpenReview (verify ID)](https://openreview.net/forum?id=xNOVfCCvDpM)
- **Pezeshkpour, Jain, Wallace & Singh (2022), "Combining Feature and Instance Attribution to Detect Artifacts", Findings of ACL 2022, arXiv 2107.00323** [M; venue/ID **[?]**]. It combines saliency with influence-style training-instance attribution to find artifacts, and evaluates on planted and natural artifacts. [arXiv](https://arxiv.org/abs/2107.00323)

**Misinformation applications**
- **Shu, Cui, Wang, Lee & Liu (2019), "dEFEND: Explainable Fake News Detection", KDD 2019, DOI 10.1145/3292500.3330935 [M].** Sentence–comment co-attention gives explanations (top-k check-worthy sentences and comments) and is evaluated on FakeNewsNet (PolitiFact, GossipCop). Its explanations are attention-based, so the Jain–Wallace caveats apply. [DOI](https://doi.org/10.1145/3292500.3330935)
- **González-Silot, Montoro-Montarroso, Martínez Cámara & Gómez-Romero (2025), "Enhancing Disinformation Detection with Explainable AI and Named Entity Replacement", arXiv 2502.04863 [V]** (preprint).
  - SHAP reveals that disinformation classifiers rely on non-informative elements, such as "$", URLs and emoticons, and on named entities (example: "Rwanda").
  - Removing these elements and pseudo-anonymizing entities raised average performance on an *external* test set by 65.78%, without a significant internal drop. Whether that figure is relative or absolute is unclear from the abstract.
  - Sources: [arXiv](https://arxiv.org/abs/2502.04863), [HTML](https://arxiv.org/html/2502.04863v1)
- Misinformation detection with LLMs and explainability (2025), arXiv 2510.18918 [V for content snippet only; authors unverified]. SHAP and LIME agree on core cue words ("vaccine", "hoax", "fake"). SHAP emphasizes globally recurrent cues, while LIME emphasizes context-specific ones. [arXiv](https://arxiv.org/pdf/2510.18918)
- Two further results came only from search snippets [V snippet only; titles/authors unverified]:
  - A Portuguese fake-news study (Journal of the Brazilian Computer Society) found that deleting the words LIME/IG ranked most important had limited impact on classifier confidence. This is a faithfulness failure of lexical explanations. [JBCS](https://journals-sol.sbc.org.br/index.php/jbcs/article/download/5787/3740/35592)
  - A TU Delft fact-checking thesis found no consensus among LIME, KernelSHAP and IG. [TU Delft repository](https://repository.tudelft.nl/file/File_a4e6d1f3-217b-4d6b-a5d3-394fefc012b3)

### Inferences
- Recommended use for provenance diagnosis:
  1. Aggregate attributions globally (mean |SHAP| per token type, or SpRAy-style clustering of explanations) and check whether top features are provenance markers: outlet names, datelines ("WASHINGTON (Reuters) -"), bylines, URLs, boilerplate, emoji, or the length/casing of titles.
  2. Confirm each candidate with an *intervention*: delete or mask the marker, then measure the accuracy drop and label flip rate (ERASER comprehensiveness). Do not trust the heatmap alone.
  3. Calibrate the attribution method with a Bastings-style planted shortcut (e.g., insert a fake outlet tag correlated with the label) before using it on real data.
- Attention-based "explainable" detectors like dEFEND should not be taken as evidence of content-based reasoning without those faithfulness checks.

### Gaps
- I found no peer-reviewed, high-profile study that systematically applies SpRAy-style global clustering of explanations to fake-news detectors. The SHAP/LIME misinformation literature I found consists mostly of preprints and theses.
- The ISOT "(Reuters)" dateline shortcut is widely discussed informally. I verified only the Haroon 2026 statement on source composition, not a dedicated attribution study.

---

## 4. Artifact statistics and shallow/partial-input baselines (PMI, z-statistics, competency problems, length/punctuation/casing)

### Takeaway
Before any deep diagnosis, compute token–label association statistics (PMI, or the Gardner et al. z-test against a uniform-conditional null) and fit "dumb" baselines: metadata-only, title-only, length/punctuation/casing-only, and claim-only for fact verification. If a shallow or partial-input baseline approaches the full model, the dataset admits a shortcut. Misinformation benchmarks often fail this test.

### Cited Findings
- **Gururangan, Swayamdipta, Levy, Schwartz, Bowman & Smith (2018), "Annotation Artifacts in Natural Language Inference Data", NAACL 2018, DOI 10.18653/v1/N18-2017 [M].**
  - A hypothesis-only fastText classifier gets about 67% on SNLI and about 53% on MNLI, against a 33% chance baseline.
  - PMI between words and labels reveals cue words ("not", "nobody" → contradiction; generic words → entailment).
  - Proposes "hard" subsets on which the hypothesis-only model fails.
  - Source: [ACL Anthology](https://aclanthology.org/N18-2017)
- **Poliak, Naradowsky, Haldar, Rudinger & Van Durme (2018), "Hypothesis Only Baselines in Natural Language Inference", *SEM 2018, DOI 10.18653/v1/S18-2023 [M].** Partial-input baselines beat majority class on many of 10 NLI datasets. [ACL Anthology](https://aclanthology.org/S18-2023)
- **Gardner, Merrill, Dodge, Peters, Ross, Singh & Smith (2021), "Competency Problems: On Finding and Removing Artifacts in Language Data", EMNLP 2021, DOI 10.18653/v1/2021.emnlp-main.135, arXiv 2104.08646 [M].**
  - For "competency problems", no single feature should be informative of the label on its own, so any simple feature with p(y|x_i) ≠ uniform is a spurious correlation.
  - They propose a hypothesis test: a one-sided binomial z-statistic of p̂(y|x_i) against p0 = 1/|Y|, plotted against feature count with a Bonferroni-corrected significance curve.
  - They argue that local edits (contrast sets) are needed because removing all artifacts by filtering is infeasible.
  - Source: [ACL Anthology](https://aclanthology.org/2021.emnlp-main.135)
- **Schuster, Shah, Yeo, Roberto Filizola Ortiz, Santus & Barzilay (2019), "Towards Debiasing Fact Verification Models", EMNLP-IJCNLP 2019, DOI 10.18653/v1/D19-1341** [M; author list **[?]**].
  - A claim-only model on FEVER, ignoring the evidence, achieves high accuracy from cue n-grams such as "not", "only" and "yet" (LMI analysis).
  - The authors build a symmetric test set in which claim-only cues are uninformative, and accuracy drops.
  - This is the fact-verification analogue of hypothesis-only.
  - Source: [ACL Anthology](https://aclanthology.org/D19-1341)
- **Hansen, Hansen, Alstrup, Simonsen & Lioma (2021), "Automatic Fake News Detection: Are Models Learning to Reason?", ACL-IJCNLP 2021 (short), DOI 10.18653/v1/2021.acl-short.12** [M; authors **[?]**]. On real-world fact-checking datasets (MultiFC, Snopes), evidence-only or claim-only models perform close to claim+evidence models. Models do not appear to reason over claim–evidence relations. [ACL Anthology](https://aclanthology.org/2021.acl-short.12)
- **Pelrine, Danovitch & Rabbany (2021), "The Surprising Performance of Simple Baselines for Misinformation Detection", WWW 2021, DOI 10.1145/3442381.3450111, arXiv 2104.06952 [M].** Off-the-shelf fine-tuned transformers without social context or other "advanced" features match or beat many specialized misinformation methods. They argue for strong simple baselines and better evaluation. [arXiv](https://arxiv.org/abs/2104.06952)
- **Horne & Adalı (2017), "This Just In: Fake News Packs a Lot in Title, Uses Simpler, Repetitive Content in Text Body, More Similar to Satire than Real News", ICWSM workshop (NECO) 2017, arXiv 1703.09398 [M].** Stylistic features (title length, proper nouns, lexical simplicity) separate fake from real. This shows how source-style differences make shallow features predictive. [arXiv](https://arxiv.org/abs/1703.09398)
- **Rashkin, Choi, Jang, Volkova & Choi (2017), "Truth of Varying Shades: Analyzing Language in Fake News and Political Fact-Checking", EMNLP 2017, DOI 10.18653/v1/D17-1317 [M].** The lexicon-level analysis of hoax, satire and propaganda vs. trusted news partly reflects outlet type. Its reliability classifier generalized worse to unseen sources than to seen ones (verify details). [ACL Anthology](https://aclanthology.org/D17-1317)
- **Haroon (2026) [V]**: class-conditional length analysis as a cheap diagnostic, e.g., fake articles about 3.4× longer in Ax-to-Grind. [arXiv](https://arxiv.org/abs/2607.14131)
- **Zhou et al. (2021) [V]**: recommends a simple model as a difficulty/bias probe during dataset construction. [ACL Anthology](https://aclanthology.org/2021.eacl-main.211)
- **McCoy, Pavlick & Linzen (2019), "Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference" (HANS), ACL 2019, DOI 10.18653/v1/P19-1334 [M].** Construct a targeted challenge set in which a known heuristic (lexical overlap) predicts the wrong label. Models trained on MNLI drop near or below chance on non-entailment. [ACL Anthology](https://aclanthology.org/P19-1334)
- **Thibault et al. (2024/2025), "A Guide to Misinformation Detection Data and Evaluation", arXiv 2411.05060 (v5 Aug 2025) [V].** It surveys 75 misinformation datasets and assesses 36 claim and 9 paragraph datasets for flaws, including spurious correlations and ambiguous or unassessable items (a "particularly severe" issue). It proposes Evaluation Quality Assurance (EQA). Authors include K. Pelrine, R. Rabbany and J.-F. Godbout. [arXiv](https://arxiv.org/abs/2411.05060)

### Inferences
- A minimal "shallow-feature audit" battery for a provenance study:
  - (i) length only (characters, tokens), punctuation/casing/emoji counts, URL presence;
  - (ii) title only;
  - (iii) first or last 20 tokens only, which captures datelines and boilerplate;
  - (iv) metadata only (domain, date);
  - (v) TF-IDF+LR on the full text;
  - (vi) the z-statistic plot of unigrams/bigrams vs. label, with outlet names and boilerplate highlighted.
- Report each baseline's accuracy as a fraction of the full model's.
- For claim-level datasets, add claim-only and evidence-only baselines (Schuster; Hansen).

### Gaps
- No verified paper applies the Gardner et al. z-statistic plot to fake-news corpora specifically. It is straightforward to apply but undocumented.

---

## 5. Counterfactual and perturbation tests (contrast sets, CheckList, CAD, LLM style transfer such as SheepDog/AdStyle, metamorphic testing)

### Takeaway
Intervene on the suspected cue while holding veracity fixed, or the reverse, and measure prediction changes. For provenance, the key manipulations are: (a) restyle fake news into mainstream or "reliable-outlet" style, and reliable news into tabloid style; (b) remove or swap source markers such as datelines, bylines and boilerplate; (c) swap entities. Recent LLM-based work shows style rewrites alone can cut detector F1 by up to 38%.

### Cited Findings
**Misinformation-specific**
- **Wu, Guo & Hooi (2024), "Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks" (SheepDog), KDD 2024 (Barcelona), arXiv 2310.10830** [V; DOI 10.1145/3637528.3671977 **[?]**].
  - LLM rewrites of fake news in the style of reliable outlets ("camouflage") cut state-of-the-art text detectors' F1 by up to 38%.
  - SheepDog combines (1) LLM-generated reframings in diverse styles, (2) a style-agnostic training objective enforcing consistent veracity predictions across reframings, and (3) content-focused veracity attributions distilled from an LLM.
  - Evaluated on three benchmarks (PolitiFact, GossipCop, LUN per the paper) across backbones.
  - The *attack itself is a diagnostic*: a large drop under content-preserving style rewriting shows reliance on source style.
  - Sources: [arXiv](https://arxiv.org/abs/2310.10830), [HTML v2](https://arxiv.org/html/2310.10830v2)
- **Park, Han, Lee & Cha (2024/2025), "Adversarial Style Augmentation via Large Language Model for Robust Fake News Detection" (AdStyle), arXiv 2406.11260 (v3 Apr 2025)** [V; peer-reviewed venue **[?]**].
  - Multi-round adversarial search over LLM style-conversion prompts that maximize detector confusion while preserving content, followed by retraining.
  - It explicitly aims to reduce reliance on "spurious style features".
  - Evaluated on PolitiFact, GossipCop and Constraint.
  - Source: [arXiv](https://arxiv.org/abs/2406.11260)
- **Wan, Wu, Luo, Zeng & Su (2025), "Truth over Tricks: Measuring and Mitigating Shortcut Learning in Misinformation Detection" (TruthOverTricks), arXiv 2506.02350** [V; venue **[?]**].
  - A unified paradigm with *intrinsic shortcut induction* (spurious correlations naturally present in benchmarks) and *extrinsic shortcut injection* (LLM-generated adversarial shortcut variants).
  - Seven detectors on 14 benchmarks plus two new datasets (NQ-Misinfo, Streaming-Misinfo) show severe degradation.
  - Its mitigation, SMF, is LLM-based augmentation by paraphrasing, factual summarization and sentiment normalization, improving robustness across 16 benchmarks.
  - Code: github.com/whr000001/TruthOverTricks. Source: [arXiv](https://arxiv.org/abs/2506.02350)
- **Chen, Yin, Cao, Zhan & Wang (2026), "Falsdo: Benchmarking Artifact-Controlled Multimodal Fake News Verification via Failure-Aligned Auditing", IJCAI-26, pp. 2474–2482, DOI 10.24963/ijcai.2026/275 [V].**
  - Multimodal, but the design pattern transfers. An *artifact-equalization* control group passes real images through the same inpainting backend and post-processing (JPEG Q=85), so low-level traces no longer separate classes.
  - Under control, Qwen3-VL drops 67.17→58.45% and RAMA 72.03→64.29%. Their DREA drops only 75.88→73.20%.
  - This is the multimodal analogue of equalizing provenance traces.
  - Source: [IJCAI](https://ijcai.org/proceedings/2026/275)
- **Chen & Shu (2024), "Can LLM-Generated Misinformation Be Detected?", ICLR 2024, arXiv 2309.13788 [M].** LLM-generated misinformation with the same semantics as human-written misinformation is harder to detect, both for humans and detectors. It supports style and authorship as a confound. [arXiv](https://arxiv.org/abs/2309.13788)
- **Su, Cardie & Nakov (2024) [M]**: human vs. LLM-paraphrased variants of real and fake news as a perturbation test. See Section 1. [arXiv](https://arxiv.org/abs/2311.04917)

**General methodology**
- **Gardner et al. (2020), "Evaluating Models' Local Decision Boundaries via Contrast Sets", Findings of EMNLP 2020, DOI 10.18653/v1/2020.findings-emnlp.117, arXiv 2004.02709 [M].**
  - Experts make small, label-changing edits to test instances.
  - Model performance on contrast sets was up to about 25% lower than on the originals across 10 datasets.
  - It introduces *contrast consistency*: all instances in a contrast set must be predicted correctly.
  - Source: [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.117)
- **Kaushik, Hovy & Lipton (2020), "Learning the Difference that Makes a Difference with Counterfactually-Augmented Data", ICLR 2020, arXiv 1909.12434 [M].** Humans minimally edit IMDb reviews and SNLI pairs to flip the label. Models trained on original data fail on the revised data, and CAD-trained models rely less on spurious features. [arXiv](https://arxiv.org/abs/1909.12434) **Kaushik, Setlur, Hovy & Lipton (2021), "Explaining the Efficacy of Counterfactually Augmented Data", ICLR 2021, arXiv 2010.02114 [M]** frames CAD through causal vs. non-causal features and adding noise to non-causal spans. [arXiv](https://arxiv.org/abs/2010.02114)
- **Ribeiro, Wu, Guestrin & Singh (2020), "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020 (Best Paper), DOI 10.18653/v1/2020.acl-main.442 [M].**
  - It defines three test types: Minimum Functionality Tests, *Invariance* (INV) tests (label-preserving perturbations must not change the prediction), and Directional Expectation tests.
  - Provenance applies directly: INV tests that strip or swap outlet markers.
  - Source: [ACL Anthology](https://aclanthology.org/2020.acl-main.442)
- **Ribeiro, Singh & Guestrin (2018), "Semantically Equivalent Adversarial Rules for Debugging NLP Models" (SEARs), ACL 2018, DOI 10.18653/v1/P18-1079 [M].** Paraphrase rules that flip predictions reveal brittle reliance on surface form. [ACL Anthology](https://aclanthology.org/P18-1079)
- **Metamorphic testing.** It derives test oracles from *relations* between outputs on transformed inputs (e.g., f(x) = f(T(x)) for a veracity-preserving T).
  - **Ma, Wang & Liu (2020), "Metamorphic Testing and Certified Mitigation of Fairness Violations in NLP Models", IJCAI 2020, DOI 10.24963/ijcai.2020/64** [M; **[?]** verify DOI]. [IJCAI](https://www.ijcai.org/proceedings/2020/64)
  - **Chen et al. (2018), "Metamorphic Testing: A Review of Challenges and Opportunities", ACM Computing Surveys 51(1), DOI 10.1145/3143561** [M; **[?]**]. [DOI](https://doi.org/10.1145/3143561)
  - CheckList INV tests are metamorphic relations in practice.
- **Wang & Culotta (2021), "Robustness to Spurious Correlations in Text Classification via Automatically Generated Counterfactuals", AAAI 2021, arXiv 2012.10040 [M].** It identifies likely-causal terms, generates counterfactuals by antonym substitution, and evaluates on counterfactual test sets. [arXiv](https://arxiv.org/abs/2012.10040)

### Inferences
- A provenance perturbation suite for fake-news detectors:
  - **INV-source**: delete datelines, bylines, outlet names, URLs and boilerplate. The prediction should not change.
  - **INV-style**: LLM-restyle fake→"Reuters/AP style" and real→"tabloid style" while preserving claims, measured as the attack success rate and the F1 drop (SheepDog/AdStyle protocol).
  - **INV-entity**: swap named entities for same-type placeholders (ENDEF; González-Silot).
  - **DIR-content**: minimally edit a factual claim so it becomes false (contrast set). The prediction *should* change.
- Report the flip rate under INV and contrast consistency under DIR, by source.
- Caveat: LLM rewriting may itself change veracity-relevant content. Human or NLI-based validation of content preservation is required.

### Gaps
- No standard, human-validated contrast set for news-article veracity was found.
- How well LLM rewriting preserves content in SheepDog/AdStyle is model-judged. I did not verify how they validate this.

---

## 6. Training-dynamics and data diagnostics (dataset cartography, influence functions / data attribution, "Name that dataset")

### Takeaway
Training-dynamics maps flag "easy-to-learn" examples, which are often artifact-carrying. Influence and data-attribution methods trace a prediction back to the training examples responsible, for example all items from one outlet. A source-identification classifier ("Name that dataset/outlet") measures how much provenance signal is available at all. Influence functions are fragile for deep networks, so scalable approximations such as TracIn and TRAK, or ablation, are preferred.

### Cited Findings
- **Swayamdipta, Schwartz, Lourie, Wang, Hajishirzi, Smith & Choi (2020), "Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics", EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.746, arXiv 2009.10795 [M].**
  - For each example it computes *confidence* (the mean probability of the gold label across epochs) and *variability* (its standard deviation), plus correctness.
  - It defines easy-to-learn, ambiguous and hard-to-learn regions.
  - Training on ambiguous examples improves OOD generalization, and hard-to-learn regions surface label errors.
  - Source: [ACL Anthology](https://aclanthology.org/2020.emnlp-main.746)
- **Toneva et al. (2019), "An Empirical Study of Example Forgetting during Deep Neural Network Learning", ICLR 2019, arXiv 1812.05159 [M]**: forgetting events. **Pleiss et al. (2020), "Identifying Mislabeled Data using the Area Under the Margin Ranking" (AUM), NeurIPS 2020, arXiv 2001.10528 [M].** Both are complementary per-example dynamics. Sources: [Toneva](https://arxiv.org/abs/1812.05159), [Pleiss](https://arxiv.org/abs/2001.10528)
- **Koh & Liang (2017), "Understanding Black-box Predictions via Influence Functions", ICML 2017 (Best Paper), arXiv 1703.04730 [M].** It approximates the effect of up-weighting or removing a training point on a test loss via Hessian-inverse-vector products. [arXiv](https://arxiv.org/abs/1703.04730)
- **Basu, Pope & Feizi (2021), "Influence Functions in Deep Learning Are Fragile", ICLR 2021, arXiv 2006.14651 [M].** Influence estimates in deep, non-convex networks can be inaccurate and depend on depth, width, regularization and architecture. [arXiv](https://arxiv.org/abs/2006.14651)
- **Pruthi, Liu, Kale & Sundararajan (2020), "Estimating Training Data Influence by Tracing Gradient Descent" (TracIn), NeurIPS 2020, arXiv 2002.08484 [M].** [arXiv](https://arxiv.org/abs/2002.08484) **Park, Georgiev, Ilyas, Leclerc & Madry (2023), "TRAK: Attributing Model Behavior at Scale", ICML 2023, arXiv 2303.14186 [M].** [arXiv](https://arxiv.org/abs/2303.14186) **Grosse et al. (2023), "Studying Large Language Model Generalization with Influence Functions", arXiv 2308.03296 [M]** scales EK-FAC influence to LLMs. [arXiv](https://arxiv.org/abs/2308.03296)
- **Han, Wallace & Tsvetkov (2020), "Explaining Black Box Predictions and Unveiling Data Artifacts through Influence Functions", ACL 2020, DOI 10.18653/v1/2020.acl-main.492 [M].** Influence functions on BERT for sentiment and NLI reveal that predictions on HANS-type examples are supported by training examples sharing lexical-overlap artifacts. It quantifies artifact reliance through the training data. [ACL Anthology](https://aclanthology.org/2020.acl-main.492)
- **Torralba & Efros (2011) [M]** and **Liu & He (2025) [V]**: the "Name that dataset" paradigm (Section 2). Sources: [DOI](https://doi.org/10.1109/CVPR.2011.5995347), [arXiv](https://arxiv.org/abs/2403.08632)
- **Utama, Moosavi & Gurevych (2020), "Towards Debiasing NLU Models from Unknown Biases", EMNLP 2020, arXiv 2009.12303 [M]** and **Sanh, Wolf, Belinkov & Rush (2021), "Learning from Others' Mistakes: Avoiding Dataset Biases without Modeling Them", ICLR 2021, arXiv 2012.01300 [M].** A shallow or weak model trained briefly, or a limited-capacity model, captures the "easy", likely-biased examples automatically. This serves as a *bias detector* when the shortcut is unknown. Sources: [Utama](https://arxiv.org/abs/2009.12303), [Sanh](https://arxiv.org/abs/2012.01300)
- **Liu et al. (2021), "Just Train Twice: Improving Group Robustness without Training Group Information" (JTT), ICML 2021, arXiv 2107.09044 [M].** It uses the error set of an ERM model as a proxy for minority or "shortcut-violating" groups. [arXiv](https://arxiv.org/abs/2107.09044)
- **Ravuru & Srivastava (2026), "UNMASK: Discovering and Causally Verifying Spurious Shortcuts in Text Classifiers", COLM 2026, arXiv 2608.09209 [V].**
  - An automated pipeline generates candidate surface patterns as executable boolean expressions, validates them statistically with independent replication, and confirms causal dependence with counterfactual interventions.
  - Confirmed features then define groups for Deep Feature Reweighting.
  - It recovered 9/10 known features on BERT-MNLI and improved HANS by up to 12.58 points. On CivilComments-WILDS it matched hand-labeled DFR at 70.1% worst-group accuracy.
  - No misinformation datasets are used, but it applies directly.
  - Source: [arXiv](https://arxiv.org/abs/2608.09209)

### Inferences
- Data-side protocol:
  - Train a source-ID classifier on the corpus. If outlets are near-perfectly identifiable *and* outlets are label-pure (each outlet entirely real or entirely fake), then the label is learnable from provenance alone.
  - Plot cartography maps colored by outlet. Shortcut sources should cluster in the easy-to-learn region.
  - Use TracIn/TRAK to check whether misclassified source-disjoint test items are most influenced by training items from stylistically similar outlets.
- "Label purity per source" (the fraction of each source's items in its majority label) is a simple, highly informative dataset statistic for provenance-shortcut risk. Many fake-news corpora are labeled at source level, giving purity of 1.0 by construction.

### Gaps
- No verified study applies dataset cartography or influence functions specifically to fake-news corpora with source-level analysis.
- No verified text-domain "Name that dataset" study across misinformation corpora was found.

---

## 7. Causal framing (spurious vs. causal features, causal inference for NLP, counterfactual invariance)

### Takeaway
Treat provenance (source S) as a confounder or proxy that correlates with label Y because of how the data were collected. A desirable detector is *counterfactually invariant* to interventions on S, or on S-driven style, that leave the veracity-relevant content fixed. The causal direction (whether content causes the label, or label and style share a cause) determines which invariance test and which regularizer is correct. Stress tests, i.e., perturbation tests, are the empirical counterpart.

### Cited Findings
- **Feder, Keith, Manzoor, Pryzant, Sridhar, Wood-Doughty, Eisenstein, Grimmer, Reichart, Roberts, Stewart, Veitch & Yang (2022), "Causal Inference in Natural Language Processing: Estimation, Prediction, Interpretation and Beyond", TACL 10:1138–1158, DOI 10.1162/tacl_a_00511, arXiv 2109.00725 [M].** It surveys text as treatment, outcome or confounder, and the link between causality and robustness (spurious correlations), fairness and interpretability. It argues that invariance to non-causal features is needed for robustness to distribution shift. [ACL Anthology](https://aclanthology.org/2022.tacl-1.66)
- **Veitch, D'Amour, Yadlowsky & Eisenstein (2021), "Counterfactual Invariance to Spurious Correlations: Why and How to Pass Stress Tests", NeurIPS 2021, arXiv 2106.00545 [M].**
  - It formalizes counterfactual invariance (CI) to a spurious factor Z.
  - The correct regularizer depends on the causal structure. In the *anti-causal* case (Y→X), enforce conditional independence f(X) ⊥ Z | Y. In the *causal* case (X→Y), enforce marginal independence f(X) ⊥ Z.
  - CI predictors are minimax-optimal across a family of shifts in the Z–Y association.
  - Source: [arXiv](https://arxiv.org/abs/2106.00545)
- **Joshi, Pan & He (2022), "Are All Spurious Features in Natural Language Alike? An Analysis through a Causal Lens", EMNLP 2022, arXiv 2210.14011 [M].** It distinguishes *irrelevant* features (p(y|x_i) should be uniform) from *necessary but insufficient* ones (e.g., negation in NLI). Removing the latter can hurt, so not every artifact is a shortcut to erase. [arXiv](https://arxiv.org/abs/2210.14011)
- **Eisenstein (2022), "Informativeness and Invariance: Two Perspectives on Spurious Correlations in Natural Language", NAACL 2022, DOI 10.18653/v1/2022.naacl-main.321, arXiv 2204.12708 [M].** It contrasts the "competency problem" view (no single feature should be informative) with the causal-invariance view, and argues that the two lead to different diagnostic and debiasing conclusions. [ACL Anthology](https://aclanthology.org/2022.naacl-main.321)
- **Wang & Culotta (2020), "Identifying Spurious Correlations for Robust Text Classification", Findings of EMNLP 2020, DOI 10.18653/v1/2020.findings-emnlp.308 [M].** It trains a classifier to distinguish spurious from genuine features using features of the features, e.g., treatment-effect estimates from matched sentences. [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.308)
- **Geirhos, Jacobsen, Michaelis, Zemel, Brendel, Bethge & Wichmann (2020), "Shortcut Learning in Deep Neural Networks", Nature Machine Intelligence 2:665–673, DOI 10.1038/s42256-020-00257-z, arXiv 2004.07780 [M].** It defines shortcuts as decision rules that perform well on standard benchmarks but fail to transfer under different test conditions. It recommends OOD testing as the default and gives Clever-Hans examples in vision and NLP. [arXiv](https://arxiv.org/abs/2004.07780)
- **Zhu et al. (2022), ENDEF [V]**: an explicit causal graph (entities → veracity as a direct effect) with counterfactual inference removing the direct entity effect. It is a misinformation-specific instance of the causal approach. [arXiv](https://arxiv.org/abs/2204.09484)

### Inferences
- Causal graph for provenance: collection process C → source S → style/boilerplate X_s, and C → label Y (fake/real is often assigned *by source*). The content X_c relates to Y through veracity.
  - Under source-level labelling, S → Y is nearly deterministic, so any S-detector is a perfect label predictor in-distribution. This is the core identifiability problem.
  - Counterfactual-invariance tests (Section 5) and source-disjoint splits (Section 1) are the two empirical handles.
  - Veitch et al. imply that the choice between conditional and marginal independence regularizers should follow from whether veracity labels are anti-causal (Y→X: the text was written *because* it is fake, which plausibly describes fabricated news).
- Following Joshi et al., not all source-correlated cues are spurious. Sensationalist style may be a genuine, if insufficient, indicator. The diagnosis should therefore quantify reliance rather than demand zero reliance.

### Gaps
- No verified paper formally applies the Veitch et al. counterfactual-invariance framework to *source* in fake-news detection. ENDEF does this for entities.

---

## 8. Metrics (worst-group accuracy, calibration under shift, bias-specific metrics)

### Takeaway
Average accuracy/F1 on a random split hides provenance shortcuts. Report:
- worst-group accuracy over (source × label) or (source-type × label) groups;
- per-source error rates, especially false-positive rates on credible minority-style sources (cf. Bozarth & Budak);
- calibration (ECE) in-distribution and under source shift;
- subgroup AUC-style bias metrics adapted to sources;
- flip rate and consistency under invariance perturbations.

### Cited Findings
- **Sagawa, Koh, Hashimoto & Liang (2020), "Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization" (Group DRO), ICLR 2020, arXiv 1911.08731 [M].**
  - It defines groups as (spurious attribute × label) and reports *worst-group accuracy*.
  - On MultiNLI with a negation spurious attribute, ERM has high average but low worst-group accuracy.
  - Group DRO needs strong regularization to improve the worst group.
  - Source: [arXiv](https://arxiv.org/abs/1911.08731)
- **Kirichenko, Izmailov & Wilson (2023), "Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations" (DFR), ICLR 2023, arXiv 2204.02937 [M].** Features often already encode the core signal. Re-training only the last layer on group-balanced data recovers worst-group accuracy, which is itself a diagnostic of whether core features exist in the representation. [arXiv](https://arxiv.org/abs/2204.02937)
- **Guo, Pleiss, Sun & Weinberger (2017), "On Calibration of Modern Neural Networks", ICML 2017, arXiv 1706.04599 [M].** ECE and reliability diagrams; temperature scaling. [arXiv](https://arxiv.org/abs/1706.04599)
- **Ovadia et al. (2019), "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift", NeurIPS 2019, arXiv 1906.02530 [M].** Calibration degrades as shift increases, and in-distribution calibration (including temperature scaling) does not carry over to shifted data. Ensembles held up best. [arXiv](https://arxiv.org/abs/1906.02530)
- **Desai & Durrett (2020), "Calibration of Pre-trained Transformers", EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.21 [M].** BERT and RoBERTa are relatively well calibrated in-domain but worse out-of-domain. Temperature scaling and label smoothing help in different regimes. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.21)
- **Borkan, Dixon, Sorensen, Thain & Vasserman (2019), "Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification", WWW 2019 Companion, arXiv 1903.04561 [M].** It defines Subgroup AUC, BPSN (Background Positive, Subgroup Negative) AUC and BNSP AUC. These can be repurposed with "subgroup" = items from a given outlet or outlet type, to show whether a source's mere presence shifts scores. [arXiv](https://arxiv.org/abs/1903.04561)
- **Dixon, Li, Sorensen, Thain & Vasserman (2018), "Measuring and Mitigating Unintended Bias in Text Classification", AIES 2018, DOI 10.1145/3278721.3278729 [M].** Identity-term templates plus false-positive/false-negative equality differences. It is the template for "source-term" bias tests. [DOI](https://doi.org/10.1145/3278721.3278729)
- **Gardner et al. (2020) [M]**: *contrast consistency* (Section 5). **Ribeiro et al. (2020) [M]**: CheckList *failure rate* on INV/DIR tests (Section 5).
- **Bozarth & Budak (2020) [V]**: the source-level bias finding (small and conservative-leaning credible sites) shows why per-source error analysis is a needed metric. [AAAI OJS](https://ojs.aaai.org/index.php/ICWSM/article/view/7279)
- **UNMASK (2026) [V]**: worst-group accuracy with *automatically discovered* groups, at 70.1% on CivilComments, matching hand-labeled groups. This makes worst-group metrics usable when source labels are missing. [arXiv](https://arxiv.org/abs/2608.09209)

### Inferences
- A suggested metric table for a provenance study (one row per model):
  - Random-split macro-F1.
  - Source-disjoint macro-F1 and the gap (absolute, relative).
  - Temporal-split F1.
  - Leave-one-dataset-out F1 for each direction.
  - Worst-group accuracy over (outlet-type × label).
  - ECE in-distribution vs. source-disjoint.
  - Perturbation INV flip rates for style, source-marker and entity.
  - Contrast consistency.
  - Shallow-baseline ratio (shallow F1 / model F1).
  - Probe selectivity for source ID, and the accuracy drop after LEACE erasure of source.
- For source-labelled corpora where each source is label-pure, worst-group accuracy over (source × label) is undefined. Use outlet-*type* groups or cross-dataset construction to obtain mixed-label groups.

### Gaps
- No verified study reports calibration under source shift for fake-news detectors specifically.
- No consensus "bias-specific metric" for provenance exists in the misinformation literature. The suggestions above adapt metrics from fairness and group robustness.
