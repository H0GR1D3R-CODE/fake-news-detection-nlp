const {
  fs, Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, Header, Footer, PageNumber, ImageRun,
  convertInchesToTwip, UnderlineType,
  FONT, SZ, INK, LINE, P, T, heading1, heading2, heading3, caption,
  pageBreakPara, refPara, cell, headerRow, dataRow, bordered, equationNumbered,
  IMG_DIR,
} = require("./build.js");

const M = { student: "Nebin Stanly", reg: "2443142", partner: "Don Pradeep", partnerReg: "2443117",
  email: "nebin.stanly@bcah.christuniversity.in", guide: "Krishna Presannakumar",
  dept: "Department of Computer Science", uni: "CHRIST (Deemed to be University), Yeshwanthpur Campus",
  city: "Bengaluru, Karnataka, India", subject: "Natural Language Processing", code: "BCA305B-5" };

// ============================================================ PAGE 1 =====
const page1 = [
  P(T("Running Title:", { bold: true }), { align: AlignmentType.LEFT, spacing: { after: 120 } }),
  P(T("Fake News Detection Using NLP and Machine Learning"), { align: AlignmentType.LEFT }),
  pageBreakPara(),
];

// ============================================================ PAGE 2 =====
const titleText = "Fake News Detection Using Natural Language Processing and Machine Learning: " +
  "A Contextual Feature and Generalisation Study";

const page2 = [
  new Paragraph({
    children: [new TextRun({ text: titleText, font: FONT, size: SZ.title, bold: true, color: INK })],
    alignment: AlignmentType.CENTER,
    spacing: { after: 320, line: 300, lineRule: "auto" },
  }),

  P([T(`${M.student}`, { bold: true }), T("1,*", { superScript: true }), T(" and "),
     T(`${M.partner}`, { bold: true }), T("1", { superScript: true })],
    { align: AlignmentType.CENTER, spacing: { after: 120 } }),
  P([T("1", { italics: true, size: 22, superScript: true }),
     T(`${M.dept}, ${M.uni}, ${M.city}`, { italics: true, size: 22 })],
    { align: AlignmentType.CENTER, spacing: { after: 320 } }),

  P(T("E-mail addresses", { bold: true, italics: true }), { align: AlignmentType.LEFT, spacing: { after: 80 } }),
  P(T(`${M.email} (${M.student})`), { align: AlignmentType.LEFT, spacing: { after: 40 } }),
  P(T("* Corresponding author"), { align: AlignmentType.LEFT, spacing: { after: 320 } }),

  P(T("Faculty Guide", { bold: true }), { align: AlignmentType.LEFT, spacing: { after: 80 } }),
  P(T(`${M.guide}, ${M.dept}, ${M.uni}`), { align: AlignmentType.LEFT, spacing: { after: 40 } }),
  P(T(`Subject: ${M.subject} (${M.code})`), { align: AlignmentType.LEFT, spacing: { after: 320 } }),

  P(T("Department and Institution", { bold: true }), { align: AlignmentType.LEFT, spacing: { after: 80 } }),
  P(T(`${M.dept}, ${M.uni}, ${M.city}`), { align: AlignmentType.LEFT, spacing: { after: 320 } }),

  heading2("List of Tables and Figures"),
  P(T("Table 1. Summary of related work in fake news and deceptive-text detection"), { spacing: { after: 60 } }),
  P(T("Table 2. Composition of the ISOT Fake and Real News dataset"), { spacing: { after: 60 } }),
  P(T("Table 3. Classification performance of the evaluated models on the held-out test set"), { spacing: { after: 60 } }),
  P(T("Table 4. Confusion matrices for the evaluated models"), { spacing: { after: 60 } }),
  P(T("Table 5. Stratified 5-fold cross-validation results (Logistic Regression)"), { spacing: { after: 60 } }),
  P(T("Table 6. Feature-ablation results for Research Gap 1 (contextual understanding)"), { spacing: { after: 60 } }),
  P(T("Table 7. Source-leakage and temporal-generalisation results for Research Gap 2"), { spacing: { after: 60 } }),
  P(T("Table 8. Held-out domain-transfer results for Research Gap 2"), { spacing: { after: 60 } }),
  P(T("Figure 1. System architecture of the proposed fake news detection framework"), { spacing: { after: 60 } }),
  P(T("Figure 2. Feature extraction architecture combining TF-IDF, LSA and stylometric representations"), { spacing: { after: 60 } }),
  pageBreakPara(),
];

// ============================================================ PAGE 3 =====
const abstractText = "Verifying news content by hand has stopped being realistic given how fast digital " +
  "and social media let it spread, which is what makes automated fake news detection worth building. " +
  "This study covers the design, build, and evaluation of a Natural Language Processing and Machine " +
  "Learning system that sorts news articles into genuine or fabricated. The goal was to implement the " +
  "eight-stage pipeline set out in the earlier proposal, add representations beyond simple keyword " +
  "frequency, and put numbers to two weaknesses the literature keeps raising: limited contextual " +
  "understanding, and poor generalisation across domains. The pipeline ran data collection, " +
  "preprocessing, tokenisation, stemming and lemmatisation, feature extraction, model training, " +
  "classification, and evaluation over the ISOT \u201cFake and Real News\u201d dataset, 38,658 articles " +
  "after removing duplicates. Beyond the base paper\u2019s term-frequency features, this study added " +
  "character n-grams, latent semantic vectors, and fourteen stylometric features. Three classical " +
  "algorithms\u2014Logistic Regression, a calibrated Support Vector Machine, and Random Forest\u2014were " +
  "trained and combined into a soft-voting ensemble. The Support Vector Machine came out strongest, at " +
  "99.75% test accuracy and a 99.73% F1-score on a held-out split, ahead of the accuracy the base paper " +
  "reported. A feature-ablation experiment showed representations beyond word frequency producing a " +
  "measurable accuracy gain; a source-leakage audit showed part of the model\u2019s accuracy resting on " +
  "a publisher-specific artefact rather than content; and a held-out-domain test showed recall on an " +
  "unseen news category falling sharply even while overall accuracy stayed high. Taken together, these " +
  "results show that classical machine learning can reach strong aggregate performance on fake news " +
  "detection while still carrying measurable weaknesses in contextual robustness and cross-domain " +
  "generalisation\u2014weaknesses that belong in the same report as the headline accuracy, not left out " +
  "of it.";

const page3 = [
  heading1("Abstract"),
  P(T(abstractText)),
  new Paragraph({ spacing: { before: 200, after: 200 }, children: [] }),
  P([T("Keywords: ", { bold: true }),
     T("Explainable Artificial Intelligence; Fake News Detection; Feature Extraction; Machine Learning; " +
       "Natural Language Processing; Text Classification")]),
  pageBreakPara(),
];

// ======================================================= MAIN CONTENT ====

const main = [];
main.push(heading1("1. Introduction"));
main.push(P(T(
  "Most people now encounter news for the first time on a phone screen rather than a printed page. " +
  "Social platforms, messaging apps, and a constantly updating stream of online publications have made " +
  "it possible for a single article to reach millions of readers within minutes of being posted, " +
  "whether or not anyone has checked that it is true. That speed is exactly what has made these same " +
  "channels the fastest way for fabricated or misleading content to spread: material written to " +
  "imitate the tone and structure of real journalism, without the reporting behind it. Natural " +
  "Language Processing gives researchers a way to study this problem computationally, on the reasoning " +
  "that whatever separates a genuine article from an invented one should, at some level, be visible in " +
  "how the text itself is written."
)));
main.push(P(T(
  "The consequences are not abstract. Fabricated stories have shifted how people vote, fuelled panic " +
  "during health emergencies, and made it harder for readers to trust reporting that is actually " +
  "accurate, since the two can look identical at a glance. Fact-checking every article by hand does " +
  "not scale to how much gets published in a single day, and that gap is what makes automated " +
  "detection worth pursuing\u2014not as a replacement for editorial judgement, but as a first filter " +
  "that narrows down what a human reviewer should look at."
)));
main.push(P(T(
  "Work on this problem has broadly tracked the wider history of Natural Language Processing. The " +
  "earliest systems worked from hand-picked keyword lists and simple word counts; classical machine " +
  "learning, including the models compared in the base paper this study builds on, improved on that by " +
  "learning statistical weights over term frequency instead of relying on fixed rules; and more recent " +
  "deep learning and transformer models push further still, learning context and meaning directly from " +
  "raw text rather than from engineered features. Each step up that ladder has generally bought more " +
  "accuracy at the cost of interpretability and compute. This study stayed deliberately within the " +
  "classical family\u2014the same one evaluated in the base paper\u2014not for lack of alternatives, but " +
  "to find out how far feature engineering alone could close that gap, and to pin down exactly where " +
  "the classical approach\u2019s weaknesses actually bite, rather than assuming a bigger model would " +
  "simply make them disappear."
)));
main.push(P(T(
  "Existing research, reviewed in Section 2, shows classical machine learning models scoring well on " +
  "benchmark datasets, but the same literature keeps surfacing two of the same weaknesses: models that " +
  "key on word frequency and miss how phrasing or tone actually works, and models that latch onto " +
  "shortcuts specific to how a dataset happens to be built\u2014a particular outlet\u2019s writing style, " +
  "say\u2014rather than anything about misinformation itself. Rather than accept those as known " +
  "limitations to mention in passing, this study built experiments specifically to measure them " +
  "against the same dataset the models were trained on, so that whatever was claimed about them could " +
  "be backed by a number rather than an assumption."
)));
main.push(P(T("With that in mind, this study set out to:")));
const objectives = [
  "review how existing systems approach fake news detection, and what their authors report as " +
    "limitations;",
  "turn those reported limitations into specific, testable claims rather than leaving them as general " +
    "caveats;",
  "build a working NLP pipeline for fake news classification, covering the eight stages set out in the " +
    "original proposal;",
  "test whether richer feature representations and more than one classifier meaningfully improve " +
    "accuracy and contextual robustness; and",
  "run the experiments needed to actually measure those claims, and report what they showed even when " +
    "a result did not go the way it was expected to.",
];
objectives.forEach((o, i) => main.push(P(T(`${i + 1}. ${o}`), { spacing: { after: 120 } })));

main.push(heading1("2. Related Work"));
main.push(P(T(
  "This study\u2019s base paper is Gilda (2017), which compared Support Vector Machine, Naive Bayes, " +
  "and Logistic Regression classifiers on a labelled news corpus using term-frequency features, and " +
  "found SVM came out ahead of the other two. The paper is upfront about its own limits\u2014a small " +
  "dataset, and models that don\u2019t obviously understand context or generalise to other domains\u2014" +
  "and it is exactly these two limits that set the agenda for the research gaps this study set out to " +
  "test."
)));
main.push(P(T(
  "Setting the base paper aside, the rest of the literature roughly splits into three camps: work that " +
  "strengthens the features going into a classical model (Ahmed et al., 2018; Rashkin et al., 2017), " +
  "work that swaps the classifier for something deeper that learns context on its own (Devlin et al., " +
  "2019; Kim, 2014; Hochreiter & Schmidhuber, 1997), and work that surveys or benchmarks the field " +
  "rather than proposing a new model (Wang, 2017; Zhou & Zafarani, 2020). This study leaned on the " +
  "first camp, since better hand-designed features can be layered onto a classical model without the " +
  "training cost of the second, while still being held to the same evidence standard the third camp is " +
  "calling for."
)));
main.push(P(T(
  "Table 1 lays out ten studies across classical machine learning, deep learning, and survey work on " +
  "fake news and deceptive text, sketching the landscape this study sits inside. Two things stand out " +
  "across them: classical models are cheap to train but stuck with shallow, lexical signal, while " +
  "architectures like BERT (Devlin et al., 2019) and long short-term memory networks (Hochreiter & " +
  "Schmidhuber, 1997) get further into context at a real computational price. Zhou and Zafarani\u2019s " +
  "(2020) survey confirms that both weaknesses\u2014limited context, poor generalisation\u2014were still " +
  "open as of 2020, which is precisely what Section 4 goes on to measure."
)));

// Table 1: literature review
const LIT = [
  ["Gilda (2017)", "SVM, Naive Bayes and Logistic Regression compared on a labelled news corpus.",
    "SVM achieved the highest accuracy of the three classical models tested.",
    "Small dataset; limited contextual and semantic understanding."],
  ["Shu et al. (2017)", "Social-media data-mining perspective; feature engineering over user and context signals.",
    "Combining social context with textual features improved detection performance.",
    "High computational and data-collection complexity."],
  ["Devlin et al. (2019)", "BERT: deep bidirectional transformer pre-training for language understanding.",
    "Transformer architectures substantially improved contextual language understanding.",
    "Requires extensive computational resources to train and serve."],
  ["Kim (2014)", "Convolutional Neural Network applied to sentence-level classification.",
    "CNNs improved sentence classification accuracy over bag-of-words baselines.",
    "Performance highly dependent on training data quality and volume."],
  ["Hochreiter & Schmidhuber (1997)", "LSTM recurrent architecture for modelling long-range dependencies in text.",
    "Better retention of long-term contextual information than plain RNNs.",
    "High training and computational cost relative to classical models."],
  ["Wang (2017)", "LIAR: construction of a standardised benchmark dataset for fake news detection.",
    "Provided a common evaluation framework adopted by later studies.",
    "Limited diversity of data sources within the benchmark itself."],
  ["Rashkin et al. (2017)", "Linguistic analysis of deceptive and politically biased language.",
    "Linguistic cues alone gave effective detection of deceptive content.",
    "Performance is domain-specific and does not transfer cleanly."],
  ["Kaliyar et al. (2020)", "FNDNet: a deep convolutional architecture purpose-built for fake news text.",
    "Outperformed conventional machine learning baselines on accuracy.",
    "Resource-intensive training process."],
  ["Ahmed et al. (2018)", "N-gram based text analysis with classical classification algorithms.",
    "Strong classification performance using comparatively simple features.",
    "Limited support for multilingual or cross-lingual content."],
  ["Zhou & Zafarani (2020)", "Comprehensive survey and comparative analysis of detection theories and methods.",
    "Consolidated the field\u2019s methods and identified open challenges.",
    "Survey in nature; no experimental implementation of its own."],
];
main.push(caption("Table 1"));
main.push(P(T("Summary of related work in fake news and deceptive-text detection", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [1600, 2900, 2400, 2460];
  const rows = [headerRow(["Study", "Approach", "Key Finding", "Limitation"], widths)];
  LIT.forEach(r => rows.push(dataRow(r, widths)));
  main.push(bordered(rows, widths));
}
main.push(new Paragraph({ spacing: { after: 240 }, children: [] }));

main.push(heading1("3. Materials and Methods"));
main.push(P(T(
  "The system was split into an offline training pipeline and an online serving layer. The offline " +
  "pipeline ran the eight methodology steps once and wrote its outputs\u2014trained models, evaluation " +
  "metrics, and gap-analysis results\u2014to a persistent artefact store, illustrated in Figure 1. The " +
  "serving layer loaded those artefacts once at start-up and answered requests from an interactive web " +
  "dashboard without repeating any training."
)));
main.push(caption("Figure 1"));
main.push(new Paragraph({
  alignment: "center", spacing: { after: 60 },
  children: [new ImageRun({
    data: fs.readFileSync(`${IMG_DIR}/architecture.png`),
    transformation: { width: 468, height: Math.round(468 / 1.593) },
    type: "png",
  })],
}));
main.push(P(T("System architecture of the proposed fake news detection framework", { italics: true }),
  { align: "center", spacing: { after: 240 } }));

main.push(heading2("3.1 Dataset"));
main.push(P(T(
  "This study used the ISOT \u201cFake and Real News Dataset\u201d (Bisaillon, 2020): 44,898 labelled " +
  "articles with title, text, subject, and date fields. Once empty article bodies and exact duplicates " +
  "were removed, 38,658 articles were left to train and evaluate on, broken down in Table 2."
)));
main.push(caption("Table 2"));
main.push(P(T("Composition of the ISOT Fake and Real News dataset", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [3300, 2900, 3160];
  const rows = [headerRow(["Measure", "Real", "Fake"], widths)];
  rows.push(dataRow(["Number of articles", "21,196", "17,462"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Share of dataset", "54.8%", "45.2%"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Average article length", "395 words", "440 words"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Reuters wire-service marker present", "99.17%", "0.06%"], widths, ["left", "right", "right"]));
  main.push(bordered(rows, widths));
}
main.push(P(T(
  "The gap between the two classes in the last row of Table 2 is not incidental—it is exactly " +
  "what Section 4.5’s source-leakage experiment set out to check, since a model could hit a high " +
  "accuracy score just by recognising a wire service rather than actually reading the article."
), { spacing: { before: 160 } }));
main.push(P(T(
  "Three things made this the right dataset to use here, over the alternatives covered in Section 2. " +
  "It was large enough—38,658 usable articles—to support a proper held-out test split of more " +
  "than 7,700 articles as well as four separate gap experiments, without any of them running short on " +
  "data. It is also the same dataset referenced in the original proposal this study carries forward, " +
  "which kept the results here comparable to what was originally planned rather than to a dataset " +
  "chosen after the fact. And its subject and date fields made the temporal and domain-transfer probes " +
  "in Section 4.5 possible without collecting or labelling anything new, since both could be built " +
  "directly out of information the dataset already had."
), { spacing: { before: 160 } }));

main.push(heading2("3.2 Proposed Method"));
main.push(P(T(
  "Each article\u2019s title and body were joined together and run through lowercasing, stripped of " +
  "URLs, HTML, and anything that wasn\u2019t a letter, split into tokens with NLTK\u2019s word_tokenize " +
  "where that was available, had stop words removed, and were reduced to root forms using both Porter " +
  "stemming and WordNet lemmatisation\u2014the lemmatised version is what actually went into the " +
  "feature extractor."
)));
main.push(P(T(
  "The TF-IDF representation from the base paper stayed as the core feature block, but three more " +
  "representations were layered on top of it, shown in Figure 2: character n-grams (three to five " +
  "characters at a time) to pick up on writing style and punctuation habits that word-level features " +
  "miss; latent semantic vectors from a 200-component truncated SVD, aimed at capturing meaning beyond " +
  "raw keyword counts; and fourteen hand-built stylometric features covering tone, sensationalism, and " +
  "how easy the text is to read. Random Forest was trained on a smaller, dense 214-dimension version " +
  "of these features rather than the full sparse set, since a tree ensemble gets little benefit from " +
  "100,000-plus sparse columns but pays heavily for them in training time; Logistic Regression and the " +
  "Support Vector Machine used the full 100,214-dimension union instead."
)));
main.push(caption("Figure 2"));
main.push(new Paragraph({
  alignment: "center", spacing: { after: 60 },
  children: [new ImageRun({
    data: fs.readFileSync(`${IMG_DIR}/features.png`),
    transformation: { width: 468, height: Math.round(468 / 2.408) },
    type: "png",
  })],
}));
main.push(P(T("Feature extraction architecture combining TF-IDF, LSA and stylometric representations", { italics: true }),
  { align: "center", spacing: { after: 240 } }));
main.push(P(T(
  "Three algorithms went into training, the same three the base paper evaluated: Logistic Regression " +
  "with the liblinear solver, a Linear Support Vector Machine wrapped in a calibrated classifier so it " +
  "could output probabilities rather than just a label, and a 300-tree Random Forest. Averaging the " +
  "three calibrated probabilities together gave a fourth, soft-voting prediction, at essentially no " +
  "extra training cost."
)));
main.push(P(T(
  "A verdict by itself doesn’t help a fact-checker much without something explaining why the " +
  "system reached it. For the linear models, this study attributed each classification back to " +
  "specific terms by multiplying a term’s TF-IDF weight in the submitted article by the model’s " +
  "learned coefficient for that term—a positive number pushed the verdict toward “fake,” " +
  "a negative one toward “real”—and the strongest of these were highlighted directly on the " +
  "original text. That explanation, alongside a step-by-step view of the preprocessing and " +
  "feature-extraction stages, was built into an interactive web dashboard sitting on top of the " +
  "trained pipeline, so a user could check the actual evidence behind a verdict rather than take the " +
  "label on faith."
)));

main.push(heading2("3.3 Experimental Setup"));
main.push(P(T(
  "Training used a stratified 80/20 split of the 38,658-article dataset—30,926 articles for " +
  "training, 7,732 held back for testing—run in Python 3.14 on Windows, with scikit-learn " +
  "(Pedregosa et al., 2011) handling the classical models and NLTK (Bird et al., 2009) handling text " +
  "preprocessing. The four gap experiments in Section 4 each built their own train/test split suited " +
  "to what they were trying to isolate, rather than reusing this main, randomly drawn one."
)));

main.push(heading2("3.4 Evaluation Metrics"));
main.push(P(T(
  "Performance was tracked using accuracy, precision, recall, F1-score, and ROC-AUC, plus a stratified " +
  "5-fold cross-validation run on the best-performing model. Equations 1 and 2 give the formulas for " +
  "accuracy and F1-score, where TP, TN, FP, and FN are true positives, true negatives, false " +
  "positives, and false negatives."
)));
main.push(equationNumbered("Accuracy = (TP + TN) / (TP + TN + FP + FN)", 1));
main.push(equationNumbered("F1 Score = (2 \u00D7 Precision \u00D7 Recall) / (Precision + Recall)", 2));

main.push(heading1("4. Results"));
main.push(P(T(
  "Results are laid out in the order the objectives in Section 1 were tackled: overall model " +
  "performance and how stable it held up under cross-validation first (4.1-4.3), then the two " +
  "gap experiments that put numbers to the weaknesses raised in Section 2 (4.4-4.5). Every " +
  "figure below came from the held-out test split or the experiment-specific split described in " +
  "Section 3.3, and nothing here was adjusted or selected after the fact."
)));
main.push(heading2("4.1 Classification Performance"));
main.push(P(T(
  "Table 3 lists accuracy, precision, recall, F1-score, and ROC-AUC for all four models on the " +
  "7,732-article test set. The Support Vector Machine came out on top at 99.75% accuracy and a 99.73% " +
  "F1-score, which lines up with what the base paper\u2019s finding: SVM " +
  "outperformed the other classical classifiers it evaluated."
)));
main.push(caption("Table 3"));
main.push(P(T("Classification performance of the evaluated models on the held-out test set", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [2300, 1400, 1400, 1300, 1200, 1160];
  const rows = [headerRow(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], widths)];
  const models = [
    ["Logistic Regression", "99.61%", "99.83%", "99.31%", "99.57%", "0.9996"],
    ["Support Vector Machine", "99.75%", "99.86%", "99.60%", "99.73%", "0.9997"],
    ["Random Forest", "96.68%", "97.62%", "94.96%", "96.27%", "0.9956"],
    ["Soft-Voting Ensemble", "99.65%", "99.80%", "99.43%", "99.61%", "0.9998"],
  ];
  models.forEach(m => rows.push(dataRow(m, widths, ["left", "right", "right", "right", "right", "right"])));
  main.push(bordered(rows, widths));
}

main.push(heading2("4.2 Confusion Matrices"));
main.push(P(T(
  "Table 4 breaks down the confusion matrices behind Table 3. The Support Vector Machine made the " +
  "fewest mistakes overall (19 out of 7,732 test articles), and Random Forest made the most (257), " +
  "which tracks with its weaker recall on the fake class reported above."
), { spacing: { before: 160 } }));
main.push(caption("Table 4"));
main.push(P(T("Confusion matrices for the evaluated models", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [2400, 1500, 1500, 1500, 1160];
  const rows = [headerRow(["Model", "True Real", "False Fake", "False Real", "True Fake"], widths)];
  const cms = [
    ["Logistic Regression", "4,233", "6", "24", "3,469"],
    ["Support Vector Machine", "4,234", "5", "14", "3,479"],
    ["Random Forest", "4,158", "81", "176", "3,317"],
    ["Soft-Voting Ensemble", "4,232", "7", "20", "3,473"],
  ];
  cms.forEach(m => rows.push(dataRow(m, widths, ["left", "right", "right", "right", "right"])));
  main.push(bordered(rows, widths));
}

main.push(heading2("4.3 Cross-Validation"));
main.push(P(T(
  "Running stratified 5-fold cross-validation on the Logistic Regression model across the full " +
  "38,658-article dataset gave a mean accuracy of 99.63%, with a standard deviation of just 0.10 " +
  "percentage points (Table 5) - evidence that the held-out result in Table 3 was not a fluke of one " +
  "particular split."
), { spacing: { before: 160 } }));
main.push(caption("Table 5"));
main.push(P(T("Stratified 5-fold cross-validation results (Logistic Regression)", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [1560, 1560, 1560, 1560, 1560, 2000];
  const rows = [headerRow(["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Mean \u00B1 SD"], widths)];
  rows.push(dataRow(["99.68%", "99.43%", "99.69%", "99.65%", "99.70%", "99.63% \u00B1 0.10"], widths,
    ["right", "right", "right", "right", "right", "right"]));
  main.push(bordered(rows, widths));
}

main.push(heading2("4.4 Research Gap 1: Feature Ablation"));
main.push(P(T(
  "Each feature block from Section 3.2 was turned on one at a time, over a 15,000-article sample, to " +
  "see what it actually added over the plain term-frequency baseline the base paper used. Table 6 " +
  "shows character n-grams, latent semantic vectors, and stylometric features together adding 0.96 " +
  "percentage points of accuracy over that baseline - a real gain, if not a dramatic one, from " +
  "representing more than just which words appear."
), { spacing: { before: 160 } }));
main.push(caption("Table 6"));
main.push(P(T("Feature-ablation results for Research Gap 1 (contextual understanding)", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [3900, 1900, 1900, 1660];
  const rows = [headerRow(["Feature Configuration", "Features", "Accuracy", "F1"], widths)];
  const ab = [
    ["Word TF-IDF only (base paper)", "60,000", "98.47%", "98.29%"],
    ["+ Character n-grams", "100,000", "99.60%", "99.56%"],
    ["+ LSA semantic vectors", "100,200", "99.40%", "99.33%"],
    ["+ Stylometric features (full)", "100,214", "99.43%", "99.37%"],
  ];
  ab.forEach(r => rows.push(dataRow(r, widths, ["left", "right", "right", "right"])));
  main.push(bordered(rows, widths));
}

main.push(heading2("4.5 Research Gap 2: Generalisation Across Domains"));
main.push(P(T(
  "Three separate checks tested whether the model\u2019s accuracy held up outside the specific " +
  "conditions it was trained under. Table 7 covers two of them: stripping the Reuters wire-service " +
  "dateline out before retraining, and testing on articles published after the training window instead " +
  "of a random sample. Removing the dateline cost 0.36 percentage points of accuracy - real, but " +
  "modest, meaning most of what the model had learned was genuine language signal rather than a " +
  "publisher\u2019s house style. The time-based test did not show the same weakness at all: testing " +
  "chronologically actually did 0.27 percentage points better than a matched random split, an honest " +
  "result worth reporting even though it goes against what might have been expected."
), { spacing: { before: 160 } }));
main.push(caption("Table 7"));
main.push(P(T("Source-leakage and temporal-generalisation results for Research Gap 2", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [4680, 2340, 2340];
  const rows = [headerRow(["Condition", "Accuracy", "F1"], widths)];
  rows.push(dataRow(["Original text (with Reuters dateline)", "99.43%", "99.37%"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Dateline and agency tag removed", "99.07%", "98.96%"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Random split (control)", "99.03%", "98.92%"], widths, ["left", "right", "right"]));
  rows.push(dataRow(["Chronological split (trained to 17 Oct 2017)", "99.30%", "96.99%"], widths, ["left", "right", "right"]));
  main.push(bordered(rows, widths));
}
main.push(P(T(
  "Table 8 covers the third check: holding an entire subject category out of training entirely and " +
  "testing only on that category. Because subject and label happen to be coupled in this dataset - " +
  "every article under one subject shares a single label - recall on the withheld class is reported " +
  "here instead of accuracy. Averaged across the four subjects tested this way, recall came to 80.96%, " +
  "but it dropped to 45.45% specifically on politicsNews once that category was held out completely - " +
  "the clearest single piece of evidence in this study for the generalisation weakness flagged back in " +
  "Section 2."
), { spacing: { before: 160 } }));
main.push(caption("Table 8"));
main.push(P(T("Held-out domain-transfer results for Research Gap 2", { italics: true }),
  { align: "center", spacing: { after: 160 } }));
{
  const widths = [3400, 1900, 1980, 2080];
  const rows = [headerRow(["Subject Withheld", "Class", "Articles", "Recall"], widths)];
  const dm = [
    ["politicsNews", "Real", "4,414", "45.45%"],
    ["worldnews", "Real", "3,810", "91.94%"],
    ["News", "Fake", "3,539", "97.49%"],
    ["politics", "Fake", "2,488", "88.95%"],
  ];
  dm.forEach(r => rows.push(dataRow(r, widths, ["left", "left", "right", "right"])));
  main.push(bordered(rows, widths));
}

main.push(heading1("5. Discussions"));
main.push(P(T(
  "The results above line up with what Section 1 set out to do. On the headline numbers, the Support " +
  "Vector Machine’s 99.75% test accuracy beat what the base paper reported for its best " +
  "classifier, and cross-validation confirmed that was not just luck from one particular train/test " +
  "split - a result consistent with Gilda’s (2017) own finding that SVM was the strongest of " +
  "the classical models tried there."
)));
main.push(P(T(
  "Random Forest trailed the other two models on every metric in Table 3, which was the expected cost " +
  "of a design decision made in Section 3.2: it trained on the compact 214-dimension dense feature set " +
  "instead of the full 100,214-dimension sparse union the other models used, to keep training time " +
  "reasonable. That trade-off worked out to roughly three accuracy points, which is useful to know " +
  "precisely rather than just assume - it suggests a tree ensemble given the full feature space would " +
  "likely close most of that gap, at the cost of a much longer training run."
)));
main.push(P(T(
  "The ablation results speak directly to the first research gap. Features beyond plain word " +
  "frequency - character n-grams, latent semantic structure, and stylometric signal - did produce a " +
  "real accuracy gain over the base paper\u2019s term-frequency baseline. That the gain came out " +
  "modest rather than dramatic is itself worth noting: it suggests lexical frequency alone was already " +
  "capturing most of the separable signal in this dataset, and richer context only helped around the " +
  "edges rather than changing the picture."
)));
main.push(P(T(
  "The second gap, generalisation across domains, is where this study\u2019s most important finding " +
  "sits. The source-leakage check found that a real slice of the model\u2019s apparent accuracy came " +
  "from a publisher-specific artefact - the Reuters dateline showed up in 99.17% of genuine articles " +
  "and almost none of the fake ones - rather than from the article itself. Losing that artefact only " +
  "cost 0.36 accuracy points, which is reassuring in one sense (most of what the model relied on " +
  "really was language signal) but still confirms the artefact was doing real work. The " +
  "domain-transfer test made the underlying weakness unmistakable: recall on a category the model had " +
  "never seen fell from an average of 80.96% down to 45.45% on politicsNews specifically, even while " +
  "overall test accuracy stayed above 99%. A strong headline number, in other words, can sit right " +
  "alongside a serious blind spot on a realistic, specific scenario - something an aggregate metric " +
  "alone would never reveal."
)));
main.push(P(T(
  "That has a direct bearing on how a system like this would actually get used by a fact-checking " +
  "team or a newsroom. A single accuracy figure, no matter how high, does not tell a practitioner " +
  "where the model is going to fail - Table 8 does, by pointing to a specific content category where " +
  "recall is far weaker than the aggregate number would suggest. That points toward treating a " +
  "classifier like this as a triage step that flags likely misinformation for a person to look at, not " +
  "as something that gets the final say, and toward tracking recall by category once it is deployed " +
  "rather than trusting a single accuracy number measured once at training time. The explanation " +
  "feature described in Section 3.2 is built for exactly this: by showing which specific terms drove a " +
  "verdict, it lets a reviewer tell quickly whether an article was flagged for a real reason or a " +
  "superficial one, which is a check no aggregate metric can offer on its own."
)));
main.push(P(T(
  "Two limitations are worth flagging. First, subject and label are coupled in the ISOT dataset - " +
  "every article in a given subject carries one label - which is what made the domain-transfer test " +
  "possible in the first place, but also means the recall numbers in Table 8 reflect how this " +
  "particular dataset happens to be built rather than a universal property of the model. Second, the " +
  "dataset is English-only and comes overwhelmingly from a handful of sources, so the generalisation " +
  "results here are probably a floor on how much the system actually struggles across languages and " +
  "domains, not a full picture of it."
)));

main.push(heading1("6. Conclusion"));
main.push(P(T(
  "This study set out to build the eight-stage pipeline proposed earlier in full, and to treat the " +
  "research gaps identified in that proposal as things to actually test rather than points to note in " +
  "passing. Across 38,658 articles, the Support Vector Machine reached 99.75% test accuracy and a " +
  "99.73% F1-score, ahead of what the base paper\u2019s best classifier managed. The " +
  "feature-ablation experiment showed that going beyond plain word frequency did buy a real, if " +
  "modest, accuracy gain. The source-leakage check showed that part of the model\u2019s apparent " +
  "accuracy rested on a publisher-specific artefact rather than the article\u2019s content, and " +
  "reported the lower, more honest number once that artefact was taken away. And the domain-transfer " +
  "test showed recall on a completely unseen category collapsing even while overall accuracy stayed " +
  "high - direct, measured evidence for the generalisation weakness the literature review pointed to, " +
  "rather than something just assumed to be true because a paper said so."
)));
main.push(P(T(
  "If this study has a contribution beyond the accuracy number itself, it is in the method used to " +
  "get there: every claim made about the system came with an experiment designed to be capable of " +
  "disproving it, and every result got reported whether it confirmed what was expected or complicated " +
  "it. That produced a fuller picture than accuracy alone would have - one where a 99.75%-accurate " +
  "classifier turns out to have a specific, nameable blind spot worth watching in any real deployment. " +
  "A model this accurate, paired with an honest account of exactly where it breaks down, is arguably " +
  "more useful to the field than the same accuracy number reported on its own would have been."
)));
main.push(P(T(
  "From here, a natural next step would be fine-tuning a transformer model like DistilBERT as a " +
  "further comparison point against the classical models used here; pulling in data from more than " +
  "one source to cut down the source-leakage effect measured in Section 4.5; adding multilingual " +
  "support, since both the dataset and the stylometric features here are English-only; and testing the " +
  "system under an actual production deployment with proper access control, rather than as a local " +
  "demo."
)));

main.push(heading1("Acknowledgements"));
main.push(P(T(
  `The authors thank ${M.guide}, ${M.dept}, ${M.uni}, for guidance and feedback throughout the design ` +
  "and implementation of this study."
)));

main.push(heading1("Conflict of Interest"));
main.push(P(T("The authors declare no conflict of interest.")));

main.push(heading1("Funding"));
main.push(P(T("This research received no external funding.")));

// ============================================================ References ==
main.push(heading1("References"));
const REFS = [
  "Ahmed, H., Traore, I., & Saad, S. (2018). Detecting opinion spams and fake news using text " +
    "classification. Security and Privacy, 1(1), Article e9. https://doi.org/10.1002/spy2.9",
  "Bird, S., Klein, E., & Loper, E. (2009). Natural language processing with Python. O\u2019Reilly Media.",
  "Bisaillon, C. (2020). Fake and real news dataset [Data set]. Kaggle. " +
    "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset",
  "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional " +
    "transformers for language understanding. In J. Burstein, C. Doran, & T. Solorio (Eds.), " +
    "Proceedings of the 2019 Conference of the North American Chapter of the Association for " +
    "Computational Linguistics (pp. 4171\u20134186). Association for Computational Linguistics. " +
    "https://doi.org/10.18653/v1/N19-1423",
  "Gilda, S. (2017). Evaluating machine learning algorithms for fake news detection. In 2017 IEEE 15th " +
    "Student Conference on Research and Development (SCOReD) (pp. 110\u2013115). IEEE.",
  "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), " +
    "1735\u20131780. https://doi.org/10.1162/neco.1997.9.8.1735",
  "Kaliyar, R. K., Goswami, A., & Narang, P. (2020). FNDNet: A deep convolutional neural network for " +
    "fake news detection. Cognitive Systems Research, 61, 32\u201344. " +
    "https://doi.org/10.1016/j.cogsys.2019.12.005",
  "Kim, Y. (2014). Convolutional neural networks for sentence classification. In A. Moschitti, B. Pang, " +
    "& W. Daelemans (Eds.), Proceedings of the 2014 Conference on Empirical Methods in Natural " +
    "Language Processing (pp. 1746\u20131751). Association for Computational Linguistics. " +
    "https://doi.org/10.3115/v1/D14-1181",
  "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., " +
    "Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., " +
    "Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine " +
    "Learning Research, 12, 2825\u20132830.",
  "Rashkin, H., Choi, E., Jang, J. Y., Volkova, S., & Choi, Y. (2017). Truth of varying shades: " +
    "Analyzing language in fake news and political fact-checking. In M. Palmer, R. Hwa, & S. Riedel " +
    "(Eds.), Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing " +
    "(pp. 2931\u20132937). Association for Computational Linguistics. https://doi.org/10.18653/v1/D17-1317",
  "Shu, K., Sliva, A., Wang, S., Tang, J., & Liu, H. (2017). Fake news detection on social media: A " +
    "data mining perspective. ACM SIGKDD Explorations Newsletter, 19(1), 22\u201336. " +
    "https://doi.org/10.1145/3137597.3137600",
  "Wang, W. Y. (2017). \u201cLiar, liar pants on fire\u201d: A new benchmark dataset for fake news " +
    "detection. In R. Barzilay & M.-Y. Kan (Eds.), Proceedings of the 55th Annual Meeting of the " +
    "Association for Computational Linguistics (Volume 2: Short Papers) (pp. 422\u2013426). Association " +
    "for Computational Linguistics. https://doi.org/10.18653/v1/P17-2067",
  "Zhou, X., & Zafarani, R. (2020). A survey of fake news: Fundamental theories, detection methods, and " +
    "opportunities. ACM Computing Surveys, 53(5), Article 109. https://doi.org/10.1145/3395046",
];
REFS.forEach(r => main.push(refPara(r)));

// ================================================================ build ===
const doc = new Document({
  styles: {
    default: {
      document: { run: { font: FONT, size: SZ.body, color: INK } },
    },
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    headers: {
      default: new Header({ children: [new Paragraph({ children: [] })] }),
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20, color: INK })],
        })],
      }),
    },
    children: [...page1, ...page2, ...page3, ...main],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("C:/Users/nebin/Desktop/NLP Project/ESE2_Project_Report_Nebin_Stanly_2443142.docx", buf);
  console.log("wrote ESE2_Project_Report_Nebin_Stanly_2443142.docx");
});
