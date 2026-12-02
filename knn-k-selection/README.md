# The structure of the data decides k, not a formula

When the same k-NN algorithm and the same measurement procedure were applied to five datasets with different structures, **the best k ranged from 1 to 81, and the k chosen by the one-standard-error rule ranged from 3 to 141**. There is no magic number for k. The structure of the dataset sets it: noise and overlapping classes push k up, while class imbalance, many classes and few examples per class push it down. On clean, well-separated data, many values of k work equally well ([executed notebook](knn_k_selection_5_datasets.ipynb)). The popular "k ≈ √n" rule suggested 11, 21, 61, 47 and 37 in this experiment, while the chosen k values were 13, 13, 3, 141 and 5: √n pointed to the right place in none of the five datasets. The rule is not a proven selection method; it only satisfies a theoretical condition ([HKUST COMP 2211 note](https://hkleungai.github.io/learning-material-backup/COMP-2211-Spring-2022/notes/supp-k-nearest-neighbor-square-root-of-n-full.pdf)). A professional analyst does not guess k, they measure it. First they take a rough look at the data: class shares, column scales, noise, number of columns. That look decides which metric to use, whether to scale, and which range of k to search. The actual choice is made by cross-validation on the training data only. Every number in this guide comes from the fully executed notebook `knn_k_selection_5_datasets.ipynb`; the validation curves are in `knn_k_selection_5_datasets.png`.

> **Files in this folder:** `knn_k_selection_5_datasets.ipynb` (runnable notebook: 16 code cells, no errors, about 2.5 minutes, `random_state=42` everywhere) and `knn_k_selection_5_datasets.png` (validation curves of the 5 datasets). Every number marked "[Notebook]" is output of this notebook ([Notebook](knn_k_selection_5_datasets.ipynb)).
>
> **Labels:** **Established** = theorem, peer-reviewed paper or official library documentation. **Rule of thumb** = a common practice that is only partly justified. **This experiment** = a result measured in this notebook (with a single train/test split).

---

## 1. The "k = 5" from the Penguins lab was not a general rule

In the Palmer Penguins lab (DSA 107, Lab 9), k-NN was run on z-scored bill length and body mass. The best test accuracy was **0.951 at k = 5**, and the same score was also reached for k = 5–11 and k = 27–41. The second fact matters more than the first: it shows that k has no single "right" value, and that the curve runs along a wide flat region (a **plateau**: a range of k where the score barely changes).

This guide takes the lab's idea one step further. "We choose k by measuring" is right, but the measuring must be done on the training data rather than the test set. What you measure (accuracy or F1?) and which range of k you search also depend on the structure of the data.

The dataset most like Penguins is Iris (small, clean, balanced). On Iris, k = 5 came within about 0.01 of the best score (CV 0.955) but fell just below the one-standard-error threshold (0.958) ([Notebook](knn_k_selection_5_datasets.ipynb)). The k = 5 from Penguins is a typical result for this "clean, well-separated data" group; on noisy or imbalanced data the same k can be very poor. The Penguins data itself was not re-run in this experiment (seaborn's `load_dataset` needs internet access).

---

## 2. The professional workflow: choosing k in seven steps

The steps below were applied in exactly the same way to all five datasets. The sources agree on this order: set the test set aside first, choose k with cross-validation on the training data only, and evaluate the chosen model on the test set **once**. This order is **established** standard practice ([Raschka 2018, arXiv:1811.12808](https://arxiv.org/pdf/1811.12808); [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)).

1. **Take a rough look at the data.** Number of rows, columns and classes, class shares (`value_counts(normalize=True)`), and the ratio between the largest and smallest column standard deviation. These values drive the decisions in the next steps (see Section 5).
2. **Make a stratified train/test split.** `train_test_split(test_size=0.25, stratify=y, random_state=42)`. *Stratified* means the class shares stay the same in every part as in the whole data. The test set is not used until the very end: choosing k by looking at the test set leaks information and makes the score look better than it is ([scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)). **Established.**
3. **Put the scaler inside a pipeline.** `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])`. A *pipeline* joins preprocessing and the model into one object, so the z-score mean and std are computed in each cross-validation round from that round's training part only. scikit-learn recommends this explicitly: pipelines are a good way to avoid data leakage, and StandardScaler and PCA are among the transforms that carry this risk ([scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)). **Established.**
4. **Choose the metric.** If the classes are balanced, accuracy. If they are imbalanced, F1, recall or balanced accuracy, always reported next to a simple model that "always predicts the majority class". The metric directly changes which k "wins" ([scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)).
5. **Draw the validation curve.** For every odd k, compute 15 scores with `RepeatedStratifiedKFold(n_splits=5, n_repeats=3)` and plot mean ± std against k. *Cross-validation (CV)* splits the training data into 5 parts and each time holds one part out for validation; repeating this 3 times with different shuffles makes the estimate more stable. It is **established** that repeated k-fold CV makes the estimates more precise ([Raschka 2018](https://arxiv.org/pdf/1811.12808)).
6. **Choose k with the one-standard-error rule.** The *standard error (SE)* shows how much the mean score wobbles: SE = std / √(number of scores) = std / √15. The *one-standard-error rule (1-SE)* means choosing the simplest model among those whose mean is at most 1 SE below the best mean. In k-NN the simplest model is the **largest** k, because the decision boundary gets smoother as k grows. The rule is a **rule of thumb** going back to Breiman et al. (1984) and Hastie et al. (ESL) ([Raschka 2018](https://arxiv.org/pdf/1811.12808); [scikit-learn gallery example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html)). It is not a theorem: some work shows that when the SE estimate is poor, the rule can do worse than simply picking the best score ([Chen & Yang 2021](https://www.mdpi.com/2571-905X/4/4/51)). If the chosen k lands on the edge of the grid, widen the range and look again.
7. **Evaluate once on the test set and run a memorisation check.** Look at the gap between training accuracy and CV score at k = 1. A large gap means the model is memorising noise. This is *overfitting*: the model memorises the training data and gets worse on data it has not seen.

**Two concrete settings used in this experiment.** The k grid was the odd numbers from 1 up to max(51, 3·√n_train), capped so it never exceeds the size of a CV training part. That gives 51 for Iris, 61 for Breast Cancer, 183 for the imbalanced data, 141 for moons and 109 for Digits ([Notebook](knn_k_selection_5_datasets.ipynb)).

The second setting is the 1-SE threshold. This experiment used a **stricter** threshold than the scikit-learn gallery example: although the gallery text says "one standard error", its code computes the threshold as "best − 1 **std**" ([scikit-learn gallery example](https://scikit-learn.org/1.9/auto_examples/model_selection/plot_grid_search_refit_callable.html)). With 15 scores, SE = std/3.87, so the 1-SE band is about 4 times narrower. The 1-std version would have chosen k = 17, 19, 5, 141, 9 here; 1-SE chose 13, 13, 3, 141, 5 ([Notebook](knn_k_selection_5_datasets.ipynb)). Always state in a report which one you used.

The skeleton below summarises the steps. The full working version is in the notebook:

```python
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)   # 15 scores per k
ks, means, sds = list(range(1, 52, 2)), [], []
for k in ks:
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
    s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")["test_score"]
    means.append(s.mean()); sds.append(s.std())
best = int(np.argmax(means)); se = sds[best] / np.sqrt(15)
k_1se = max(k for k, m in zip(ks, means) if m >= means[best] - se)   # largest k above the threshold
# touch the test set ONLY at the very end, once, with the chosen k_1se
```

---

## 3. Five datasets, five different k logics

![Validation curves of k-NN on five datasets: mean CV score, ±1 std band, best − 1 SE threshold, best k (orange dot) and 1-SE k (green diamond)](knn_k_selection_5_datasets.png)

*Figure 1. Validation curves of the five datasets (5×3 repeated stratified CV, training data only). The orange dot marks the best k, the green diamond the k chosen by the 1-SE rule, and the dotted line the best − 1 SE threshold. In panel 3 the measured class shares are 0.965/0.035 rather than 0.97/0.03, because 1% of the labels were flipped at random when the data was generated (`flip_y=0.01`). In panel 5 the best k and the 1-SE k are the same (5), so the diamond covers the dot ([Notebook](knn_k_selection_5_datasets.ipynb)).*

### 3.1 Iris: small, clean data has a wide plateau, but class size sets the ceiling

**What the data looks like, and why it is realistic.** 150 flowers, 4 measurement columns, 3 species, exactly 50 of each. The std ratio of the columns is only 4.1. Train/test split 112/38 ([Notebook](knn_k_selection_5_datasets.ipynb)). Course labs, small experiments and pilot studies look exactly like this: few rows, clean measurements, balanced classes. Penguins belongs to this group too.

**Deciding property:** few rows and clean classes. Each CV training part has 89–90 rows, i.e. about 30 flowers per species.

**The analyst's steps:**

1. Rough look: √n_train = 10.583. The classes are balanced, so the metric is accuracy. The std ratio is small, but the units may differ, so the scaler still goes in the pipeline.
2. Grid: odd k, 1–51 (26 values).
3. Curve: **best k = 3 (0.964 ± 0.024, SE 0.006)**, threshold 0.958. **1-SE k = 13 (0.962).** Plateau {3, 11, 13}. The plateau is not contiguous: k = 5–9 dips to 0.953–0.956.
4. Shape of the curve: flat up to k = 15 (0.956), then a fast drop: 0.944 at k = 17, 0.920 at k = 19, 0.893 at k = 25, 0.864 at k = 51 ([Notebook](knn_k_selection_5_datasets.ipynb)). The reason: as k approaches the roughly 30 examples per species, many neighbours from other species enter the vote. On small data, the ceiling for k is set by **the number of examples per class**, not by √n.
5. Memorisation check: at k = 1, training accuracy 1.000, CV 0.937 (gap 0.063). A moderate gap.
6. Test (k = 13): **0.974**. For information only: k = 3 gives 0.921 on the test set. The difference is **2 flowers** out of 38 test flowers. A difference that small is noise, which is exactly why the decision is made by the 15-score CV curve and not by the test set.

**Lesson:** on small, clean data any k between 3 and 15 is practically the same, but do not let k approach the number of examples per class.

### 3.2 Breast Cancer: with a 215,000-fold scale gap, scale first, then choose k

**What the data looks like, and why it is realistic.** 569 patients, 30 measurements, 2 classes (212 malignant, 357 benign, shares 0.373/0.627). The largest std is in `worst area` (569.357), the smallest in `fractal dimension error` (0.00265). **Ratio 215170.7** ([Notebook](knn_k_selection_5_datasets.ipynb)). Real medical, financial or sensor data mixes units such as areas, ratios, counts and percentages in one table, so this structure is very common.

**Deciding property:** the scale gap. k-NN uses Euclidean distance. Without scaling, the distance is set almost entirely by the columns with large numbers and the small-number columns are ignored. scikit-learn notes that scaled and unscaled data produce "completely different models" in k-NN ([scikit-learn: Importance of Feature Scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html)). **Established.**

**The analyst's steps:**

1. Rough look: `X.describe().loc["std"]` → max/min ratio 215170.7. That is a "scale first" signal. √n_train = 20.640, grid 1–61 (31 values).
2. Confirm the scaling decision with CV. CV accuracy scaled vs unscaled at the same k: 0.944 vs 0.910 at k = 1, 0.968 vs 0.937 at k = 5, 0.969 vs 0.929 at k = 13. Scaling gains about 3 points at every k and cuts the std from 0.027 to 0.009 ([Notebook](knn_k_selection_5_datasets.ipynb)).
3. Scaled curve: **best k = 11 (0.969 ± 0.009, SE 0.002)**, threshold 0.967. **1-SE k = 13 (0.969).** Plateau 5–13 (5 values, contiguous).
4. Unscaled curve for comparison: best k = 5 (0.937 ± 0.027), 1-SE k = 11, plateau 3–11. The best k changes with scaling, which is why k is always searched **after** the preprocessing is settled.
5. Memorisation check: at k = 1, training accuracy 1.000, CV 0.944 (gap 0.056).
6. Test (scaled, k = 13): **0.958**. For information only: scaled k = 11 gives 0.972 on the test set, unscaled k = 11 gives 0.951. The test difference between k = 11 and k = 13 is 2 of 143 patients, and their CV means are identical to three decimals (0.969), so the difference is noise.

**Lesson:** when column scales differ a lot, the scaling decision matters more than the exact value of k. Scale first, then search for k. Note: the recall of the malignant class (the clinically most expensive error) was not computed in this experiment; a real medical study should track recall as a metric too.

### 3.3 Imbalanced "fraud" data: change the metric and the chosen k changes

**What the data looks like, and why it is realistic.** 5,000 synthetic rows, 8 columns, 2 classes: 4,823 normal and 177 "fraud" (**0.965 / 0.035**). Std ratio 1.8, train/test 3750/1250 ([Notebook](knn_k_selection_5_datasets.ipynb)). Fraud detection, credit scoring and medical screening are typical problems where one class is much larger than the other. Hand and Vinciotti (2003) study choosing k for imbalanced classes on exactly these kinds of examples ([Hand & Vinciotti summary page](https://www.bohrium.com/paper-details/choosing-k-for-two-class-nearest-neighbour-classifiers-with-unbalanced-classes/812412473175965698-2594)).

**Deciding property:** class imbalance. As k grows the majority class fills the neighbourhood, and the drift of k-NN towards the larger class is a known problem ([Garg, Ghosh & Sarkar, arXiv:2206.10866](https://arxiv.org/abs/2206.10866)). **Established.**

**The analyst's steps:**

1. Rough look: minority share 0.035. At this share accuracy alone is misleading. √n_train = 61.237, grid 1–183 (92 values).
2. First build a **baseline** (a comparison model that learns nothing): `DummyClassifier(strategy="most_frequent")` says "normal" for every row. CV accuracy **0.965**, F1 0.000, balanced accuracy 0.500 ([Notebook](knn_k_selection_5_datasets.ipynb)).
3. Define the metrics. *Recall*: how many of the real frauds you catch. *Precision*: how many of the rows you call "fraud" really are fraud. *F1*: the harmonic mean of precision and recall; it is high only if both are high. *Balanced accuracy*: the mean of the recall of each class, designed for imbalanced data ([scikit-learn: balanced_accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)).
4. Draw the curves metric by metric:
   - **F1:** best k = 1 (0.479 ± 0.055, SE 0.014), threshold 0.464, **1-SE k = 3 (0.473)**, plateau 1–3.
   - **Accuracy:** best k = 3 (0.975 ± 0.004), 1-SE k = 5 (0.974).
   - **Balanced accuracy** and **recall:** both give best k = 1-SE k = 1 (0.703 and 0.419).
5. Put the candidate k values side by side (CV means, [Notebook](knn_k_selection_5_datasets.ipynb)):

   | k | Accuracy | F1 | Recall | Precision | Balanced accuracy |
   |---|---|---|---|---|---|
   | 1 | 0.968 | 0.479 | 0.419 | 0.579 | 0.703 |
   | 3 | 0.975 | 0.473 | 0.329 | 0.877 | 0.664 |
   | 5 | 0.974 | 0.441 | 0.291 | 0.969 | 0.645 |

   *Table 1. How the metrics change across candidate k on the imbalanced data.* As k grows, precision rises and recall falls.
6. See what happens at large k: F1 is 0.332 at k = 11, 0.208 at k = 21, 0.090 at k = 31 and 0.029 at k = 51. At k = 101, 151 and 181, F1 = 0, recall = 0 and accuracy = 0.965 (exactly the baseline). Panel 3 of Figure 1 shows F1 sticking to zero after about k = 61. The reason: k neighbours contain on average 0.035·k frauds, so once k is a little larger the majority vote almost never says "fraud".
7. `weights="distance"` (closer neighbours get a heavier vote, [scikit-learn KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)) barely changes the chosen k: on F1 the best k is still 1 (0.479) and the 1-SE k is still 3 (0.469). It only slows the collapse at large k a little: 0.147 vs 0.090 at k = 31.
8. Test (k = 3, uniform, 1-SE on F1): accuracy 0.970, precision 0.818, **recall 0.205, F1 0.327**, balanced accuracy 0.601. Confusion matrix: TN 1204, FP 2, FN 35, TP 9. Only 9 of the 44 frauds in the test set were caught ([Notebook](knn_k_selection_5_datasets.ipynb)).

Accuracy looks "great" at every k (0.97 and above), yet even the best model is only 1 point above the baseline. The real story is in recall: even the best k-NN catches only about 20–40% of the frauds. The large gap between CV F1 (0.473) and test F1 (0.327) is not surprising either: the test set has only 44 positives, and catching one more fraud changes recall by 0.023. Lowering the decision threshold or resampling (such as SMOTE) was **not tested** in this experiment, so how much they would help is unverified.

**Lesson:** on imbalanced data, choose the metric first. With the right metric, k gets smaller. Never report accuracy without the baseline.

### 3.4 Noisy moons: k = 1 memorises, a large k averages the noise away

**What the data looks like, and why it is realistic.** 3,000 points from `make_moons` with noise 0.45. 2 columns, two classes (1500/1500), std ratio 1.4, train/test 2250/750 ([Notebook](knn_k_selection_5_datasets.ipynb)). Any real problem with a curved boundary between two classes and noisy measurements (sensor readings, customer behaviour, borderline cases) looks like this. It is a scenario where the classes overlap heavily.

**Deciding property:** label noise and class overlap, with plenty of rows. In scikit-learn's words, a larger k generally suppresses the effect of noise but makes the boundaries less distinct ([scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)). **Established.**

**The analyst's steps:**

1. Rough look: √n_train = 47.434, grid 1–141 (71 values). The classes are balanced, so the metric is accuracy.
2. Curve: 0.758 at k = 1, 0.808 at k = 5, 0.823 at k = 15, 0.825 at k = 31, 0.827 at k = 51 ([Notebook](knn_k_selection_5_datasets.ipynb)). It climbs fast and flattens at about 0.82 (Figure 1, panel 4).
3. Choice: **best k = 81 (0.828 ± 0.012, SE 0.003)**, threshold 0.825. **1-SE k = 141**, which is the top of the grid. Plateau 17–141 (55 of 71 values).
4. Professional habit: if the chosen k lands on the edge of the grid, widen the grid. An extra check from k = 161 to 601 in steps of 20 gave 0.826 at 161, 0.823 at 201 and 241, 0.822 at 301, 0.818 at 401, 0.815 at 501 and 0.812 at 601. The recomputed **1-SE k = 161** (plateau 17–161), and the curve clearly falls after that. Because the step is 20, the true 1-SE k is somewhere between 161 and 181.
5. Memorisation check: at k = 1, training **1.000**, CV **0.758**. The gap of **0.242** is the largest of the five datasets. The decision-boundary figure in the notebook shows it visually: k = 1 draws little "islands" around single noisy points, while k = 141 draws an almost straight diagonal boundary.
6. Test (k = 141): **0.848**. For information only: 0.847 at k = 81 and 0.851 at k = 161. At k = 141 training (0.830), CV (0.827) and test (0.848) are close to each other, which is the sign of a model that does not overfit.

**Lesson:** on noisy, overlapping data a large k wins. Here a "large k" is not one magic number but "smooth enough": everything from k = 17 to k = 160 is within 0.003.

### 3.5 Digits: ten classes and tight clusters want a small k, and scaling hurts here

**What the data looks like, and why it is realistic.** 1,797 images of handwritten digits. 64 pixel columns, 10 classes (174–183 per class). Every pixel is in the same 0–16 range. Std ratio 277.2, and 3 columns have std zero (always-empty pixels). Train/test 1347/450 ([Notebook](knn_k_selection_5_datasets.ipynb)). Images, signals and sensor arrays, i.e. "many columns, all in the same unit", have this structure.

**Deciding property:** many classes, with tight, well-separated clusters across many same-unit columns. The neighbours are reliable, and as k grows the classes start to mix. Each CV training part has only about 108 images per class.

**The analyst's steps:**

1. Rough look: √n_train = 36.701, grid 1–109 (55 values). A std ratio of 277 looks high, but this is not a "different units" problem: the low-std pixels are on the border and almost always empty. So do not scale blindly; **test** it with CV.
2. Compare three kinds of preprocessing (CV accuracy, scaled / unscaled / PCA20):

   | k | Scaled | Unscaled | PCA(20), unscaled |
   |---|---|---|---|
   | 1 | 0.972 | 0.987 | 0.986 |
   | 5 | 0.975 | 0.985 | 0.985 |
   | 11 | 0.962 | 0.977 | 0.976 |
   | 21 | 0.950 | 0.964 | 0.967 |
   | 51 | 0.919 | 0.938 | 0.936 |

   *Table 2. CV accuracy on Digits by preprocessing and k ([Notebook](knn_k_selection_5_datasets.ipynb)).* *PCA (principal component analysis)* compresses many columns into fewer new columns while keeping as much of the information as possible. Here 20 components keep 0.895 of the training variance.
3. Scaled curve: best k = 1-SE k = **5** (0.975 ± 0.010), plateau 3–5. Unscaled curve: best k = 1 (0.987 ± 0.006), **1-SE k = 3** (0.987), plateau 1–3. PCA(20): best k = 1 (0.986), 1-SE k = 5, plateau 1–5.
4. Decision: CV clearly prefers unscaled. StandardScaler inflates the almost-always-empty border pixels to unit variance and adds noise to the distance. PCA(20) gives almost the same score with a third of the dimensions.
5. Memorisation check (scaled): at k = 1, training 1.000, CV 0.972 (gap only 0.028). On cleanly clustered data even k = 1 generalises well.
6. Test: unscaled k = 3 → **0.984**. For comparison: scaled k = 5 → 0.964, PCA(20) k = 5 → 0.980.

The curve keeps falling as k grows (unscaled, from 0.987 down to 0.938 at k = 51). Many classes mean fewer neighbours per class, which pushes k down. This experiment searched odd k only; with many classes an odd k does not prevent ties (see below), so searching every integer would be more correct.

**Lesson:** "always scale for k-NN" is a strong default, not a law. When the columns are already in the same unit, choose scaling with CV, just like k.

---

## 4. √n pointed to the right place in none of the five datasets

| # | Dataset | n | Columns | Classes | Class shares | Std ratio max/min | √n_train | Metric | Best k (mean ± std) | 1-SE k | Plateau (k within 1 SE) | Test score | Deciding property |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Iris | 150 | 4 | 3 | 0.333 each | 4.1 | 10.583 | accuracy | 3 (0.964 ± 0.024) | 13 | 3–13 (3 values, with gaps) | 0.974 | small n, clean classes: wide plateau but a ceiling of about 30 examples/class/fold |
| 2 | Breast Cancer | 569 | 30 | 2 | 0.373 / 0.627 | 215170.7 | 20.640 | accuracy | 11 (0.969 ± 0.009) | 13 | 5–13 (5) | 0.958 | scale gap: scale first (+3.2 points CV), then a medium k |
| 3 | Imbalanced (fraud-like) | 5000 | 8 | 2 | 0.965 / 0.035 | 1.8 | 61.237 | F1 (minority) | 1 (0.479 ± 0.055) | 3 | 1–3 (2) | F1 0.327 (accuracy 0.970, recall 0.205) | imbalance: metric choice; a large k wipes out the minority (F1 = 0 for k ≳ 61) |
| 4 | make_moons, noise 0.45 | 3000 | 2 | 2 | 0.5 / 0.5 | 1.4 | 47.434 | accuracy | 81 (0.828 ± 0.012) | 141 (grid edge; 161 after widening) | 17–141 (55 of 71) | 0.848 | noise/overlap with plenty of rows: a large k averages the noise |
| 5 | Digits | 1797 | 64 | 10 | 0.097–0.102 | 277.2 (3 zero-std columns) | 36.701 | accuracy | 5 (0.975 ± 0.010, scaled) | 5 (3 unscaled) | 3–5 (2) | 0.964 scaled; unscaled k = 3: 0.984 | many classes, tight same-unit clusters: small k, scaling hurts |

*Table 3. Summary of the five datasets. The test column shows the score at the 1-SE k with the relevant metric ([Notebook](knn_k_selection_5_datasets.ipynb)).*

The most instructive column of the table is √n_train against the 1-SE k:

| Dataset | √n_train (rough suggestion) | Chosen 1-SE k | Verdict |
|---|---|---|---|
| Iris | 10.583 | 13 | close, but by chance: class size sets the ceiling |
| Breast Cancer | 20.640 | 13 | √n is a bit too large |
| Imbalanced | 61.237 | 3 | **disaster**: F1 is almost 0 at k = 61 |
| Moons | 47.434 | 141 (161) | √n is far too small |
| Digits | 36.701 | 5 (3 unscaled) | √n is far too large; accuracy is clearly lower around k = 37 |

*Table 4. The mismatch between the √n rule and the measured k ([Notebook](knn_k_selection_5_datasets.ipynb)).*

There is a theoretical reason. k = ⌊√n⌋ satisfies the two conditions k-NN needs to be *consistent* (to approach the best possible error as the data grows to infinity): k must go to infinity and k/n must go to zero. But infinitely many other choices satisfy the same two conditions. The source itself advises against using the recipe blindly and recommends getting feedback from the data, i.e. choosing with CV or a test set ([HKUST COMP 2211 note, based on Devroye–Györfi–Lugosi 1996](https://hkleungai.github.io/learning-material-backup/COMP-2211-Spring-2022/notes/supp-k-nearest-neighbor-square-root-of-n-full.pdf)). So **what is established is "√n is consistent"; "√n is a good k" is only a rule of thumb**, and it did not hold in this experiment.

More advanced theory says that, under certain smoothness assumptions, the best k grows like n^(4/(d+4)) (d = effective dimension). That means √n matches the theory only at about 4 dimensions, and the constant in the formula depends on the class distributions and is unknown ([Samworth 2012, Annals of Statistics](https://ar5iv.labs.arxiv.org/html/1101.5783)). So no formula replaces CV. scikit-learn's own documentation says the best k is "highly data-dependent" ([scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)).

Two diagnostic tools come out of this table. First, **the training–CV gap at k = 1**: 0.242 for moons, 0.028–0.063 for the others. A large gap warns in advance that a large k will be preferred. Second, **test differences between k values on the same plateau** (Iris 0.974 / 0.921, Breast Cancer 0.958 / 0.972) are only 2 test rows each time. They are noise, not evidence that one k is better. Also keep in mind that all results rest on **a single train/test split** (random_state=42); how much the chosen k moves across different splits was not measured.

---

## 5. What to check first

**Is there a clear answer?** There is no single formula. But there is a clear list of where to look and **which direction** each finding pushes k. The table below organises that list as checks to do in 5–10 minutes before running CV. The "Basis" column shows how solid each row is.

| # | Indicator | What to look at / how to measure (code) | What you might see | Effect on k | What to do | Basis |
|---|---|---|---|---|---|---|
| 1 | **Number of rows n and √n** | `n = len(X_train)`; `np.sqrt(n)` | Small n (e.g. < 100): a jumpy CV curve. Large n: a wider range of k is possible | k grows with n, but much more slowly than n. √n is only a rough centre | Grid: from 1 to max(51, 3·√n_train). Use repeated CV on small n. Never take √n as the answer | Consistency **established**; using √n as a selection rule is a **rule of thumb** that failed 5/5 here ([HKUST](https://hkleungai.github.io/learning-material-backup/COMP-2211-Spring-2022/notes/supp-k-nearest-neighbor-square-root-of-n-full.pdf)) |
| 2 | **Examples per class (smallest class)** | `y_train.value_counts()`; per fold ≈ 0.8 × class count | Iris: ≈ 30 per class per fold. Digits: ≈ 108 per class | The score collapses as k approaches this number (Iris: k ≥ 17) | Keep the top of the grid well below the smallest class's count per fold | **This experiment**; the logic is the arithmetic of the vote |
| 3 | **Class balance** | `y.value_counts(normalize=True)`; `DummyClassifier(strategy="most_frequent")` | Small minority share (e.g. < 20%; here 3.5%). Accuracy ≈ baseline | Pushes k **down**. A large k drowns the minority in the vote (here F1 = 0 for k ≳ 61) | Metric: F1 / recall / `balanced_accuracy`, always with the baseline. Stratified CV. Try `weights="distance"`. Resample only inside the pipeline | k-NN drifting to the larger class **established** ([Garg et al.](https://arxiv.org/abs/2206.10866)); resampling inside the pipeline **established** ([imbalanced-learn](https://imbalanced-learn.org/stable/common_pitfalls.html)); the 20% cut-off is a **rule of thumb** |
| 4 | **Noise / class overlap** | Training accuracy − CV score at k = 1; compare CV at k = 1 and k ≈ 15; scatter plot | A large gap (moons: 0.242), or k = 15 much better than k = 1 (0.823 vs 0.758) | Pushes k **up**. Wide plateau | Widen the grid. Pick a large k with the 1-SE rule. If it lands on the edge, widen again | "A larger k suppresses noise" **established** ([scikit-learn](https://scikit-learn.org/stable/modules/neighbors.html)); 1-NN being inconsistent under label noise **established** ([Gao et al.](https://arxiv.org/abs/1607.07526v4)) |
| 5 | **Number of columns d / effective dimension** | `X.shape[1]`; `PCA().fit(X_train).explained_variance_ratio_.cumsum()` | d above about 15–20, or a few components explain most of the variance (Digits: 20 components 0.895) | Distances start to look alike; the score drops at every k | Use PCA or feature selection inside the pipeline. Try `p=1` (Manhattan). Tune the number of PCA components together with k | Nearest and farthest distances converging **established** ([Beyer et al. 1999](https://link.springer.com/chapter/10.1007%2F3-540-49257-7_15)); the advantage of L1 in high dimensions **established** ([Aggarwal et al. 2001](https://link.springer.com/chapter/10.1007/3-540-44503-X_27)); the 15–20 cut-off is approximate |
| 6 | **Column scale gap** | `X.describe().loc["std"]` → max/min ratio | Ratio above 10 with different units (Breast Cancer: 215170.7) | Scale first. The best k changes with scaling (5 unscaled, 11 scaled) | `StandardScaler` inside the pipeline, then search k **again**. With outliers, `RobustScaler`. If the columns share a unit (Digits), compare scaled and unscaled with CV | Scaling changing the k-NN model **established** ([scikit-learn](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html)); "it can hurt with a shared unit" is **this experiment** |
| 7 | **Number of classes** | `y.nunique()` | 2 classes / 3 or more | With 2 classes an odd k prevents ties. Many classes with few examples each push k **down** (Digits: 1-SE k = 3–5) | With 2 classes search odd k only. With more classes search every integer; with 3 classes even k = 5 can tie 2-2-1 | The odd-k rule is a **rule of thumb** ([arXiv:0912.1014](https://arxiv.org/pdf/0912.1014)); results depending on data order when distances tie **established** ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)) |
| 8 | **Categorical columns** | `X.dtypes`; `nunique()` for each column | Many-level categories, mixed types | One-hot adds dimensions and creates more equal distances (ties) | One-hot + scaling, or Gower distance with `metric="precomputed"`. If categories dominate, question whether k-NN is the right model | Gower overweighting categorical columns **established** ([arXiv:1905.02257](https://arxiv.org/pdf/1905.02257)); `precomputed` support **established** ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)); not tested here |
| 9 | **Density differences** | Histogram of 5th-neighbour distances from `NearestNeighbors(n_neighbors=5).fit(X).kneighbors()` | A long right tail or several peaks | One global k smooths too much in sparse regions and too little in dense ones | Add `weights=["uniform","distance"]` to the grid. Try `RadiusNeighborsClassifier` | Radius-based methods possibly doing better on non-uniformly sampled data **established** ([scikit-learn](https://scikit-learn.org/stable/modules/neighbors.html)); the histogram idea is a **rule of thumb** |
| 10 | **Data size / compute cost** | Is n 10⁵–10⁶ or more? Is d large? | Every k × every fold means new neighbour searches | A wide k range is possible in theory, but the search is expensive | Use a log-spaced grid on a stratified subsample (1, 3, 5, 9, 15, 25, 41, 71, …), then refine around the best region. Use trees (KD/Ball) or an approximate neighbour index (HNSW) | Brute force O[D·N²] and KD-trees slowing above D ≈ 20 **established** ([scikit-learn](https://scikit-learn.org/stable/modules/neighbors.html)); HNSW **established** ([Malkov & Yashunin](https://arxiv.org/abs/1603.09320)); the log grid is a **rule of thumb** |
| 11 | **Edge of the curve** (after CV) | Is the chosen k the largest value in the grid? | Moons: 1-SE k = 141 = end of the grid | The real k may be larger | Widen the grid and choose again (for moons it rose to 161) | **Rule of thumb**, **this experiment** |

*Table 5. Indicators to check before searching for k.*

Direction summary, from this experiment and the sources:

| What you see | Where k goes | Example (this experiment) |
|---|---|---|
| Lots of noise / overlapping classes | **Larger k** | Moons: 1-SE k = 141–161 |
| Strong class imbalance | **Smaller k** (and the metric changes) | Fraud: 1-SE k on F1 = 3 |
| Many classes, few examples per class | **Smaller k** | Digits: 3–5 |
| Small n | Low ceiling (class size) | Iris: collapse at k ≥ 17 |
| Clean, well-separated classes | Wide plateau, many k equivalent | Iris 3–13, Breast Cancer 5–13, Penguins 5–11 and 27–41 |
| Large scale gap | Scale first; k is secondary | Breast Cancer: +3 points |
| High dimension | Reduce dimensions first; k is secondary | Digits: 0.986 with PCA(20) |

*Table 6. The direction in which data properties push k.*

The concrete defaults a practitioner actually uses:

| Decision | Concrete default | Basis |
|---|---|---|
| Test split | `test_size=0.2–0.25`, `stratify=y`, the test set used once at the end | **Established** ([scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html)) |
| CV | 5 folds (the `GridSearchCV` default, stratified for classification) or 10 folds. On small data, 5×3 repeated | The 5-fold default **established** ([GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)); 10 folds as the best trade-off comes from Kohavi's experiments ([Raschka](https://arxiv.org/pdf/1811.12808)) |
| k grid | Odd k for 2 classes, every integer for more; from 1 to max(51, 3·√n_train); log-spaced for large n | **Rule of thumb**. No primary source found for "search up to 20–50", only convention |
| Preprocessing | `Pipeline(StandardScaler → KNN)`; if the columns share a unit, also try unscaled | **Established** (pipeline) + **this experiment** (Digits) |
| Metric | Balanced classes: accuracy. Imbalanced: F1 / recall / `balanced_accuracy` + baseline | **Established** ([scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html)) |
| Tuned together with k | `weights=["uniform","distance"]`, `p=[1, 2]` | **Rule of thumb** ([scikit-learn API](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)) |
| Selection rule | 1-SE: the largest k above best − std/√(number of scores). Report which threshold (SE or std) you used | **Rule of thumb** ([Raschka](https://arxiv.org/pdf/1811.12808); critique: [Chen & Yang](https://www.mdpi.com/2571-905X/4/4/51)) |
| Starting value | `n_neighbors=5` in scikit-learn, but this number was not chosen as "the best" | **Established** (the default value) ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)) |

*Table 7. Concrete defaults.*

---

## Conclusion

The main lesson of this study: in k-NN, k is not a dial you tune on its own but the result of earlier decisions. In two of the five datasets (Breast Cancer and Digits) a preprocessing decision had to come before any discussion of k: scale or not, apply PCA or not. In one (fraud) the measuring tool itself, the metric, had to change. The logic that led to "0.951 at k = 5" in the Penguins lab was right. Applying it next time to the CV curve on the training data instead of the test set, reporting a plateau instead of a single "best k", and justifying the choice with an explicit rule such as 1-SE takes a report from "I found a result" to "here is why the result can be trusted".

Some questions remain open. All numbers come from a single train/test split. Decision-threshold tuning and resampling, which might matter more than k on the fraud data, were not tried. The 1-SE rule itself is a debated rule of thumb. So rather than memorising the k values in these tables, learn the order of checks in Table 5 and the direction logic in Table 6. When you meet a new dataset you will not guess k: you will set the range and the metric with these indicators and read the answer off the CV curve.

---

*Source: follow-up research to DSA 107 Lab 9 (Palmer Penguins), 2 December 2026. Related Claude skill: `knn-k-selection`.*
