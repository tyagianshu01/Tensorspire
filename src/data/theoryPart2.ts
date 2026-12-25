import type { ProblemTheory } from '../problems.types'

export const theoryPart2: Record<number, ProblemTheory> = {
  2: {
    whereUsed:
      'Evaluating search engines, retrieval-augmented generation (RAG) top-k context windows, and e-commerce product carousels.',
    whyItMatters:
      'Users typically inspect only the first k items; counting duplicate items multiple times artificially inflates precision and recall.',
    mathIntuition: [
      'Precision@k measures result purity (unique relevant hits in top k divided by k), while Recall@k measures coverage (unique relevant hits in top k divided by all relevant items).',
      'As k increases, Recall@k rises monotonically while Precision@k typically trades off against recall.',
    ],
    keyFormulas: ['Precision@k = |unique(ranked[:k]) ∩ relevant| / k', 'Recall@k = |unique(ranked[:k]) ∩ relevant| / |relevant|'],
    diagram: 'confusion-roc',
    diagramCaption: 'Top-k prefix truncation balances recommendation purity vs catalog coverage.',
  },
  3: {
    whereUsed:
      'Analytics reporting, customer LTV aggregation, category feature engineering, and preparing aggregated tables before joining.',
    whyItMatters:
      'Default groupby leaves the grouping key in the DataFrame index and keeps hash order unless reset and sorted cleanly.',
    mathIntuition: [
      'Grouping partitions rows by equivalence class of category and applies the monoid sum Σ amount inside each bucket.',
      'Resetting the index restores relational 2D table structure compatible with downstream joins.',
    ],
    keyFormulas: ['revenue(c) = Σ_{row : category=c} amount'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Partition rows by category key before summing numeric revenue.',
  },
  4: {
    whereUsed:
      'Primary node-splitting criterion inside CART decision trees, Random Forests, and interpretable rule induction.',
    whyItMatters:
      'Decision trees must prefer child nodes dominated by one class; Gini quantifies label mixedness without needing logarithms.',
    mathIntuition: [
      'Suppose we draw a label randomly from a node (class i has probability p_i) and assign it a random label drawn from the same distribution (correct with probability p_i, wrong with 1 - p_i).',
      'The expected misclassification probability across all classes is Σ p_i (1 - p_i) = 1 - Σ p_i².',
    ],
    keyFormulas: ['Gini(S) = 1 - Σᵢ pᵢ²   ∈ [0, 1 - 1/K]'],
    diagram: 'tree-split',
    diagramCaption: 'Measures expected random-assignment error rate inside a node.',
  },
  6: {
    whereUsed:
      'Automated schema validation, data-quality gates (Great Expectations / dbt tests), and choosing drop vs imputation strategies.',
    whyItMatters:
      'Standard Python `is None` misses Pandas `NaN`, `pd.NA`, and `pd.NaT`, under-reporting null contamination across numeric and datetime columns.',
    mathIntuition: [
      'Pandas null detection unifies IEEE NaN floats, Python None objects, nullable pd.NA scalars, and missing timestamps pd.NaT under a single mask.',
      'Casting sums to Python int prevents numpy.int64 serialization surprises in JSON APIs.',
    ],
    keyFormulas: ['missing[col] = int(frame[col].isna().sum())'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Column-wise null census preserving full schema width and key ordering.',
  },
  8: {
    whereUsed:
      'Core relational reporting pattern across SaaS churn dashboards, CRM summaries, and customer activity scorecards.',
    whyItMatters:
      'Inner joins silently erase zero-order users, while LEFT JOIN + COUNT(*) wrongly counts unmatched NULL rows as order_count = 1.',
    mathIntuition: [
      'A LEFT JOIN preserves every customer row, padding non-matching order columns with NULL.',
      'SQL aggregate COUNT(o.order_id) ignores NULLs—yielding exact 0 for inactive customers—whereas COUNT(*) counts rows indiscriminately.',
    ],
    keyFormulas: ['LEFT JOIN orders + COUNT(o.order_id)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'LEFT JOIN retains unmatched parents while column COUNT counts non-NULL children.',
  },
  10: {
    whereUsed:
      'Robust outlier detection (`[Q1 - 1.5·IQR, Q3 + 1.5·IQR]` Tukey fences), RobustScaler preprocessing, and skewed SLA/latency monitoring.',
    whyItMatters:
      'Standard deviation explodes in the presence of a single corrupted extreme outlier, whereas IQR measures dispersion strictly across the central 50% of mass.',
    mathIntuition: [
      'Sorting values places order statistics at fractional index (n - 1) · q.',
      'Linear interpolation between adjacent order indices produces smooth Q1 (q = 0.25) and Q3 (q = 0.75) whose difference Q3 - Q1 resists up to 25% tail contamination.',
    ],
    keyFormulas: ['pos = (n - 1) · q', 'IQR = Q3 - Q1'],
    diagram: 'scaling-range',
    diagramCaption: 'Central 50% span between 25th and 75th percentiles ignores tail outliers.',
  },
  12: {
    whereUsed:
      'Setting operating cutoffs for fraud alerts, medical screening classifiers, and imbalanced churn predictions.',
    whyItMatters:
      'When positives represent 2% of traffic, a default 0.50 threshold often achieves near-zero recall; sweeping candidate score cutoffs matches business precision-recall goals.',
    mathIntuition: [
      'F1 is the harmonic mean 2·Precision·Recall / (Precision + Recall) = 2·TP / (2·TP + FP + FN), punishing extreme precision/recall imbalance.',
      'Evaluating every unique predicted score discovers every distinct operating point without grid resolution loss.',
    ],
    keyFormulas: ['F1(t) = 2·TP / (2·TP + FP + FN)'],
    diagram: 'confusion-roc',
    diagramCaption: 'Sweeping score threshold t trades off TP, FP, and FN to maximize F1.',
  },
  14: {
    whereUsed:
      'Error analysis dashboards in multiclass vision, NLP intent classification, and model fairness audits across cohorts.',
    whyItMatters:
      'High overall accuracy masks systematic confusion between minority classes; inspecting off-diagonal cells highlights label confusion pairs.',
    mathIntuition: [
      'Matrix entry M[i, j] counts how many times true class labels[i] was predicted as labels[j].',
      'Diagonal entries M[i, i] hold true positives per class, row sums give ground-truth class counts, and column sums give predicted counts.',
    ],
    keyFormulas: ['M[i, j] = count(y_true = labels[i] ∧ y_pred = labels[j])'],
    diagram: 'confusion-roc',
    diagramCaption: 'Cross-tabulates actual class rows against predicted class columns.',
  },
  15: {
    whereUsed:
      'Training objective and proper scoring rule for ad click-through rate (CTR), calibrated forecasting, and Kaggle binary classification competitions.',
    whyItMatters:
      'Log loss is a strictly proper scoring rule: expected loss is minimized if and only if predicted probabilities equal true posterior probabilities.',
    mathIntuition: [
      'Cross-entropy -y log p - (1 - y) log(1 - p) diverges sharply toward +∞ when predicting confidence 0 or 1 on the wrong class.',
      'Clipping predictions into [1e-7, 1 - 1e-7] keeps rare confident errors bounded.',
    ],
    keyFormulas: ['L = -mean(y · log(clip(p)) + (1 - y) · log(1 - clip(p)))'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Logarithmic penalty rewards well-calibrated probabilities over overconfident guesses.',
  },
  16: {
    whereUsed:
      'Assessing probability trustworthiness in medical triage, credit risk scoring, weather models, and deep neural network temperature scaling.',
    whyItMatters:
      'Modern deep networks often maintain high accuracy/AUC while outputting overconfident 0.99 scores that correspond to only 80% empirical accuracy.',
    mathIntuition: [
      'Perfect calibration requires P(Y = 1 | p̂ = c) = c for all confidence levels c ∈ [0, 1].',
      'Partitioning predictions into m confidence bins measures the sample-weighted L1 gap between empirical positive fraction and average predicted confidence.',
    ],
    keyFormulas: ['ECE = Σₘ (|Bₘ| / N) · |acc(Bₘ) - conf(Bₘ)|'],
    diagram: 'calibration-bins',
    diagramCaption: 'Reliability bars measure vertical deviation from the y = x calibration diagonal.',
  },
  19: {
    whereUsed:
      'Threshold-independent ranking evaluation across credit underwriting, medical diagnostics, fraud ranking, and binary Kaggle benchmarks.',
    whyItMatters:
      'Unlike accuracy, ROC AUC stays invariant to monotonic score transformations and handles extreme class skew cleanly when ranking quality matters.',
    mathIntuition: [
      'AUC equals the Mann-Whitney U probability P(score(pos) > score(neg)) + 0.5·P(score(pos) == score(neg)).',
      'Giving tied scores exactly 0.5 credit keeps evaluation unbiased against input ordering.',
    ],
    keyFormulas: ['AUC = Σ_{pos,neg} [1(s₊ > s₋) + 0.5·1(s₊ = s₋)] / (N₊ · N₋)'],
    diagram: 'confusion-roc',
    diagramCaption: 'Equivalent to pairwise concordance probability plus half credit on ties.',
  },
  20: {
    whereUsed:
      'A/B testing metric uncertainty, small-sample clinical trials, and non-parametric confidence bounds on offline eval metrics.',
    whyItMatters:
      'Closed-form Normal intervals misrepresent skewed revenue or latency averages; empirical bootstrapping makes no parametric distribution assumption.',
    mathIntuition: [
      'Sampling n points with replacement simulates drawing fresh samples from the empirical distribution F̂_n.',
      'Taking the (α/2) and (1 - α/2) quantiles across B resample means captures finite-sample skewness and variance directly.',
    ],
    keyFormulas: ['CI = [percentile_{100·α/2}(μ̂*), percentile_{100·(1-α/2)}(μ̂*)]'],
    diagram: 'calibration-bins',
    diagramCaption: 'Empirical quantiles of resampled means form non-parametric confidence intervals.',
  },
  21: {
    whereUsed:
      'CDC warehouse snapshots, user profile state extraction, subscription billing status tables, and event deduplication.',
    whyItMatters:
      'Using MAX(occurred_at) inside GROUP BY drops auxiliary columns like event_type and fails when timestamps collide; partitioned ROW_NUMBER keeps full row integrity.',
    mathIntuition: [
      'Partitioning by account_id creates independent ordered streams per entity.',
      'Ordering by (occurred_at DESC, event_id DESC) breaks ties cleanly and selects exactly rank 1 per account.',
    ],
    keyFormulas: ['ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY occurred_at DESC, event_id DESC)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Window partitioning isolates each entity timeline before taking row 1.',
  },
  22: {
    whereUsed:
      'Leaderboards, regional top-seller analytics, recommender category caps, and grouped SKU performance reports.',
    whyItMatters:
      'Applying RANK before summing sales ranks individual transactions rather than product totals, while ROW_NUMBER drops genuine rank-2 ties.',
    mathIntuition: [
      'Aggregate to the (store_id, product_id) grain first via GROUP BY.',
      'Competition RANK() assigns identical rank on ties and skips subsequent ranks cleanly (`1, 2, 2, 4`).',
    ],
    keyFormulas: ['RANK() OVER (PARTITION BY store_id ORDER BY SUM(amount) DESC)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Two-stage grain aggregation followed by partitioned competition ranking.',
  },
  23: {
    whereUsed:
      'Demand forecasting dashboards, rolling traffic smoothing, and SQL feature tables.',
    whyItMatters:
      'Applying window AVG directly over raw unaggregated orders weights busy days disproportionately by transaction count instead of computing equal-day averages.',
    mathIntuition: [
      'Collapse raw orders down to daily grain (`order_date`, `daily_orders`) first.',
      'Slide a physical 3-row window (`2 PRECEDING AND CURRENT ROW`) along sorted `order_date` using floating-point division.',
    ],
    keyFormulas: ['AVG(daily_orders * 1.0) OVER (ORDER BY order_date ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Daily grain rollup followed by a 3-row trailing sliding window frame.',
  },
  24: {
    whereUsed:
      'Joining feature lookup tables onto event logs in batch scoring, time-series feature enrichment, and ETL transformations.',
    whyItMatters:
      'Pandas `pd.merge` can reorder rows or reset row indices unexpectedly unless join alignment explicitly preserves left-table ordering.',
    mathIntuition: [
      'A relational left lookup attaches matching attributes by foreign key without filtering, sorting, or duplicating rows when keys are unique on the dimension table.',
    ],
    keyFormulas: ['events[k] ↦ users.segment[events.user_id[k]] (NaN if absent)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Dimension map enriches every event row in place without altering order.',
  },
  25: {
    whereUsed:
      'Preparing daily time-series inputs for ARIMA/Prophet/lag features and ensuring billing charts show zero-revenue days accurately.',
    whyItMatters:
      'Lagging sparse series without zero-filling absent dates treats a 3-day gap identically to a 1-day step.',
    mathIntuition: [
      'Aggregate transaction timestamps down to calendar date grain, then align against a dense continuous calendar index spanning [min_date, max_date] filling gaps with 0.',
    ],
    keyFormulas: ['calendar = [d_min, d_min + 1, ..., d_max]'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Dense calendar reindexing inserts explicit 0 entries for quiet days.',
  },
  26: {
    whereUsed:
      'Benchmark comparison tables in MLflow / Weights & Biases, model selection matrices, and pivoting long telemetry into tabular ML features.',
    whyItMatters:
      'Without explicit metric ordering and empty-column handling, wide pivots drop missing metrics and vary schema across experiment runs.',
    mathIntuition: [
      'Pivoting converts `(row_key, col_key, val)` triples into a 2D matrix indexed by unique sorted `run_id` and fixed `metric_order` columns.',
    ],
    keyFormulas: ['Matrix[run_id, metric] = value   (NaN if absent)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Long key-value telemetry reshapes onto deterministic sorted run rows and metric columns.',
  },
  30: {
    whereUsed:
      'Feature/data drift detection in MLOps monitoring, GAN training objectives, and comparing topic distributions.',
    whyItMatters:
      'Raw KL divergence explodes to +∞ whenever q(x) = 0 while p(x) > 0, and depends asymmetrically on argument order; JSD fixes both.',
    mathIntuition: [
      'Mixing P and Q into M = 0.5·(P + Q) ensures M(x) > 0 wherever either P(x) > 0 or Q(x) > 0.',
      'Averaging base-2 KL(P || M) and KL(Q || M) produces a symmetric bounded divergence in [0, 1] (square root of JSD is even a true metric!).',
    ],
    keyFormulas: ['M = ½(P + Q)', 'JSD₂(P, Q) = ½ KL₂(P || M) + ½ KL₂(Q || M) ∈ [0, 1]'],
    diagram: 'calibration-bins',
    diagramCaption: 'Comparing both distributions against their midpoint M keeps divergence finite and symmetric.',
  },
  40: {
    whereUsed:
      'Error bars in experiment charts, A/B test sample size planning, and hypothesis test statistics.',
    whyItMatters:
      'Confusing population std (ddof=0) vs sample std (ddof=1) or standard deviation vs standard error misstates confidence intervals on small samples.',
    mathIntuition: [
      'If individual observations have variance σ², the mean of n independent observations has variance σ² / n and standard deviation σ / √n.',
      'Substituting Bessel-corrected sample standard deviation s gives the empirical standard error s / √n.',
    ],
    keyFormulas: ['SE = s / √n,   s = √(Σ(xᵢ - x̄)² / (n - 1))'],
    diagram: 'calibration-bins',
    diagramCaption: 'Uncertainty around the mean shrinks proportionally to 1 / √n.',
  },
  41: {
    whereUsed:
      'Conversion rate dashboards, bandit lower/upper confidence bounds (UCB), Reddit/ranking confidence sorting, and small-sample proportions.',
    whyItMatters:
      'The textbook Wald interval p ± z·√(p(1-p)/n) gives zero width on 0/10 or 5/5 conversions, producing absurd 100% certainty from tiny samples.',
    mathIntuition: [
      'Solving the score test inequality |p̂ - p| ≤ z·√(p(1-p)/n) directly as a quadratic in true p shifts the center slightly toward 0.5 and guarantees bounds stay inside [0, 1].',
    ],
    keyFormulas: ['center = (p + z²/(2n)) / (1 + z²/n)', 'half = (z/(1 + z²/n)) · √(p(1-p)/n + z²/(4n²))'],
    diagram: 'calibration-bins',
    diagramCaption: 'Exact binomial score inversion stays valid even at extreme 0% and 100% rates.',
  },
  42: {
    whereUsed:
      'ID3/C4.5 decision tree splitting, compression bounds, feature selection mutual information, and distribution uniformity checks.',
    whyItMatters:
      'Unweighted class counts miss skewed label certainty; Shannon entropy measures expected optimal encoding bits per observation.',
    mathIntuition: [
      'An outcome of probability p carries -log₂(p) bits of surprise; weighting across all observed classes gives average uncertainty H = -Σ p_i log₂(p_i).',
      'Pure distributions yield 0 bits, while K equally likely outcomes maximize entropy at log₂(K) bits.',
    ],
    keyFormulas: ['H(S) = -Σᵢ pᵢ log₂(pᵢ) ≥ 0'],
    diagram: 'tree-split',
    diagramCaption: 'Measures expected uncertainty in bits from label distribution proportions.',
  },
  43: {
    whereUsed:
      'Validating LLM/ranker score ordering against human Likert judgments, monotonic feature correlation, and non-linear sensor tracking.',
    whyItMatters:
      'The shortcut formula 1 - 6Σd² / (n(n²-1)) fails mathematically whenever duplicate tied values appear.',
    mathIntuition: [
      'Replacing raw numbers with 1-based average ranks converts arbitrary monotonic relationships into linear rank relationships.',
      'Running exact Pearson correlation on the tied rank vectors handles arbitrary ties and constant sequences gracefully.',
    ],
    keyFormulas: ['ρ = corr(avg_rank(x), avg_rank(y)) ∈ [-1, 1]'],
    diagram: 'vector-angle',
    diagramCaption: 'Pearson correlation on fractional tie-averaged ranks measures monotonic alignment.',
  },
  50: {
    whereUsed:
      'Leakage-free temporal feature generation (lifetime spend before or at each purchase) in fraud detection and churn tables.',
    whyItMatters:
      'Summing across unsorted rows leaks future transactions backward; altering output row order misaligns features with caller labels.',
    mathIntuition: [
      'Partition cumulative addition chronologically within each customer ID using deterministic tie-breaking, then re-project onto original row positions.',
    ],
    keyFormulas: ['cum_spend(t) = Σ_{τ ≤ t, same customer} amount(τ)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Temporal customer sort computes cumulative spend before restoring caller row order.',
  },
  51: {
    whereUsed:
      'Executive KPI finance reporting, SaaS MRR growth tracking, and sequential trend anomaly detection.',
    whyItMatters:
      'Zero division on turnaround months (previous revenue = 0) crashes queries unless guarded explicitly; running LAG before monthly aggregation computes transaction deltas instead of monthly deltas.',
    mathIntuition: [
      'Aggregate daily sales up to YYYY-MM grain first, then read the prior observed month via LAG() OVER (ORDER BY month) and guard division by zero.',
    ],
    keyFormulas: ['pct_change = (rev_t - rev_{t-1}) / rev_{t-1}'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Monthly CTE aggregation followed by ordered LAG window comparison.',
  },
  52: {
    whereUsed:
      'Web/app telemetry sessionization, user engagement funnel attribution, and behavioral feature engineering from raw clickstreams.',
    whyItMatters:
      'Off-by-one boundary comparisons (> 1800 vs >= 1800) split sessions incorrectly right on the 30-minute boundary.',
    mathIntuition: [
      'Sort events chronologically per user, mark rows whose time gap from the preceding event exceeds 1800s as session boundaries (1 vs 0), take a running cumulative sum to label session IDs, and aggregate each session.',
    ],
    keyFormulas: ['new_session = 1 if (t - t_prev > 1800 or NULL) else 0', 'session_id = Σ new_session'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Gaps exceeding 1800s increment the cumulative session counter per user.',
  },
  53: {
    whereUsed:
      'Evaluating multi-hundred-class vision classifiers (ImageNet Top-5), candidate rerankers, and next-token accuracy.',
    whyItMatters:
      'In tasks with hundreds of valid near-synonyms or large label spaces, top-1 accuracy understates whether the true answer ranks near the top.',
    mathIntuition: [
      'Sort each row’s class indices descending by predicted score (breaking ties stably by smaller class index) and check membership of the true label inside the first k slots.',
    ],
    keyFormulas: ['Acc@k = (1/n) Σᵢ 1[yᵢ ∈ top_k(scoresᵢ)]'],
    diagram: 'confusion-roc',
    diagramCaption: 'Counts a prediction correct whenever the true label falls in the top k classes.',
  },
  54: {
    whereUsed:
      'Class-imbalanced multiclass benchmarks (NLP NER tags, defect classification, multi-disease screening).',
    whyItMatters:
      'Micro-F1/accuracy let majority classes hide total failure on rare classes; averaging per-class F1 across all fixed classes reveals every class equally.',
    mathIntuition: [
      'Compute binary F1 = 2·TP / (2·TP + FP + FN) independently per label in the fixed list (0.0 when undefined), then take the unweighted mean across all listed classes.',
    ],
    keyFormulas: ['Macro-F1 = (1 / |L|) Σ_{c ∈ L} F1_c'],
    diagram: 'confusion-roc',
    diagramCaption: 'Equal unweighted mean across every class in the fixed class list.',
  },
  55: {
    whereUsed:
      'Regression objectives robust to noisy labels, object detection bounding-box heads (Smooth L1), and Deep Q-Network TD errors.',
    whyItMatters:
      'MSE squares outliers into destabilizing gradients, while pure L1 has non-smooth kink derivatives around 0; Huber achieves smooth quadratic curvature near 0 and bounded linear slope outside delta.',
    mathIntuition: [
      'Matching both value and first derivative at |e| = δ yields ½e² inside |e| ≤ δ and δ(|e| - ½δ) outside.',
    ],
    keyFormulas: ['L_δ(e) = ½e² if |e| ≤ δ else δ(|e| - ½δ)'],
    diagram: 'gd-landscape',
    diagramCaption: 'Quadratic bowl inside [-δ, +δ] transitions smoothly to linear tails.',
  },
  56: {
    whereUsed:
      'Object detection mAP (COCO/Pascal VOC), imbalanced fraud/anomaly retrieval evaluation, and information retrieval ranking benchmarks.',
    whyItMatters:
      'Because positives can be 1% of samples, ROC AUC can look deceptively high even when precision is poor; Average Precision focuses directly on precision across positive hits.',
    mathIntuition: [
      'Integrating precision against increments in recall across grouped score thresholds prevents arbitrary tie-ordering bias.',
    ],
    keyFormulas: ['AP = Σₜ (Rₜ - Rₜ₋₁) · Pₜ'],
    diagram: 'confusion-roc',
    diagramCaption: 'Sums step-wise precision weighted by recall gains across ranked score groups.',
  },
  60: {
    whereUsed:
      'Threshold selection visuals, clinical diagnostic tradeoff curves, and model comparison across operating regimes.',
    whyItMatters:
      'Emitting separate points inside tied score blocks draws misleading staircase artifacts that vary with input row order.',
    mathIntuition: [
      'Threshold t = +∞ predicts all negatives -> (0.0, 0.0).',
      'As threshold drops through distinct sorted scores, absorb all observations sharing threshold t before recording (FP / N_neg, TP / N_pos).',
    ],
    keyFormulas: ['FPR(t) = FP(t) / N₋,   TPR(t) = TP(t) / N₊'],
    diagram: 'confusion-roc',
    diagramCaption: 'Traces (FPR, TPR) across distinct descending score blocks starting at (+∞, 0, 0).',
  },
  69: {
    whereUsed:
      'Medical diagnostic testing, spam filtering updates, sensor fusion, and Bayesian belief tracking.',
    whyItMatters:
      'Human intuition routinely ignores low prior base rates (base-rate fallacy), vastly overestimating posterior probability from a single positive test.',
    mathIntuition: [
      'Posterior odds update multiplies prior odds by likelihood ratio, normalized across total marginal probability P(E) = P(E|H)P(H) + P(E|¬H)(1 - P(H)).',
    ],
    keyFormulas: ['P(H | E) = (P(H) · P(E|H)) / (P(H)P(E|H) + (1 - P(H))P(E|¬H))'],
    diagram: 'calibration-bins',
    diagramCaption: 'Reweights prior plausibility by relative likelihood under positive vs negative hypotheses.',
  },
  70: {
    whereUsed:
      'Gold-standard imbalanced binary classification metric in bioinformatics, churn, fraud, and industrial defect inspection.',
    whyItMatters:
      'Unlike F1 (which ignores True Negatives and flips when labels invert), MCC achieves high scores only when predictions perform well on BOTH positives and negatives.',
    mathIntuition: [
      'MCC equals the exact Pearson correlation between binary vectors y_true and y_pred in {0, 1}.',
      '+1 indicates perfect prediction, 0 matches random guessing, and -1 indicates total inversion.',
    ],
    keyFormulas: ['MCC = (TP·TN - FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))'],
    diagram: 'confusion-roc',
    diagramCaption: 'Balanced correlation summary across all four confusion quadrants.',
  },
  71: {
    whereUsed:
      'Measuring human annotator agreement in LLM RLHF / dataset labeling guidelines, radiology agreement, and quality audits.',
    whyItMatters:
      'Raw percent agreement looks high even when annotators guess randomly if one label dominates 90% of examples; Kappa subtracts expected random agreement.',
    mathIntuition: [
      'Expected random agreement p_e sums P(rater1 = k) · P(rater2 = k) assuming independent guesses matching observed marginals.',
      'Dividing observed excess (p_o - p_e) by maximum possible excess (1 - p_e) normalizes score up to 1.0.',
    ],
    keyFormulas: ['κ = (p₀ - pₑ) / (1 - pₑ),   pₑ = Σₖ P₁(k)·P₂(k)'],
    diagram: 'confusion-roc',
    diagramCaption: 'Normalizes observed agreement above random chance baseline.',
  },
  72: {
    whereUsed:
      'Primary offline metric for web search engines, learning-to-rank (LambdaMART), e-commerce relevance, and RAG rerankers.',
    whyItMatters:
      'Binary precision ignores graded relevance (highly relevant vs slightly relevant) and treats position 1 equally to position 10.',
    mathIntuition: [
      'Gain 2^rel - 1 exponentially favors top relevance grades, while discount 1 / log₂(i + 2) penalizes lower positions smoothly.',
      'Dividing DCG@k by ideal IDCG@k bounds score cleanly in [0.0, 1.0] across queries with different relevant counts.',
    ],
    keyFormulas: ['DCG@k = Σ_{i=0}^{min(k,n)-1} (2^{relᵢ} - 1) / log₂(i + 2)', 'NDCG@k = DCG@k / IDCG@k'],
    diagram: 'confusion-roc',
    diagramCaption: 'Logarithmically discounted graded gains normalized by ideal oracle sorting.',
  },
  73: {
    whereUsed:
      'Industry-default A/B testing hypothesis test across experimentation platforms (Optimizely, Statsig, GrowthBook).',
    whyItMatters:
      'Treatment variants often alter variance as well as mean (e.g., power users responding strongly); Student’s pooled t-test fails when variances and sizes differ.',
    mathIntuition: [
      'Using unpooled variance estimate s_a² / n_a + s_b² / n_b computes exact standard error for the difference of means under unequal group spreads.',
    ],
    keyFormulas: ['t = (x̄_a - x̄_b) / √(s_a² / n_a + s_b² / n_b)'],
    diagram: 'calibration-bins',
    diagramCaption: 'Unpooled two-sample comparison safe under unequal variances and sizes.',
  },
  74: {
    whereUsed:
      'Kolmogorov-Smirnov drift tests, percentile rank feature transforms, and empirical latency SLA checks.',
    whyItMatters:
      'Linear interpolation can extrapolate beyond observed support, whereas ECDF directly reports exact empirical tail probabilities.',
    mathIntuition: [
      'ECDF is a right-continuous step function increasing by 1/n at each sorted sample point (counting multiplicity).',
      'Binary search over sorted samples answers m queries cleanly in O((n + m) log n).',
    ],
    keyFormulas: ['F̂(q) = (1/n) · #{i : xᵢ ≤ q}'],
    diagram: 'scaling-range',
    diagramCaption: 'Non-parametric step function counting observations up to each query threshold.',
  },
  75: {
    whereUsed:
      'Regression diagnostics, econometric modeling, and feature selection sanity checks.',
    whyItMatters:
      'Plain R² never decreases when adding noisy irrelevant predictors; Adjusted R² penalizes model complexity by degrees of freedom n - p - 1.',
    mathIntuition: [
      'R² compares residual variance SS_res against target variance around the mean SS_tot.',
      'Adjusted R² multiplies (1 - R²) by (n - 1) / (n - p - 1), dropping whenever extra features fail to justify their degree-of-freedom cost.',
    ],
    keyFormulas: ['R² = 1 - SS_res / SS_tot', 'Adj R² = 1 - (1 - R²)(n - 1)/(n - p - 1)'],
    diagram: 'calibration-bins',
    diagramCaption: 'Explained variance ratio adjusted for sample size minus feature count.',
  },
  77: {
    whereUsed:
      'Streaming telemetry, online feature normalization (River, Spark streaming, PyTorch RunningStats), and memory-bounded data streams.',
    whyItMatters:
      'The naive single-pass E[X²] - E[X]² formula loses catastrophic digits on large-offset streams like timestamps or 1e9 + x.',
    mathIntuition: [
      'Welford maintains centered second moment M₂ = Σ (x_i - μ_i)² incrementally.',
      'Since deltas x - mean remain small around the moving center, squaring them preserves full float64 precision in O(1) space.',
    ],
    keyFormulas: ['δ = x - μ; μ ← μ + δ/n; M₂ ← M₂ + δ(x - μ)', 'var = M₂ / n'],
    diagram: 'gd-landscape',
    diagramCaption: 'Incremental centered deviations avoid catastrophic cancellation in O(1) memory.',
  },
  81: {
    whereUsed:
      'Tracking smoothed loss/gradient metrics in TensorBoard/W&B, financial signal indicators, and non-stationary stream tracking.',
    whyItMatters:
      'Zero-initializing EMA drags early time steps artificially toward 0 unless anchored directly at the first observed sample values[0].',
    mathIntuition: [
      'EMA weights lag t - k proportionally to α (1 - α)^k, creating an exponential memory window controlled by α without storing historical buffers.',
    ],
    keyFormulas: ['ema[0] = x[0]', 'ema[t] = α · x[t] + (1 - α) · ema[t - 1]'],
    diagram: 'scaling-range',
    diagramCaption: 'Exponentially decaying recursive filter anchored at the initial observation.',
  },
  83: {
    whereUsed:
      'Cleaning skewed tabular datasets before linear/neural modeling while respecting subgroup heterogeneity (e.g., income by region).',
    whyItMatters:
      'Global median imputation erases real cohort structure, while failing on all-NaN subgroups silently leaves missing values behind.',
    mathIntuition: [
      'Group transform broadcasts each subgroup’s median back to original row shapes, then falls back cleanly to global median or 0.0 for empty subgroups.',
    ],
    keyFormulas: ['fill = group_median ?? global_median ?? 0.0'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Subgroup median alignment with safe global fallback for empty cohorts.',
  },
  84: {
    whereUsed:
      'Outlier robustification in tabular regression, ad pricing feeds, and physiological/IoT telemetry.',
    whyItMatters:
      'Deleting extreme rows alters sample counts and loses valid non-outlier features on the same row; clipping bounds extreme tails smoothly.',
    mathIntuition: [
      'Quantile boundaries [Q_{low}, Q_{high}] establish data-driven limits that preserve index structure and existing NaNs.',
    ],
    keyFormulas: ['clip(x, quantile(q_low), quantile(q_high))'],
    diagram: 'scaling-range',
    diagramCaption: 'Winsorizes outer tails back onto quantile fence boundaries.',
  },
  85: {
    whereUsed:
      'Processing Kafka/CDC event streams into current-state relational tables and removing stale retries.',
    whyItMatters:
      'Naively dropping duplicates with keep="first" on unsorted logs keeps obsolete state whenever events arrive out of order.',
    mathIntuition: [
      'Sorting stably by (id, updated_at, arrival_pos) puts the newest and last-arrived event for each entity last before dropping earlier duplicates.',
    ],
    keyFormulas: ['keep="last" after stable sort on (id, updated_at, row_order)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Deterministic tie-breaking retains freshest entity snapshot per ID.',
  },
  86: {
    whereUsed:
      'CRM VIP segmentation, loyalty tier qualification, and SQL filtering after status validation.',
    whyItMatters:
      'Putting status filtering in HAVING instead of WHERE or forgetting it counts cancelled orders toward customer qualification.',
    mathIntuition: [
      'SQL evaluates WHERE row filters before GROUP BY aggregation and HAVING predicate filters afterward on grouped totals.',
    ],
    keyFormulas: ['WHERE status = \'completed\' → GROUP BY customer_id → HAVING COUNT >= 2 AND SUM >= 100'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Pre-group WHERE row filter paired with post-group HAVING threshold.',
  },
  87: {
    whereUsed:
      'Growth marketing attribution dashboards, CAC/LTV funnel analysis, and SaaS conversion reporting.',
    whyItMatters:
      'Counting raw purchase rows instead of DISTINCT purchase user IDs pushes conversion rate above 100% when repeat customers buy multiple times.',
    mathIntuition: [
      'Coalesce missing channels into "unknown", left-join users to purchases, and divide COUNT(DISTINCT buyer) by COUNT(DISTINCT user).',
    ],
    keyFormulas: ['conversion_rate = 1.0 * COUNT(DISTINCT p.user_id) / COUNT(DISTINCT u.user_id)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Distinct numerator and denominator prevent repeat-purchase funnel inflation.',
  },
  88: {
    whereUsed:
      'Daily active streak metrics, habit retention cohorts, and fraud detection on consecutive access patterns.',
    whyItMatters:
      'Naive integer +1 string comparison breaks across month/year boundaries like Jan 31 -> Feb 01, and un-deduplicated logins match a user to themselves on the same day.',
    mathIntuition: [
      'Deduplicating (user_id, login_date) first and joining against SQLite date(d, "+1 day") accurately spans calendar rollovers.',
    ],
    keyFormulas: ['b.login_date = date(a.login_date, "+1 day")'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Deduplicated calendar self-join matches consecutive dates across month rollovers.',
  },
  89: {
    whereUsed:
      'Financial revenue mix reporting, portfolio weight tables, and market-share analytics.',
    whyItMatters:
      'Computing SUM(revenue) across raw rows or omitting floating-point multiplication triggers SQLite integer division (`75 / 100 = 0`).',
    mathIntuition: [
      'Group category totals first with REAL arithmetic, then evaluate grand total SUM(revenue) OVER () across aggregated categories with zero-sum guard.',
    ],
    keyFormulas: ['share = rev / SUM(rev) OVER ()   (NULL if total = 0)'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Post-aggregation window sum computes overall share without losing category rows.',
  },
  91: {
    whereUsed:
      'Debugging custom gradient training loops across logistic regression, GLMs, and neural optimization.',
    whyItMatters:
      'Sign errors ascend loss into divergence, unguarded exp overflows on outliers, and mutating weights mid-step silently turns batch GD into mixed coordinate updates.',
    mathIntuition: [
      'Simultaneous gradient descent freezes current (w, b) to compute prediction probabilities stably, then subtracts η·dw and η·db together.',
    ],
    keyFormulas: ['dw = Xᵀ(σ(Xw+b) - y)/n,   db = mean(σ(Xw+b) - y)'],
    diagram: 'gd-landscape',
    diagramCaption: 'Stable sigmoid + simultaneous negative-gradient steps guarantee smooth convergence.',
  },
  92: {
    whereUsed:
      'Financial warehouse ETL joining multi-line invoices, orders, shipments, and partial refunds without revenue double-counting.',
    whyItMatters:
      'Joining one parent row directly to N child rows before summing parent totals multiplies revenue by N—a classic billing analytics bug.',
    mathIntuition: [
      'Ensure join cardinality stays many-to-one (or one-to-one) by pre-aggregating refunds down to order_id grain inside a CTE before joining to orders.',
    ],
    keyFormulas: ['refunds → GROUP BY order_id (1 row/order) → LEFT JOIN orders'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Pre-aggregating refunds by order_id eliminates Cartesian row multiplication.',
  },
  93: {
    whereUsed:
      'Computing partition functions, conditional random fields, softmax cross-entropy, and energy-based generative models safely.',
    whyItMatters:
      'Even a single +1000 or -1000 logit blows up naive log(sum(exp(x))) to inf or -inf.',
    mathIntuition: [
      'Factoring out each row’s maximum m_i shifts the largest exponent to 0 so exp(x - m_i) ∈ (0, 1] and sum ≥ 1 always.',
    ],
    keyFormulas: ['log Σ exp(xᵢ) = m + log Σ exp(xᵢ - m),   m = max(x)'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Per-row max-shift preserves exact mathematical sum inside safe floating-point bounds.',
  },
  94: {
    whereUsed:
      'Production Pandas ETL cleaning scripts where caller DataFrames are shared across pipeline stages.',
    whyItMatters:
      'Bitwise `&` on numeric float columns coerces 0.0 into False or breaks on None flags, while direct column assignment corrupts upstream state.',
    mathIntuition: [
      'Explicit boolean comparison `.eq(True)` separates active membership cleanly from score magnitude `0.0`, while working on a slice copy prevents mutation.',
    ],
    keyFormulas: ['mask = df["active"].eq(True)', 'out = df.loc[mask, cols].copy()'],
    diagram: 'sql-fanout-window',
    diagramCaption: 'Explicit boolean filtering + defensive copying isolates downstream cleaning.',
  },
}
