import type { Problem } from '../problems.types'

export const statsMetricsProblems: Problem[] = [
  {
    id: 2,
    title: 'Precision and Recall at K',
    topic: 'Metrics',
    difficulty: 'Easy',
    time: '20 min',
    language: 'python',
    status: 'preview',
    tags: ['ranking', 'retrieval', 'precision-recall'],
    prerequisites: [],
    learningGoal: 'Evaluate top-K retrieval rankings while handling duplicates and zero-size boundary cases.',
    prompt: "Ranking systems show only the top `k` candidates to users, so quality depends on both how clean those top `k` recommendations are (`precision@k`) and what share of all relevant items they capture (`recall@k`).\n\nImplement `precision_recall_at_k(ranked, relevant, k)` counting each relevant ID at most once even if duplicated in `ranked`. Return `(0.0, 0.0)` when `k <= 0` or `relevant` is empty, without mutating inputs.",
    constraints: [
      'ranked is a sequence of hashable item IDs; relevant is a set of hashable item IDs.',
      'Return a tuple (float, float).',
      'Do not mutate ranked or relevant.',
    ],
    signature: 'precision_recall_at_k(ranked, relevant, k)',
    example: "Input:  ranked = [10, 20, 10, 30], relevant = {10, 30, 40}, k = 3\nOutput: (0.3333333333333333, 0.3333333333333333)",
    runSnippet: 'precision_recall_at_k(["a", "b", "c"], {"a", "c"}, 2)',
    starterCode: `def precision_recall_at_k(ranked, relevant, k):
    # Return (precision_at_k, recall_at_k).
    raise NotImplementedError
`,
    referenceSolution: `def precision_recall_at_k(ranked, relevant, k):
    if k <= 0 or not relevant:
        return (0.0, 0.0)
    hits = len(set(ranked[:k]) & set(relevant))
    return (hits / k, hits / len(relevant))
`,
    explanation:
      'Slice ranked[:k] first, then take the set intersection with relevant so repeated items inside the top k only count once while items beyond index k are ignored.',
    complexity: 'Time O(k + |relevant|), Space O(k)',
    commonMistakes: [
      'Deduplicating ranked before slicing [:k], which pulls item k+1 into the top k.',
      'Dividing precision by len(ranked[:k]) instead of k when k > len(ranked).',
      'Forgetting to return (0.0, 0.0) when relevant is empty or k <= 0.',
    ],
    tests: [
      {
        name: "Scores the first k ranked items",
        code: `assert precision_recall_at_k(["a", "b", "c"], {"a", "c"}, 2) == (0.5, 0.5)`,
      },
      {
        name: "Does not count duplicate ranked items twice",
        code: `result = precision_recall_at_k(["a", "a", "b"], {"a", "b"}, 3)
assert abs(result[0] - (2 / 3)) < 1e-9 and result[1] == 1.0`,
      },
      {
        name: "Handles zero k and an empty relevant set",
        code: `assert precision_recall_at_k(["a"], {"a"}, 0) == (0.0, 0.0)
assert precision_recall_at_k(["a"], set(), 1) == (0.0, 0.0)`,
      },
      {
        name: "Slices top k before deduplicating ranked items",
        code: `assert precision_recall_at_k(["a", "a", "c"], {"a", "c"}, 2) == (0.5, 0.5)`,
      },
      {
        name: "Ignores duplicate relevant items across the k boundary",
        code: `assert precision_recall_at_k(["a", "b", "a"], {"a"}, 2) == (0.5, 1.0)
res = precision_recall_at_k(["a", "b", "a"], {"a"}, 3)
assert abs(res[0] - (1 / 3)) < 1e-9 and res[1] == 1.0`,
      },
      {
        name: "Divides precision by k even with duplicate irrelevant items",
        code: `res = precision_recall_at_k(["x", "x", "a"], {"a"}, 3)
assert abs(res[0] - (1 / 3)) < 1e-9 and res[1] == 1.0`,
      },
      {
        name: "Handles k larger than the ranked list length",
        code: `assert precision_recall_at_k(["a", "b"], {"a"}, 4) == (0.25, 1.0)
assert precision_recall_at_k([], {"a", "b"}, 3) == (0.0, 0.0)`,
      },
      {
        name: "Ignores relevant items appearing after index k",
        code: `assert precision_recall_at_k(["x", "y", "a", "b"], {"a", "b"}, 2) == (0.0, 0.0)`,
      },
      {
        name: "Achieves perfect precision with partial recall",
        code: `assert precision_recall_at_k(["a", "b", "c"], {"a", "b", "c", "d"}, 2) == (1.0, 0.5)`,
      },
      {
        name: "Handles single-element exact match and complete miss",
        code: `assert precision_recall_at_k(["a"], {"a"}, 1) == (1.0, 1.0)
assert precision_recall_at_k(["x"], {"a"}, 1) == (0.0, 0.0)`,
      },
      {
        name: "Supports integer item IDs and tuple inputs",
        code: `assert precision_recall_at_k((101, 202, 303), {202, 404}, 2) == (0.5, 0.5)`,
      },
      {
        name: "Returns a pair of Python floats",
        code: `res = precision_recall_at_k(["a"], {"a"}, 0)
assert isinstance(res, tuple) and len(res) == 2
assert isinstance(res[0], float) and isinstance(res[1], float)`,
      },
      {
        name: "Does not mutate ranked or relevant inputs",
        code: `ranked = ["a", "b", "c"]
relevant = {"a", "c"}
_ = precision_recall_at_k(ranked, relevant, 2)
assert ranked == ["a", "b", "c"] and relevant == {"a", "c"}`,
      },
      {
        name: "Scales efficiently on large rankings",
        code: `big_ranked = [f"item_{i}" for i in range(10000)]
big_rel = {f"item_{i}" for i in range(0, 1000, 2)}
p, r = precision_recall_at_k(big_ranked, big_rel, 500)
assert abs(p - 0.5) < 1e-9 and abs(r - 0.5) < 1e-9`,
      },
      {
        name: "Additional: precision recall edge case 1",
        code: `assert precision_recall_at_k(["a","b","c"], {"a","c","d"}, 1) == (1.0, 1.0/3.0)`,
      },
      {
        name: "Additional: precision recall edge case 2",
        code: `assert abs(precision_recall_at_k(["a","a","b"], {"a","b","c"}, 2)[1] - 1.0/3.0) < 1e-12`
      },
      {
        name: "Additional: precision recall edge case 3",
        code: `assert precision_recall_at_k(["x","y"], set(), 2) == (0.0,0.0)`,
      },
      {
        name: "Additional: precision recall edge case 4",
        code: `assert precision_recall_at_k(["a","b"], {"a"}, -1) == (0.0,0.0)`,
      },
      {
        name: "Additional: precision recall edge case 5",
        code: `assert precision_recall_at_k(["a","b"], {"b"}, 1) == (0.0,0.0)`,
      },
    ],
    hints: [
      'Slice the first k ranked items before deduplicating.',
      'Use set intersection to count unique relevant hits.',
    ],
  },
  {
    id: 4,
    title: 'Compute Gini Impurity',
    topic: 'Statistics',
    difficulty: 'Easy',
    time: '15 min',
    language: 'python',
    status: 'preview',
    tags: ['decision-trees', 'classification', 'impurity'],
    prerequisites: [],
    learningGoal: 'Compute node impurity across arbitrary class counts from empirical probabilities.',
    prompt: "Gini impurity measures how mixed a group of class labels is—specifically, the probability that a randomly picked label from the group would be misclassified if reassigned randomly according to the group's class proportions. A pure group has Gini impurity `0.0`, while an even two-class split yields `0.5`.\n\nImplement `gini_impurity(labels)` computing `1 - sum(p_i ** 2)` over the observed class fractions `p_i` in a sequence of hashable labels (returning `0.0` for empty input) without mutating `labels`.",
    constraints: [
      'labels is a finite sequence of hashable values.',
      'Return a float in [0.0, 1.0).',
      'Do not mutate labels.',
    ],
    signature: 'gini_impurity(labels)',
    example: "Input:  labels = ['yes', 'yes', 'no', 'maybe']\nOutput: 0.625   # 1 - (0.5^2 + 0.25^2 + 0.25^2)",
    runSnippet: 'gini_impurity(["yes", "yes", "no", "no"])',
    starterCode: `def gini_impurity(labels):
    # Return a float between zero and one.
    raise NotImplementedError
`,
    referenceSolution: `def gini_impurity(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return float(1.0 - sum((c / n) ** 2 for c in counts.values()))
`,
    explanation:
      'Count occurrences of each distinct label, convert counts to empirical proportions p_i = count / n, and subtract the sum of squared proportions from 1.0.',
    complexity: 'Time O(n), Space O(K)',
    commonMistakes: [
      'Returning sum(p_i ** 2) instead of 1 - sum(p_i ** 2).',
      'Hard-coding 2 * p * (1 - p), which fails for 3+ classes.',
      'Zero-division on an empty sequence.',
    ],
    tests: [
      {
        name: "Computes impurity for two balanced classes",
        code: `assert abs(gini_impurity(["yes", "yes", "no", "no"]) - 0.5) < 1e-9`,
      },
      {
        name: "Returns zero for a pure or empty set",
        code: `assert gini_impurity(["yes", "yes"]) == 0.0
assert gini_impurity([]) == 0.0`,
      },
      {
        name: "Returns zero float for a single label and empty sequence",
        code: `res_single = gini_impurity(["only"])
res_empty = gini_impurity([])
assert res_single == 0.0 and isinstance(res_empty, float)`,
      },
      {
        name: "Computes impurity for three balanced classes",
        code: `assert abs(gini_impurity(["a", "b", "c"]) - (2 / 3)) < 1e-9`,
      },
      {
        name: "Approaches one minus one-over-K for K unique classes",
        code: `assert abs(gini_impurity(list(range(10))) - 0.9) < 1e-9`,
      },
      {
        name: "Computes impurity for imbalanced classes",
        code: `assert abs(gini_impurity(["a", "a", "a", "b"]) - 0.375) < 1e-9`,
      },
      {
        name: "Handles extreme class imbalance",
        code: `assert abs(gini_impurity(["a"] * 99 + ["b"]) - 0.0198) < 1e-9`,
      },
      {
        name: "Supports integer boolean and tuple labels",
        code: `assert abs(gini_impurity([0, 0, 1]) - (4 / 9)) < 1e-9
assert abs(gini_impurity([True, False, True]) - (4 / 9)) < 1e-9
assert abs(gini_impurity([(1, 0), (1, 0), (0, 1)]) - (4 / 9)) < 1e-9`,
      },
      {
        name: "Accepts tuple sequences",
        code: `assert abs(gini_impurity(("a", "b", "a")) - (4 / 9)) < 1e-9`,
      },
      {
        name: "Does not mutate the input sequence",
        code: `labels = ["b", "a", "b"]
_ = gini_impurity(labels)
assert labels == ["b", "a", "b"]`,
      },
      {
        name: "Handles large label sequences accurately",
        code: `assert abs(gini_impurity(["a"] * 7000 + ["b"] * 3000) - 0.42) < 1e-9`,
      },
      {
        name: "Additional: gini edge case 1",
        code: `assert abs(gini_impurity(["a","b","a","b","a","b"]) - 0.5)<1e-12`,
      },
      {
        name: "Additional: gini edge case 2",
        code: `assert gini_impurity(tuple()) == 0.0`,
      },
      {
        name: "Additional: gini edge case 3",
        code: `assert abs(gini_impurity([None,None,"x"])-4.0/9.0)<1e-12`,
      },
      {
        name: "Additional: gini edge case 4",
        code: `assert abs(gini_impurity(["x"]*10+["y"]*2)-2.0*10.0*2.0/144.0)<1e-12`,
      },
      {
        name: "Additional: gini edge case 5",
        code: `assert isinstance(gini_impurity(["x"]),float)`,
      },
    ],
    hints: [
      'Count how many times each label appears.',
      'Convert each count to a probability before squaring it.',
    ],
  },
  {
    id: 10,
    title: 'Calculate the Interquartile Range',
    topic: 'Statistics',
    difficulty: 'Medium',
    time: '20 min',
    language: 'python',
    status: 'preview',
    tags: ['quantiles', 'outliers', 'summary-stats'],
    prerequisites: [],
    learningGoal: 'Implement an explicit linear-interpolation quantile rule rather than relying on ambiguous defaults.',
    prompt: "The interquartile range (`IQR = Q3 - Q1`) captures the spread of the middle 50% of a sample, resisting distortion from extreme outliers.\n\nImplement `interquartile_range(values)` computing `Q3 - Q1` using linear quantile interpolation at `(n - 1) * q` for `q = 0.25` and `q = 0.75` (returning `0.0` for empty sequences) without mutating `values`.",
    constraints: [
      'values is a finite 1D numeric sequence.',
      'Do not mutate values.',
      'Return a float.',
    ],
    signature: 'interquartile_range(values)',
    example: "Input:  values = [10, 2, 8, 4]\nOutput: 5.0",
    runSnippet: 'interquartile_range([8, 1, 1, 5])',
    starterCode: `def interquartile_range(values):
    # Use linear interpolation between adjacent sorted values.
    raise NotImplementedError
`,
    referenceSolution: `import math

def interquartile_range(values):
    n = len(values)
    if n == 0:
        return 0.0
    sorted_vals = sorted(values)

    def quantile(q):
        idx = (n - 1) * q
        lo = math.floor(idx)
        hi = math.ceil(idx)
        return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])

    return float(quantile(0.75) - quantile(0.25))
`,
    explanation:
      'Sort a fresh copy of the sequence, compute fractional position idx = (n - 1) * q, and interpolate linearly between floor(idx) and ceil(idx). This matches NumPy\'s default linear percentile convention.',
    complexity: 'Time O(n log n), Space O(n)',
    commonMistakes: [
      'Sorting values in place with values.sort(), which mutates lists and crashes on tuples.',
      'Using nearest-rank or midpoint quartiles instead of linear interpolation.',
      'Failing on 0, 1, or 2 elements.',
    ],
    tests: [
      {
        name: "Uses linear interpolation for an odd-length input",
        code: `assert abs(interquartile_range([1, 2, 3, 4, 5]) - 2.0) < 1e-9`,
      },
      {
        name: "Handles unsorted and repeated values",
        code: `assert abs(interquartile_range([8, 1, 1, 5]) - 4.75) < 1e-9`,
      },
      {
        name: "Returns zero for an empty input",
        code: `assert interquartile_range([]) == 0.0`,
      },
      {
        name: "Returns zero for a single-element input",
        code: `assert interquartile_range([42]) == 0.0`,
      },
      {
        name: "Interpolates properly for two-element input",
        code: `assert abs(interquartile_range([10, 20]) - 5.0) < 1e-9`,
      },
      {
        name: "Interpolates properly for three-element input",
        code: `assert abs(interquartile_range([10, 20, 40]) - 15.0) < 1e-9`,
      },
      {
        name: "Returns zero when all values are equal",
        code: `assert interquartile_range([7, 7, 7, 7, 7]) == 0.0`,
      },
      {
        name: "Handles negative and floating-point values",
        code: `assert abs(interquartile_range([-10.5, -2.5, 0.0, 3.5, 11.5]) - 6.0) < 1e-9`,
      },
      {
        name: "Does not mutate the caller list",
        code: `vals = [9, 1, 5, 3, 7]
assert abs(interquartile_range(vals) - 4.0) < 1e-9
assert vals == [9, 1, 5, 3, 7]`,
      },
      {
        name: "Accepts immutable tuple sequences",
        code: `assert abs(interquartile_range((8, 1, 1, 5)) - 4.75) < 1e-9`,
      },
      {
        name: "Remains robust against extreme outliers",
        code: `assert abs(interquartile_range([1, 2, 3, 4, 1000]) - 2.0) < 1e-9`,
      },
      {
        name: "Matches NumPy linear percentile on random samples",
        code: `import numpy as np
rng = np.random.default_rng(42)
sample = rng.normal(0.0, 10.0, size=1001).tolist()
q75, q25 = np.percentile(sample, [75, 25], method="linear")
assert abs(interquartile_range(sample) - (q75 - q25)) < 1e-9`,
      },
      {
        name: "Additional: IQR edge case 1",
        code: `assert abs(interquartile_range([0,1,2,3])-1.5)<1e-12`,
      },
      {
        name: "Additional: IQR edge case 2",
        code: `assert abs(interquartile_range([100,-100,0])-100.0)<1e-12`,
      },
      {
        name: "Additional: IQR edge case 3",
        code: `assert abs(interquartile_range([1,1,1,2]) - 0.25) < 1e-12`
      },
      {
        name: "Additional: IQR edge case 4",
        code: `v=[9,4,1]; interquartile_range(v); assert v==[9,4,1]`,
      },
      {
        name: "Additional: IQR edge case 5",
        code: `assert isinstance(interquartile_range([1,2]),float)`,
      },
    ],
    hints: [
      'Sort a copy of the input so the caller\'s sequence is unchanged.',
      'For each quartile, interpolate between floor(index) and ceil(index).',
    ],
  },
  {
    id: 12,
    title: 'Choose a Classification Threshold',
    topic: 'Metrics',
    difficulty: 'Hard',
    time: '40 min',
    language: 'python',
    status: 'preview',
    tags: ['f1-score', 'threshold-tuning', 'classification'],
    prerequisites: [2],
    learningGoal: 'Sweep probability thresholds cleanly in O(n log n) while handling tied probabilities and F1 ties.',
    prompt: "Classifier probability outputs often need a tuned cutoff threshold rather than a fixed `0.5`, especially on imbalanced data where F1 balances precision and recall.\n\nImplement `best_f1_threshold(y_true, probabilities)` (`y_true` in `{0, 1}`) predicting positive whenever `probability >= threshold`. Evaluate every unique probability as a candidate and return `(threshold, f1)` maximizing F1 (`0.0` when `2*TP + FP + FN == 0`), breaking ties in favor of the largest threshold.",
    constraints: [
      'y_true and probabilities are nonempty equal-length sequences.',
      'Duplicate probabilities must be evaluated together as a single threshold.',
      'Do not mutate inputs.',
    ],
    signature: 'best_f1_threshold(y_true, probabilities)',
    example: "Input:  y_true = [1, 0, 1, 0], probabilities = [0.9, 0.8, 0.7, 0.2]\nOutput: (0.7, 0.8)",
    runSnippet: 'best_f1_threshold([1, 0, 0, 1], [0.9, 0.7, 0.5, 0.3])',
    starterCode: `def best_f1_threshold(y_true, probabilities):
    # Return (best_threshold, best_f1).
    raise NotImplementedError
`,
    referenceSolution: `def best_f1_threshold(y_true, probabilities):
    total_pos = sum(1 for y in y_true if y == 1)
    pairs = sorted(zip(probabilities, y_true), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    best_t = float(pairs[0][0])
    best_f1 = -1.0
    i = 0
    n = len(pairs)
    while i < n:
        t = float(pairs[i][0])
        while i < n and pairs[i][0] == t:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fn = total_pos - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 or (f1 == best_f1 and t > best_t):
            best_f1 = f1
            best_t = t
    return (best_t, float(best_f1))
`,
    explanation:
      'Sort samples by descending probability and advance a sweep pointer across all items sharing the same probability before updating TP, FP, FN, and F1. This runs in O(n log n) and handles tied probabilities accurately.',
    complexity: 'Time O(n log n), Space O(n)',
    commonMistakes: [
      'Evaluating F1 after each individual sample when duplicate probabilities exist.',
      'Breaking F1 ties toward the smallest threshold instead of the largest.',
      'Using strict > instead of >= when thresholding.',
    ],
    tests: [
      {
        name: "Finds a threshold with perfect F1",
        code: `threshold, score = best_f1_threshold([0, 1, 1], [0.1, 0.6, 0.9])
assert threshold == 0.6 and score == 1.0`,
      },
      {
        name: "Prefers the larger threshold when scores tie",
        code: `threshold, score = best_f1_threshold([0, 0], [0.1, 0.2])
assert threshold == 0.2 and score == 0.0`,
      },
      {
        name: "Handles a set with no positive labels",
        code: `threshold, score = best_f1_threshold([0, 0], [0.1, 0.2])
assert score == 0.0`,
      },
      {
        name: "Breaks positive F1 ties in favor of the largest threshold",
        code: `# At t=0.9: TP=1, FP=0, FN=1 -> F1=2/3. At t=0.3: TP=2, FP=2, FN=0 -> F1=2/3.
threshold, score = best_f1_threshold([1, 0, 0, 1], [0.9, 0.7, 0.5, 0.3])
assert threshold == 0.9 and abs(score - (2 / 3)) < 1e-9`,
      },
      {
        name: "Evaluates duplicate probabilities together at the same threshold",
        code: `# At t=0.5, both probability=0.5 items must be predicted positive: TP=2, FP=1, FN=0 -> F1=0.8.
threshold, score = best_f1_threshold([1, 0, 1], [0.5, 0.5, 0.8])
assert threshold == 0.5 and abs(score - 0.8) < 1e-9`,
      },
      {
        name: "Uses inclusive greater-than-or-equal thresholding",
        code: `threshold, score = best_f1_threshold([0, 1], [0.3, 0.7])
assert threshold == 0.7 and score == 1.0`,
      },
      {
        name: "Handles all-positive labels",
        code: `threshold, score = best_f1_threshold([1, 1, 1], [0.2, 0.5, 0.8])
assert threshold == 0.2 and score == 1.0`,
      },
      {
        name: "Handles single-sample positive and negative inputs",
        code: `assert best_f1_threshold([1], [0.4]) == (0.4, 1.0)
assert best_f1_threshold([0], [0.4]) == (0.4, 0.0)`,
      },
      {
        name: "Handles boundary probabilities zero and one",
        code: `assert best_f1_threshold([0, 1], [0.0, 1.0]) == (1.0, 1.0)
assert best_f1_threshold([1, 1], [0.0, 0.0]) == (0.0, 1.0)`,
      },
      {
        name: "Handles unsorted probability arrays",
        code: `threshold, score = best_f1_threshold([1, 0, 1], [0.9, 0.1, 0.6])
assert threshold == 0.6 and score == 1.0`,
      },
      {
        name: "Does not mutate y_true or probabilities",
        code: `y_true = [0, 1, 1]
probs = [0.1, 0.6, 0.9]
_ = best_f1_threshold(y_true, probs)
assert y_true == [0, 1, 1] and probs == [0.1, 0.6, 0.9]`,
      },
      {
        name: "Completes efficiently on 5000 samples",
        code: `import numpy as np
rng = np.random.default_rng(7)
probs = np.round(rng.uniform(0.0, 1.0, size=5000), 3).tolist()
labels = [int(p > 0.55) for p in probs]
threshold, score = best_f1_threshold(labels, probs)
assert score == 1.0 and threshold > 0.55`,
      },
      {
        name: "Additional: F1 threshold edge case 1",
        code: `assert best_f1_threshold([1,1],[0.0,0.0])[1]==1.0`,
      },
      {
        name: "Additional: F1 threshold edge case 2",
        code: `assert best_f1_threshold([0,1],[0.25,0.75])[0]==0.75`,
      },
      {
        name: "Additional: F1 threshold edge case 3",
        code: `assert best_f1_threshold([1,0,1],[0.5,0.5,0.5])[0]==0.5`,
      },
      {
        name: "Additional: F1 threshold edge case 4",
        code: `y=[1,0]; p=[0.1,0.9]; best_f1_threshold(y,p); assert y==[1,0] and p==[0.1,0.9]`,
      },
      {
        name: "Additional: F1 threshold edge case 5",
        code: `assert isinstance(best_f1_threshold([0],[0.3])[1],float)`,
      },
    ],
    hints: [
      'Group items with equal probability before computing TP, FP, and FN.',
      'Compare candidates by F1 first, then prefer larger threshold on exact ties.',
    ],
  },
  {
    id: 14,
    title: 'Build a Confusion Matrix',
    topic: 'Metrics',
    difficulty: 'Easy',
    time: '20 min',
    language: 'python',
    status: 'study',
    tags: ['confusion-matrix', 'classification', 'evaluation'],
    prerequisites: [],
    learningGoal: 'Map arbitrary class labels into an ordered integer confusion matrix.',
    prompt: "A confusion matrix breaks down exact model errors across every pair of actual and predicted classes, revealing per-class mistakes hidden inside overall accuracy.\n\nWrite `confusion_matrix(y_true, y_pred, labels)` returning an integer `(len(labels), len(labels))` NumPy array with actual classes as rows and predicted classes as columns in exact `labels` order (zeros matrix for empty inputs) without mutating inputs.",
    constraints: [
      'labels is a nonempty sequence of unique hashable labels.',
      'Return integer NumPy array of shape (len(labels), len(labels)).',
      'Do not mutate inputs.',
    ],
    signature: 'confusion_matrix(y_true, y_pred, labels)',
    example: "Input:  y_true = [0, 1, 1], y_pred = [0, 0, 1], labels = [0, 1]\nOutput: array([[1, 0], [1, 1]])",
    runSnippet: 'confusion_matrix([0, 1, 1], [0, 0, 1], [0, 1])',
    starterCode: `import numpy as np

def confusion_matrix(y_true, y_pred, labels):
    # Return an integer NumPy array of shape (len(labels), len(labels)).
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def confusion_matrix(y_true, y_pred, labels):
    idx = {label: i for i, label in enumerate(labels)}
    m = len(labels)
    mat = np.zeros((m, m), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        mat[idx[yt], idx[yp]] += 1
    return mat
`,
    explanation:
      'Build a lookup dict mapping each label to its position in labels so non-integer or unsorted labels index in O(1) time without sorting or mutating inputs.',
    complexity: 'Time O(n + |labels|), Space O(|labels|^2)',
    commonMistakes: [
      'Transposing rows (actual) and columns (predicted).',
      'Sorting labels alphabetically instead of preserving the provided order.',
      'Indexing directly by label value instead of mapping through labels.',
    ],
    tests: [
      {
        name: "Builds binary confusion matrix with actual rows and predicted columns",
        code: `import numpy as np
mat = np.asarray(confusion_matrix([0, 1, 1], [0, 0, 1], [0, 1]))
assert np.issubdtype(mat.dtype, np.integer)
assert np.array_equal(mat, [[1, 0], [1, 1]])`,
      },
      {
        name: "Preserves caller-specified label ordering",
        code: `import numpy as np
mat = np.asarray(confusion_matrix(["b", "a", "b"], ["a", "a", "b"], ["b", "a"]))
assert np.array_equal(mat, [[1, 1], [0, 1]])`,
      },
      {
        name: "Returns zero matrix for empty predictions",
        code: `import numpy as np
mat = np.asarray(confusion_matrix([], [], ["x", "y", "z"]))
assert mat.shape == (3, 3) and np.issubdtype(mat.dtype, np.integer)
assert np.array_equal(mat, np.zeros((3, 3), dtype=int))`,
      },
      {
        name: "Distinguishes actual-row versus predicted-column orientation",
        code: `import numpy as np
# True=0 predicted as 1 twice -> row 0, col 1 must be 2; row 1, col 0 must be 0
mat = np.asarray(confusion_matrix([0, 0, 1], [1, 1, 1], [0, 1]))
assert np.array_equal(mat, [[0, 2], [0, 1]])`,
      },
      {
        name: "Includes zero rows and columns for unseen labels",
        code: `import numpy as np
mat = np.asarray(confusion_matrix(["cat", "cat"], ["cat", "dog"], ["bird", "cat", "dog"]))
assert np.array_equal(mat, [[0, 0, 0], [0, 1, 1], [0, 0, 0]])`,
      },
      {
        name: "Handles negative and non-contiguous integer labels",
        code: `import numpy as np
mat = np.asarray(confusion_matrix([-1, 10, 5, -1], [10, 10, 5, -1], [10, -1, 5]))
assert np.array_equal(mat, [[1, 0, 0], [1, 1, 0], [0, 0, 1]])`,
      },
      {
        name: "Handles single-class label list",
        code: `import numpy as np
mat = np.asarray(confusion_matrix(["only", "only"], ["only", "only"], ["only"]))
assert mat.shape == (1, 1) and np.array_equal(mat, [[2]])`,
      },
      {
        name: "Matches total predictions sum across matrix entries",
        code: `import numpy as np
y_t = ["a", "b", "c", "a", "b", "c", "c"]
y_p = ["a", "c", "b", "a", "b", "a", "c"]
mat = np.asarray(confusion_matrix(y_t, y_p, ["c", "b", "a"]))
assert mat.sum() == len(y_t)
assert np.array_equal(mat, [[1, 1, 1], [1, 1, 0], [0, 0, 2]])`,
      },
      {
        name: "Handles diagonal-only perfect multiclass predictions",
        code: `import numpy as np
mat = np.asarray(confusion_matrix([1, 2, 3, 2], [1, 2, 3, 2], [3, 2, 1]))
assert np.array_equal(mat, [[1, 0, 0], [0, 2, 0], [0, 0, 1]])`,
      },
      {
        name: "Does not mutate input sequences",
        code: `y_t = ["b", "a"]
y_p = ["a", "a"]
lbls = ["b", "a"]
_ = confusion_matrix(y_t, y_p, lbls)
assert y_t == ["b", "a"] and y_p == ["a", "a"] and lbls == ["b", "a"]`,
      },
      {
        name: "Handles 10000 predictions efficiently",
        code: `import numpy as np
labels = [f"c{i}" for i in range(5)]
y_t = [labels[i % 5] for i in range(10000)]
y_p = [labels[(i + 1) % 5] for i in range(10000)]
mat = np.asarray(confusion_matrix(y_t, y_p, labels))
assert mat.shape == (5, 5) and mat.sum() == 10000
assert mat[0, 1] == 2000 and mat[4, 0] == 2000`,
      },
      {
        name: "Additional: confusion matrix edge case 1",
        code: `import numpy as np
m=confusion_matrix([2,1,2],[1,1,2],[1,2]); assert np.array_equal(m,[[1,0],[1,1]])`,
      },
      {
        name: "Additional: confusion matrix edge case 2",
        code: `import numpy as np
m=confusion_matrix([],[ ],["z","a"]); assert m.shape==(2,2) and m.dtype.kind=="i"`,
      },
      {
        name: "Additional: confusion matrix edge case 3",
        code: `import numpy as np
m=confusion_matrix(["b","a"],["a","b"],["a","b"]); assert np.array_equal(m,[[0,1],[1,0]])`,
      },
      {
        name: "Additional: confusion matrix edge case 4",
        code: `import numpy as np
y=[1,2]; p=[2,2]; l=[2,1]; m=confusion_matrix(y,p,l); assert m[0,0]==1`,
      },
      {
        name: "Additional: confusion matrix edge case 5",
        code: `import numpy as np
y=[-1,0]; p=[0,-1]; l=[0,-1]; _=confusion_matrix(y,p,l); assert y==[-1,0] and p==[0,-1] and l==[0,-1]`,
      },
    ],
    hints: [
      'Create a dictionary mapping each label to its index in labels.',
      'Increment matrix[row_true, col_pred] for each pair.',
    ],
  },
  {
    id: 15,
    title: 'Binary Log Loss with Probability Clipping',
    topic: 'Metrics',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['cross-entropy', 'calibration', 'loss'],
    prerequisites: [14],
    learningGoal: 'Implement binary cross-entropy safely with explicit probability clipping.',
    prompt: "Binary log loss (cross-entropy) measures probability calibration quality by heavily penalizing confident wrong predictions, requiring clipping away from `0` and `1` so `log(0)` stays finite.\n\nImplement `binary_log_loss(y_true, probabilities)` clipping each probability into `[1e-7, 1 - 1e-7]` before computing `-mean(y * log(p) + (1 - y) * log(1 - p))` without mutating inputs.",
    constraints: [
      'Inputs are nonempty and equal-length.',
      'Use natural logarithms (ln) and exact [1e-7, 1 - 1e-7] clipping.',
      'Do not mutate inputs.',
    ],
    signature: 'binary_log_loss(y_true, probabilities)',
    example: "Input:  y_true = [1, 0], probabilities = [0.9, 0.2]\nOutput: 0.164252033486018",
    runSnippet: 'binary_log_loss([1, 0], [0.8, 0.25])',
    starterCode: `import numpy as np

def binary_log_loss(y_true, probabilities):
    # Return scalar mean log loss.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def binary_log_loss(y_true, probabilities):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
`,
    explanation:
      'Clipping probabilities to [1e-7, 1 - 1e-7] guarantees log(p) and log(1 - p) remain finite even for overconfident predictions of 0.0 or 1.0.',
    complexity: 'Time O(n), Space O(n)',
    commonMistakes: [
      'Forgetting to clip 0.0 and 1.0, causing 0 * -inf = NaN.',
      'Using log2 or log10 instead of natural log.',
      'Returning sum instead of mean.',
    ],
    tests: [
      {
        name: "Matches analytical natural-log cross-entropy",
        code: `import math
expected = -(math.log(0.8) + math.log(0.75)) / 2.0
assert abs(binary_log_loss([1, 0], [0.8, 0.25]) - expected) < 1e-9`,
      },
      {
        name: "Clips exact zero and one probabilities cleanly",
        code: `import math
assert math.isfinite(binary_log_loss([1, 0], [1.0, 0.0]))
assert abs(binary_log_loss([1, 0], [1.0, 0.0]) - (-math.log(1.0 - 1e-7))) < 1e-9`,
      },
      {
        name: "Penalizes completely confident wrong predictions with clipping",
        code: `import math
expected = -math.log(1e-7)
assert abs(binary_log_loss([1, 0], [0.0, 1.0]) - expected) < 1e-9`,
      },
      {
        name: "Computes exact loss for a single positive or negative sample",
        code: `import math
assert abs(binary_log_loss([1], [0.5]) - math.log(2.0)) < 1e-9
assert abs(binary_log_loss([0], [0.2]) - (-math.log(0.8))) < 1e-9`,
      },
      {
        name: "Verifies exact 1e-7 clipping boundary rather than 1e-15",
        code: `import math
assert abs(binary_log_loss([1], [1e-12]) - (-math.log(1e-7))) < 1e-9
assert abs(binary_log_loss([0], [1.0 - 1e-12]) - (-math.log(1e-7))) < 1e-9`,
      },
      {
        name: "Returns mean rather than total sum over samples",
        code: `import math
loss = binary_log_loss([1, 1, 1, 1], [0.5, 0.5, 0.5, 0.5])
assert abs(loss - math.log(2.0)) < 1e-9`,
      },
      {
        name: "Handles all-zero and all-one label vectors",
        code: `import math
assert abs(binary_log_loss([0, 0], [0.1, 0.4]) - (-(math.log(0.9) + math.log(0.6)) / 2.0)) < 1e-9
assert abs(binary_log_loss([1, 1], [0.1, 0.4]) - (-(math.log(0.1) + math.log(0.4)) / 2.0)) < 1e-9`,
      },
      {
        name: "Accepts NumPy arrays as inputs",
        code: `import math
import numpy as np
y = np.array([1, 0, 1])
p = np.array([0.9, 0.1, 0.5])
expected = -(2 * math.log(0.9) + math.log(0.5)) / 3.0
assert abs(binary_log_loss(y, p) - expected) < 1e-9`,
      },
      {
        name: "Returns a finite non-negative Python float",
        code: `res = binary_log_loss([0, 1], [0.2, 0.8])
assert isinstance(res, float) and res > 0.0`,
      },
      {
        name: "Does not mutate input lists or arrays",
        code: `import numpy as np
y = np.array([1, 0])
p = np.array([0.0, 1.0])
_ = binary_log_loss(y, p)
assert np.array_equal(y, [1, 0]) and np.array_equal(p, [0.0, 1.0])`,
      },
      {
        name: "Computes loss accurately on 10000 samples",
        code: `import math
import numpy as np
y = np.array([1, 0] * 5000)
p = np.array([0.8, 0.2] * 5000)
assert abs(binary_log_loss(y, p) - (-math.log(0.8))) < 1e-9`,
      },
      {
        name: "Additional: binary log loss edge case 1",
        code: `import math
assert abs(binary_log_loss([0],[0.25])-(-math.log(0.75)))<1e-12`,
      },
      {
        name: "Additional: binary log loss edge case 2",
        code: `assert binary_log_loss([1],[1.0]) >= 0.0`,
      },
      {
        name: "Additional: binary log loss edge case 3",
        code: `assert binary_log_loss([0],[0.0]) >= 0.0`,
      },
      {
        name: "Additional: binary log loss edge case 4",
        code: `import numpy as np
y=np.array([1,0]); p=np.array([0.9,0.1]); binary_log_loss(y,p); assert np.array_equal(y,[1,0])`,
      },
      {
        name: "Additional: binary log loss edge case 5",
        code: `assert isinstance(binary_log_loss([1],[0.5]),float)`,
      },
    ],
    hints: [
      'Use np.clip(..., 1e-7, 1.0 - 1e-7) before taking np.log.',
      'Negate the mean across all samples.',
    ],
  },
  {
    id: 16,
    title: 'Expected Calibration Error',
    topic: 'Metrics',
    difficulty: 'Hard',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['calibration', 'probabilities', 'evaluation'],
    prerequisites: [15],
    learningGoal: 'Quantify probability calibration across uniform confidence bins with exact boundary rules.',
    prompt: "Expected Calibration Error (ECE) checks whether a classifier's predicted confidences match real-world empirical positive rates across probability buckets.\n\nImplement `expected_calibration_error(y_true, probabilities, n_bins)` dividing `[0, 1]` into `n_bins` equal-width intervals (`[a, b)`, closed at `1.0` on the final bin), weighting `|mean_prob - empirical_pos_rate|` in each nonempty bin by its fraction of total samples.",
    constraints: [
      'Probabilities are in [0.0, 1.0]; n_bins >= 1.',
      'Bin m covers [m/n_bins, (m+1)/n_bins), except the last bin which is [1 - 1/n_bins, 1.0].',
      'Do not mutate inputs.',
    ],
    signature: 'expected_calibration_error(y_true, probabilities, n_bins)',
    example: "Input:  y_true = [1, 0, 1, 1], probabilities = [0.9, 0.8, 0.2, 0.9], n_bins = 2\nOutput: 0.35",
    runSnippet: 'expected_calibration_error([0, 1, 1], [0.49, 0.5, 1.0], 2)',
    starterCode: `import numpy as np

def expected_calibration_error(y_true, probabilities, n_bins):
    # Return scalar float ECE.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def expected_calibration_error(y_true, probabilities, n_bins):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    n = len(y)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)
`,
    explanation:
      'Iterate over the n_bins equal-width intervals, keeping the last bin right-closed at 1.0, and weight each nonempty bin\'s |mean_conf - mean_pos| by count / n.',
    complexity: 'Time O(n * n_bins), Space O(n)',
    commonMistakes: [
      'Omitting p == 1.0 from the last bin.',
      'Putting bin edge p == k / n_bins into the lower bin instead of [k/n_bins, (k+1)/n_bins).',
      'Canceling positive and negative errors across bins without abs().',
    ],
    tests: [
      {
        name: "Computes single-bin calibration error",
        code: `assert abs(expected_calibration_error([1, 0], [0.9, 0.2], 1) - 0.05) < 1e-9`,
      },
      {
        name: "Weights bins by sample count and skips empty bins",
        code: `# Bin 0 [0, 0.5): p=[0.1, 0.3], y=[0, 0] -> |0.2 - 0| = 0.2 (weight 2/3)
# Bin 1 [0.5, 1]: p=[0.8], y=[1] -> |0.8 - 1| = 0.2 (weight 1/3)
assert abs(expected_calibration_error([0, 0, 1], [0.1, 0.3, 0.8], 2) - 0.2) < 1e-9`,
      },
      {
        name: "Includes probability 1.0 in the final bin",
        code: `assert abs(expected_calibration_error([1, 0], [1.0, 0.0], 5) - 0.0) < 1e-9`,
      },
      {
        name: "Places exact bin boundary values into the upper bin",
        code: `# n_bins=2: [0.0, 0.5) vs [0.5, 1.0]. p=0.5 goes to bin 1 with p=0.9 -> mean p=0.7, y=[0,1] -> acc=0.5 -> diff=0.2 (w=2/3)
# bin 0 has p=0.1, y=0 -> diff=0.1 (w=1/3). ECE = 2/3*0.2 + 1/3*0.1 = 0.5/3 = 1/6
res = expected_calibration_error([0, 0, 1], [0.1, 0.5, 0.9], 2)
assert abs(res - (1.0 / 6.0)) < 1e-9`,
      },
      {
        name: "Weights unevenly populated bins by fraction of samples",
        code: `# Bin 0 [0, 0.5): 3 samples p=0.2, y=[0,0,0] -> 0.2 * 3/4 = 0.15
# Bin 1 [0.5, 1]: 1 sample p=0.6, y=[1] -> 0.4 * 1/4 = 0.10 -> total 0.25
res = expected_calibration_error([0, 0, 0, 1], [0.2, 0.2, 0.2, 0.6], 2)
assert abs(res - 0.25) < 1e-9`,
      },
      {
        name: "Takes absolute bin error before weighting so opposite errors do not cancel",
        code: `# Bin 0: p=0.25, y=1 -> diff=0.75 (w=0.5); Bin 1: p=0.75, y=0 -> diff=0.75 (w=0.5) -> 0.75
res = expected_calibration_error([1, 0], [0.25, 0.75], 2)
assert abs(res - 0.75) < 1e-9`,
      },
      {
        name: "Handles n_bins larger than sample count with empty intermediate bins",
        code: `# n_bins=10: p=0.05 in bin 0 (y=0 -> err=0.05), p=0.95 in bin 9 (y=1 -> err=0.05) -> 0.05
res = expected_calibration_error([0, 1], [0.05, 0.95], 10)
assert abs(res - 0.05) < 1e-9`,
      },
      {
        name: "Handles single-sample input",
        code: `assert abs(expected_calibration_error([1], [0.7], 4) - 0.3) < 1e-9
assert abs(expected_calibration_error([0], [0.0], 4) - 0.0) < 1e-9`,
      },
      {
        name: "Returns zero for perfectly calibrated bins",
        code: `# Bin 0 [0, 0.5): p=[0.25]*4, y=[1,0,0,0] -> mean p=0.25, acc=0.25
# Bin 1 [0.5, 1]: p=[0.75]*4, y=[1,1,1,0] -> mean p=0.75, acc=0.75
res = expected_calibration_error([1, 0, 0, 0, 1, 1, 1, 0], [0.25]*4 + [0.75]*4, 2)
assert abs(res) < 1e-12`,
      },
      {
        name: "Accepts NumPy arrays without mutating them",
        code: `import numpy as np
y = np.array([1, 0, 1])
p = np.array([0.8, 0.1, 0.6])
_ = expected_calibration_error(y, p, 3)
assert np.array_equal(y, [1, 0, 1]) and np.allclose(p, [0.8, 0.1, 0.6])`,
      },
      {
        name: "Includes boundary 1.0 accurately with many bins",
        code: `# 10 bins: [0.9, 1.0] gets p=0.95 and p=1.0, y=[1, 0] -> mean p=0.975, acc=0.5 -> 0.475
res = expected_calibration_error([1, 0], [0.95, 1.0], 10)
assert abs(res - 0.475) < 1e-9`,
      },
      {
        name: "Additional: expected calibration error edge case 1",
        code: `assert abs(expected_calibration_error([1,0],[0.9,0.1],10) - 0.1) < 1e-12`
      },
      {
        name: "Additional: expected calibration error edge case 2",
        code: `assert 0.0<=expected_calibration_error([0,1],[0.1,0.9],2)<=1.0`,
      },
      {
        name: "Additional: expected calibration error edge case 3",
        code: `assert abs(expected_calibration_error([1,1,0,0],[0.75,0.75,0.25,0.25],2)-0.25)<1e-12`,
      },
      {
        name: "Additional: expected calibration error edge case 4",
        code: `y=[0,1]; p=[0.2,0.8]; expected_calibration_error(y,p,5); assert y==[0,1] and p==[0.2,0.8]`,
      },
      {
        name: "Additional: expected calibration error edge case 5",
        code: `assert isinstance(expected_calibration_error([1],[0.5],1),float)`,
      },
    ],
    hints: [
      'Handle the last bin with p <= 1.0 and earlier bins with p < hi.',
      'Skip bins with zero samples and weight nonempty bins by count / len(y_true).',
    ],
  },
  {
    id: 19,
    title: 'ROC AUC with Tied Scores',
    topic: 'Metrics',
    difficulty: 'Hard',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['roc-auc', 'ranking', 'ties'],
    prerequisites: [12],
    learningGoal: 'Compute exact ROC AUC via pairwise positive-negative concordance with half-credit for ties.',
    prompt: "ROC AUC represents the probability that a randomly chosen positive example ranks strictly higher than a randomly chosen negative example (with ties counting half).\n\nImplement `roc_auc_score(y_true, scores)` comparing every `(positive, negative)` pair (`1.0` if `pos > neg`, `0.5` if `pos == neg`, `0.0` if `pos < neg`) and returning the average across all pairs without mutating inputs.",
    constraints: [
      'At least one positive (1) and one negative (0) label exist.',
      'Return a Python float in [0.0, 1.0].',
      'Do not mutate inputs.',
    ],
    signature: 'roc_auc_score(y_true, scores)',
    example: "Input:  y_true = [1, 0, 1, 0], scores = [0.9, 0.5, 0.5, 0.1]\nOutput: 0.875",
    runSnippet: 'roc_auc_score([0, 1, 1], [0.2, 0.2, 0.9])',
    starterCode: `def roc_auc_score(y_true, scores):
    # Return scalar float ROC AUC.
    raise NotImplementedError
`,
    referenceSolution: `def roc_auc_score(y_true, scores):
    pos = [float(s) for y, s in zip(y_true, scores) if y == 1]
    neg = [float(s) for y, s in zip(y_true, scores) if y == 0]
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos) * len(neg))
`,
    explanation:
      'ROC AUC equals the Mann-Whitney U probability that a randomly chosen positive outranks a randomly chosen negative, awarding 0.5 on exact score ties.',
    complexity: 'Time O(P * N) (or O(n log n) via rank averaging), Space O(n)',
    commonMistakes: [
      'Awarding 0 or 1 instead of 0.5 when a positive and negative score tie.',
      'Including same-class pairs in the denominator.',
    ],
    tests: [
      {
        name: "Scores ties between positive and negative items as half",
        code: `assert abs(roc_auc_score([0, 1, 1], [0.2, 0.2, 0.9]) - 0.75) < 1e-9`,
      },
      {
        name: "Returns one for perfect separation and zero for inverted scores",
        code: `assert abs(roc_auc_score([0, 1, 0, 1], [0.1, 0.8, 0.3, 0.9]) - 1.0) < 1e-9
assert abs(roc_auc_score([0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2]) - 0.0) < 1e-9`,
      },
      {
        name: "Returns 0.5 when all scores are tied",
        code: `assert abs(roc_auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9`,
      },
      {
        name: "Handles multiple ties across multiple positive and negative pairs",
        code: `# Pos scores: [0.5, 0.5, 0.2], Neg scores: [0.5, 0.8] -> 6 pairs:
# (0.5 vs 0.5)=0.5, (0.5 vs 0.8)=0, (0.5 vs 0.5)=0.5, (0.5 vs 0.8)=0, (0.2 vs 0.5)=0, (0.2 vs 0.8)=0 -> 1.0/6
assert abs(roc_auc_score([1, 1, 1, 0, 0], [0.5, 0.5, 0.2, 0.5, 0.8]) - (1.0 / 6.0)) < 1e-9`,
      },
      {
        name: "Ignores ties within the same class",
        code: `# Pos: [1.0, 1.0], Neg: [0.0, 0.0] -> every pos > every neg -> 1.0
assert abs(roc_auc_score([1, 1, 0, 0], [1.0, 1.0, 0.0, 0.0]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles single positive with multiple negatives",
        code: `# Pos: [0.4], Neg: [0.1, 0.4, 0.9] -> (1 + 0.5 + 0) / 3 = 0.5
assert abs(roc_auc_score([0, 1, 0, 0], [0.1, 0.4, 0.4, 0.9]) - 0.5) < 1e-9`,
      },
      {
        name: "Handles negative scores and arbitrary unnormalized logits",
        code: `assert abs(roc_auc_score([0, 0, 1], [-100.0, -5.0, -1.0]) - 1.0) < 1e-9
assert abs(roc_auc_score([0, 1], [-5.0, -10.0]) - 0.0) < 1e-9`,
      },
      {
        name: "Handles minimal two-element inputs",
        code: `assert abs(roc_auc_score([0, 1], [0.3, 0.3]) - 0.5) < 1e-9
assert abs(roc_auc_score([1, 0], [0.9, 0.1]) - 1.0) < 1e-9`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
y = np.array([0, 1, 0, 1])
s = np.array([0.4, 0.2, 0.4, 0.9])
res = roc_auc_score(y, s)
# Pos: [0.2, 0.9], Neg: [0.4, 0.4] -> (0+0+1+1)/4 = 0.5
assert abs(res - 0.5) < 1e-9
assert np.array_equal(y, [0, 1, 0, 1]) and np.allclose(s, [0.4, 0.2, 0.4, 0.9])`,
      },
      {
        name: "Returns a Python float",
        code: `res = roc_auc_score([0, 1], [0.1, 0.9])
assert isinstance(res, float)`,
      },
      {
        name: "Evaluates 1000 predictions accurately",
        code: `import numpy as np
y = np.array([0] * 500 + [1] * 500)
s = np.concatenate([np.linspace(0.0, 0.6, 500), np.linspace(0.4, 1.0, 500)])
res = roc_auc_score(y, s)
assert 0.85 < res < 0.95`,
      },
      {
        name: "Additional: ROC AUC edge case 1",
        code: `assert roc_auc_score([1,0],[1.0,0.0])==1.0`,
      },
      {
        name: "Additional: ROC AUC edge case 2",
        code: `assert roc_auc_score([1,0],[0.0,1.0])==0.0`,
      },
      {
        name: "Additional: ROC AUC edge case 3",
        code: `assert roc_auc_score([1,0],[0.5,0.5])==0.5`,
      },
      {
        name: "Additional: ROC AUC edge case 4",
        code: `y=[1,0]; s=[0.7,0.2]; roc_auc_score(y,s); assert y==[1,0] and s==[0.7,0.2]`,
      },
      {
        name: "Additional: ROC AUC edge case 5",
        code: `assert isinstance(roc_auc_score([0,1],[0.1,0.9]),float)`,
      },
    ],
    hints: [
      'Separate scores into positive-class and negative-class lists.',
      'Score each positive-negative pair with 1.0 if p > n, 0.5 if equal, else 0.0.',
    ],
  },
  {
    id: 70,
    title: 'Matthews Correlation Coefficient',
    topic: 'Metrics',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['imbalanced-data', 'confusion-matrix', 'correlation'],
    prerequisites: [14],
    learningGoal: 'Evaluate imbalanced binary classification using all four cells of the confusion matrix.',
    prompt: "Matthews Correlation Coefficient (MCC) evaluates binary predictions on a symmetric `[-1.0, +1.0]` scale using all four confusion-matrix quadrants (`TP, TN, FP, FN`), remaining informative even under severe class imbalance.\n\nImplement `matthews_corrcoef(y_true, y_pred)` avoiding integer overflow on large counts and returning `0.0` whenever any denominator factor is zero, without mutating inputs.",
    constraints: [
      'y_true and y_pred contain values in {0, 1}.',
      'Return a Python float in [-1.0, 1.0].',
      'Do not mutate inputs.',
    ],
    signature: 'matthews_corrcoef(y_true, y_pred)',
    example: "Input:  y_true = [1, 1, 0, 0], y_pred = [1, 0, 0, 0]\nOutput: 0.5773502691896258",
    runSnippet: 'matthews_corrcoef([1, 1, 0, 0], [1, 0, 0, 0])',
    starterCode: `import math

def matthews_corrcoef(y_true, y_pred):
    # Return scalar float MCC.
    raise NotImplementedError
`,
    referenceSolution: `import math

def matthews_corrcoef(y_true, y_pred):
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        elif yt == 1 and yp == 0:
            fn += 1
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq == 0:
        return 0.0
    return float((tp * tn - fp * fn) / math.sqrt(denom_sq))
`,
    explanation:
      'Unlike accuracy or F1, MCC stays symmetric across positive and negative classes and yields 0.0 whenever a classifier collapses to predicting only one class.',
    complexity: 'Time O(n), Space O(1)',
    commonMistakes: [
      'Dividing by zero when all predictions or all labels share one class.',
      'Overflowing 32-bit NumPy integers when multiplying four large sums before sqrt.',
    ],
    tests: [
      {
        name: "Computes MCC for imbalanced binary confusion counts",
        code: `import math
assert abs(matthews_corrcoef([1, 1, 0, 0], [1, 0, 0, 0]) - (1.0 / math.sqrt(3.0))) < 1e-9`,
      },
      {
        name: "Returns one for perfect and minus one for inverted predictions",
        code: `assert abs(matthews_corrcoef([0, 1, 0, 1], [0, 1, 0, 1]) - 1.0) < 1e-12
assert abs(matthews_corrcoef([0, 1, 0, 1], [1, 0, 1, 0]) - (-1.0)) < 1e-12`,
      },
      {
        name: "Returns zero when denominator factor is zero",
        code: `assert matthews_corrcoef([0, 1, 1], [0, 0, 0]) == 0.0
assert matthews_corrcoef([1, 1, 1], [1, 0, 1]) == 0.0`,
      },
      {
        name: "Returns zero for random chance balanced table",
        code: `assert abs(matthews_corrcoef([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12`,
      },
      {
        name: "Penalizes majority-class collapse on imbalanced targets",
        code: `y_t = [0] * 95 + [1] * 5
y_p = [0] * 100
assert matthews_corrcoef(y_t, y_p) == 0.0`,
      },
      {
        name: "Is symmetric under swapping y_true and y_pred",
        code: `yt = [1, 0, 1, 1, 0, 0, 1]
yp = [1, 1, 0, 1, 0, 1, 0]
assert abs(matthews_corrcoef(yt, yp) - matthews_corrcoef(yp, yt)) < 1e-12`,
      },
      {
        name: "Is invariant under swapping label zero and one simultaneously",
        code: `yt = [1, 0, 1, 1, 0]
yp = [1, 1, 1, 0, 0]
yt_flip = [1 - v for v in yt]
yp_flip = [1 - v for v in yp]
assert abs(matthews_corrcoef(yt, yp) - matthews_corrcoef(yt_flip, yp_flip)) < 1e-12`,
      },
      {
        name: "Handles single-sample input returning zero",
        code: `assert matthews_corrcoef([1], [1]) == 0.0`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
yt = np.array([0, 0, 1, 1])
yp = np.array([0, 1, 1, 1])
res = matthews_corrcoef(yt, yp)
assert abs(res - (1.0 / np.sqrt(3.0))) < 1e-9
assert np.array_equal(yt, [0, 0, 1, 1]) and np.array_equal(yp, [0, 1, 1, 1])`,
      },
      {
        name: "Returns Python float",
        code: `res = matthews_corrcoef([0, 1], [0, 1])
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Handles large 10000-sample arrays without integer overflow",
        code: `yt = [1, 0] * 5000
yp = [1, 0] * 5000
assert abs(matthews_corrcoef(yt, yp) - 1.0) < 1e-12`,
      },
      {
        name: "Additional: MCC behavior edge 1",
        code: `assert matthews_corrcoef([0,0],[0,0])==0.0`,
      },
      {
        name: "Additional: MCC behavior edge 2",
        code: `assert matthews_corrcoef([1,0],[1,0])==1.0`,
      },
      {
        name: "Additional: MCC behavior edge 3",
        code: `assert matthews_corrcoef([0,1],[1,0])==-1.0`,
      },
      {
        name: "Additional: MCC behavior edge 4",
        code: `assert matthews_corrcoef([1,1,0,0],[1,1,0,1])>0.0`,
      },
      {
        name: "Additional: MCC behavior edge 5",
        code: `import numpy as np
y=np.array([0,1]); p=np.array([0,1]); matthews_corrcoef(y,p); assert np.array_equal(y,[0,1])`,
      },
      {
        name: "Additional: MCC behavior edge 6",
        code: `assert isinstance(matthews_corrcoef([0,1],[0,1]),float)`,
      },
      {
        name: "Additional: MCC behavior edge 7",
        code: `assert -1.0<=matthews_corrcoef([1,0,1],[0,1,1])<=1.0`,
      },
      {
        name: "Additional: MCC behavior edge 8",
        code: `assert matthews_corrcoef([1,1],[1,1])==0.0`,
      },
      {
        name: "Additional: MCC behavior edge 9",
        code: `assert matthews_corrcoef([0,0],[1,1])==0.0`,
      },
      {
        name: "Additional: MCC behavior edge 10",
        code: `assert abs(matthews_corrcoef([1,0,1,0],[1,0,1,0])-1.0)<1e-12`,
      },
    ],
    hints: [
      'Accumulate TP, FP, TN, FN in Python integers to avoid 32-bit overflow.',
      'Check if any factor in (TP+FP)*(TP+FN)*(TN+FP)*(TN+FN) is zero.',
    ],
  },
  {
    id: 72,
    title: 'Normalized Discounted Cumulative Gain (NDCG@K)',
    topic: 'Metrics',
    difficulty: 'Hard',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['ranking', 'recsys', 'ndcg'],
    prerequisites: [2],
    learningGoal: 'Measure graded ranking quality with logarithmic position discounting against the full-list ideal ordering.',
    prompt: "Normalized Discounted Cumulative Gain (`NDCG@k`) scores graded search rankings by giving exponentially higher weight to top relevance grades (`2**rel - 1`) discounted logarithmically down the ranked list (`1 / log2(rank + 2)`), normalized against the best possible ranking (`IDCG@k`).\n\nImplement `ndcg_at_k(relevances, k)` returning `0.0` when `k == 0`, `relevances` is empty, or `IDCG@k == 0.0`, without mutating `relevances`.",
    constraints: [
      'All relevance values are >= 0; k >= 0.',
      'IDCG@k sorts the entire relevances sequence before slicing top k.',
      'Return a Python float in [0.0, 1.0].',
    ],
    signature: 'ndcg_at_k(relevances, k)',
    example: "Input:  relevances = [3, 2, 0, 1], k = 2\nOutput: 1.0",
    runSnippet: 'ndcg_at_k([3, 2, 3, 0, 1, 2], 6)',
    starterCode: `import math

def ndcg_at_k(relevances, k):
    # Return scalar float NDCG@k.
    raise NotImplementedError
`,
    referenceSolution: `import math

def ndcg_at_k(relevances, k):
    if k <= 0 or not relevances:
        return 0.0

    def dcg(seq):
        return sum(((2.0 ** r) - 1.0) / math.log2(i + 2.0) for i, r in enumerate(seq[:k]))

    idcg = dcg(sorted(relevances, reverse=True))
    if idcg == 0.0:
        return 0.0
    return float(dcg(relevances) / idcg)
`,
    explanation:
      'Sort the entire relevance sequence descending before taking [:k] to form IDCG@k, then divide DCG@k by IDCG@k.',
    complexity: 'Time O(n log n), Space O(n)',
    commonMistakes: [
      'Sorting only relevances[:k] for IDCG@k instead of sorting all relevances first.',
      'Using linear gain rel_i instead of 2**rel_i - 1.',
      'Using log2(i + 1) and dividing by zero at index 0.',
    ],
    tests: [
      {
        name: "Matches textbook graded NDCG@6 example",
        code: `import math
rels = [3, 2, 3, 0, 1, 2]
ideal = [3, 3, 2, 2, 1, 0]
dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))
idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
assert abs(ndcg_at_k(rels, 6) - dcg / idcg) < 1e-9`,
      },
      {
        name: "Returns one for already ideal ordering",
        code: `assert abs(ndcg_at_k([3, 2, 1, 0], 4) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero for zero k empty input or all-zero relevances",
        code: `assert ndcg_at_k([3, 2, 1], 0) == 0.0
assert ndcg_at_k([], 3) == 0.0
assert ndcg_at_k([0, 0, 0], 3) == 0.0`,
      },
      {
        name: "Computes IDCG from entire list rather than only top k",
        code: `# First item is 0, second item (beyond k=1) is 3 -> DCG@1 = 0, IDCG@1 = 7 -> NDCG@1 = 0.0!
assert ndcg_at_k([0, 3], 1) == 0.0`,
      },
      {
        name: "Uses exponential 2**rel - 1 gain rather than linear rel",
        code: `import math
# [1, 2] with k=2: exp gains (1, 3), ideal (3, 1):
# DCG = 1/1 + 3/log2(3); IDCG = 3/1 + 1/log2(3)
dcg = 1.0 + 3.0 / math.log2(3.0)
idcg = 3.0 + 1.0 / math.log2(3.0)
assert abs(ndcg_at_k([1, 2], 2) - dcg / idcg) < 1e-9`,
      },
      {
        name: "Handles k larger than length of relevances",
        code: `assert abs(ndcg_at_k([2, 1], 10) - 1.0) < 1e-9`,
      },
      {
        name: "Handles binary relevance labels",
        code: `import math
# [0, 1] at k=2 -> DCG = 1/log2(3), IDCG = 1/log2(2) = 1 -> 1/log2(3)
assert abs(ndcg_at_k([0, 1], 2) - (1.0 / math.log2(3.0))) < 1e-9`,
      },
      {
        name: "Handles continuous nonnegative relevance grades",
        code: `import math
rels = [0.5, 1.5]
dcg = (2 ** 0.5 - 1.0) + (2 ** 1.5 - 1.0) / math.log2(3.0)
idcg = (2 ** 1.5 - 1.0) + (2 ** 0.5 - 1.0) / math.log2(3.0)
assert abs(ndcg_at_k(rels, 2) - dcg / idcg) < 1e-9`,
      },
      {
        name: "Handles single relevant item at position zero",
        code: `assert abs(ndcg_at_k([2, 0, 0], 1) - 1.0) < 1e-9`,
      },
      {
        name: "Does not mutate the input list",
        code: `rels = [1, 3, 2]
_ = ndcg_at_k(rels, 2)
assert rels == [1, 3, 2]`,
      },
      {
        name: "Returns Python float",
        code: `res = ndcg_at_k([1, 0], 2)
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Additional: NDCG behavior edge 1",
        code: `assert ndcg_at_k([3,2,1],3)==1.0`,
      },
      {
        name: "Additional: NDCG behavior edge 2",
        code: `assert ndcg_at_k([0,0,0],3)==0.0`,
      },
      {
        name: "Additional: NDCG behavior edge 3",
        code: `assert ndcg_at_k([],2)==0.0`,
      },
      {
        name: "Additional: NDCG behavior edge 4",
        code: `assert ndcg_at_k([2,1],0)==0.0`,
      },
      {
        name: "Additional: NDCG behavior edge 5",
        code: `assert ndcg_at_k([1,0,1],5)<=1.0`,
      },
      {
        name: "Additional: NDCG behavior edge 6",
        code: `import math
assert abs(ndcg_at_k([1,0],1)-1.0)<1e-12`,
      },
      {
        name: "Additional: NDCG behavior edge 7",
        code: `r=[1,3,2]; ndcg_at_k(r,2); assert r==[1,3,2]`,
      },
      {
        name: "Additional: NDCG behavior edge 8",
        code: `assert isinstance(ndcg_at_k([1,0],2),float)`,
      },
      {
        name: "Additional: NDCG behavior edge 9",
        code: `assert ndcg_at_k([0,1],1)==0.0`,
      },
      {
        name: "Additional: NDCG behavior edge 10",
        code: `assert abs(ndcg_at_k([1,1],2)-1.0)<1e-12`,
      },
    ],
    hints: [
      'Sort the entire relevances sequence in descending order before taking the first k items for IDCG.',
      'Use discount factor log2(i + 2) for 0-based index i.',
    ],
  },
  {
    id: 20,
    title: "Bootstrap Confidence Interval for a Mean",
    topic: "Statistics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "bootstrap", "resampling"],
    prerequisites: [40],
    learningGoal: "Use resampling to estimate uncertainty and make stochastic work reproducible.",
    prompt: "Bootstrap resampling estimates a confidence interval for an empirical mean directly from observed data without assuming the sample follows a Normal distribution.\n\nImplement `bootstrap_mean_interval(values, n_resamples, confidence, seed)` drawing `n_resamples` samples with replacement of size `len(values)` via `numpy.random.default_rng(seed)` and returning the `(lower, upper)` linear-interpolated percentile interval without touching `values` or global RNG state.",
    constraints: ["values is nonempty 1D finite; n_resamples >= 1; 0 < confidence < 1.", "Use numpy.random.default_rng(seed) locally without touching global random state.", "Do not mutate values."],
    signature: "bootstrap_mean_interval(values, n_resamples, confidence, seed)",
    example: "Input:  values = [3.0, 3.0, 3.0], n_resamples = 200, confidence = 0.95, seed = 42\nOutput: (3.0, 3.0)",
    runSnippet: "bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0], 500, 0.95, 42)",
    starterCode: `import numpy as np

def bootstrap_mean_interval(values, n_resamples, confidence, seed):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def bootstrap_mean_interval(values, n_resamples, confidence, seed):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = rng.choice(arr, size=n, replace=True)
        means[i] = float(np.mean(sample))
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(means, [alpha * 100.0, (1.0 - alpha) * 100.0], method="linear")
    return (float(lo), float(hi))
`,
    explanation: "Draw n_resamples bootstrap samples of size n with replacement using a local Generator, collect sample means, and compute linear percentiles at alpha/2 and 1 - alpha/2.",
    complexity: "Time O(n_resamples * n), Space O(n_resamples + n)",
    commonMistakes: ["Using global np.random.seed instead of local default_rng(seed).", "Sampling without replacement instead of replace=True."],
    tests: [
      {
        name: "Returns exact value bounds for a constant sample",
        code: `assert bootstrap_mean_interval([3.0, 3.0, 3.0], 50, 0.95, 42) == (3.0, 3.0)`,
      },
      {
        name: "Is reproducible for the same seed",
        code: `a = bootstrap_mean_interval([1.0, 2.0, 4.0, 8.0], 200, 0.9, 7)
b = bootstrap_mean_interval([1.0, 2.0, 4.0, 8.0], 200, 0.9, 7)
assert a == b and a[0] < a[1]`,
      },
      {
        name: "Does not mutate the input or global random state",
        code: `import random
import numpy as np
values = [4.0, 1.0, 7.0, 2.0]
np.random.seed(123)
expected_np = np.random.random()
np.random.seed(123)
random.seed(456)
expected_py = random.random()
random.seed(456)
_ = bootstrap_mean_interval(values, 100, 0.95, 9)
assert values == [4.0, 1.0, 7.0, 2.0]
assert np.random.random() == expected_np
assert random.random() == expected_py`,
      },
      {
        name: "Samples with replacement rather than without replacement",
        code: `# Without replacement on [0, 10], every sample of size 2 has mean 5.0 -> (5.0, 5.0).
# With replacement, ~25% of draws are [0,0] and ~25% [10,10] -> interval spans [0.0, 10.0].
lo, hi = bootstrap_mean_interval([0.0, 10.0], 500, 0.9, 42)
assert lo < 1.0 and hi > 9.0`,
      },
      {
        name: "Produces wider intervals for higher confidence levels",
        code: `data = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0]
lo_50, hi_50 = bootstrap_mean_interval(data, 1000, 0.50, 11)
lo_95, hi_95 = bootstrap_mean_interval(data, 1000, 0.95, 11)
assert lo_95 <= lo_50 <= hi_50 <= hi_95
assert (hi_95 - lo_95) > (hi_50 - lo_50)`,
      },
      {
        name: "Handles single-element sample",
        code: `assert bootstrap_mean_interval([7.5], 100, 0.95, 1) == (7.5, 7.5)`,
      },
      {
        name: "Handles n_resamples equal to one",
        code: `lo, hi = bootstrap_mean_interval([2.0, 6.0, 10.0], 1, 0.95, 5)
assert abs(lo - hi) < 1e-12
assert 2.0 <= lo <= 10.0`,
      },
      {
        name: "Returns valid intervals for multiple seeds",
        code: `data = [1.0, 3.0, 7.0, 15.0, 22.0]
for seed in (1, 2):
    lo, hi = bootstrap_mean_interval(data, 30, 0.9, seed)
    assert 1.0 <= lo <= hi <= 22.0`,
      },
      {
        name: "Keeps interval endpoints within sample extrema",
        code: `data = [10.0, 20.0, 30.0, 40.0, 50.0]
lo, hi = bootstrap_mean_interval(data, 1000, 0.95, 99)
assert 10.0 <= lo <= hi <= 50.0`,
      },
      {
        name: "Keeps large-resample interval within sample extrema",
        code: `import numpy as np
rng = np.random.default_rng(20)
sample = rng.normal(50.0, 10.0, size=200)
lo, hi = bootstrap_mean_interval(sample, 2000, 0.95, 20)
assert float(np.min(sample)) <= lo <= hi <= float(np.max(sample))`,
      },
      {
        name: "Returns a tuple of two Python floats",
        code: `res = bootstrap_mean_interval([1, 2, 3], 20, 0.8, 3)
assert isinstance(res, tuple) and len(res) == 2
assert isinstance(res[0], float) and isinstance(res[1], float)`,
      },
      {
        name: "Additional: bootstrap edge case 1",
        code: `assert bootstrap_mean_interval([5,5,5],100,0.95,1)==(5.0,5.0)`,
      },
      {
        name: "Additional: bootstrap edge case 2",
        code: `lo,hi=bootstrap_mean_interval([0,10],100,0.8,3); assert lo<=hi`,
      },
      {
        name: "Additional: bootstrap edge case 3",
        code: `a=bootstrap_mean_interval([1,2,3],20,0.9,11); b=bootstrap_mean_interval([1,2,3],20,0.9,11); assert a==b`,
      },
      {
        name: "Additional: bootstrap edge case 4",
        code: `x=[1,2,3]; bootstrap_mean_interval(x,10,0.8,2); assert x==[1,2,3]`,
      },
      {
        name: "Additional: bootstrap edge case 5",
        code: `assert isinstance(bootstrap_mean_interval([1,2],10,0.9,1)[0],float)`,
      },
    ],
    hints: ["Instantiate rng = np.random.default_rng(seed).", "Use alpha = (1.0 - confidence) / 2.0 and np.percentile(means, [alpha*100, (1-alpha)*100], method=\"linear\")."],
  },
  {
    id: 30,
    title: "Jensen-Shannon Divergence",
    topic: "Statistics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["information-theory", "divergence", "probability"],
    prerequisites: [42],
    learningGoal: "Compare probability distributions using a symmetric, bounded divergence.",
    prompt: "Jensen-Shannon divergence is a symmetric, bounded (`[0, 1]`) distance between two discrete probability distributions defined by averaging their KL divergences to the midpoint distribution `m = 0.5 * (p + q)`.\n\nImplement `jensen_shannon_divergence(p, q)` using base-2 logarithms and treating `0 * log2(0)` as `0.0`, returning a float in `[0.0, 1.0]` without mutating inputs.",
    constraints: ["p and q are valid 1D probability vectors of equal length summing to 1.", "Return base-2 JSD bounded in [0.0, 1.0].", "Ignore zero-probability terms using convention 0 * log(0) = 0. Do not mutate inputs."],
    signature: "jensen_shannon_divergence(p, q)",
    example: "Input:  p = [1.0, 0.0], q = [0.0, 1.0]\nOutput: 1.0",
    runSnippet: "jensen_shannon_divergence([0.5, 0.5], [1.0, 0.0])",
    starterCode: `import numpy as np

def jensen_shannon_divergence(p, q):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def jensen_shannon_divergence(p, q):
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    m = 0.5 * (p_arr + q_arr)

    def kl(a, b):
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    val = 0.5 * (kl(p_arr, m) + kl(q_arr, m))
    return float(max(0.0, min(1.0, val)))
`,
    explanation: "Compute midpoint distribution M = 0.5 * (P + Q) and average KL_2(P || M) and KL_2(Q || M), masking a > 0 to avoid 0 * log(0).",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Using natural log instead of base-2 log2 (which puts JSD in [0, ln 2] instead of [0, 1]).", "Evaluating log(0) without masking a > 0."],
    tests: [
      {
        name: "Returns one for disjoint distributions",
        code: `assert abs(jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero for identical distributions",
        code: `assert abs(jensen_shannon_divergence([0.2, 0.5, 0.3], [0.2, 0.5, 0.3])) < 1e-12`,
      },
      {
        name: "Is symmetric in p and q",
        code: `p = [0.7, 0.2, 0.1]
q = [0.1, 0.4, 0.5]
assert abs(jensen_shannon_divergence(p, q) - jensen_shannon_divergence(q, p)) < 1e-12`,
      },
      {
        name: "Uses base-2 log and does not take square root",
        code: `import math
# p=[1, 0], q=[0.5, 0.5] -> m=[0.75, 0.25]
# KL(p||m) = log2(4/3); KL(q||m) = 0.5*log2(2/3) + 0.5*log2(2)
expected = 0.5 * (math.log2(4.0 / 3.0) + 0.5 * math.log2(2.0 / 3.0) + 0.5 * math.log2(2.0))
assert abs(jensen_shannon_divergence([1.0, 0.0], [0.5, 0.5]) - expected) < 1e-9`,
      },
      {
        name: "Handles zero probabilities shared by both p and q",
        code: `assert abs(jensen_shannon_divergence([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]) - 1.0) < 1e-9
assert abs(jensen_shannon_divergence([0.0, 0.5, 0.5], [0.0, 0.5, 0.5])) < 1e-12`,
      },
      {
        name: "Handles degenerate single-outcome distributions",
        code: `assert abs(jensen_shannon_divergence([1.0], [1.0])) < 1e-12`,
      },
      {
        name: "Stays bounded within zero and one",
        code: `res = jensen_shannon_divergence([0.99, 0.01, 0.0], [0.0, 0.01, 0.99])
assert 0.0 <= res <= 1.0`,
      },
      {
        name: "Matches analytical value for uniform versus concentrated",
        code: `# p=[1, 0, 0, 0], q=[0.25, 0.25, 0.25, 0.25]
import math
m = [0.625, 0.125, 0.125, 0.125]
kl_pm = math.log2(1.0 / 0.625)
kl_qm = 0.25 * math.log2(0.25 / 0.625) + 3 * 0.25 * math.log2(0.25 / 0.125)
expected = 0.5 * (kl_pm + kl_qm)
assert abs(jensen_shannon_divergence([1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]) - expected) < 1e-9`,
      },
      {
        name: "Returns non-negative scalar float even under rounding noise",
        code: `res = jensen_shannon_divergence([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
assert isinstance(res, float) and res >= 0.0`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
p = np.array([0.4, 0.6])
q = np.array([0.6, 0.4])
val = jensen_shannon_divergence(p, q)
assert 0.0 < val < 0.1
assert np.allclose(p, [0.4, 0.6]) and np.allclose(q, [0.6, 0.4])`,
      },
      {
        name: "Handles high-dimensional sparse probability vectors",
        code: `import numpy as np
p = np.zeros(1000)
q = np.zeros(1000)
p[0], p[1] = 0.5, 0.5
q[1], q[2] = 0.5, 0.5
# Disjoint mass on index 0 and 2 (0.5 each) and identical on index 1 -> JSD = 0.5
assert abs(jensen_shannon_divergence(p, q) - 0.5) < 1e-9`,
      },
      {
        name: "Additional: Jensen Shannon edge case 1",
        code: `assert jensen_shannon_divergence([0.5,0.5],[0.5,0.5])==0.0`,
      },
      {
        name: "Additional: Jensen Shannon edge case 2",
        code: `assert abs(jensen_shannon_divergence([1,0],[0,1])-1.0)<1e-12`,
      },
      {
        name: "Additional: Jensen Shannon edge case 3",
        code: `p=[0.2,0.8]; q=[0.8,0.2]; assert abs(jensen_shannon_divergence(p,q)-jensen_shannon_divergence(q,p))<1e-12`,
      },
      {
        name: "Additional: Jensen Shannon edge case 4",
        code: `p=[0.2,0.8]; q=[0.8,0.2]; jensen_shannon_divergence(p,q); assert p==[0.2,0.8] and q==[0.8,0.2]`,
      },
      {
        name: "Additional: Jensen Shannon edge case 5",
        code: `assert isinstance(jensen_shannon_divergence([1],[1]),float)`,
      },
    ],
    hints: ["Let m = 0.5 * (p_arr + q_arr).", "For KL(a, b), restrict to mask = a > 0.0 before np.sum(a[mask] * np.log2(a[mask] / b[mask]))."],
  },
  {
    id: 40,
    title: "Calculate the Standard Error of a Mean",
    topic: "Statistics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "standard-error", "uncertainty"],
    prerequisites: [],
    learningGoal: "Distinguish sample variability from uncertainty in an estimated mean.",
    prompt: "Standard error (`SE`) estimates the uncertainty of a sample mean across repeated sampling, shrinking as sample size grows.\n\nImplement `standard_error(values)` for a finite sequence of at least two observations returning the sample standard deviation (`ddof=1`) divided by `sqrt(len(values))` as a Python float without mutating `values`.",
    constraints: ["values has length n >= 2 with finite numbers.", "Use sample standard deviation (ddof=1) divided by sqrt(n).", "Return Python float. Do not mutate values."],
    signature: "standard_error(values)",
    example: "Input:  values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]\nOutput: 0.7559289460184544",
    runSnippet: "standard_error([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])",
    starterCode: `import numpy as np

def standard_error(values):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def standard_error(values):
    arr = np.asarray(values, dtype=float)
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
`,
    explanation: "Compute sample standard deviation with Bessel correction (ddof=1) and divide by sqrt(n).",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Using population std (ddof=0) instead of sample std (ddof=1).", "Forgetting to divide by sqrt(len(values))."],
    tests: [
      {
        name: "Computes standard error for two-element example",
        code: `assert abs(standard_error([1, 3]) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero for constant observations",
        code: `assert abs(standard_error([4.5, 4.5, 4.5, 4.5])) < 1e-12`,
      },
      {
        name: "Uses ddof=1 sample standard deviation rather than ddof=0",
        code: `import math
# [0, 3, 6]: sample std (ddof=1) = 3.0 -> SE = 3.0 / sqrt(3) = sqrt(3)
assert abs(standard_error([0.0, 3.0, 6.0]) - math.sqrt(3.0)) < 1e-9`,
      },
      {
        name: "Handles negative and floating-point values",
        code: `assert abs(standard_error([-4.0, -2.0]) - 1.0) < 1e-9`,
      },
      {
        name: "Scales inversely with square root of sample size",
        code: `# Repeating a balanced pair 4x increases n from 2 to 8 (sample variance changes slightly, check exact formula)
import numpy as np
vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
expected = np.std(vals, ddof=1) / np.sqrt(len(vals))
assert abs(standard_error(vals) - expected) < 1e-12`,
      },
      {
        name: "Accepts tuples and NumPy arrays",
        code: `import numpy as np
assert abs(standard_error((1.0, 3.0)) - 1.0) < 1e-9
assert abs(standard_error(np.array([1.0, 3.0])) - 1.0) < 1e-9`,
      },
      {
        name: "Does not mutate the input list",
        code: `vals = [5.0, 1.0, 3.0]
_ = standard_error(vals)
assert vals == [5.0, 1.0, 3.0]`,
      },
      {
        name: "Is invariant under constant additive shifts",
        code: `assert abs(standard_error([1001.0, 1003.0, 1005.0]) - standard_error([1.0, 3.0, 5.0])) < 1e-9`,
      },
      {
        name: "Returns a Python float",
        code: `res = standard_error([1, 3])
assert isinstance(res, float)`,
      },
      {
        name: "Matches large-sample calculation cleanly",
        code: `import numpy as np
rng = np.random.default_rng(40)
vals = rng.normal(10.0, 4.0, size=2500)
expected = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
assert abs(standard_error(vals) - expected) < 1e-12`,
      },
      {
        name: "Additional: standard error edge case 1",
        code: `assert abs(standard_error([1,3])-1.0)<1e-12`,
      },
      {
        name: "Additional: standard error edge case 2",
        code: `assert standard_error([2,2,2])==0.0`,
      },
      {
        name: "Additional: standard error edge case 3",
        code: `assert standard_error([-5,-1])==2.0`,
      },
      {
        name: "Additional: standard error edge case 4",
        code: `x=(1,3,5); standard_error(x); assert x==(1,3,5)`,
      },
      {
        name: "Additional: standard error edge case 5",
        code: `assert isinstance(standard_error([1,2]),float)`,
      },
    ],
    hints: ["Use np.std(arr, ddof=1) / np.sqrt(len(arr))."],
  },
  {
    id: 41,
    title: "Compute a Wilson Score Interval",
    topic: "Statistics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "confidence-interval", "binomial"],
    prerequisites: [],
    learningGoal: "Estimate binomial uncertainty without the poor small-sample behavior of a naive normal interval.",
    prompt: "The Wilson score interval provides a calibrated confidence interval for binomial proportions that avoids collapsing to zero width at `0%` or `100%` observed conversion rates.\n\nImplement `wilson_interval(successes, trials, z)` (`trials > 0`, `0 <= successes <= trials`, `z > 0`) returning `(lower, upper)` bounds using the exact Wilson score center and half-width formula.",
    constraints: ["0 <= successes <= trials with trials >= 1 and z > 0.", "Return (lower, upper) Python floats."],
    signature: "wilson_interval(successes, trials, z)",
    example: "Input:  successes = 0, trials = 10, z = 1.96\nOutput: (0.0, 0.27754)",
    runSnippet: "wilson_interval(8, 10, 1.96)",
    starterCode: `import math

def wilson_interval(successes, trials, z):
    raise NotImplementedError
`,
    referenceSolution: `import math

def wilson_interval(successes, trials, z):
    p = successes / trials
    d = 1.0 + (z ** 2) / trials
    center = (p + (z ** 2) / (2.0 * trials)) / d
    half_width = (z / d) * math.sqrt(p * (1.0 - p) / trials + (z ** 2) / (4.0 * (trials ** 2)))
    return (float(center - half_width), float(center + half_width))
`,
    explanation: "Use the closed-form Wilson score formula which shrinks the midpoint toward 0.5 and stays well-calibrated even at 0% or 100% empirical rates.",
    complexity: "Time O(1), Space O(1)",
    commonMistakes: ["Returning the Wald interval p +/- z*sqrt(p(1-p)/n), which collapses to width 0 when successes == 0 or trials.", "Omitting the z^2 / (4 * n^2) term under the square root."],
    tests: [
      {
        name: "Matches single-trial zero-success example",
        code: `lo, hi = wilson_interval(0, 1, 1.0)
assert abs(lo - 0.0) < 1e-12 and abs(hi - 0.5) < 1e-12`,
      },
      {
        name: "Avoids zero-width collapse when all trials succeed",
        code: `lo, hi = wilson_interval(1, 1, 1.0)
assert abs(lo - 0.5) < 1e-12 and abs(hi - 1.0) < 1e-12`,
      },
      {
        name: "Is symmetric around 0.5 when successes equal half of trials",
        code: `lo, hi = wilson_interval(5, 10, 1.96)
assert abs((lo + hi) / 2.0 - 0.5) < 1e-12
assert 0.0 < lo < 0.5 < hi < 1.0`,
      },
      {
        name: "Satisfies complementary symmetry between successes and failures",
        code: `lo1, hi1 = wilson_interval(3, 20, 1.96)
lo2, hi2 = wilson_interval(17, 20, 1.96)
assert abs(lo1 - (1.0 - hi2)) < 1e-12
assert abs(hi1 - (1.0 - lo2)) < 1e-12`,
      },
      {
        name: "Stays strictly within zero and one for small n and large z",
        code: `lo, hi = wilson_interval(1, 2, 3.0)
assert 0.0 <= lo < hi <= 1.0`,
      },
      {
        name: "Widens as z increases",
        code: `lo1, hi1 = wilson_interval(4, 10, 1.0)
lo2, hi2 = wilson_interval(4, 10, 2.58)
assert (hi2 - lo2) > (hi1 - lo1)`,
      },
      {
        name: "Narrows as trials increase for fixed proportion",
        code: `lo_small, hi_small = wilson_interval(5, 10, 1.96)
lo_large, hi_large = wilson_interval(500, 1000, 1.96)
assert (hi_large - lo_large) < (hi_small - lo_small)`,
      },
      {
        name: "Matches analytical formula for nontrivial inputs",
        code: `import math
s, n, z = 12, 40, 1.645
p = s / n
d = 1.0 + z ** 2 / n
c = (p + z ** 2 / (2.0 * n)) / d
hw = (z / d) * math.sqrt(p * (1.0 - p) / n + z ** 2 / (4.0 * n ** 2))
lo, hi = wilson_interval(s, n, z)
assert abs(lo - (c - hw)) < 1e-12 and abs(hi - (c + hw)) < 1e-12`,
      },
      {
        name: "Handles zero successes with many trials without returning zero upper bound",
        code: `lo, hi = wilson_interval(0, 100, 1.96)
assert abs(lo) < 1e-12 and hi > 0.03`,
      },
      {
        name: "Returns a tuple of two floats",
        code: `res = wilson_interval(2, 5, 2)
assert isinstance(res, tuple) and len(res) == 2
assert isinstance(res[0], float) and isinstance(res[1], float)`,
      },
      {
        name: "Additional: Wilson interval edge case 1",
        code: `assert abs(wilson_interval(0,10,1.96)[0]) < 1e-12`
      },
      {
        name: "Additional: Wilson interval edge case 2",
        code: `lo,hi=wilson_interval(50,100,1.96); assert lo<0.5<hi`,
      },
      {
        name: "Additional: Wilson interval edge case 3",
        code: `lo1,hi1=wilson_interval(10,100,1.96); lo2,hi2=wilson_interval(10,100,2.58); assert hi2-lo2>hi1-lo1`,
      },
      {
        name: "Additional: Wilson interval edge case 4",
        code: `assert wilson_interval(1,1,1.0)[1]==1.0`,
      },
      {
        name: "Additional: Wilson interval edge case 5",
        code: `assert all(isinstance(v,float) for v in wilson_interval(4,10,1.96))`,
      },
    ],
    hints: ["Denominator is d = 1.0 + (z**2) / trials.", "Center is (p + z**2 / (2*trials)) / d."],
  },
  {
    id: 42,
    title: "Compute Shannon Entropy in Bits",
    topic: "Statistics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["information-theory", "entropy", "decision-trees"],
    prerequisites: [4],
    learningGoal: "Measure uncertainty from empirical class proportions.",
    prompt: "Shannon entropy measures the average uncertainty or surprise (in bits) of a categorical label distribution—reaching `0.0` for completely homogeneous labels and peaking when all classes occur equally often.\n\nImplement `shannon_entropy(labels)` computing `-sum(p_i * log2(p_i))` over observed class proportions (`0.0` when empty or single-class) without mutating `labels`.",
    constraints: ["labels is a sequence of hashable class labels (may be empty).", "Return non-negative Python float (0.0 for empty or homogeneous labels). Do not mutate labels."],
    signature: "shannon_entropy(labels)",
    example: "Input:  labels = ['a', 'a', 'b', 'b']\nOutput: 1.0   # 1 bit of uncertainty",
    runSnippet: "shannon_entropy([\"a\", \"a\", \"b\", \"b\"])",
    starterCode: `import math

def shannon_entropy(labels):
    raise NotImplementedError
`,
    referenceSolution: `import math

def shannon_entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    if len(counts) <= 1:
        return 0.0
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))
`,
    explanation: "Count class frequencies p_i = c_i / n and evaluate -sum(p_i * log2(p_i)), returning 0.0 when empty or single-class.",
    complexity: "Time O(n), Space O(k)",
    commonMistakes: ["Using natural log instead of log2.", "Returning -0.0 or failing on empty input."],
    tests: [
      {
        name: "Returns one bit for balanced binary labels",
        code: `assert abs(shannon_entropy(["a", "a", "b", "b"]) - 1.0) < 1e-12`,
      },
      {
        name: "Returns zero for empty or single-class sequences",
        code: `assert shannon_entropy([]) == 0.0
assert shannon_entropy(["only", "only", "only"]) == 0.0`,
      },
      {
        name: "Uses base-2 logarithms for four balanced classes",
        code: `assert abs(shannon_entropy([0, 1, 2, 3]) - 2.0) < 1e-12`,
      },
      {
        name: "Computes exact entropy for imbalanced binary labels",
        code: `import math
expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
assert abs(shannon_entropy(["x", "x", "x", "y"]) - expected) < 1e-12`,
      },
      {
        name: "Computes exact entropy for three balanced classes",
        code: `import math
assert abs(shannon_entropy(["r", "g", "b"]) - math.log2(3.0)) < 1e-12`,
      },
      {
        name: "Handles single observation",
        code: `assert shannon_entropy(["alone"]) == 0.0`,
      },
      {
        name: "Supports tuples integers booleans and None as hashable labels",
        code: `assert abs(shannon_entropy((True, False, None, (1, 2))) - 2.0) < 1e-12`,
      },
      {
        name: "Does not mutate the input sequence",
        code: `labels = ["b", "a", "b"]
_ = shannon_entropy(labels)
assert labels == ["b", "a", "b"]`,
      },
      {
        name: "Returns non-negative Python float",
        code: `res = shannon_entropy(["a"])
assert isinstance(res, float) and res == 0.0`,
      },
      {
        name: "Computes entropy on 10000 labels accurately",
        code: `assert abs(shannon_entropy(["a"] * 5000 + ["b"] * 2500 + ["c"] * 2500) - 1.5) < 1e-12`,
      },
      {
        name: "Additional: entropy edge case 1",
        code: `assert shannon_entropy([])==0.0`,
      },
      {
        name: "Additional: entropy edge case 2",
        code: `assert shannon_entropy([5,5,5])==0.0`,
      },
      {
        name: "Additional: entropy edge case 3",
        code: `assert abs(shannon_entropy([0,1])-1.0)<1e-12`,
      },
      {
        name: "Additional: entropy edge case 4",
        code: `x=["a","b","a"]; shannon_entropy(x); assert x==["a","b","a"]`,
      },
      {
        name: "Additional: entropy edge case 5",
        code: `assert isinstance(shannon_entropy([1,2]),float)`,
      },
    ],
    hints: ["Count frequencies into a dict.", "Return 0.0 if n == 0 or len(counts) <= 1."],
  },
  {
    id: 43,
    title: "Compute Spearman Rank Correlation with Ties",
    topic: "Statistics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "correlation", "ranking"],
    prerequisites: [64],
    learningGoal: "Measure monotonic association while accounting for tied ranks.",
    prompt: "Spearman's rank correlation assesses monotonic relationships between two variables regardless of non-linear scaling by measuring Pearson correlation across their 1-based rank orders.\n\nImplement `spearman_correlation(x, y)` assigning average ranks whenever values tie and returning `0.0` if either rank sequence is constant, without mutating `x` or `y`.",
    constraints: ["x and y have equal length >= 2.", "Assign average ranks to ties, then compute Pearson correlation of rank vectors.", "Return 0.0 if either input has zero rank variance. Do not mutate inputs."],
    signature: "spearman_correlation(x, y)",
    example: "Input:  x = [10, 20, 20, 40], y = [1, 2, 3, 4]\nOutput: 0.9486832980505138",
    runSnippet: "spearman_correlation([10, 20, 20, 40], [1, 3, 2, 4])",
    starterCode: `import numpy as np

def spearman_correlation(x, y):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def spearman_correlation(x, y):
    def avg_ranks(seq):
        n = len(seq)
        indexed = sorted(enumerate(seq), key=lambda t: t[1])
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i + 1
            while j < n and indexed[j][1] == indexed[i][1]:
                j += 1
            avg_r = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[indexed[k][0]] = avg_r
            i = j
        return ranks

    rx = avg_ranks(x)
    ry = avg_ranks(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom == 0.0:
        return 0.0
    return float(np.dot(dx, dy) / denom)
`,
    explanation: "Compute fractional average ranks (1-based) by grouping sorted ties, then return Pearson correlation between rx and ry (0.0 when constant).",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Using the simplified 1 - 6*sum(d^2)/(n*(n^2-1)) shortcut, which breaks when ties are present.", "Returning NaN when a sequence is constant."],
    tests: [
      {
        name: "Returns one for strictly increasing sequences",
        code: `assert abs(spearman_correlation([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero when either sequence is constant",
        code: `assert spearman_correlation([5, 5, 5], [1, 2, 3]) == 0.0
assert spearman_correlation([1, 2, 3], [7, 7, 7]) == 0.0`,
      },
      {
        name: "Returns one for nonlinear strictly monotonic relationships",
        code: `assert abs(spearman_correlation([1, 2, 3, 4], [1, 8, 27, 64]) - 1.0) < 1e-9`,
      },
      {
        name: "Assigns average ranks on ties rather than using no-ties shortcut formula",
        code: `# x=[1, 1, 2, 3] -> ranks=[1.5, 1.5, 3, 4]; y=[10, 20, 30, 40] -> ranks=[1, 2, 3, 4]
# No-ties formula gives 1 - 6*(0.5)/(4*15) = 0.95; exact Pearson on avg ranks = 0.9486832980505138!
import math
expected = 3.0 / math.sqrt(10.0)
assert abs(spearman_correlation([1, 1, 2, 3], [10, 20, 30, 40]) - expected) < 1e-9`,
      },
      {
        name: "Returns negative one for strictly decreasing sequences",
        code: `assert abs(spearman_correlation([1, 2, 3, 4], [100, 50, 10, -5]) - (-1.0)) < 1e-9`,
      },
      {
        name: "Handles ties in both x and y simultaneously",
        code: `# x=[1, 1, 2, 2] -> ranks=[1.5, 1.5, 3.5, 3.5]; y=[10, 20, 10, 20] -> ranks=[1.5, 3.5, 1.5, 3.5] -> corr = 0.0
assert abs(spearman_correlation([1, 1, 2, 2], [10, 20, 10, 20])) < 1e-9`,
      },
      {
        name: "Handles two-element sequences",
        code: `assert abs(spearman_correlation([10, 20], [5, 1]) - (-1.0)) < 1e-9
assert abs(spearman_correlation([10, 20], [1, 5]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles negative values and unsorted order",
        code: `assert abs(spearman_correlation([3, -1, 0, 10], [30, -10, 0, 100]) - 1.0) < 1e-9`,
      },
      {
        name: "Is invariant to strictly increasing transformations",
        code: `import math
x = [1.0, 2.0, 2.0, 4.0, 5.0]
y = [3.0, 1.0, 4.0, 2.0, 5.0]
y_exp = [math.exp(v) for v in y]
assert abs(spearman_correlation(x, y) - spearman_correlation(x, y_exp)) < 1e-9`,
      },
      {
        name: "Does not mutate input sequences",
        code: `x = [3, 1, 2]
y = [9, 4, 6]
_ = spearman_correlation(x, y)
assert x == [3, 1, 2] and y == [9, 4, 6]`,
      },
      {
        name: "Returns a Python float",
        code: `res = spearman_correlation([1, 1], [2, 3])
assert isinstance(res, float) and res == 0.0`,
      },
      {
        name: "Additional: Spearman edge case 1",
        code: `assert abs(spearman_correlation([1,2,3],[3,2,1]) - (-1.0)) < 1e-12`
      },
      {
        name: "Additional: Spearman edge case 2",
        code: `assert spearman_correlation([1,1,2],[1,2,3])>0.0`,
      },
      {
        name: "Additional: Spearman edge case 3",
        code: `assert spearman_correlation([1,1],[1,2])==0.0`,
      },
      {
        name: "Additional: Spearman edge case 4",
        code: `x=[4,1,3]; y=[2,4,1]; spearman_correlation(x,y); assert x==[4,1,3] and y==[2,4,1]`,
      },
      {
        name: "Additional: Spearman edge case 5",
        code: `assert isinstance(spearman_correlation([1,2],[2,1]),float)`,
      },
    ],
    hints: ["Sort indices by value and assign the mean of positions (i+1 .. j) to tied groups.", "Center rx and ry and divide dot(dx, dy) by norm(dx)*norm(dy)."],
  },
  {
    id: 53,
    title: "Calculate Top-K Classification Accuracy",
    topic: "Metrics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "classification", "ranking"],
    prerequisites: [37],
    learningGoal: "Evaluate whether the correct class appears among a model's highest-scored predictions.",
    prompt: "Top-`k` classification accuracy evaluates whether the true target label appears anywhere among the model's `k` highest-scoring predicted classes.\n\nImplement `top_k_accuracy(y_true, scores, k)` (`scores` `(n, c)`, `1 <= k <= c`), breaking equal-score ties by smaller class index and returning the hit fraction in `[0.0, 1.0]` without mutating inputs.",
    constraints: ["scores has shape (n, C) with n >= 1, y_true has shape (n,), 1 <= k <= C.", "Break ties by smaller class index.", "Return Python float in [0.0, 1.0]. Do not mutate inputs."],
    signature: "top_k_accuracy(y_true, scores, k)",
    example: "Input:  y_true = [0, 2], scores = [[0.1, 0.9, 0.2], [0.8, 0.4, 0.5]], k = 2\nOutput: 0.5",
    runSnippet: "top_k_accuracy([0, 2], [[0.1, 0.9, 0.2], [0.8, 0.4, 0.5]], 2)",
    starterCode: `import numpy as np

def top_k_accuracy(y_true, scores, k):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def top_k_accuracy(y_true, scores, k):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y_true, dtype=int)
    ranked = np.argsort(-s, axis=1, kind="mergesort")[:, :k]
    hits = np.any(ranked == y[:, None], axis=1)
    return float(np.mean(hits))
`,
    explanation: "Sort class indices per row stably descending (-s, kind=\"mergesort\"), keep the first k columns, and check if y_true[i] is present in row i.",
    complexity: "Time O(n * C log C), Space O(n * C)",
    commonMistakes: ["Breaking ties inconsistently instead of smaller class index.", "Comparing labels wrongly across row axes."],
    tests: [
      {
        name: "Computes top-k accuracy on example scores",
        code: `assert abs(top_k_accuracy([1], [[0.4, 0.6, 0.2]], 2) - 1.0) < 1e-9`,
      },
      {
        name: "Breaks equal score ties by lower class index",
        code: `# Tied scores [0.5, 0.5, 0.5]: k=1 selects class 0 only
assert abs(top_k_accuracy([0, 2], [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], 1) - 0.5) < 1e-9`,
      },
      {
        name: "Returns one when k equals number of classes",
        code: `assert abs(top_k_accuracy([0, 2, 1], [[0.1, 0.2, 0.7], [0.9, 0.05, 0.05], [0.4, 0.2, 0.4]], 3) - 1.0) < 1e-9`,
      },
      {
        name: "Matches top-1 standard classification accuracy",
        code: `scores = [[0.9, 0.1, 0.0], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]
assert abs(top_k_accuracy([0, 1, 0, 2], scores, 1) - 0.5) < 1e-9`,
      },
      {
        name: "Handles negative unnormalized logits",
        code: `scores = [[-1.0, -2.0, -0.5], [-10.0, -3.0, -4.0]]
assert abs(top_k_accuracy([0, 2], scores, 2) - 1.0) < 1e-9`,
      },
      {
        name: "Handles tie at exact k boundary",
        code: `# Scores [0.9, 0.5, 0.5], k=2 selects classes {0, 1}, excluding class 2
assert abs(top_k_accuracy([1, 2], [[0.9, 0.5, 0.5], [0.9, 0.5, 0.5]], 2) - 0.5) < 1e-9`,
      },
      {
        name: "Handles single-class predictions",
        code: `assert abs(top_k_accuracy([0, 0, 0], [[1.0], [-5.0], [0.0]], 1) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero when no true class is in top k",
        code: `assert abs(top_k_accuracy([2, 2], [[0.6, 0.4, 0.0], [0.1, 0.9, 0.0]], 2)) < 1e-12`,
      },
      {
        name: "Does not mutate input arrays or lists",
        code: `import numpy as np
y = np.array([1, 0])
s = np.array([[0.2, 0.8], [0.9, 0.1]])
_ = top_k_accuracy(y, s, 1)
assert np.array_equal(y, [1, 0]) and np.allclose(s, [[0.2, 0.8], [0.9, 0.1]])`,
      },
      {
        name: "Returns Python float on large batch",
        code: `import numpy as np
rng = np.random.default_rng(53)
scores = rng.normal(size=(1000, 10))
y = np.argmax(scores, axis=1)
res = top_k_accuracy(y, scores, 1)
assert isinstance(res, float) and abs(res - 1.0) < 1e-9`,
      },
      {
        name: "Additional: top-k accuracy edge case 1",
        code: `assert top_k_accuracy([1,2],[ [1,3],[4,2] ],1)==0.5`,
      },
      {
        name: "Additional: top-k accuracy edge case 2",
        code: `assert top_k_accuracy([1],[ [1,2,3] ],3)==1.0`,
      },
      {
        name: "Additional: top-k accuracy edge case 3",
        code: `assert top_k_accuracy([1], [[2,3]], 2) == 1.0`
      },
      {
        name: "Additional: top-k accuracy edge case 4",
        code: `y=[1,2]; top_k_accuracy(y,[[1],[2]],1); assert y==[1,2]`,
      },
      {
        name: "Additional: top-k accuracy edge case 5",
        code: `assert isinstance(top_k_accuracy([1],[[1]],1),float)`,
      },
    ],
    hints: ["Use np.argsort(-s, axis=1, kind=\"mergesort\")[:, :k].", "Check np.any(ranked == y[:, None], axis=1) and take np.mean."],
  },
  {
    id: 54,
    title: "Compute Macro-F1 for a Fixed Class List",
    topic: "Metrics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "classification", "f1"],
    prerequisites: [14],
    learningGoal: "Understand how macro averaging gives each class equal weight.",
    prompt: "Macro-F1 averages F1 scores equally across a fixed list of classes, giving rare classes the same weight in overall score as dominant classes.\n\nImplement `macro_f1(y_true, y_pred, labels)` computing per-class F1 for each class in `labels` (`0.0` when `2*TP + FP + FN == 0`) and returning their unweighted mean without mutating inputs.",
    constraints: ["labels is a nonempty list of distinct class labels; y_true and y_pred have equal length.", "Treat classes with 2*TP + FP + FN == 0 as F1 = 0.0 and average across all provided labels.", "Do not mutate inputs."],
    signature: "macro_f1(y_true, y_pred, labels)",
    example: "Input:  y_true = ['a', 'b', 'a'], y_pred = ['a', 'a', 'a'], labels = ['a', 'b']\nOutput: 0.4",
    runSnippet: "macro_f1([\"a\", \"b\", \"a\"], [\"a\", \"a\", \"a\"], [\"a\", \"b\"])",
    starterCode: `def macro_f1(y_true, y_pred, labels):
    raise NotImplementedError
`,
    referenceSolution: `def macro_f1(y_true, y_pred, labels):
    f1s = []
    for lbl in labels:
        tp = fp = fn = 0
        for yt, yp in zip(y_true, y_pred):
            if yt == lbl and yp == lbl:
                tp += 1
            elif yt != lbl and yp == lbl:
                fp += 1
            elif yt == lbl and yp != lbl:
                fn += 1
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(labels))
`,
    explanation: "Compute F1 = 2*TP / (2*TP + FP + FN) independently for each label in labels (0.0 if denominator is 0) and average equally over len(labels).",
    complexity: "Time O(|labels| * n), Space O(|labels|)",
    commonMistakes: ["Averaging only over classes present in y_true instead of every label in labels.", "Crashing on zero-division when a class has zero TP, FP, and FN."],
    tests: [
      {
        name: "Computes unweighted mean F1 across binary labels",
        code: `assert abs(macro_f1([0, 1, 1], [0, 0, 1], [0, 1]) - (2.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Includes zero F1 contribution for absent labels in denominator",
        code: `# label 0: F1=1.0, label 1: F1=0.0 (2*TP+FP+FN=0) -> macro = 0.5
assert abs(macro_f1([0, 0], [0, 0], [0, 1]) - 0.5) < 1e-9`,
      },
      {
        name: "Returns one for perfect multiclass predictions",
        code: `assert abs(macro_f1(["a", "b", "c"], ["a", "b", "c"], ["c", "a", "b"]) - 1.0) < 1e-9`,
      },
      {
        name: "Weights minority and majority classes equally unlike micro or weighted F1",
        code: `# Class "maj": 9 TP, 1 FP, 0 FN -> F1 = 18/19; Class "min": 0 TP, 0 FP, 1 FN -> F1 = 0.0
# Macro-F1 = 9/19 (~0.4737), whereas micro-F1 = 0.9 and weighted-F1 = 0.9 * 18/19
y_t = ["maj"] * 9 + ["min"]
y_p = ["maj"] * 10
assert abs(macro_f1(y_t, y_p, ["maj", "min"]) - (9.0 / 19.0)) < 1e-9`,
      },
      {
        name: "Returns zero when all predictions are wrong",
        code: `assert abs(macro_f1([0, 1], [1, 0], [0, 1])) < 1e-12`,
      },
      {
        name: "Handles single-label list",
        code: `assert abs(macro_f1(["x", "x"], ["x", "x"], ["x"]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles non-contiguous negative integer labels",
        code: `# -1: TP=1, FP=1, FN=0 -> F1=2/3; 10: TP=0, FP=0, FN=1 -> F1=0.0 -> macro=1/3
assert abs(macro_f1([-1, 10], [-1, -1], [-1, 10]) - (1.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Ignores label order when computing unweighted average",
        code: `y_t = ["a", "b", "c", "a"]
y_p = ["a", "c", "c", "b"]
assert abs(macro_f1(y_t, y_p, ["a", "b", "c"]) - macro_f1(y_t, y_p, ["c", "a", "b"])) < 1e-12`,
      },
      {
        name: "Does not mutate input sequences",
        code: `yt = [0, 1, 1]
yp = [0, 0, 1]
lbls = [0, 1]
_ = macro_f1(yt, yp, lbls)
assert yt == [0, 1, 1] and yp == [0, 0, 1] and lbls == [0, 1]`,
      },
      {
        name: "Returns a Python float",
        code: `res = macro_f1([0], [0], [0])
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Additional: macro F1 edge case 1",
        code: `assert abs(macro_f1([0,1],[0,0],[0,1]) - 1.0/3.0) < 1e-12`
      },
      {
        name: "Additional: macro F1 edge case 2",
        code: `assert macro_f1([1,1],[1,1],[1,2])==0.5`,
      },
      {
        name: "Additional: macro F1 edge case 3",
        code: `assert macro_f1(["a","b"],["b","a"],["a","b"])==0.0`,
      },
      {
        name: "Additional: macro F1 edge case 4",
        code: `y=["a"]; p=["a"]; l=["a"]; macro_f1(y,p,l); assert y==["a"] and p==["a"] and l==["a"]`,
      },
      {
        name: "Additional: macro F1 edge case 5",
        code: `assert isinstance(macro_f1([1],[1],[1]),float)`,
      },
    ],
    hints: ["Loop over lbl in labels to accumulate tp, fp, fn.", "Divide sum of per-class F1 scores by len(labels)."],
  },
  {
    id: 55,
    title: "Compute Mean Huber Loss",
    topic: "Statistics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "loss", "regression"],
    prerequisites: [],
    learningGoal: "Compare a regression loss that is quadratic near zero and linear for large residuals.",
    prompt: "Huber loss combines smooth quadratic behavior for small residuals (`<= delta`) with linear L1 resistance against large regression outliers.\n\nImplement `mean_huber_loss(y_true, y_pred, delta)` (`delta > 0`) evaluating `0.5 * e^2` when `|e| <= delta` and `delta * (|e| - 0.5 * delta)` otherwise, returning the mean loss without mutating inputs.",
    constraints: ["y_true and y_pred have equal nonempty 1D length; delta > 0.", "Return Python float. Do not mutate inputs."],
    signature: "mean_huber_loss(y_true, y_pred, delta)",
    example: "Input:  y_true = [0.0, 10.0], y_pred = [0.5, 5.0], delta = 1.0\nOutput: 2.3125",
    runSnippet: "mean_huber_loss([0.0, 10.0], [0.5, 5.0], 1.0)",
    starterCode: `import numpy as np

def mean_huber_loss(y_true, y_pred, delta):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def mean_huber_loss(y_true, y_pred, delta):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_e = np.abs(yp - yt)
    loss = np.where(abs_e <= delta, 0.5 * (abs_e ** 2), delta * (abs_e - 0.5 * delta))
    return float(np.mean(loss))
`,
    explanation: "Use 0.5 * |e|^2 when |e| <= delta and delta * (|e| - 0.5 * delta) when |e| > delta, then take the mean.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Using delta * |e| instead of delta * (|e| - 0.5 * delta), making the loss discontinuous at delta."],
    tests: [
      {
        name: "Matches example residuals across quadratic and linear regimes",
        code: `assert abs(mean_huber_loss([1.0, 0.0], [0.0, 2.0], 1.0) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero for exact predictions",
        code: `assert abs(mean_huber_loss([1.0, -2.0, 3.0], [1.0, -2.0, 3.0], 0.5)) < 1e-12`,
      },
      {
        name: "Is continuous at exact boundary abs(e) == delta",
        code: `# At |e| == delta = 2.0: 0.5 * 4 = 2.0; linear formula also 2*(2 - 1) = 2.0
assert abs(mean_huber_loss([0.0, 0.0], [2.0, -2.0], 2.0) - 2.0) < 1e-9`,
      },
      {
        name: "Returns mean rather than sum over samples",
        code: `# Each residual = 0.5, delta = 1.0 -> per sample 0.125 -> mean 0.125 (not 0.5)
assert abs(mean_huber_loss([0.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5], 1.0) - 0.125) < 1e-9`,
      },
      {
        name: "Applies linear branch delta*(|e|-0.5*delta) for large residuals",
        code: `# |e| = 10, delta = 2 -> 2 * (10 - 1) = 18.0
assert abs(mean_huber_loss([0.0], [10.0], 2.0) - 18.0) < 1e-9
assert abs(mean_huber_loss([10.0], [0.0], 2.0) - 18.0) < 1e-9`,
      },
      {
        name: "Handles fractional delta less than one",
        code: `# e1=0.1 <= 0.2 -> 0.5*0.01=0.005; e2=1.0 > 0.2 -> 0.2*(1.0 - 0.1)=0.18 -> mean=0.0925
assert abs(mean_huber_loss([0.0, 0.0], [0.1, 1.0], 0.2) - 0.0925) < 1e-9`,
      },
      {
        name: "Is symmetric in y_true and y_pred",
        code: `yt = [1.0, -3.0, 5.5]
yp = [2.5, -1.0, 5.0]
assert abs(mean_huber_loss(yt, yp, 1.0) - mean_huber_loss(yp, yt, 1.0)) < 1e-12`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
yt = np.array([1.0, 2.0])
yp = np.array([1.5, 5.0])
res = mean_huber_loss(yt, yp, 1.0)
assert abs(res - ((0.125 + 2.5) / 2.0)) < 1e-9
assert np.array_equal(yt, [1.0, 2.0]) and np.array_equal(yp, [1.5, 5.0])`,
      },
      {
        name: "Returns a Python float",
        code: `res = mean_huber_loss([0], [1], 1)
assert isinstance(res, float) and abs(res - 0.5) < 1e-9`,
      },
      {
        name: "Handles 5000 residuals cleanly",
        code: `import numpy as np
yt = np.zeros(5000)
yp = np.full(5000, 3.0)
assert abs(mean_huber_loss(yt, yp, 1.5) - (1.5 * (3.0 - 0.75))) < 1e-9`,
      },
      {
        name: "Additional: Huber edge case 1",
        code: `assert mean_huber_loss([0],[1],1)==0.5`,
      },
      {
        name: "Additional: Huber edge case 2",
        code: `assert mean_huber_loss([0],[2],1)==1.5`,
      },
      {
        name: "Additional: Huber edge case 3",
        code: `assert mean_huber_loss([5,5],[5,5],0.1)==0.0`,
      },
      {
        name: "Additional: Huber edge case 4",
        code: `y=[1,2]; p=[1,4]; mean_huber_loss(y,p,1); assert y==[1,2] and p==[1,4]`,
      },
      {
        name: "Additional: Huber edge case 5",
        code: `assert isinstance(mean_huber_loss([0],[1],1),float)`,
      },
    ],
    hints: ["Compute abs_e = np.abs(yp - yt).", "Use np.where(abs_e <= delta, 0.5 * abs_e**2, delta * (abs_e - 0.5 * delta))."],
  },
  {
    id: 56,
    title: "Compute Average Precision from Ranked Scores",
    topic: "Metrics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "ranking", "precision-recall"],
    prerequisites: [19],
    learningGoal: "Summarize precision as recall increases while treating tied scores as one threshold.",
    prompt: "Average Precision (AP) summarizes the area under a ranked precision-recall curve across classification thresholds.\n\nImplement `average_precision(y_true, scores)` grouping tied scores before computing each `(recall - prev_recall) * precision` increment so tie order never biases the metric. Return `0.0` when `y_true` contains no positives.",
    constraints: ["y_true in {0, 1}, equal length to scores.", "Group identical scores before updating precision and recall so tie ordering has no bias.", "Return 0.0 when y_true has no positives."],
    signature: "average_precision(y_true, scores)",
    example: "Input:  y_true = [1, 0, 1, 0], scores = [0.9, 0.8, 0.4, 0.1]\nOutput: 0.8333333333333333",
    runSnippet: "average_precision([1, 0, 1, 0], [0.9, 0.8, 0.4, 0.1])",
    starterCode: `def average_precision(y_true, scores):
    raise NotImplementedError
`,
    referenceSolution: `def average_precision(y_true, scores):
    total_pos = sum(1 for y in y_true if y == 1)
    if total_pos == 0:
        return 0.0
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        s = pairs[i][0]
        while i < n and pairs[i][0] == s:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(ap)
`,
    explanation: "Sort descending by score, process ties as a single block to compute cumulative precision and recall, and sum (recall - prev_recall) * precision.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Stepping one item at a time through tied scores (which depends on input row order)."],
    tests: [
      {
        name: "Computes average precision for distinct ranked scores",
        code: `assert abs(average_precision([1, 0, 1], [0.9, 0.8, 0.2]) - (5.0 / 6.0)) < 1e-9`,
      },
      {
        name: "Groups tied scores at one threshold",
        code: `# All tied at 0.5 -> single threshold gives P = 2/3, R = 1 -> AP = 2/3
assert abs(average_precision([1, 0, 1], [0.5, 0.5, 0.5]) - (2.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Returns zero when there are no positive labels",
        code: `assert average_precision([0, 0, 0], [0.9, 0.5, 0.1]) == 0.0`,
      },
      {
        name: "Does not split tied scores across arbitrary orderings",
        code: `# Same tied score 0.4 for (y=0) and (y=1) after top positive at 0.9:
# t=0.9: P=1.0, R=0.5 -> +0.5; t=0.4: TP=2, FP=1 -> P=2/3, R=1.0 -> +0.5*(2/3)=1/3 -> AP=5/6
assert abs(average_precision([0, 1, 1], [0.4, 0.4, 0.9]) - (5.0 / 6.0)) < 1e-9
assert abs(average_precision([1, 0, 1], [0.4, 0.4, 0.9]) - (5.0 / 6.0)) < 1e-9`,
      },
      {
        name: "Returns one for perfect ranking with all positives ranked highest",
        code: `assert abs(average_precision([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles worst-case ranking with all negatives ranked above positives",
        code: `# Negs at 0.9, 0.8; Pos at 0.2 -> single positive hit at rank 3 -> P=1/3, R=1 -> AP=1/3
assert abs(average_precision([0, 0, 1], [0.9, 0.8, 0.2]) - (1.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Does not interpolate precision envelopes",
        code: `# [1, 0, 0, 1] at scores [0.9, 0.8, 0.7, 0.6]:
# R=0.5 at P=1.0 -> 0.5; R=1.0 at P=2/4=0.5 -> +0.5*0.5=0.25 -> 0.75 (not 11-pt or step-max)
assert abs(average_precision([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) - 0.75) < 1e-9`,
      },
      {
        name: "Handles negative scores and all-positive labels",
        code: `assert abs(average_precision([1, 1, 1], [-1.0, -5.0, -2.0]) - 1.0) < 1e-9`,
      },
      {
        name: "Does not mutate input lists or arrays",
        code: `import numpy as np
y = np.array([1, 0, 1])
s = np.array([0.2, 0.8, 0.9])
_ = average_precision(y, s)
assert np.array_equal(y, [1, 0, 1]) and np.allclose(s, [0.2, 0.8, 0.9])`,
      },
      {
        name: "Returns a Python float",
        code: `res = average_precision([0], [0.5])
assert isinstance(res, float) and res == 0.0`,
      },
      {
        name: "Additional: AP edge case 1",
        code: `assert average_precision([1,0],[1.0,0.0])==1.0`,
      },
      {
        name: "Additional: AP edge case 2",
        code: `assert average_precision([0,0],[1.0,0.5])==0.0`,
      },
      {
        name: "Additional: AP edge case 3",
        code: `assert abs(average_precision([1,1,0],[0.5,0.5,0.5])-2.0/3.0)<1e-12`,
      },
      {
        name: "Additional: AP edge case 4",
        code: `y=[1,0]; s=[0.8,0.2]; average_precision(y,s); assert y==[1,0] and s==[0.8,0.2]`,
      },
      {
        name: "Additional: AP edge case 5",
        code: `assert isinstance(average_precision([1],[1.0]),float)`,
      },
    ],
    hints: ["Group consecutive items with equal score s before computing precision and recall.", "Accumulate (recall - prev_recall) * precision."],
  },
  {
    id: 60,
    title: "Construct an ROC Curve with Tied Scores",
    topic: "Metrics",
    difficulty: "Hard",
    time: "35 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "roc", "classification"],
    prerequisites: [19],
    learningGoal: "Build threshold-based true- and false-positive rates without splitting equal scores.",
    prompt: "An ROC curve maps `(false_positive_rate, true_positive_rate)` across descending score thresholds starting from `+inf` (`(0.0, 0.0)`), handling tied scores cleanly by absorbing all tied samples at once.\n\nImplement `roc_curve_points(y_true, scores)` returning `(fprs, tprs, thresholds)` across `[inf]` plus every distinct descending score without mutating inputs.",
    constraints: ["y_true has at least one 1 and at least one 0.", "Prepend (0.0, 0.0, inf) and step by distinct sorted-descending score blocks.", "Return (fprs, tprs, thresholds) Python float lists."],
    signature: "roc_curve_points(y_true, scores)",
    example: "Input:  y_true = [1, 0, 1, 0], scores = [0.9, 0.7, 0.7, 0.2]\nOutput: ([0.0, 0.0, 0.5, 1.0], [0.0, 0.5, 1.0, 1.0], [inf, 0.9, 0.7, 0.2])",
    runSnippet: "roc_curve_points([1, 0, 1, 0], [0.9, 0.7, 0.7, 0.2])",
    starterCode: `def roc_curve_points(y_true, scores):
    raise NotImplementedError
`,
    referenceSolution: `def roc_curve_points(y_true, scores):
    total_pos = sum(1 for y in y_true if y == 1)
    total_neg = len(y_true) - total_pos
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0], reverse=True)
    fprs = [0.0]
    tprs = [0.0]
    thresholds = [float("inf")]
    tp = fp = 0
    i = 0
    n = len(pairs)
    while i < n:
        t = float(pairs[i][0])
        while i < n and pairs[i][0] == t:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fprs.append(fp / total_neg)
        tprs.append(tp / total_pos)
        thresholds.append(t)
    return fprs, tprs, thresholds
`,
    explanation: "Sort (score, y_true) descending, start with (0, 0, inf), and process each distinct threshold block atomically so ties produce exact diagonal segments.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Emitting duplicate thresholds or intermediate points inside tied score blocks.", "Omitting the initial (0.0, 0.0, inf) point."],
    tests: [
      {
        name: "Starts at infinity and steps through distinct descending thresholds",
        code: `import math
import numpy as np
fpr, tpr, thr = roc_curve_points([0, 1], [0.2, 0.8])
assert math.isinf(thr[0]) and thr[0] > 0
assert np.allclose(fpr, [0.0, 0.0, 1.0])
assert np.allclose(tpr, [0.0, 1.0, 1.0])
assert np.allclose(thr[1:], [0.8, 0.2])`,
      },
      {
        name: "Aggregates tied scores into a single point",
        code: `import math
import numpy as np
fpr, tpr, thr = roc_curve_points([0, 1, 1], [0.5, 0.5, 0.9])
assert len(fpr) == len(tpr) == len(thr) == 3
assert math.isinf(thr[0]) and thr[0] > 0
assert np.allclose(fpr, [0.0, 0.0, 1.0])
assert np.allclose(tpr, [0.0, 0.5, 1.0])
assert np.allclose(thr[1:], [0.9, 0.5])`,
      },
      {
        name: "Handles unsorted input scores",
        code: `import numpy as np
fpr, tpr, thr = roc_curve_points([1, 0, 1], [0.2, 0.6, 0.9])
assert np.allclose(fpr, [0.0, 0.0, 1.0, 1.0])
assert np.allclose(tpr, [0.0, 0.5, 0.5, 1.0])
assert np.allclose(thr[1:], [0.9, 0.6, 0.2])`,
      },
      {
        name: "Produces single jump to (1, 1) when all scores are identical",
        code: `import math
import numpy as np
fpr, tpr, thr = roc_curve_points([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3])
assert len(thr) == 2 and math.isinf(thr[0])
assert np.allclose(fpr, [0.0, 1.0]) and np.allclose(tpr, [0.0, 1.0])
assert abs(thr[1] - 0.3) < 1e-12`,
      },
      {
        name: "Traces diagonal staircase for mixed ties",
        code: `import numpy as np
# Scores: 0.9(pos), 0.5(pos, neg), 0.1(neg)
fpr, tpr, thr = roc_curve_points([1, 1, 0, 0], [0.9, 0.5, 0.5, 0.1])
assert np.allclose(fpr, [0.0, 0.0, 0.5, 1.0])
assert np.allclose(tpr, [0.0, 0.5, 1.0, 1.0])
assert np.allclose(thr[1:], [0.9, 0.5, 0.1])`,
      },
      {
        name: "Handles negative scores and zero threshold",
        code: `import numpy as np
fpr, tpr, thr = roc_curve_points([0, 1], [-2.0, 0.0])
assert np.allclose(fpr, [0.0, 0.0, 1.0])
assert np.allclose(tpr, [0.0, 1.0, 1.0])
assert np.allclose(thr[1:], [0.0, -2.0])`,
      },
      {
        name: "Handles inverted worst-case ranking",
        code: `import numpy as np
fpr, tpr, thr = roc_curve_points([0, 0, 1], [0.9, 0.7, 0.1])
assert np.allclose(fpr, [0.0, 0.5, 1.0, 1.0])
assert np.allclose(tpr, [0.0, 0.0, 0.0, 1.0])`,
      },
      {
        name: "Ensures FPR and TPR are non-decreasing and end at (1, 1)",
        code: `import numpy as np
rng = np.random.default_rng(60)
y = rng.integers(0, 2, size=200)
y[0], y[1] = 0, 1
s = np.round(rng.normal(size=200), 1)
fpr, tpr, thr = roc_curve_points(y, s)
assert np.all(np.diff(fpr) >= -1e-12) and np.all(np.diff(tpr) >= -1e-12)
assert np.all(np.diff(thr[1:]) < 0)
assert abs(fpr[-1] - 1.0) < 1e-12 and abs(tpr[-1] - 1.0) < 1e-12`,
      },
      {
        name: "Does not mutate y_true or scores",
        code: `y = [0, 1, 0]
s = [0.2, 0.9, 0.5]
_ = roc_curve_points(y, s)
assert y == [0, 1, 0] and s == [0.2, 0.9, 0.5]`,
      },
      {
        name: "Handles NumPy array inputs cleanly",
        code: `import numpy as np
fpr, tpr, thr = roc_curve_points(np.array([0, 1]), np.array([0.1, 0.9]))
assert np.allclose(fpr, [0.0, 0.0, 1.0]) and np.allclose(tpr, [0.0, 1.0, 1.0])`,
      },
      {
        name: "Additional: ROC points edge case 1",
        code: `import math
f,t,h=roc_curve_points([1,0],[0.8,0.2]); assert math.isinf(h[0]) and f[-1]==1.0 and t[-1]==1.0`,
      },
      {
        name: "Additional: ROC points edge case 2",
        code: `import numpy as np
f,t,h=roc_curve_points([1,0],[0.5,0.5]); assert np.allclose(h[1],[0.5])`,
      },
      {
        name: "Additional: ROC points edge case 3",
        code: `f,t,h=roc_curve_points([0,1],[0.1,0.9]); assert f[0]==0.0 and t[0]==0.0`,
      },
      {
        name: "Additional: ROC points edge case 4",
        code: `y=[0,1]; s=[0.2,0.8]; roc_curve_points(y,s); assert y==[0,1] and s==[0.2,0.8]`,
      },
      {
        name: "Additional: ROC points edge case 5",
        code: `assert isinstance(roc_curve_points([0,1],[0.1,0.9])[0],list)`,
      },
    ],
    hints: ["Initialize fprs = [0.0], tprs = [0.0], thresholds = [float(\"inf\")].", "Consume all pairs sharing the current score t before appending (fp / total_neg, tp / total_pos, t)."],
  },
  {
    id: 69,
    title: "Bayes' Theorem Posterior Update",
    topic: "Statistics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "bayes", "probability"],
    prerequisites: [],
    learningGoal: "Apply Bayes' rule to compute posterior probability from prior and likelihoods.",
    prompt: "Bayes' theorem updates a prior belief `P(H)` after observing evidence `E` using true-positive rate `P(E | H)` and false-positive rate `P(E | not H)`—crucial when base rates are low.\n\nImplement `bayes_posterior(prior, likelihood_pos, likelihood_neg)` computing `P(H | E)` cleanly and returning `0.0` if total marginal evidence probability `P(E)` is zero.",
    constraints: ["prior, likelihood_pos, likelihood_neg are in [0, 1].", "Return 0.0 if denominator is 0.0."],
    signature: "bayes_posterior(prior, likelihood_pos, likelihood_neg)",
    example: "Input:  prior = 0.01, likelihood_pos = 0.99, likelihood_neg = 0.05\nOutput: 0.16666666666666666",
    runSnippet: "bayes_posterior(0.01, 0.99, 0.05)",
    starterCode: `def bayes_posterior(prior, likelihood_pos, likelihood_neg):
    raise NotImplementedError
`,
    referenceSolution: `def bayes_posterior(prior, likelihood_pos, likelihood_neg):
    num = prior * likelihood_pos
    den = num + (1.0 - prior) * likelihood_neg
    if den == 0.0:
        return 0.0
    return float(num / den)
`,
    explanation: "Multiply prior by P(E|H) and divide by total marginal evidence P(E|H)*P(H) + P(E|not H)*(1 - P(H)), guarding 0 denominator.",
    complexity: "Time O(1), Space O(1)",
    commonMistakes: ["Forgetting to normalize by P(E).", "Using prior instead of (1 - prior) for likelihood_neg."],
    tests: [
      {
        name: "Computes classic rare-disease base-rate posterior",
        code: `expected = (0.01 * 0.99) / (0.01 * 0.99 + 0.99 * 0.05)
assert abs(bayes_posterior(0.01, 0.99, 0.05) - expected) < 1e-9`,
      },
      {
        name: "Returns zero when evidence probability is zero",
        code: `assert bayes_posterior(0.5, 0.0, 0.0) == 0.0`,
      },
      {
        name: "Leaves prior unchanged when likelihoods are equal",
        code: `assert abs(bayes_posterior(0.3, 0.4, 0.4) - 0.3) < 1e-12`,
      },
      {
        name: "Returns zero when prior is zero and evidence is possible",
        code: `assert bayes_posterior(0.0, 1.0, 0.5) == 0.0`,
      },
      {
        name: "Returns one when prior is one and positive likelihood is nonzero",
        code: `assert abs(bayes_posterior(1.0, 0.2, 0.9) - 1.0) < 1e-12`,
      },
      {
        name: "Returns one when negative likelihood is zero and numerator is nonzero",
        code: `assert abs(bayes_posterior(0.1, 0.8, 0.0) - 1.0) < 1e-12`,
      },
      {
        name: "Returns zero when positive likelihood is zero and negative is positive",
        code: `assert bayes_posterior(0.8, 0.0, 0.2) == 0.0`,
      },
      {
        name: "Matches 0.5 prior ratio cleanly",
        code: `assert abs(bayes_posterior(0.5, 0.6, 0.2) - 0.75) < 1e-12`,
      },
      {
        name: "Returns a Python float within zero and one",
        code: `res = bayes_posterior(0.25, 0.8, 0.4)
assert isinstance(res, float) and 0.0 <= res <= 1.0`,
      },
      {
        name: "Supports sequential Bayesian updating",
        code: `p1 = bayes_posterior(0.5, 0.8, 0.2)
p2 = bayes_posterior(p1, 0.8, 0.2)
assert abs(p2 - (16.0 / 17.0)) < 1e-12`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 1",
        code: `assert bayes_posterior(0.5,0.5,0.5)==0.5`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 2",
        code: `assert bayes_posterior(1.0,0.7,0.2)==1.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 3",
        code: `assert bayes_posterior(0.0,0.7,0.2)==0.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 4",
        code: `assert bayes_posterior(0.25,0.0,0.0)==0.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 5",
        code: `assert bayes_posterior(0.5,1.0,0.0)==1.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 6",
        code: `assert bayes_posterior(0.5,0.0,1.0)==0.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 7",
        code: `assert abs(bayes_posterior(0.1,0.9,0.1)-0.5)<1e-12`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 8",
        code: `assert isinstance(bayes_posterior(0.2,0.8,0.3),float)`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 9",
        code: `assert 0.0<=bayes_posterior(0.01,0.99,0.05)<=1.0`,
      },
      {
        name: "Additional: Bayes posterior behavior edge 10",
        code: `assert abs(bayes_posterior(0.5,0.4,0.4)-0.5)<1e-12`,
      },
    ],
    hints: ["num = prior * likelihood_pos; den = num + (1.0 - prior) * likelihood_neg."],
  },
  {
    id: 71,
    title: "Cohen's Kappa Agreement Score",
    topic: "Metrics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "agreement", "classification"],
    prerequisites: [14],
    learningGoal: "Measure inter-rater agreement adjusted for chance agreement.",
    prompt: "Cohen's Kappa measures agreement between two labelers above what would occur purely by random chance given their class distributions: `(p_o - p_e) / (1 - p_e)`.\n\nImplement `cohens_kappa(y_true, y_pred, labels)` returning `0.0` whenever chance agreement `p_e == 1.0`, without mutating inputs.",
    constraints: ["y_true and y_pred are nonempty with equal length; labels contains all values.", "Return 0.0 when expected agreement pe == 1.0. Do not mutate inputs."],
    signature: "cohens_kappa(y_true, y_pred, labels)",
    example: "Input:  y_true = ['a', 'b', 'a'], y_pred = ['a', 'a', 'a'], labels = ['a', 'b']\nOutput: 0.0",
    runSnippet: "cohens_kappa([\"a\", \"b\", \"a\"], [\"a\", \"a\", \"a\"], [\"a\", \"b\"])",
    starterCode: `def cohens_kappa(y_true, y_pred, labels):
    raise NotImplementedError
`,
    referenceSolution: `def cohens_kappa(y_true, y_pred, labels):
    n = len(y_true)
    true_counts = {l: 0 for l in labels}
    pred_counts = {l: 0 for l in labels}
    agree = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            agree += 1
        true_counts[yt] += 1
        pred_counts[yp] += 1
    po = agree / n
    pe = sum((true_counts[l] / n) * (pred_counts[l] / n) for l in labels)
    if pe == 1.0:
        return 0.0
    return float((po - pe) / (1.0 - pe))
`,
    explanation: "Compute observed agreement po = mean(y_true == y_pred) and chance agreement pe = sum_c p_true(c) * p_pred(c), then return (po - pe) / (1 - pe).",
    complexity: "Time O(n + |labels|), Space O(|labels|)",
    commonMistakes: ["Zero-division when pe == 1.0 (e.g., both predictions and truth use only 1 class)."],
    tests: [
      {
        name: "Returns one for perfect agreement across multiple classes",
        code: `assert abs(cohens_kappa([0, 1, 0, 1], [0, 1, 0, 1], [0, 1]) - 1.0) < 1e-12`,
      },
      {
        name: "Returns zero when chance agreement equals one",
        code: `assert cohens_kappa(["a", "a"], ["a", "a"], ["a", "b"]) == 0.0`,
      },
      {
        name: "Returns zero when observed agreement equals expected chance agreement",
        code: `assert abs(cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0], [0, 1])) < 1e-12`,
      },
      {
        name: "Computes exact kappa for asymmetric three-class ratings",
        code: `# po = 4/5 = 0.8; true: a=2/5, b=2/5, c=1/5; pred: a=3/5, b=1/5, c=1/5
# pe = 6/25 + 2/25 + 1/25 = 9/25 = 0.36; kappa = (0.8 - 0.36) / 0.64 = 0.6875
y_t = ["a", "a", "b", "b", "c"]
y_p = ["a", "a", "a", "b", "c"]
assert abs(cohens_kappa(y_t, y_p, ["a", "b", "c"]) - 0.6875) < 1e-12`,
      },
      {
        name: "Produces negative kappa for worse-than-chance disagreement",
        code: `assert abs(cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0], [0, 1]) - (-1.0)) < 1e-12`,
      },
      {
        name: "Ignores unused classes in labels without altering p_o or p_e",
        code: `assert abs(cohens_kappa([0, 1, 1], [0, 0, 1], [0, 1]) - cohens_kappa([0, 1, 1], [0, 0, 1], [0, 1, 99])) < 1e-12`,
      },
      {
        name: "Is symmetric when swapping y_true and y_pred",
        code: `yt = ["x", "y", "z", "x", "y"]
yp = ["x", "x", "z", "y", "y"]
assert abs(cohens_kappa(yt, yp, ["x", "y", "z"]) - cohens_kappa(yp, yt, ["x", "y", "z"])) < 1e-12`,
      },
      {
        name: "Handles single-item disagreement cleanly",
        code: `# po=0, pe=0 -> kappa=0.0
assert abs(cohens_kappa(["a"], ["b"], ["a", "b"])) < 1e-12`,
      },
      {
        name: "Does not mutate input lists",
        code: `yt = ["a", "b"]
yp = ["a", "a"]
lbls = ["a", "b"]
_ = cohens_kappa(yt, yp, lbls)
assert yt == ["a", "b"] and yp == ["a", "a"] and lbls == ["a", "b"]`,
      },
      {
        name: "Returns Python float",
        code: `res = cohens_kappa([0, 1], [0, 1], [0, 1])
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Additional: Kappa behavior edge 1",
        code: `assert cohens_kappa([0,1],[0,1],[0,1])==1.0`,
      },
      {
        name: "Additional: Kappa behavior edge 2",
        code: `assert cohens_kappa([0,0],[1,1],[0,1]) == 0.0`
      },
      {
        name: "Additional: Kappa behavior edge 3",
        code: `assert cohens_kappa([0,0],[0,0],[0,1])==0.0`,
      },
      {
        name: "Additional: Kappa behavior edge 4",
        code: `assert cohens_kappa(["a","b"],["b","a"],["a","b"])==-1.0`,
      },
      {
        name: "Additional: Kappa behavior edge 5",
        code: `assert cohens_kappa([0,1,1],[0,0,1],[0,1])>=0.0`,
      },
      {
        name: "Additional: Kappa behavior edge 6",
        code: `l=["a","b"]; y=["a","b"]; p=["a","b"]; cohens_kappa(y,p,l); assert y==["a","b"]`,
      },
      {
        name: "Additional: Kappa behavior edge 7",
        code: `assert isinstance(cohens_kappa([0],[0],[0,1]),float)`,
      },
      {
        name: "Additional: Kappa behavior edge 8",
        code: `assert cohens_kappa([0,1,0,1],[0,1,1,0],[0,1])>=-1.0`,
      },
      {
        name: "Additional: Kappa behavior edge 9",
        code: `assert cohens_kappa([1],[0],[0,1])==0.0`,
      },
      {
        name: "Additional: Kappa behavior edge 10",
        code: `assert abs(cohens_kappa([0,1],[1,0],[0,1])-(-1.0))<1e-12`,
      },
    ],
    hints: ["Count marginals for true and predicted labels separately.", "pe = sum((true_counts[l] / n) * (pred_counts[l] / n) for l in labels)."],
  },
  {
    id: 73,
    title: "Welch's Two-Sample t-Statistic",
    topic: "Statistics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "hypothesis-testing", "t-test"],
    prerequisites: [40],
    learningGoal: "Compare two independent sample means without assuming equal variances.",
    prompt: "Welch's t-statistic compares whether two independent samples differ significantly in mean without assuming equal variances or equal sample sizes.\n\nImplement `welch_t_stat(a, b)` for samples of size `>= 2` using unpooled sample variances (`ddof=1`), returning `0.0` if standard error is zero without mutating inputs.",
    constraints: ["a and b each have length >= 2 with finite numbers.", "Use sample variances (ddof=1). Return 0.0 if combined SE is 0.0. Do not mutate inputs."],
    signature: "welch_t_stat(a, b)",
    example: "Input:  a = [10.0, 12.0, 14.0], b = [7.0, 8.0, 9.0]\nOutput: 3.0983866769659336",
    runSnippet: "welch_t_stat([10.0, 12.0, 14.0], [7.0, 8.0, 9.0])",
    starterCode: `import numpy as np
import math

def welch_t_stat(a, b):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np
import math

def welch_t_stat(a, b):
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    va = float(np.var(a_arr, ddof=1))
    vb = float(np.var(b_arr, ddof=1))
    se = math.sqrt(va / len(a_arr) + vb / len(b_arr))
    if se == 0.0:
        return 0.0
    return float((np.mean(a_arr) - np.mean(b_arr)) / se)
`,
    explanation: "Compute sample variances va, vb with ddof=1, unequal-variance standard error sqrt(va/n_a + vb/n_b), and return (mean_a - mean_b) / se.",
    complexity: "Time O(n_a + n_b), Space O(n_a + n_b)",
    commonMistakes: ["Using pooled Student t-test variance instead of Welch unpooled variance.", "Using ddof=0 instead of ddof=1."],
    tests: [
      {
        name: "Computes Welch t-statistic for equal-size samples",
        code: `import math
assert abs(welch_t_stat([2.0, 4.0], [0.0, 2.0]) - math.sqrt(2.0)) < 1e-9`,
      },
      {
        name: "Returns zero when both samples have zero variance",
        code: `assert welch_t_stat([3.0, 3.0], [1.0, 1.0]) == 0.0`,
      },
      {
        name: "Flips sign when swapping sample order",
        code: `a = [1.0, 2.0, 4.0]
b = [5.0, 7.0, 8.0, 10.0]
assert abs(welch_t_stat(a, b) + welch_t_stat(b, a)) < 1e-12`,
      },
      {
        name: "Uses unpooled Welch variance rather than pooled Student variance",
        code: `import math
# a=[0, 2] (n=2, var=2), b=[0, 0, 0, 0, 2, 2, 2, 2] (n=8, var=8/7)
# mean_a=1, mean_b=1 -> shift b by -1: b=[-1,-1,-1,-1,1,1,1,1] (mean=0, var=8/7)
# Welch SE^2 = 2/2 + (8/7)/8 = 1 + 1/7 = 8/7 -> t = 1 / sqrt(8/7) = sqrt(7/8)
# Pooled Student SE^2 gives a different denominator!
b = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
assert abs(welch_t_stat([0.0, 2.0], b) - math.sqrt(7.0 / 8.0)) < 1e-9`,
      },
      {
        name: "Returns zero when sample means are equal",
        code: `assert abs(welch_t_stat([0.0, 10.0], [4.0, 5.0, 6.0])) < 1e-12`,
      },
      {
        name: "Handles one constant sample and one variable sample",
        code: `# a=[5, 5] (var=0), b=[1, 3] (var=2, n=2) -> SE = sqrt(0 + 1) = 1 -> t = (5 - 2)/1 = 3.0
assert abs(welch_t_stat([5.0, 5.0], [1.0, 3.0]) - 3.0) < 1e-9`,
      },
      {
        name: "Handles negative values",
        code: `import math
assert abs(welch_t_stat([-4.0, -2.0], [-2.0, 0.0]) - (-math.sqrt(2.0))) < 1e-9`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
a = np.array([1.0, 3.0, 5.0])
b = np.array([0.0, 2.0, 4.0])
res = welch_t_stat(a, b)
assert res > 0.0
assert np.array_equal(a, [1.0, 3.0, 5.0]) and np.array_equal(b, [0.0, 2.0, 4.0])`,
      },
      {
        name: "Returns a Python float",
        code: `res = welch_t_stat([1, 2], [3, 4])
assert isinstance(res, float)`,
      },
      {
        name: "Is invariant under equal constant shifts to both samples",
        code: `assert abs(welch_t_stat([1.0, 4.0, 7.0], [2.0, 3.0]) - welch_t_stat([101.0, 104.0, 107.0], [102.0, 103.0])) < 1e-9`,
      },
      {
        name: "Additional: Welch behavior edge 1",
        code: `assert welch_t_stat([1,1],[1,1])==0.0`,
      },
      {
        name: "Additional: Welch behavior edge 2",
        code: `assert welch_t_stat([0,2],[0,2])==0.0`,
      },
      {
        name: "Additional: Welch behavior edge 3",
        code: `assert welch_t_stat([0,2],[0,0])>0.0`,
      },
      {
        name: "Additional: Welch behavior edge 4",
        code: `assert abs(welch_t_stat([1,3],[3,1])-0.0)<1e-12`,
      },
      {
        name: "Additional: Welch behavior edge 5",
        code: `a=[1,2]; b=[3,4]; z=welch_t_stat(a,b); assert z<0.0`,
      },
      {
        name: "Additional: Welch behavior edge 6",
        code: `a=[1.0,2.0,4.0]; b=[0.5,1.5,2.5]
assert abs(welch_t_stat(a,b)+welch_t_stat(b,a)) < 1e-12`
      },
      {
        name: "Additional: Welch behavior edge 7",
        code: `assert isinstance(welch_t_stat([1,2],[2,3]),float)`,
      },
      {
        name: "Additional: Welch behavior edge 8",
        code: `assert welch_t_stat([-2,-1],[-2,-1])==0.0`,
      },
      {
        name: "Additional: Welch behavior edge 9",
        code: `a=[1.0,3.0]; b=[2.0,4.0]
_ = welch_t_stat(a,b)
assert a == [1.0,3.0] and b == [2.0,4.0]`
      },
      {
        name: "Additional: Welch behavior edge 10",
        code: `assert welch_t_stat([100,102],[100,100])>0.0`,
      },
    ],
    hints: ["se = math.sqrt(va / len(a_arr) + vb / len(b_arr))."],
  },
  {
    id: 74,
    title: "Empirical Cumulative Distribution Lookup",
    topic: "Statistics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "ecdf", "numpy"],
    prerequisites: [],
    learningGoal: "Evaluate empirical CDF `F_n(q) = (1/n) * count(x <= q)` cleanly across ties and boundaries.",
    prompt: "The empirical cumulative distribution function (`ECDF`) maps each threshold query `q` to the proportion of observed sample points satisfying `x <= q`.\n\nImplement `empirical_cdf(sample, queries)` returning matching float probabilities in `[0.0, 1.0]` (handling empty `queries` cleanly) without mutating inputs.",
    constraints: ["sample is nonempty 1D finite; queries may be empty.", "Return float array in [0.0, 1.0] counting P(X <= q) = count(x <= q) / n. Do not mutate inputs."],
    signature: "empirical_cdf(sample, queries)",
    example: "Input:  sample = [1.0, 2.0, 2.0, 5.0], queries = [0.5, 2.0, 5.0]\nOutput: array([0.0, 0.75, 1.0])",
    runSnippet: "empirical_cdf([1.0, 2.0, 2.0, 5.0], [0.5, 2.0, 5.0])",
    starterCode: `import numpy as np

def empirical_cdf(sample, queries):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def empirical_cdf(sample, queries):
    s = np.sort(np.asarray(sample, dtype=float))
    q = np.asarray(queries, dtype=float)
    counts = np.searchsorted(s, q, side="right")
    return counts / float(len(s))
`,
    explanation: "Sort the sample once and use binary search np.searchsorted(s, q, side=\"right\") / len(s) so exact ties count as <= q.",
    complexity: "Time O((n + m) log n), Space O(n + m)",
    commonMistakes: ["Using side=\"left\" instead of side=\"right\", which computes strict < q instead of <= q."],
    tests: [
      {
        name: "Counts values less than or equal to each query",
        code: `import numpy as np
res = empirical_cdf([1.0, 2.0, 2.0, 4.0], [0.0, 2.0, 5.0])
assert np.allclose(res, [0.0, 0.75, 1.0])`,
      },
      {
        name: "Handles unsorted sample and unsorted queries",
        code: `import numpy as np
res = empirical_cdf([4.0, 1.0, 3.0, 2.0], [3.0, 1.0, 4.0, 0.5])
assert np.allclose(res, [0.75, 0.25, 1.0, 0.0])`,
      },
      {
        name: "Handles empty queries returning empty float array",
        code: `import numpy as np
res = empirical_cdf([1.0, 2.0], [])
assert res.shape == (0,)`,
      },
      {
        name: "Includes all duplicate occurrences at exact boundary",
        code: `import numpy as np
assert np.allclose(empirical_cdf([5.0, 5.0, 5.0, 10.0], [5.0, 4.99]), [0.75, 0.0])`,
      },
      {
        name: "Handles single-element sample",
        code: `import numpy as np
assert np.allclose(empirical_cdf([3.0], [2.0, 3.0, 4.0]), [0.0, 1.0, 1.0])`,
      },
      {
        name: "Handles negative values",
        code: `import numpy as np
assert np.allclose(empirical_cdf([-10.0, -5.0, 0.0], [-10.0, -7.0, 0.0]), [1.0 / 3.0, 1.0 / 3.0, 1.0])`,
      },
      {
        name: "Does not mutate sample or queries",
        code: `import numpy as np
s = np.array([3.0, 1.0, 2.0])
q = np.array([2.5, 0.5])
_ = empirical_cdf(s, q)
assert np.array_equal(s, [3.0, 1.0, 2.0]) and np.array_equal(q, [2.5, 0.5])`,
      },
      {
        name: "Returns values monotonically non-decreasing for sorted queries",
        code: `import numpy as np
rng = np.random.default_rng(74)
s = rng.normal(size=500)
q = np.linspace(-4.0, 4.0, 100)
res = empirical_cdf(s, q)
assert np.all(np.diff(res) >= 0.0) and (res >= 0.0).all() and (res <= 1.0).all()`,
      },
      {
        name: "Matches direct count comparison on large sample",
        code: `import numpy as np
rng = np.random.default_rng(740)
s = rng.integers(0, 50, size=2000)
q = np.array([0, 25, 49, 50])
expected = np.array([np.mean(s <= v) for v in q])
assert np.allclose(empirical_cdf(s, q), expected)`,
      },
      {
        name: "Returns floating-point output for integer inputs",
        code: `import numpy as np
res = empirical_cdf([1, 2], [1])
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [0.5])`,
      },
      {
        name: "Additional: ECDF behavior edge 1",
        code: `import numpy as np
assert np.array_equal(empirical_cdf([1,2],[1,2]),[0.5,1.0])`,
      },
      {
        name: "Additional: ECDF behavior edge 2",
        code: `import numpy as np
assert np.array_equal(empirical_cdf([1,1,2],[1]),[2.0/3.0])`,
      },
      {
        name: "Additional: ECDF behavior edge 3",
        code: `import numpy as np
assert empirical_cdf([1,2],[]).size==0`,
      },
      {
        name: "Additional: ECDF behavior edge 4",
        code: `import numpy as np
s=[3,1,2]; q=[0,4]; empirical_cdf(s,q); assert s==[3,1,2]`,
      },
      {
        name: "Additional: ECDF behavior edge 5",
        code: `import numpy as np
assert np.issubdtype(empirical_cdf([1,2],[1]).dtype,np.floating)`,
      },
      {
        name: "Additional: ECDF behavior edge 6",
        code: `import numpy as np
assert np.all(empirical_cdf([-2,-1],[ -3,-2,0])==[0.0,0.5,1.0])`,
      },
      {
        name: "Additional: ECDF behavior edge 7",
        code: `import numpy as np
assert np.all(np.diff(empirical_cdf([0,1,2],[-1,0,1,2,3])) >= 0)`
      },
      {
        name: "Additional: ECDF behavior edge 8",
        code: `assert empirical_cdf([5],[5])[0]==1.0`,
      },
      {
        name: "Additional: ECDF behavior edge 9",
        code: `assert empirical_cdf([5],[4])[0]==0.0`,
      },
      {
        name: "Additional: ECDF behavior edge 10",
        code: `assert empirical_cdf([1,2,3],[2])[0]==2.0/3.0`,
      },
    ],
    hints: ["Sort sample ascending, then call np.searchsorted(s, q, side=\"right\") / float(len(s))."],
  },
  {
    id: 75,
    title: "R-Squared and Adjusted R-Squared",
    topic: "Metrics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["metrics", "regression", "r2"],
    prerequisites: [],
    learningGoal: "Relate explained variance to degrees-of-freedom adjustment for model complexity.",
    prompt: "R-squared (`R^2`) measures the fraction of target variance explained by regression predictions, while Adjusted `R^2` corrects for degrees of freedom consumed by `n_features` predictors.\n\nImplement `r2_and_adjusted_r2(y_true, y_pred, n_features)` handling zero target variance (`1.0` if predictions are exact else `0.0`) and returning `0.0` for Adjusted `R^2` when `n - n_features - 1 <= 0`, without mutating inputs.",
    constraints: ["y_true and y_pred have equal length >= 1; n_features >= 0.", "Handle constant y_true (ss_tot == 0) and small n <= n_features + 1 without division by zero.", "Return (r2, adjusted_r2) floats. Do not mutate inputs."],
    signature: "r2_and_adjusted_r2(y_true, y_pred, n_features)",
    example: "Input:  y_true = [1.0, 2.0, 3.0, 4.0], y_pred = [1.0, 2.0, 3.0, 4.0], n_features = 1\nOutput: (1.0, 1.0)",
    runSnippet: "r2_and_adjusted_r2([1.0, 2.0, 3.0], [1.1, 1.9, 3.0], 1)",
    starterCode: `import numpy as np

def r2_and_adjusted_r2(y_true, y_pred, n_features):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def r2_and_adjusted_r2(y_true, y_pred, n_features):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    n = len(yt)
    denom = n - n_features - 1
    if denom <= 0:
        adj_r2 = 0.0
    else:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / denom
    return float(r2), float(adj_r2)
`,
    explanation: "Compute SS_res = sum((y - y_hat)^2) and SS_tot = sum((y - mean(y))^2), handle SS_tot == 0 cleanly, and compute Adjusted R^2 when n - n_features - 1 > 0 (0.0 otherwise).",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Dividing by zero when y_true is constant or n <= n_features + 1."],
    tests: [
      {
        name: "Returns one and one for perfect predictions",
        code: `assert r2_and_adjusted_r2([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], 1) == (1.0, 1.0)`,
      },
      {
        name: "Applies degrees-of-freedom penalty in adjusted R-squared",
        code: `# y=[0, 2, 4, 6] (mean=3, SS_tot=20), pred=[1, 2, 4, 5] (SS_res=2) -> R2=0.9
# adj_R2 = 1 - 0.1 * (3 / 2) = 0.85
r2, adj = r2_and_adjusted_r2([0.0, 2.0, 4.0, 6.0], [1.0, 2.0, 4.0, 5.0], 1)
assert abs(r2 - 0.9) < 1e-9 and abs(adj - 0.85) < 1e-9`,
      },
      {
        name: "Handles zero target variance and zero residual degrees of freedom",
        code: `assert r2_and_adjusted_r2([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], 1) == (1.0, 1.0)
assert r2_and_adjusted_r2([5.0, 5.0, 5.0], [4.0, 5.0, 6.0], 1) == (0.0, -1.0)
r2, adj = r2_and_adjusted_r2([1.0, 2.0], [1.0, 3.0], 1)
assert adj == 0.0`,
      },
      {
        name: "Allows negative R-squared for worse-than-mean predictions",
        code: `# y=[0, 2] (mean=1, SS_tot=2), pred=[4, -2] (SS_res=32) -> R2 = 1 - 16 = -15.0
r2, adj = r2_and_adjusted_r2([0.0, 2.0, 0.0, 2.0], [4.0, -2.0, 4.0, -2.0], 1)
assert r2 < 0.0 and adj < r2`,
      },
      {
        name: "Returns zero R-squared when predictions equal target mean",
        code: `r2, adj = r2_and_adjusted_r2([1.0, 2.0, 3.0, 6.0], [3.0, 3.0, 3.0, 3.0], 1)
assert abs(r2) < 1e-12 and abs(adj - (-0.5)) < 1e-9`,
      },
      {
        name: "Matches R-squared when n_features equals zero",
        code: `r2, adj = r2_and_adjusted_r2([1.0, 2.0, 5.0], [1.5, 2.0, 4.5], 0)
assert abs(r2 - adj) < 1e-12`,
      },
      {
        name: "Penalizes adjusted R-squared more as n_features grows",
        code: `yt = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
yp = [1.2, 1.9, 3.1, 3.8, 5.2, 5.9]
_, adj1 = r2_and_adjusted_r2(yt, yp, 1)
_, adj3 = r2_and_adjusted_r2(yt, yp, 3)
assert adj3 < adj1`,
      },
      {
        name: "Handles n - n_features - 1 negative without crashing",
        code: `r2, adj = r2_and_adjusted_r2([1.0, 2.0, 3.0], [1.0, 2.0, 2.0], 5)
assert r2 > 0.0 and adj == 0.0`,
      },
      {
        name: "Does not mutate input arrays or lists",
        code: `import numpy as np
yt = np.array([1.0, 2.0, 3.0])
yp = np.array([1.0, 2.5, 2.5])
_ = r2_and_adjusted_r2(yt, yp, 1)
assert np.array_equal(yt, [1.0, 2.0, 3.0]) and np.array_equal(yp, [1.0, 2.5, 2.5])`,
      },
      {
        name: "Returns a tuple of two Python floats",
        code: `res = r2_and_adjusted_r2([1, 2, 3], [1, 2, 3], 1)
assert isinstance(res, tuple) and isinstance(res[0], float) and isinstance(res[1], float)`,
      },
      {
        name: "Additional: R-squared behavior edge 1",
        code: `assert r2_and_adjusted_r2([1,2,3],[1,2,3],1)==(1.0,1.0)`,
      },
      {
        name: "Additional: R-squared behavior edge 2",
        code: `r,a=r2_and_adjusted_r2([1,1,1],[1,1,1],1); assert r==1.0`,
      },
      {
        name: "Additional: R-squared behavior edge 3",
        code: `r,a=r2_and_adjusted_r2([1,1,1],[0,1,2],1); assert r==0.0`,
      },
      {
        name: "Additional: R-squared behavior edge 4",
        code: `r,a=r2_and_adjusted_r2([1,2],[1,3],1); assert r<1.0 and a==0.0`,
      },
      {
        name: "Additional: R-squared behavior edge 5",
        code: `r,a=r2_and_adjusted_r2([0,2,4],[1,2,5],1); assert isinstance(r,float)`,
      },
      {
        name: "Additional: R-squared behavior edge 6",
        code: `y=[1,2,3]; p=[1,2,3]; r2_and_adjusted_r2(y,p,1); assert y==[1,2,3] and p==[1,2,3]`,
      },
      {
        name: "Additional: R-squared behavior edge 7",
        code: `r,a=r2_and_adjusted_r2([1,2,3,4],[4,3,2,1],1); assert r<0.0`,
      },
      {
        name: "Additional: R-squared behavior edge 8",
        code: `assert r2_and_adjusted_r2([5,5],[5,5],0)[1] == 1.0`
      },
      {
        name: "Additional: R-squared behavior edge 9",
        code: `assert isinstance(r2_and_adjusted_r2([1,2],[1,2],1)[1],float)`,
      },
      {
        name: "Additional: R-squared behavior edge 10",
        code: `assert r2_and_adjusted_r2([1,2,3],[1,2,3],5)[1]==0.0`,
      },
    ],
    hints: ["When ss_tot == 0.0: r2 = 1.0 if ss_res == 0.0 else 0.0.", "When n - n_features - 1 <= 0: return 0.0 for adjusted R^2."],
  },
  {
    id: 77,
    title: "One-Pass Mean and Variance (Welford)",
    topic: "Statistics",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "streaming", "numerical-stability"],
    prerequisites: [],
    learningGoal: "Compute mean and population variance without catastrophic floating-point cancellation.",
    prompt: "Computing variance naively via `mean(x^2) - mean(x)^2` loses precision when data shares a large offset (`1e9 + x`), whereas single-pass centered updates preserve accuracy in constant memory.\n\nImplement `running_mean_variance(values)` returning `(mean, population_variance)` (`ddof=0`) over any numeric sequence or generator, returning `(0.0, 0.0)` when empty.",
    constraints: ["values is a 1D iterable/sequence of finite numbers (may be empty).", "Use Welford single-pass algorithm to return (mean, population_variance).", "Return (0.0, 0.0) if empty. Do not mutate inputs."],
    signature: "running_mean_variance(values)",
    example: "Input:  values = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]\nOutput: (1000000002.0, 0.6666666666666666)",
    runSnippet: "running_mean_variance([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])",
    starterCode: `def running_mean_variance(values):
    raise NotImplementedError
`,
    referenceSolution: `def running_mean_variance(values):
    n = 0
    mean = 0.0
    m2 = 0.0
    for x in values:
        x = float(x)
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        m2 += delta * delta2
    if n == 0:
        return 0.0, 0.0
    return float(mean), float(m2 / n)
`,
    explanation: "Maintain running count n, mean, and centered sum-of-squares m2 incrementally via Welford update so large offsets never suffer catastrophic cancellation.",
    complexity: "Time O(n), Space O(1)",
    commonMistakes: ["Using E[X^2] - E[X]^2, which suffers catastrophic cancellation for large offsets like 1e9 + x.", "Dividing by n - 1 instead of n (population variance)."],
    tests: [
      {
        name: "Avoids catastrophic cancellation on large-offset sequences",
        code: `m, v = running_mean_variance([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
assert abs(m - 1000000002.0) < 1e-6
assert abs(v - (2.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Returns zeros for empty and constant inputs",
        code: `assert running_mean_variance([]) == (0.0, 0.0)
assert running_mean_variance([5.0, 5.0, 5.0]) == (5.0, 0.0)`,
      },
      {
        name: "Computes population variance for single and multiple elements",
        code: `assert running_mean_variance([7.0]) == (7.0, 0.0)
m, v = running_mean_variance([2.0, 4.0])
assert abs(m - 3.0) < 1e-12 and abs(v - 1.0) < 1e-12`,
      },
      {
        name: "Works on a single-pass generator expression",
        code: `gen = (x * 2.0 for x in range(1, 5))
m, v = running_mean_variance(gen)
assert abs(m - 5.0) < 1e-12 and abs(v - 5.0) < 1e-12`,
      },
      {
        name: "Handles negative and mixed-sign observations",
        code: `m, v = running_mean_variance([-3.0, 0.0, 3.0])
assert abs(m) < 1e-12 and abs(v - 6.0) < 1e-12`,
      },
      {
        name: "Maintains accuracy on extreme constant shift 1e12",
        code: `m, v = running_mean_variance([1e12 + 0.0, 1e12 + 2.0, 1e12 + 4.0])
assert abs(m - (1e12 + 2.0)) < 1e-4 and abs(v - (8.0 / 3.0)) < 1e-6`,
      },
      {
        name: "Matches NumPy ddof=0 variance on random floats",
        code: `import numpy as np
rng = np.random.default_rng(77)
vals = rng.normal(-10.0, 3.5, size=500).tolist()
m, v = running_mean_variance(vals)
assert abs(m - float(np.mean(vals))) < 1e-9
assert abs(v - float(np.var(vals, ddof=0))) < 1e-9`,
      },
      {
        name: "Produces non-negative variance always",
        code: `_, v = running_mean_variance([1e8 + 0.1, 1e8 + 0.1, 1e8 + 0.1])
assert v >= 0.0`,
      },
      {
        name: "Does not mutate the input list",
        code: `vals = [3.0, 1.0, 2.0]
_ = running_mean_variance(vals)
assert vals == [3.0, 1.0, 2.0]`,
      },
      {
        name: "Returns a tuple of two Python floats",
        code: `res = running_mean_variance([1, 2, 3])
assert isinstance(res, tuple) and isinstance(res[0], float) and isinstance(res[1], float)`,
      },
      {
        name: "Additional: Welford behavior edge 1",
        code: `assert running_mean_variance([])==(0.0,0.0)`,
      },
      {
        name: "Additional: Welford behavior edge 2",
        code: `assert running_mean_variance([4,4])==(4.0,0.0)`,
      },
      {
        name: "Additional: Welford behavior edge 3",
        code: `m,v=running_mean_variance([1,2,3]); assert m==2.0 and abs(v-2.0/3.0)<1e-12`,
      },
      {
        name: "Additional: Welford behavior edge 4",
        code: `m,v=running_mean_variance([1e12,1e12+1]); assert abs(v-0.25)<1e-6`,
      },
      {
        name: "Additional: Welford behavior edge 5",
        code: `m,v=running_mean_variance(x for x in [-1,0,1]); assert m==0.0 and v==2.0/3.0`,
      },
      {
        name: "Additional: Welford behavior edge 6",
        code: `x=[1,2,3]; running_mean_variance(x); assert x==[1,2,3]`,
      },
      {
        name: "Additional: Welford behavior edge 7",
        code: `assert all(isinstance(v,float) for v in running_mean_variance([1,2]))`,
      },
      {
        name: "Additional: Welford behavior edge 8",
        code: `m,v=running_mean_variance([100,100,101]); assert m>99.0 and v>=0.0`,
      },
      {
        name: "Additional: Welford behavior edge 9",
        code: `m,v=running_mean_variance([1,-1]); assert m==0.0 and v==1.0`,
      },
      {
        name: "Additional: Welford behavior edge 10",
        code: `assert running_mean_variance([7])[1]==0.0`,
      },
    ],
    hints: ["delta = x - mean; mean += delta / n; delta2 = x - mean; m2 += delta * delta2.", "Return mean, m2 / n."],
  },
  {
    id: 81,
    title: "Exponential Moving Average",
    topic: "Statistics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["statistics", "time-series", "smoothing"],
    prerequisites: [],
    learningGoal: "Smooth sequential observations recursively with a fixed decay factor.",
    prompt: "An Exponential Moving Average (EMA) smooths noisy time series or training curves by blending each new observation (`alpha`) with the previous smoothed estimate (`1 - alpha`), seeded directly at `values[0]`.\n\nImplement `exponential_moving_average(values, alpha)` (`0 < alpha <= 1`) returning an empty float array when `values` is empty without mutating `values`.",
    constraints: ["values is 1D numeric (may be empty); 0 < alpha <= 1.", "Initialize out[0] = values[0] and iterate out[t] = alpha * values[t] + (1 - alpha) * out[t-1].", "Do not mutate values."],
    signature: "exponential_moving_average(values, alpha)",
    example: "Input:  values = [10.0, 12.0, 16.0], alpha = 0.5\nOutput: array([10.0, 11.0, 13.5])",
    runSnippet: "exponential_moving_average([10.0, 12.0, 16.0], 0.5)",
    starterCode: `import numpy as np

def exponential_moving_average(values, alpha):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def exponential_moving_average(values, alpha):
    if len(values) == 0:
        return np.empty(0, dtype=float)
    out = np.empty(len(values), dtype=float)
    out[0] = float(values[0])
    for i in range(1, len(values)):
        out[i] = alpha * float(values[i]) + (1.0 - alpha) * out[i - 1]
    return out
`,
    explanation: "Initialize the first output value to values[0] and iteratively blend each subsequent observation with weight alpha and prior smoothed value with weight 1 - alpha.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Initializing EMA at 0.0 instead of values[0], biasing early points toward zero.", "Crashing on empty input."],
    tests: [
      {
        name: "Matches recursive smoothing on three-element example",
        code: `import numpy as np
res = exponential_moving_average([10.0, 20.0, 30.0], 0.5)
assert np.allclose(res, [10.0, 15.0, 22.5])`,
      },
      {
        name: "Returns empty array for empty input",
        code: `import numpy as np
res = exponential_moving_average([], 0.3)
assert res.shape == (0,)`,
      },
      {
        name: "Does not mutate the input list or array",
        code: `import numpy as np
v = np.array([1.0, 4.0, 2.0])
_ = exponential_moving_average(v, 0.5)
assert np.array_equal(v, [1.0, 4.0, 2.0])`,
      },
      {
        name: "Returns exact copy when alpha equals one",
        code: `import numpy as np
assert np.allclose(exponential_moving_average([3.0, -1.0, 7.0], 1.0), [3.0, -1.0, 7.0])`,
      },
      {
        name: "Preserves constant series across any valid alpha",
        code: `import numpy as np
assert np.allclose(exponential_moving_average([4.0, 4.0, 4.0, 4.0], 0.1), [4.0, 4.0, 4.0, 4.0])`,
      },
      {
        name: "Distinguishes alpha from one minus alpha",
        code: `import numpy as np
res = exponential_moving_average([0.0, 10.0], 0.2)
assert np.allclose(res, [0.0, 2.0])`,
      },
      {
        name: "Handles single-element input",
        code: `import numpy as np
assert np.allclose(exponential_moving_average([9.5], 0.25), [9.5])`,
      },
      {
        name: "Handles negative observations",
        code: `import numpy as np
res = exponential_moving_average([-10.0, 0.0, 10.0], 0.5)
assert np.allclose(res, [-10.0, -5.0, 2.5])`,
      },
      {
        name: "Returns floating-point output for integer inputs",
        code: `import numpy as np
res = exponential_moving_average([1, 2, 3], 0.5)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [1.0, 1.5, 2.25])`,
      },
      {
        name: "Stays bounded within min and max of series",
        code: `import numpy as np
rng = np.random.default_rng(81)
vals = rng.uniform(-5.0, 15.0, size=500)
res = exponential_moving_average(vals, 0.15)
assert res.shape == (500,) and res.min() >= vals.min() - 1e-12 and res.max() <= vals.max() + 1e-12`,
      },
      {
        name: "Additional: EMA behavior edge 1",
        code: `import numpy as np
assert np.allclose(exponential_moving_average([10,20,30],0.5),[10,15,22.5])`,
      },
      {
        name: "Additional: EMA behavior edge 2",
        code: `assert exponential_moving_average([],0.5).size==0`,
      },
      {
        name: "Additional: EMA behavior edge 3",
        code: `assert np.allclose(exponential_moving_average([3,3,3],0.2),[3,3,3])`,
      },
      {
        name: "Additional: EMA behavior edge 4",
        code: `assert np.allclose(exponential_moving_average([2,-2],1.0),[2,-2])`,
      },
      {
        name: "Additional: EMA behavior edge 5",
        code: `assert np.allclose(exponential_moving_average([5],0.1),[5])`,
      },
      {
        name: "Additional: EMA behavior edge 6",
        code: `import numpy as np
x=np.array([1,2]); exponential_moving_average(x,0.5); assert np.array_equal(x,[1,2])`,
      },
      {
        name: "Additional: EMA behavior edge 7",
        code: `assert np.issubdtype(exponential_moving_average([1,2],0.5).dtype,np.floating)`,
      },
      {
        name: "Additional: EMA behavior edge 8",
        code: `assert np.allclose(exponential_moving_average([0,10],0.25),[0,2.5])`,
      },
      {
        name: "Additional: EMA behavior edge 9",
        code: `assert np.allclose(exponential_moving_average([-4,4],0.5),[-4,0])`,
      },
      {
        name: "Additional: EMA behavior edge 10",
        code: `r=exponential_moving_average([1,3,2],0.3); assert r.shape==(3,)`,
      },
    ],
    hints: ["Return np.empty(0, dtype=float) when len(values) == 0.", "Set out[0] = float(values[0]) before looping i from 1 to n - 1."],
  },
  {
    id: 108,
    title: "Root Mean Squared Logarithmic Error (RMSLE)",
    topic: "Metrics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["metrics", "regression", "rmsle"],
    prerequisites: [],
    learningGoal: "Evaluate multiplicative relative regression error while penalizing under-prediction asymmetrically.",
    prompt: "Root Mean Squared Logarithmic Error (`RMSLE`) measures relative ratio discrepancy between positive forecasts and targets, making it standard in demand forecasting and pricing tasks.\n\nImplement `rmsle(y_true, y_pred)` for nonempty equal-length nonnegative arrays returning `sqrt(mean((log1p(y_pred) - log1p(y_true))**2))` as a Python float without mutating inputs.",
    constraints: ["y_true and y_pred are nonempty equal-length nonnegative finite 1D sequences.", "Return Python float.", "Do not mutate inputs."],
    signature: "rmsle(y_true, y_pred)",
    example: "Input:  y_true = [3.0, 5.0], y_pred = [2.5, 5.0]\nOutput: 0.094592",
    runSnippet: "rmsle([3.0, 5.0, 10.0], [2.5, 5.0, 12.0])",
    starterCode: `import numpy as np

def rmsle(y_true, y_pred):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def rmsle(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))
`,
    explanation: "Apply np.log1p to both arrays, take mean squared difference, and return the square root as float.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Using log instead of log1p (crashing on zeros).", "Forgetting sqrt and returning MSLE."],
    tests: [
      {
        name: "Computes exact RMSLE on mixed errors",
        code: `import math
expected = math.sqrt(((math.log1p(2.5) - math.log1p(3.0)) ** 2) / 2.0)
assert abs(rmsle([3.0, 5.0], [2.5, 5.0]) - expected) < 1e-12`,
      },
      {
        name: "Returns zero for exact predictions including zeros",
        code: `assert rmsle([0.0, 10.0, 100.0], [0.0, 10.0, 100.0]) == 0.0`,
      },
      {
        name: "Penalizes under-prediction more heavily than equal absolute over-prediction",
        code: `assert rmsle([10.0], [5.0]) > rmsle([10.0], [15.0])`,
      },
      {
        name: "Matches log1p relative scaling on huge targets",
        code: `assert rmsle([1e6], [2e6]) < 1.0`,
      },
      {
        name: "Handles single-element inputs",
        code: `import math
assert abs(rmsle([0.0], [math.e - 1.0]) - 1.0) < 1e-12`,
      },
      {
        name: "Accepts integer inputs",
        code: `assert abs(rmsle([0, 9], [9, 9]) - (rmsle([0.0, 9.0], [9.0, 9.0]))) < 1e-12`,
      },
      {
        name: "Always returns nonnegative Python float",
        code: `val = rmsle([1, 2], [2, 3])
assert isinstance(val, float) and val >= 0.0`,
      },
      {
        name: "Symmetric when swapping y_true and y_pred",
        code: `assert abs(rmsle([2.0, 10.0], [4.0, 5.0]) - rmsle([4.0, 5.0], [2.0, 10.0])) < 1e-12`,
      },
      {
        name: "Handles zero true targets cleanly with log1p",
        code: `import math
assert abs(rmsle([0.0], [1.0]) - math.log(2.0)) < 1e-12`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
yt = np.array([1.0, 2.0]); yp = np.array([2.0, 3.0])
_ = rmsle(yt, yp)
assert np.array_equal(yt, [1.0, 2.0]) and np.array_equal(yp, [2.0, 3.0])`,
      },
      {
        name: "Additional: RMSLE behavior edge 1",
        code: `assert rmsle([0,0],[0,0])==0.0`,
      },
      {
        name: "Additional: RMSLE behavior edge 2",
        code: `assert rmsle([1],[1])==0.0`,
      },
      {
        name: "Additional: RMSLE behavior edge 3",
        code: `import math
assert abs(rmsle([0],[1])-math.log(2))<1e-12`,
      },
      {
        name: "Additional: RMSLE behavior edge 4",
        code: `assert rmsle([100],[50])>rmsle([100],[150])`,
      },
      {
        name: "Additional: RMSLE behavior edge 5",
        code: `assert isinstance(rmsle([1,2],[1,3]),float)`,
      },
      {
        name: "Additional: RMSLE behavior edge 6",
        code: `import numpy as np
a=np.array([1,2]); b=np.array([2,3]); rmsle(a,b); assert np.array_equal(a,[1,2])`,
      },
      {
        name: "Additional: RMSLE behavior edge 7",
        code: `assert rmsle([1e6],[2e6])<1.0`,
      },
      {
        name: "Additional: RMSLE behavior edge 8",
        code: `assert rmsle([3,5],[2.5,5])>0.0`,
      },
      {
        name: "Additional: RMSLE behavior edge 9",
        code: `assert rmsle([0,10],[0,10])==0.0`,
      },
      {
        name: "Additional: RMSLE behavior edge 10",
        code: `assert rmsle([2],[2])>=0.0`,
      },
    ],
    hints: ["Compute np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))."],
  },
  {
    id: 109,
    title: "Symmetric Mean Absolute Percentage Error (sMAPE)",
    topic: "Metrics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["metrics", "forecasting", "time-series"],
    prerequisites: [],
    learningGoal: "Compute bounded symmetric percentage error guarding against zero-vs-zero targets.",
    prompt: "Unlike plain MAPE (which explodes when `y_true == 0`), Symmetric MAPE scales each error against the average magnitude of true and predicted values, bounding errors in `[0.0, 2.0]`.\n\nImplement `smape(y_true, y_pred)` computing the mean of `2 * |y_pred - y_true| / (|y_true| + |y_pred|)` as a Python float, treating any element where `|y_true| + |y_pred| == 0` as `0.0` error. Do not mutate inputs.",
    constraints: ["y_true and y_pred are nonempty equal-length finite 1D sequences.", "Return Python float in [0.0, 2.0] (fraction, not 0-200%).", "Do not mutate inputs."],
    signature: "smape(y_true, y_pred)",
    example: "Input:  y_true = [100.0, 0.0], y_pred = [120.0, 0.0]\nOutput: 0.09090909",
    runSnippet: "smape([100.0, 50.0, 0.0], [120.0, 40.0, 0.0])",
    starterCode: `import numpy as np

def smape(y_true, y_pred):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def smape(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    num = 2.0 * np.abs(yp - yt)
    den = np.abs(yt) + np.abs(yp)
    terms = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return float(np.mean(terms))
`,
    explanation: "Divide 2 * |y_pred - y_true| by |y_true| + |y_pred| wherever denominator > 0 (0.0 where both are zero) and take the mean.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Returning percentage 0..200 instead of 0..2 fraction.", "Crashing on 0 vs 0 pairs."],
    tests: [
      {
        name: "Computes sMAPE and treats 0-vs-0 cleanly as zero",
        code: `expected = (2.0 * 20.0 / 220.0 + 0.0) / 2.0
assert abs(smape([100.0, 0.0], [120.0, 0.0]) - expected) < 1e-12`,
      },
      {
        name: "Reaches maximum bound 2.0 on exact opposite signs or nonzero-vs-zero",
        code: `assert abs(smape([0.0, 5.0], [10.0, -5.0]) - 2.0) < 1e-12`,
      },
      {
        name: "Symmetric in y_true and y_pred",
        code: `assert abs(smape([10.0, 30.0], [15.0, 20.0]) - smape([15.0, 20.0], [10.0, 30.0])) < 1e-12`,
      },
      {
        name: "Returns zero for exact forecasts",
        code: `assert smape([-5.0, 0.0, 12.0], [-5.0, 0.0, 12.0]) == 0.0`,
      },
      {
        name: "Handles negative observations accurately using absolute denominators",
        code: `assert abs(smape([-10.0], [-30.0]) - (2.0 * 20.0 / 40.0)) < 1e-12`,
      },
      {
        name: "Scale invariant under uniform positive multiplication",
        code: `assert abs(smape([2.0, 4.0], [3.0, 5.0]) - smape([200.0, 400.0], [300.0, 500.0])) < 1e-12`,
      },
      {
        name: "Handles all-zero arrays safely",
        code: `assert smape([0.0, 0.0], [0.0, 0.0]) == 0.0`,
      },
      {
        name: "Accepts integer inputs",
        code: `assert abs(smape([10], [30]) - 1.0) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(smape([1.0], [2.0]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
yt = np.array([1.0, 2.0]); yp = np.array([3.0, 4.0])
_ = smape(yt, yp)
assert np.array_equal(yt, [1.0, 2.0]) and np.array_equal(yp, [3.0, 4.0])`,
      },
      {
        name: "Additional: sMAPE behavior edge 1",
        code: `assert smape([0,0],[0,0])==0.0`,
      },
      {
        name: "Additional: sMAPE behavior edge 2",
        code: `assert abs(smape([100],[120]) - 40.0/220.0) < 1e-12`
      },
      {
        name: "Additional: sMAPE behavior edge 3",
        code: `assert abs(smape([10,30],[15,20])-smape([15,20],[10,30]))<1e-12`,
      },
      {
        name: "Additional: sMAPE behavior edge 4",
        code: `assert smape([5],[5])==0.0`,
      },
      {
        name: "Additional: sMAPE behavior edge 5",
        code: `assert 0.0<=smape([0,5],[10,-5])<=2.0`,
      },
      {
        name: "Additional: sMAPE behavior edge 6",
        code: `assert isinstance(smape([1],[2]),float)`,
      },
      {
        name: "Additional: sMAPE behavior edge 7",
        code: `import numpy as np
a=np.array([1,2]); b=np.array([2,3]); smape(a,b); assert np.array_equal(a,[1,2])`,
      },
      {
        name: "Additional: sMAPE behavior edge 8",
        code: `assert smape([-10],[-30])>0.0`,
      },
      {
        name: "Additional: sMAPE behavior edge 9",
        code: `assert smape([1,2],[100,200])>0.0`,
      },
      {
        name: "Additional: sMAPE behavior edge 10",
        code: `assert abs(smape([10],[30])-1.0)<1e-12`,
      },
    ],
    hints: ["Use np.divide(..., out=np.zeros_like(...), where=den > 0)."],
  },
  {
    id: 110,
    title: "Mean Reciprocal Rank (MRR)",
    topic: "Metrics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["metrics", "ranking", "search"],
    prerequisites: [2],
    learningGoal: "Measure how high the very first relevant result appears across multiple search queries.",
    prompt: "Mean Reciprocal Rank (`MRR`) evaluates search and QA systems where users care primarily about how quickly they encounter the first correct match.\n\nImplement `mean_reciprocal_rank(rankings, relevant_sets)` given a sequence of ranked prediction lists and a matching sequence of relevant ID sets. Each query contributes `1 / (zero_based_first_hit_index + 1)` (or `0.0` if no relevant item appears). Return `0.0` for empty queries without mutating inputs.",
    constraints: ["rankings and relevant_sets have equal length >= 0.", "Return Python float in [0.0, 1.0].", "Do not mutate inputs."],
    signature: "mean_reciprocal_rank(rankings, relevant_sets)",
    example: "Input:  rankings = [[10, 20, 30], [40, 50]], relevant_sets = [{20}, {99}]\nOutput: 0.25   # (1/2 + 0.0) / 2",
    runSnippet: "mean_reciprocal_rank([[10, 20, 30], [40, 50], [7]], [{20, 30}, {99}, {7}])",
    starterCode: `def mean_reciprocal_rank(rankings, relevant_sets):
    raise NotImplementedError
`,
    referenceSolution: `def mean_reciprocal_rank(rankings, relevant_sets):
    if len(rankings) == 0:
        return 0.0
    total = 0.0
    for ranked, rel in zip(rankings, relevant_sets):
        rel_set = set(rel)
        for idx, item in enumerate(ranked):
            if item in rel_set:
                total += 1.0 / (idx + 1)
                break
    return float(total / len(rankings))
`,
    explanation: "For each query, scan its ranked list in order, add 1 / (pos + 1) on the first hit and stop, then average across all queries.",
    complexity: "Time O(total_items), Space O(max_relevant_size)",
    commonMistakes: ["Summing reciprocals of ALL hits instead of stopping at the first hit.", "Using 0-based division by 0."],
    tests: [
      {
        name: "Computes MRR using first relevant hit per query",
        code: `assert abs(mean_reciprocal_rank([[10, 20, 30], [40, 50]], [{20, 30}, {99}]) - 0.25) < 1e-12`,
      },
      {
        name: "Returns 1.0 when first item is always relevant",
        code: `assert mean_reciprocal_rank([[1, 2], [3]], [{1}, {3}]) == 1.0`,
      },
      {
        name: "Returns 0.0 for empty query list",
        code: `assert mean_reciprocal_rank([], []) == 0.0`,
      },
      {
        name: "Handles empty inner ranking and empty relevant set",
        code: `assert mean_reciprocal_rank([[], [1]], [{1}, set()]) == 0.0`,
      },
      {
        name: "Ignores subsequent hits after the first hit",
        code: `assert abs(mean_reciprocal_rank([[5, 6, 7]], [{6, 7}]) - 0.5) < 1e-12`,
      },
      {
        name: "Handles string document identifiers",
        code: `assert abs(mean_reciprocal_rank([["d1", "d2", "d3"]], [{"d3"}]) - (1.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Accepts lists as relevant_sets items cleanly",
        code: `assert abs(mean_reciprocal_rank([[1, 2]], [[2]]) - 0.5) < 1e-12`,
      },
      {
        name: "Handles duplicate relevant items in ranking by stopping on earliest",
        code: `assert abs(mean_reciprocal_rank([[1, 2, 2]], [{2}]) - 0.5) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(mean_reciprocal_rank([[1]], [{1}]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `r = [[1, 2]]; s = [{2}]
_ = mean_reciprocal_rank(r, s)
assert r == [[1, 2]] and s == [{2}]`,
      },
      {
        name: "Additional: MRR behavior edge 1",
        code: `assert mean_reciprocal_rank([],[])==0.0`,
      },
      {
        name: "Additional: MRR behavior edge 2",
        code: `assert mean_reciprocal_rank([[1],[1],[1],[1],[1]],[{1},{1},{1},{1},{1}])==1.0`,
      },
      {
        name: "Additional: MRR behavior edge 3",
        code: `assert mean_reciprocal_rank([[1,2],[1,2],[1,2],[1,2],[1,2]],[{2},{2},{2},{2},{2}])==0.5`,
      },
      {
        name: "Additional: MRR behavior edge 4",
        code: `assert mean_reciprocal_rank([[1]],[{2}])==0.0`,
      },
      {
        name: "Additional: MRR behavior edge 5",
        code: `r=[[1,2]]; s=[{2}]; mean_reciprocal_rank(r,s); assert r==[[1,2]]`,
      },
      {
        name: "Additional: MRR behavior edge 6",
        code: `assert isinstance(mean_reciprocal_rank([[1]],[{1}]),float)`,
      },
      {
        name: "Additional: MRR behavior edge 7",
        code: `assert mean_reciprocal_rank([["a","b"]],[{"b"}])==0.5`,
      },
      {
        name: "Additional: MRR behavior edge 8",
        code: `assert mean_reciprocal_rank([[1,2,2],[ ]],[{2},{1}])==0.25`,
      },
      {
        name: "Additional: MRR behavior edge 9",
        code: `assert mean_reciprocal_rank([[],[]],[set(),set()])==0.0`,
      },
      {
        name: "Additional: MRR behavior edge 10",
        code: `assert abs(mean_reciprocal_rank([[1,2],[1,2]],[{1},{2}])-0.75)<1e-12`,
      },
    ],
    hints: ["Break out of the inner loop immediately upon finding the first item present in set(rel)."],
  },
  {
    id: 111,
    title: "Brier Score for Binary Probabilities",
    topic: "Metrics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["metrics", "calibration", "probability"],
    prerequisites: [15, 16],
    learningGoal: "Measure mean squared calibration and discrimination error of probabilistic binary forecasts.",
    prompt: "The Brier score is a strictly proper scoring rule that measures the mean squared error between predicted probabilities and actual binary outcomes in `{0, 1}` without exploding at extremes like log loss.\n\nImplement `brier_score(y_true, probabilities)` for nonempty equal-length sequences returning `mean((probabilities - y_true)**2)` as a Python float without mutating inputs.",
    constraints: ["y_true in {0, 1} and probabilities in [0, 1], nonempty equal length.", "Return Python float in [0.0, 1.0].", "Do not mutate inputs."],
    signature: "brier_score(y_true, probabilities)",
    example: "Input:  y_true = [1, 0, 1, 0], probabilities = [0.9, 0.2, 0.8, 0.1]\nOutput: 0.025",
    runSnippet: "brier_score([1, 0, 1, 0], [0.9, 0.2, 0.8, 0.1])",
    starterCode: `import numpy as np

def brier_score(y_true, probabilities):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def brier_score(y_true, probabilities):
    yt = np.asarray(y_true, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    return float(np.mean((probs - yt) ** 2))
`,
    explanation: "Evaluate mean squared difference between predicted probability vector and binary ground-truth labels.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Returning sum instead of mean.", "Rounding probabilities before scoring."],
    tests: [
      {
        name: "Computes exact mean squared probability error",
        code: `expected = (0.01 + 0.04 + 0.04 + 0.01) / 4.0
assert abs(brier_score([1, 0, 1, 0], [0.9, 0.2, 0.8, 0.1]) - expected) < 1e-12`,
      },
      {
        name: "Returns 0.0 for perfect predictions",
        code: `assert brier_score([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0]) == 0.0`,
      },
      {
        name: "Returns 1.0 for maximally wrong predictions",
        code: `assert brier_score([1, 0], [0.0, 1.0]) == 1.0`,
      },
      {
        name: "Scores uniform coin flip 0.5 at 0.25",
        code: `assert abs(brier_score([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) - 0.25) < 1e-12`,
      },
      {
        name: "Handles extreme 0/1 probabilities safely without log issues",
        code: `assert abs(brier_score([1, 0], [0.0, 0.0]) - 0.5) < 1e-12`,
      },
      {
        name: "Handles single-sample inputs",
        code: `assert abs(brier_score([1], [0.6]) - 0.16) < 1e-12`,
      },
      {
        name: "Accepts integer and list inputs cleanly",
        code: `assert abs(brier_score([0, 1], [0, 1]) - 0.0) < 1e-12`,
      },
      {
        name: "Is invariant to label permutation when probs flip accordingly",
        code: `a = brier_score([1, 0, 0], [0.8, 0.1, 0.3])
b = brier_score([0, 1, 1], [0.2, 0.9, 0.7])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(brier_score([1], [0.5]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
yt = np.array([1, 0]); p = np.array([0.8, 0.2])
_ = brier_score(yt, p)
assert np.array_equal(yt, [1, 0]) and np.array_equal(p, [0.8, 0.2])`,
      },
      {
        name: "Additional: Brier behavior edge 1",
        code: `assert brier_score([0,1],[0,1])==0.0`,
      },
      {
        name: "Additional: Brier behavior edge 2",
        code: `assert brier_score([1,0],[0,1])==1.0`,
      },
      {
        name: "Additional: Brier behavior edge 3",
        code: `assert brier_score([1,0],[0.5,0.5])==0.25`,
      },
      {
        name: "Additional: Brier behavior edge 4",
        code: `assert brier_score([1],[0])==1.0`,
      },
      {
        name: "Additional: Brier behavior edge 5",
        code: `assert isinstance(brier_score([0],[0.2]),float)`,
      },
      {
        name: "Additional: Brier behavior edge 6",
        code: `assert 0.0<=brier_score([0,1],[0.2,0.8])<=1.0`,
      },
      {
        name: "Additional: Brier behavior edge 7",
        code: `import numpy as np
y=np.array([1,0]); p=np.array([0.7,0.3]); brier_score(y,p); assert np.array_equal(y,[1,0])`,
      },
      {
        name: "Additional: Brier behavior edge 8",
        code: `assert abs(brier_score([1,1],[0.8,0.8])-0.04)<1e-12`,
      },
      {
        name: "Additional: Brier behavior edge 9",
        code: `assert abs(brier_score([0,0],[0.2,0.2])-0.04)<1e-12`,
      },
      {
        name: "Additional: Brier behavior edge 10",
        code: `assert brier_score([1,0,1,0],[1,0,1,0])>=0.0`,
      },
    ],
    hints: ["Return float(np.mean((probabilities - y_true) ** 2))."],
  },
  {
    id: 112,
    title: "Intersection-over-Union (IoU / Jaccard Score)",
    topic: "Metrics",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["metrics", "segmentation", "classification"],
    prerequisites: [14, 90],
    learningGoal: "Measure overlap ratio TP / (TP + FP + FN) for a chosen target class in segmentation or classification.",
    prompt: "Intersection-over-Union (`IoU`) evaluates binary masks, bounding-box pixel overlap, and imbalanced target predictions by dividing true positives by total predicted-or-actual positives (`TP / (TP + FP + FN)`).\n\nImplement `iou_score(y_true, y_pred, positive_label)` returning the IoU score for `positive_label` as a Python float in `[0.0, 1.0]`. Return `1.0` when neither `y_true` nor `y_pred` contains `positive_label` (`TP + FP + FN == 0`) without mutating inputs.",
    constraints: ["y_true and y_pred have equal length >= 0.", "Return Python float in [0.0, 1.0].", "Do not mutate inputs."],
    signature: "iou_score(y_true, y_pred, positive_label)",
    example: "Input:  y_true = [1, 1, 0, 0], y_pred = [1, 0, 1, 0], positive_label = 1\nOutput: 0.3333333333333333   # TP=1, FP=1, FN=1 -> 1/3",
    runSnippet: "iou_score([1, 1, 0, 0], [1, 0, 1, 0], 1)",
    starterCode: `def iou_score(y_true, y_pred, positive_label=1):
    raise NotImplementedError
`,
    referenceSolution: `def iou_score(y_true, y_pred, positive_label=1):
    tp = fp = fn = 0
    for yt, yp in zip(y_true, y_pred):
        t_pos = yt == positive_label
        p_pos = yp == positive_label
        if t_pos and p_pos:
            tp += 1
        elif p_pos:
            fp += 1
        elif t_pos:
            fn += 1
    denom = tp + fp + fn
    return 1.0 if denom == 0 else float(tp / denom)
`,
    explanation: "Accumulate TP, FP, FN specifically for positive_label and return tp / (tp + fp + fn), returning 1.0 if denom == 0.",
    complexity: "Time O(n), Space O(1)",
    commonMistakes: ["Dividing by total samples (including TN) instead of TP + FP + FN.", "Zero division when positive_label never appears."],
    tests: [
      {
        name: "Computes exact IoU TP / (TP + FP + FN)",
        code: `assert abs(iou_score([1, 1, 0, 0], [1, 0, 1, 0], 1) - (1.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Returns 1.0 when both contain no positives",
        code: `assert iou_score([0, 0, 0], [0, 0, 0], 1) == 1.0
assert iou_score([], [], 1) == 1.0`,
      },
      {
        name: "Returns 0.0 when predictions and truth are disjoint positives",
        code: `assert iou_score([1, 0], [0, 1], 1) == 0.0`,
      },
      {
        name: "Supports string multiclass target labels",
        code: `assert abs(iou_score(["road", "sky", "tree"], ["road", "road", "tree"], "road") - 0.5) < 1e-12`,
      },
      {
        name: "Returns 1.0 on exact positive agreement",
        code: `assert iou_score([2, 0, 2], [2, 0, 2], 2) == 1.0`,
      },
      {
        name: "Ignores True Negatives properly",
        code: `assert abs(iou_score([1, 0, 0, 0, 0], [1, 1, 0, 0, 0], 1) - 0.5) < 1e-12`,
      },
      {
        name: "Symmetric in y_true and y_pred",
        code: `assert iou_score([1, 1, 0], [1, 0, 0], 1) == iou_score([1, 0, 0], [1, 1, 0], 1)`,
      },
      {
        name: "Handles negative integer class IDs cleanly",
        code: `assert abs(iou_score([-1, 0, -1], [-1, -1, 0], -1) - (1.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(iou_score([1], [1], 1), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `a = [1, 0]; b = [1, 1]
_ = iou_score(a, b, 1)
assert a == [1, 0] and b == [1, 1]`,
      },
      {
        name: "Additional: IoU behavior edge 1",
        code: `assert iou_score([],[],1)==1.0`,
      },
      {
        name: "Additional: IoU behavior edge 2",
        code: `assert iou_score([0,0],[0,0],1)==1.0`,
      },
      {
        name: "Additional: IoU behavior edge 3",
        code: `assert iou_score([1],[1],1)==1.0`,
      },
      {
        name: "Additional: IoU behavior edge 4",
        code: `assert iou_score([1],[0],1)==0.0`,
      },
      {
        name: "Additional: IoU behavior edge 5",
        code: `assert iou_score([0],[1],1)==0.0`,
      },
      {
        name: "Additional: IoU behavior edge 6",
        code: `assert abs(iou_score([1,1,0],[1,0,0],1)-0.5)<1e-12`,
      },
      {
        name: "Additional: IoU behavior edge 7",
        code: `assert iou_score(["a","b"],["a","b"],"a")==1.0`,
      },
      {
        name: "Additional: IoU behavior edge 8",
        code: `y=[1,0]; p=[1,1]; iou_score(y,p,1); assert y==[1,0] and p==[1,1]`,
      },
      {
        name: "Additional: IoU behavior edge 9",
        code: `assert isinstance(iou_score([1],[1],1),float)`,
      },
      {
        name: "Additional: IoU behavior edge 10",
        code: `assert abs(iou_score([1,1,0,0],[1,0,1,0],1)-1.0/3.0)<1e-12`,
      },
    ],
    hints: ["Only count positions where either y_true or y_pred equals positive_label."],
  },
  {
    id: 113,
    title: "Discrete KL Divergence in Bits",
    topic: "Statistics",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["information-theory", "kl-divergence", "statistics"],
    prerequisites: [30, 42],
    learningGoal: "Compute directional Kullback-Leibler relative entropy KL(p || q) with support-mismatch handling.",
    prompt: "Kullback-Leibler divergence `KL(p || q)` measures how many extra bits are needed when encoding outcomes distributed according to `p` using a code optimized for `q`.\n\nImplement `kl_divergence(p, q)` for nonempty equal-length discrete probability vectors summing to `1.0`: evaluate `sum(p_i * log2(p_i / q_i))`. Follow `0 * log2(0) = 0.0`, and return `float('inf')` whenever `p_i > 0` while `q_i == 0`. Do not mutate inputs.",
    constraints: ["p and q are equal-length nonempty probability vectors summing to 1.0.", "Use base-2 logarithms.", "Do not mutate p or q."],
    signature: "kl_divergence(p, q)",
    example: "Input:  p = [0.5, 0.5], q = [0.25, 0.75]\nOutput: 0.20751874963942196",
    runSnippet: "kl_divergence([0.5, 0.5], [0.25, 0.75])",
    starterCode: `import numpy as np

def kl_divergence(p, q):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def kl_divergence(p, q):
    pa = np.asarray(p, dtype=float)
    qa = np.asarray(q, dtype=float)
    pos = pa > 0.0
    if np.any(qa[pos] <= 0.0):
        return float("inf")
    val = float(np.sum(pa[pos] * np.log2(pa[pos] / qa[pos])))
    return float(max(0.0, val))
`,
    explanation: "Filter to p > 0: return inf if any corresponding q == 0, otherwise sum p * log2(p / q) clamped >= 0.0.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Returning NaN when p_i == 0 and q_i == 0.", "Using natural log instead of log2."],
    tests: [
      {
        name: "Computes base-2 relative entropy",
        code: `import math
exp = 0.5 * math.log2(0.5 / 0.25) + 0.5 * math.log2(0.5 / 0.75)
assert abs(kl_divergence([0.5, 0.5], [0.25, 0.75]) - exp) < 1e-12`,
      },
      {
        name: "Returns zero for identical distributions",
        code: `assert kl_divergence([0.2, 0.8], [0.2, 0.8]) == 0.0`,
      },
      {
        name: "Treats 0*log(0/q) and 0*log(0/0) safely as zero",
        code: `assert kl_divergence([1.0, 0.0, 0.0], [0.5, 0.5, 0.0]) == 1.0`,
      },
      {
        name: "Returns inf when q assigns zero probability to p positive mass",
        code: `import math
assert math.isinf(kl_divergence([0.5, 0.5], [1.0, 0.0]))`,
      },
      {
        name: "Always nonnegative (Gibbs inequality)",
        code: `assert kl_divergence([0.1, 0.3, 0.6], [0.4, 0.4, 0.2]) >= 0.0`,
      },
      {
        name: "Demonstrates asymmetry KL(p||q) != KL(q||p)",
        code: `a = kl_divergence([0.1, 0.9], [0.5, 0.5])
b = kl_divergence([0.5, 0.5], [0.1, 0.9])
assert abs(a - b) > 0.1`,
      },
      {
        name: "Matches uniform mismatch entropy log2(K) for one-hot target",
        code: `assert abs(kl_divergence([1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]) - 2.0) < 1e-12`,
      },
      {
        name: "Handles single-outcome deterministic distributions",
        code: `assert kl_divergence([1.0], [1.0]) == 0.0`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(kl_divergence([0.5, 0.5], [0.5, 0.5]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
p = np.array([0.5, 0.5]); q = np.array([0.25, 0.75])
_ = kl_divergence(p, q)
assert np.array_equal(p, [0.5, 0.5]) and np.array_equal(q, [0.25, 0.75])`,
      },
      {
        name: "Additional: KL behavior edge 1",
        code: `assert kl_divergence([1],[1])==0.0`,
      },
      {
        name: "Additional: KL behavior edge 2",
        code: `assert kl_divergence([0.5,0.5],[0.5,0.5])==0.0`,
      },
      {
        name: "Additional: KL behavior edge 3",
        code: `assert kl_divergence([1,0],[0.5,0.5])>0.0`,
      },
      {
        name: "Additional: KL behavior edge 4",
        code: `import math
assert math.isinf(kl_divergence([0.5,0.5],[1.0,0.0]))`,
      },
      {
        name: "Additional: KL behavior edge 5",
        code: `assert kl_divergence([0.0,1.0],[0.5,0.5])>0.0`,
      },
      {
        name: "Additional: KL behavior edge 6",
        code: `import numpy as np
p=np.array([0.5,0.5]); q=np.array([0.25,0.75]); kl_divergence(p,q); assert np.array_equal(p,[0.5,0.5])`,
      },
      {
        name: "Additional: KL behavior edge 7",
        code: `assert isinstance(kl_divergence([0.5,0.5],[0.5,0.5]),float)`,
      },
      {
        name: "Additional: KL behavior edge 8",
        code: `assert kl_divergence([0.25]*4,[0.25]*4)==0.0`,
      },
      {
        name: "Additional: KL behavior edge 9",
        code: `assert kl_divergence([1.0,0.0],[0.0,1.0])==float("inf")`,
      },
      {
        name: "Additional: KL behavior edge 10",
        code: `assert kl_divergence([0.1,0.9],[0.1,0.9])>=0.0`,
      },
    ],
    hints: ["Evaluate terms strictly on indices where p > 0; check if any q[p > 0] == 0 first."],
  },
  {
    id: 114,
    title: "Population Skewness and Excess Kurtosis",
    topic: "Statistics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["statistics", "moments", "eda"],
    prerequisites: [77],
    learningGoal: "Summarize distribution asymmetry and tail heaviness using standardized 3rd and 4th moments.",
    prompt: "Skewness measures asymmetry around the mean, while excess kurtosis measures tail heaviness relative to a Gaussian distribution (whose excess kurtosis is `0.0`).\n\nImplement `moments_skew_kurtosis(values)` returning `(skewness, excess_kurtosis)` as Python floats using population moments (`z = (x - mean) / std(ddof=0)`): `mean(z**3)` and `mean(z**4) - 3.0`. Return `(0.0, 0.0)` for empty or constant inputs without mutating `values`.",
    constraints: ["values is finite 1D sequence.", "Return (0.0, 0.0) if len == 0 or population std == 0.0.", "Do not mutate values."],
    signature: "moments_skew_kurtosis(values)",
    example: "Input:  values = [1.0, 2.0, 3.0, 4.0, 100.0]\nOutput: (1.498..., 0.249...)   # strongly right-skewed",
    runSnippet: "moments_skew_kurtosis([1.0, 2.0, 2.0, 3.0])",
    starterCode: `import numpy as np

def moments_skew_kurtosis(values):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def moments_skew_kurtosis(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    centered = arr - mean
    var = float(np.mean(centered ** 2))
    if var == 0.0:
        return 0.0, 0.0
    std = float(np.sqrt(var))
    z = centered / std
    return float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)
`,
    explanation: "Center values around the mean, guard zero variance, standardize by ddof=0 std, and compute mean(z^3) and mean(z^4) - 3.0.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Returning raw kurtosis mean(z^4) instead of excess kurtosis (mean(z^4) - 3.0).", "Zero division on constant data."],
    tests: [
      {
        name: "Symmetric two-point Bernoulli gives zero skew and minus-2 excess kurtosis",
        code: `sk, ku = moments_skew_kurtosis([0.0, 1.0, 0.0, 1.0])
assert abs(sk) < 1e-12 and abs(ku - (-2.0)) < 1e-12`,
      },
      {
        name: "Positive right tail produces positive skewness",
        code: `sk, _ = moments_skew_kurtosis([1.0, 1.0, 1.0, 1.0, 10.0])
assert sk > 1.0`,
      },
      {
        name: "Negative left tail produces negative skewness",
        code: `sk, _ = moments_skew_kurtosis([-10.0, 1.0, 1.0, 1.0, 1.0])
assert sk < -1.0`,
      },
      {
        name: "Returns (0.0, 0.0) for constant and empty inputs",
        code: `assert moments_skew_kurtosis([]) == (0.0, 0.0)
assert moments_skew_kurtosis([5.0, 5.0, 5.0]) == (0.0, 0.0)`,
      },
      {
        name: "Is invariant under affine shifts and positive scaling",
        code: `x = [1.0, 2.0, 4.0, 9.0]
sk1, ku1 = moments_skew_kurtosis(x)
sk2, ku2 = moments_skew_kurtosis([100.0 + 3.0 * v for v in x])
assert abs(sk1 - sk2) < 1e-9 and abs(ku1 - ku2) < 1e-9`,
      },
      {
        name: "Uniform finite grid has negative excess kurtosis near -1.2",
        code: `import numpy as np
_, ku = moments_skew_kurtosis(np.linspace(0.0, 1.0, 5000))
assert abs(ku - (-1.2)) < 0.02`,
      },
      {
        name: "Negating data flips skew sign and keeps kurtosis invariant",
        code: `x = [1.0, 2.0, 5.0, 12.0]
sk1, ku1 = moments_skew_kurtosis(x)
sk2, ku2 = moments_skew_kurtosis([-v for v in x])
assert abs(sk1 + sk2) < 1e-12 and abs(ku1 - ku2) < 1e-12`,
      },
      {
        name: "Returns Python floats",
        code: `sk, ku = moments_skew_kurtosis([1, 2, 4])
assert isinstance(sk, float) and isinstance(ku, float)`,
      },
      {
        name: "Handles single-element sample safely",
        code: `assert moments_skew_kurtosis([42.0]) == (0.0, 0.0)`,
      },
      {
        name: "Does not mutate input",
        code: `import numpy as np
x = np.array([1.0, 2.0, 5.0])
_ = moments_skew_kurtosis(x)
assert np.array_equal(x, [1.0, 2.0, 5.0])`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 1",
        code: `assert moments_skew_kurtosis([])==(0.0,0.0)`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 2",
        code: `assert moments_skew_kurtosis([5,5,5])==(0.0,0.0)`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 3",
        code: `sk,ku=moments_skew_kurtosis([0,1,0,1]); assert abs(sk)<1e-12 and abs(ku+2.0)<1e-12`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 4",
        code: `sk,ku=moments_skew_kurtosis([1,1,1,10]); assert sk>0.0`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 5",
        code: `sk,ku=moments_skew_kurtosis([-10,1,1,1]); assert sk<0.0`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 6",
        code: `x=[1,2,3,4]; s1,k1=moments_skew_kurtosis(x); s2,k2=moments_skew_kurtosis([10+v*2 for v in x]); assert abs(s1-s2)<1e-12`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 7",
        code: `assert isinstance(moments_skew_kurtosis([1,2,3])[0],float)`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 8",
        code: `x=[1,2,4]; moments_skew_kurtosis(x); assert x==[1,2,4]`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 9",
        code: `sk,ku=moments_skew_kurtosis([1,2,3,4,5]); assert abs(sk)<1e-12`,
      },
      {
        name: "Additional: skew kurtosis behavior edge 10",
        code: `assert moments_skew_kurtosis([42])[1]==0.0`,
      },
    ],
    hints: ["Standardize centered deviations by population std before computing 3rd and 4th powers."],
  },
  {
    id: 115,
    title: "Exponentially Weighted Moving Variance",
    topic: "Statistics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["statistics", "time-series", "streaming"],
    prerequisites: [77, 81],
    learningGoal: "Track time-varying volatility recursively using online exponentially weighted updates.",
    prompt: "Financial volatility trackers and adaptive telemetry detectors measure how spread evolves over recent history by weighting newer squared deviations more heavily than stale ones.\n\nImplement `ewm_variance(values, alpha)` (`0 < alpha <= 1`) returning a 1D float array where `mean[0] = values[0], var[0] = 0.0`, and for `t >= 1`: `diff = x[t] - mean[t-1]`, `mean[t] = mean[t-1] + alpha * diff`, `var[t] = (1 - alpha) * (var[t-1] + alpha * diff**2)`. Return empty float array for empty input without mutating `values`.",
    constraints: ["values is 1D finite numeric; 0 < alpha <= 1.", "Return float NumPy array matching len(values).", "Do not mutate values."],
    signature: "ewm_variance(values, alpha)",
    example: "Input:  values = [10.0, 12.0, 12.0], alpha = 0.5\nOutput: array([0.0, 1.0, 0.625])",
    runSnippet: "ewm_variance([10.0, 12.0, 12.0], 0.5)",
    starterCode: `import numpy as np

def ewm_variance(values, alpha):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def ewm_variance(values, alpha):
    if len(values) == 0:
        return np.empty(0, dtype=float)
    out = np.empty(len(values), dtype=float)
    mean = float(values[0])
    var = 0.0
    out[0] = 0.0
    for i in range(1, len(values)):
        x = float(values[i])
        diff = x - mean
        mean = mean + alpha * diff
        var = (1.0 - alpha) * (var + alpha * (diff ** 2))
        out[i] = var
    return out
`,
    explanation: "Maintain scalar running EWM mean and variance incrementally from t=0 without negative cancellation.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Initializing mean at 0.0 instead of values[0].", "Updating mean before computing diff = x - mean_prev."],
    tests: [
      {
        name: "Matches step-by-step exponential variance updates",
        code: `import numpy as np
# t=0: m=10, v=0; t=1: diff=2, m=11, v=0.5*(0+0.5*4)=1; t=2: diff=1, v=0.5*(1+0.5*1)=0.75
assert np.allclose(ewm_variance([10.0, 12.0, 12.0], 0.5), [0.0, 1.0, 0.75])`,
      },
      {
        name: "Returns zeros for constant sequences",
        code: `import numpy as np
assert np.allclose(ewm_variance([7.0, 7.0, 7.0, 7.0], 0.3), [0.0, 0.0, 0.0, 0.0])`,
      },
      {
        name: "Handles alpha == 1.0 returning all zeros",
        code: `import numpy as np
assert np.allclose(ewm_variance([1.0, 5.0, 20.0], 1.0), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Handles empty sequence cleanly",
        code: `import numpy as np
assert ewm_variance([], 0.2).shape == (0,)`,
      },
      {
        name: "Handles single-element sequence returning [0.0]",
        code: `import numpy as np
assert np.allclose(ewm_variance([99.0], 0.4), [0.0])`,
      },
      {
        name: "Remains strictly nonnegative",
        code: `import numpy as np
res = ewm_variance([1e9 + 1.0, 1e9 + 3.0, 1e9 + 2.0], 0.3)
assert np.all(res >= 0.0)`,
      },
      {
        name: "Decays after volatility shock subsides",
        code: `res = ewm_variance([0.0, 10.0, 5.0, 5.0, 5.0], 0.5)
assert res[-1] < res[1]`,
      },
      {
        name: "Is shift-invariant across baseline offsets",
        code: `import numpy as np
x = np.array([1.0, 4.0, 2.0])
assert np.allclose(ewm_variance(x, 0.3), ewm_variance(x + 1000.0, 0.3))`,
      },
      {
        name: "Accepts integer input list cleanly",
        code: `import numpy as np
res = ewm_variance([0, 4], 0.5)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [0.0, 4.0])`,
      },
      {
        name: "Does not mutate input array",
        code: `import numpy as np
x = np.array([1.0, 2.0, 3.0])
_ = ewm_variance(x, 0.4)
assert np.array_equal(x, [1.0, 2.0, 3.0])`,
      },
      {
        name: "Additional: EWM variance behavior edge 1",
        code: `import numpy as np
assert np.allclose(ewm_variance([10,12,12],0.5), [0.0,1.0,0.75])`
      },
      {
        name: "Additional: EWM variance behavior edge 2",
        code: `assert np.allclose(ewm_variance([5,5,5],0.2),[0,0,0])`,
      },
      {
        name: "Additional: EWM variance behavior edge 3",
        code: `assert ewm_variance([],0.5).size==0`,
      },
      {
        name: "Additional: EWM variance behavior edge 4",
        code: `assert np.allclose(ewm_variance([7],0.5),[0])`,
      },
      {
        name: "Additional: EWM variance behavior edge 5",
        code: `assert np.all(ewm_variance([1,5,2],0.3)>=0)`,
      },
      {
        name: "Additional: EWM variance behavior edge 6",
        code: `assert np.allclose(ewm_variance([1,4],1.0),[0,0])`,
      },
      {
        name: "Additional: EWM variance behavior edge 7",
        code: `x=np.array([1,2,3]); ewm_variance(x,0.3); assert np.array_equal(x,[1,2,3])`,
      },
      {
        name: "Additional: EWM variance behavior edge 8",
        code: `assert np.issubdtype(ewm_variance([1,2],0.5).dtype,np.floating)`,
      },
      {
        name: "Additional: EWM variance behavior edge 9",
        code: `assert ewm_variance([0,10,10],0.5).shape==(3,) `,
      },
      {
        name: "Additional: EWM variance behavior edge 10",
        code: `assert np.allclose(ewm_variance([100,100,100,100],0.1),np.zeros(4))`,
      },
    ],
    hints: ["Compute diff = x[t] - prev_mean before updating mean and var."],
  },
  {
    id: 116,
    title: "Two-Proportion Z-Test Statistic",
    topic: "Statistics",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["statistics", "ab-testing", "hypothesis-testing"],
    prerequisites: [40, 41],
    learningGoal: "Test whether two conversion rates differ significantly under the pooled null hypothesis.",
    prompt: "Conversion-rate A/B experiments test whether treatment group conversion `p1 = x1 / n1` differs significantly from control `p2 = x2 / n2` under the null hypothesis that both variants share a common pooled conversion probability.\n\nImplement `two_proportion_z_stat(x1, n1, x2, n2)` (`n1, n2 >= 1`, `0 <= x1 <= n1`, `0 <= x2 <= n2`) computing `(p1 - p2) / sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))` where `p_pool = (x1 + x2) / (n1 + n2)`. Return `0.0` if standard error is zero.",
    constraints: ["n1 >= 1, n2 >= 1, 0 <= x1 <= n1, 0 <= x2 <= n2.", "Return Python float.", "Return 0.0 when p_pool is 0 or 1."],
    signature: "two_proportion_z_stat(x1, n1, x2, n2)",
    example: "Input:  x1 = 60, n1 = 100, x2 = 40, n2 = 100\nOutput: 2.8284271247461903",
    runSnippet: "two_proportion_z_stat(60, 100, 40, 100)",
    starterCode: `import math

def two_proportion_z_stat(x1, n1, x2, n2):
    raise NotImplementedError
`,
    referenceSolution: `import math

def two_proportion_z_stat(x1, n1, x2, n2):
    p1 = x1 / n1
    p2 = x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return 0.0
    return float((p1 - p2) / se)
`,
    explanation: "Under H0: p1 == p2, pool successes (x1 + x2) / (n1 + n2) for the standard error and return (p1 - p2) / se.",
    complexity: "Time O(1), Space O(1)",
    commonMistakes: ["Using unpooled p1(1-p1)/n1 + p2(1-p2)/n2 instead of pooled null variance.", "Zero division when everyone converts or zero convert."],
    tests: [
      {
        name: "Computes exact pooled z-statistic on balanced experiment",
        code: `import math
assert abs(two_proportion_z_stat(60, 100, 40, 100) - (0.2 / math.sqrt(0.25 * 0.02))) < 1e-12`,
      },
      {
        name: "Returns zero when conversion rates match",
        code: `assert two_proportion_z_stat(20, 100, 40, 200) == 0.0`,
      },
      {
        name: "Returns zero when all users convert or zero convert",
        code: `assert two_proportion_z_stat(0, 50, 0, 50) == 0.0
assert two_proportion_z_stat(50, 50, 30, 30) == 0.0`,
      },
      {
        name: "Antisymmetric when swapping groups",
        code: `assert abs(two_proportion_z_stat(30, 100, 20, 80) + two_proportion_z_stat(20, 80, 30, 100)) < 1e-12`,
      },
      {
        name: "Handles extreme contrast x1=100, x2=0 safely",
        code: `import math
z = two_proportion_z_stat(50, 50, 0, 50)
assert abs(z - math.sqrt(100)) < 1e-12`,
      },
      {
        name: "Negative z-stat when group 1 underperforms group 2",
        code: `assert two_proportion_z_stat(10, 100, 30, 100) < 0.0`,
      },
      {
        name: "Scales with sample size by sqrt(k)",
        code: `import math
z1 = two_proportion_z_stat(6, 10, 4, 10)
z2 = two_proportion_z_stat(600, 1000, 400, 1000)
assert abs(z2 / z1 - 10.0) < 1e-12`,
      },
      {
        name: "Handles unequal group sample sizes cleanly",
        code: `import math
p_pool = 50 / 250; se = math.sqrt(p_pool * (1 - p_pool) * (1/100 + 1/150))
assert abs(two_proportion_z_stat(30, 100, 20, 150) - ((0.3 - 20/150) / se)) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(two_proportion_z_stat(5, 10, 4, 10), float)`,
      },
      {
        name: "Handles single-user groups cleanly",
        code: `assert abs(two_proportion_z_stat(1, 1, 0, 1) - (1.0 / (0.5 * 1.4142135623730951))) < 1e-9`,
      },
      {
        name: "Additional: two proportion Z behavior edge 1",
        code: `assert two_proportion_z_stat(50,100,50,100)==0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 2",
        code: `assert two_proportion_z_stat(60,100,40,100)>0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 3",
        code: `assert two_proportion_z_stat(40,100,60,100)<0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 4",
        code: `assert two_proportion_z_stat(0,100,0,100)==0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 5",
        code: `assert two_proportion_z_stat(100,100,100,100)==0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 6",
        code: `assert abs(two_proportion_z_stat(60,100,40,100)+two_proportion_z_stat(40,100,60,100))<1e-12`,
      },
      {
        name: "Additional: two proportion Z behavior edge 7",
        code: `assert isinstance(two_proportion_z_stat(5,10,4,10),float)`,
      },
      {
        name: "Additional: two proportion Z behavior edge 8",
        code: `assert two_proportion_z_stat(1,10,0,10)>0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 9",
        code: `assert two_proportion_z_stat(0,10,1,10)<0.0`,
      },
      {
        name: "Additional: two proportion Z behavior edge 10",
        code: `assert abs(two_proportion_z_stat(50,50,0,50)-10.0)<1e-12`,
      },
    ],
    hints: ["Compute p_pool = (x1 + x2) / (n1 + n2) for the pooled standard error denominator."],
  },
  {
    id: 117,
    title: "Median Absolute Deviation (MAD)",
    topic: "Statistics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["statistics", "robust", "outliers"],
    prerequisites: [10],
    learningGoal: "Measure robust scale via median deviation around the sample median.",
    prompt: "Median Absolute Deviation (`MAD = median(|X - median(X)|)`) is the most outlier-resistant measure of statistical dispersion, remaining reliable even when up to nearly half the sample is corrupted.\n\nImplement `median_abs_deviation(values)` returning raw MAD as a Python float (`0.0` for empty input) without mutating `values`.",
    constraints: ["values is a 1D finite numeric sequence.", "Return Python float (0.0 for empty input).", "Do not mutate values."],
    signature: "median_abs_deviation(values)",
    example: "Input:  values = [1.0, 2.0, 2.0, 3.0, 100.0]\nOutput: 1.0   # median is 2.0, |diffs|=[1,0,0,1,98] -> median=1.0",
    runSnippet: "median_abs_deviation([1.0, 2.0, 2.0, 3.0, 100.0])",
    starterCode: `import numpy as np

def median_abs_deviation(values):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def median_abs_deviation(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))
`,
    explanation: "Compute sample median, take absolute deviations |arr - median|, and return their median (0.0 if empty).",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Subtracting mean instead of median.", "Dividing by 0.6745 when raw MAD is requested."],
    tests: [
      {
        name: "Resists extreme outlier cleanly",
        code: `assert median_abs_deviation([1.0, 2.0, 2.0, 3.0, 100.0]) == 1.0`,
      },
      {
        name: "Returns zero for constant or single-element arrays",
        code: `assert median_abs_deviation([4.0, 4.0, 4.0]) == 0.0
assert median_abs_deviation([9.0]) == 0.0`,
      },
      {
        name: "Returns zero for empty sequence",
        code: `assert median_abs_deviation([]) == 0.0`,
      },
      {
        name: "Handles even-length sequences using average middle deviations",
        code: `assert abs(median_abs_deviation([1.0, 2.0, 4.0, 5.0]) - 1.5) < 1e-12`,
      },
      {
        name: "Invariant under additive shifts",
        code: `assert median_abs_deviation([101.0, 102.0, 106.0]) == median_abs_deviation([1.0, 2.0, 6.0])`,
      },
      {
        name: "Scales linearly under positive multiplication",
        code: `assert abs(median_abs_deviation([3.0, 6.0, 15.0]) - 3.0 * median_abs_deviation([1.0, 2.0, 5.0])) < 1e-12`,
      },
      {
        name: "Handles unsorted negative values",
        code: `assert median_abs_deviation([-1.0, -9.0, -3.0]) == 2.0`,
      },
      {
        name: "Accepts integer inputs cleanly",
        code: `assert isinstance(median_abs_deviation([1, 2, 5]), float)`,
      },
      {
        name: "Returns zero even if nearly half the values differ while majority equal",
        code: `assert median_abs_deviation([5.0, 5.0, 5.0, 100.0, 200.0]) == 0.0`,
      },
      {
        name: "Does not mutate input",
        code: `import numpy as np
x = np.array([5.0, 1.0, 3.0])
_ = median_abs_deviation(x)
assert np.array_equal(x, [5.0, 1.0, 3.0])`,
      },
      {
        name: "Additional: MAD behavior edge 1",
        code: `assert median_abs_deviation([])==0.0`,
      },
      {
        name: "Additional: MAD behavior edge 2",
        code: `assert median_abs_deviation([7])==0.0`,
      },
      {
        name: "Additional: MAD behavior edge 3",
        code: `assert median_abs_deviation([1,2,2,3,100])==1.0`,
      },
      {
        name: "Additional: MAD behavior edge 4",
        code: `assert median_abs_deviation([1,2,3,4])==1.0`,
      },
      {
        name: "Additional: MAD behavior edge 5",
        code: `assert median_abs_deviation([5,5,5,100])==0.0`,
      },
      {
        name: "Additional: MAD behavior edge 6",
        code: `assert median_abs_deviation([-1,-9,-3])==2.0`,
      },
      {
        name: "Additional: MAD behavior edge 7",
        code: `import numpy as np
x=np.array([1,2,3]); median_abs_deviation(x); assert np.array_equal(x,[1,2,3])`,
      },
      {
        name: "Additional: MAD behavior edge 8",
        code: `assert isinstance(median_abs_deviation([1,2]),float)`,
      },
      {
        name: "Additional: MAD behavior edge 9",
        code: `assert abs(median_abs_deviation([101,102,106])-median_abs_deviation([1,2,6]))<1e-12`,
      },
      {
        name: "Additional: MAD behavior edge 10",
        code: `assert median_abs_deviation([1,3,5])==2.0`,
      },
    ],
    hints: ["Compute med = np.median(arr) first, then np.median(np.abs(arr - med))."],
  },
  {
    id: 118,
    title: "Mean Pinball (Quantile) Loss",
    topic: "Metrics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["metrics", "quantile-regression", "forecasting"],
    prerequisites: [55],
    learningGoal: "Evaluate asymmetric quantile forecasting error targeting any conditional percentile q.",
    prompt: "Quantile regression models (such as Gradient Boosting quantile intervals in demand forecasting) minimize the asymmetric pinball loss so predictions target the `q`-th conditional quantile instead of the mean.\n\nImplement `mean_pinball_loss(y_true, y_pred, alpha)` (`0 <= alpha <= 1`) computing `mean(max(alpha * (y_true - y_pred), (alpha - 1) * (y_true - y_pred)))` as a Python float without mutating inputs.",
    constraints: ["y_true and y_pred are nonempty equal-length finite sequences; 0.0 <= alpha <= 1.0.", "Return Python float.", "Do not mutate inputs."],
    signature: "mean_pinball_loss(y_true, y_pred, alpha)",
    example: "Input:  y_true = [10.0, 10.0], y_pred = [8.0, 12.0], alpha = 0.8\nOutput: 1.0   # 0.8*2 on under-pred (1.6), 0.2*2 on over-pred (0.4) -> mean=1.0",
    runSnippet: "mean_pinball_loss([10.0, 10.0], [8.0, 12.0], 0.8)",
    starterCode: `import numpy as np

def mean_pinball_loss(y_true, y_pred, alpha=0.5):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def mean_pinball_loss(y_true, y_pred, alpha=0.5):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    loss = np.maximum(alpha * err, (alpha - 1.0) * err)
    return float(np.mean(loss))
`,
    explanation: "With error e = y_true - y_pred, alpha*e activates for under-predictions (e > 0) and (alpha - 1)*e = (1 - alpha)*|e| activates for over-predictions (e < 0).",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Flipping sign on e = y_pred - y_true, which targets quantile 1 - alpha instead of alpha."],
    tests: [
      {
        name: "Weights under-predictions by alpha and over-predictions by 1 - alpha",
        code: `assert abs(mean_pinball_loss([10.0, 10.0], [8.0, 12.0], 0.8) - 1.0) < 1e-12`,
      },
      {
        name: "At alpha=0.5 equals half of MAE",
        code: `import numpy as np
yt = np.array([1.0, 4.0, 9.0]); yp = np.array([2.0, 2.0, 5.0])
assert abs(mean_pinball_loss(yt, yp, 0.5) - 0.5 * np.mean(np.abs(yt - yp))) < 1e-12`,
      },
      {
        name: "Returns zero for exact predictions",
        code: `assert mean_pinball_loss([1.0, 2.0], [1.0, 2.0], 0.9) == 0.0`,
      },
      {
        name: "Penalizes under-predictions at alpha=0.9 nine times more than over-predictions",
        code: `assert abs(mean_pinball_loss([10.0], [9.0], 0.9) / mean_pinball_loss([10.0], [11.0], 0.9) - 9.0) < 1e-12`,
      },
      {
        name: "Handles boundary alpha=0.0 and alpha=1.0",
        code: `assert abs(mean_pinball_loss([10.0], [8.0], 0.0) - 0.0) < 1e-12
assert abs(mean_pinball_loss([10.0], [8.0], 1.0) - 2.0) < 1e-12`,
      },
      {
        name: "Accepts integer sequences",
        code: `assert abs(mean_pinball_loss([5], [3], 0.25) - 0.5) < 1e-12`,
      },
      {
        name: "Handles negative targets and predictions",
        code: `assert abs(mean_pinball_loss([-5.0], [-2.0], 0.2) - 2.4) < 1e-12`,
      },
      {
        name: "Nonnegative everywhere",
        code: `assert mean_pinball_loss([-10.0, 20.0], [5.0, -5.0], 0.1) >= 0.0`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(mean_pinball_loss([1.0], [2.0], 0.5), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
yt = np.array([1.0]); yp = np.array([2.0])
_ = mean_pinball_loss(yt, yp, 0.5)
assert yt[0] == 1.0 and yp[0] == 2.0`,
      },
      {
        name: "Additional: pinball behavior edge 1",
        code: `assert mean_pinball_loss([1,2,3],[1,2,3],0.5)==0.0`,
      },
      {
        name: "Additional: pinball behavior edge 2",
        code: `assert abs(mean_pinball_loss([0],[1],0.5) - 0.5) < 1e-12`
      },
      {
        name: "Additional: pinball behavior edge 3",
        code: `assert abs(mean_pinball_loss([1],[0],0.5) - 0.5) < 1e-12`
      },
      {
        name: "Additional: pinball behavior edge 4",
        code: `assert mean_pinball_loss([0,0],[1,-1],0.5)==0.5`,
      },
      {
        name: "Additional: pinball behavior edge 5",
        code: `assert isinstance(mean_pinball_loss([1],[1],0.5),float)`,
      },
      {
        name: "Additional: pinball behavior edge 6",
        code: `assert mean_pinball_loss([1,1],[1,2],0.9)>0.0`,
      },
      {
        name: "Additional: pinball behavior edge 7",
        code: `assert mean_pinball_loss([1,1],[1,0],0.1)>0.0`,
      },
      {
        name: "Additional: pinball behavior edge 8",
        code: `y=[1,2]; p=[1,3]; mean_pinball_loss(y,p,0.5); assert y==[1,2] and p==[1,3]`,
      },
      {
        name: "Additional: pinball behavior edge 9",
        code: `assert 0.0<=mean_pinball_loss([1,2],[2,1],0.25)<=1.0`,
      },
      {
        name: "Additional: pinball behavior edge 10",
        code: `assert mean_pinball_loss([5],[5],0.0)==0.0`,
      },
    ],
    hints: ["Compute err = y_true - y_pred and take np.maximum(alpha * err, (alpha - 1.0) * err)."],
  },
  {
    id: 119,
    title: "Balanced Accuracy Score",
    topic: "Metrics",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["metrics", "classification", "imbalanced"],
    prerequisites: [14, 54],
    learningGoal: "Compute unweighted mean recall across true classes observed in y_true.",
    prompt: "Raw accuracy looks deceptively strong whenever one majority class accounts for 95% of labels; Balanced Accuracy avoids that trap by averaging recall equally across every ground-truth class present in `y_true`.\n\nImplement `balanced_accuracy(y_true, y_pred)` for nonempty equal-length sequences returning the unweighted mean of per-class recalls across all distinct classes occurring in `y_true`, without mutating inputs.",
    constraints: ["y_true and y_pred are nonempty equal-length sequences of hashable labels.", "Return Python float in [0.0, 1.0].", "Do not mutate inputs."],
    signature: "balanced_accuracy(y_true, y_pred)",
    example: "Input:  y_true = [0, 0, 0, 0, 1], y_pred = [0, 0, 0, 0, 0]\nOutput: 0.5   # class 0 recall = 1.0, class 1 recall = 0.0 -> avg = 0.5",
    runSnippet: "balanced_accuracy([0, 0, 0, 0, 1], [0, 0, 0, 0, 0])",
    starterCode: `def balanced_accuracy(y_true, y_pred):
    raise NotImplementedError
`,
    referenceSolution: `def balanced_accuracy(y_true, y_pred):
    totals = {}
    hits = {}
    for yt, yp in zip(y_true, y_pred):
        totals[yt] = totals.get(yt, 0) + 1
        if yt == yp:
            hits[yt] = hits.get(yt, 0) + 1
    recalls = [hits.get(c, 0) / count for c, count in totals.items()]
    return float(sum(recalls) / len(recalls))
`,
    explanation: "Count total occurrences and exact hits per class present in y_true, compute hits/total per class, and return their arithmetic mean.",
    complexity: "Time O(n), Space O(K)",
    commonMistakes: ["Including hallucinated classes from y_pred that have 0 true observations.", "Computing overall weighted accuracy instead of macro-recall."],
    tests: [
      {
        name: "Exposes majority-class collapse on imbalanced binary labels",
        code: `assert balanced_accuracy([0, 0, 0, 0, 1], [0, 0, 0, 0, 0]) == 0.5`,
      },
      {
        name: "Equals standard accuracy when true classes have equal support",
        code: `assert abs(balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 0]) - 0.5) < 1e-12`,
      },
      {
        name: "Handles multiclass string labels cleanly",
        code: `assert abs(balanced_accuracy(["a", "a", "b", "c"], ["a", "x", "b", "x"]) - ((0.5 + 1.0 + 0.0) / 3.0)) < 1e-12`,
      },
      {
        name: "Does not penalize unseen predicted-only classes",
        code: `assert abs(balanced_accuracy(["a", "a"], ["a", "z"]) - 0.5) < 1e-12`,
      },
      {
        name: "Returns 1.0 for perfect predictions",
        code: `assert balanced_accuracy([1, 2, 3], [1, 2, 3]) == 1.0`,
      },
      {
        name: "Returns 0.0 when every prediction is wrong",
        code: `assert balanced_accuracy([0, 1], [1, 0]) == 0.0`,
      },
      {
        name: "Handles single-class ground truth cleanly",
        code: `assert abs(balanced_accuracy([7, 7, 7, 7], [7, 7, 0, 7]) - 0.75) < 1e-12`,
      },
      {
        name: "Respects binary label flipping symmetrically",
        code: `a = balanced_accuracy([1, 1, 0], [1, 0, 0])
b = balanced_accuracy([0, 0, 1], [0, 1, 1])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(balanced_accuracy([0, 1], [0, 1]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `yt = [0, 1]; yp = [0, 0]
_ = balanced_accuracy(yt, yp)
assert yt == [0, 1] and yp == [0, 0]`,
      },
      {
        name: "Additional: balanced accuracy perfect multiclass prediction",
        code: `assert balanced_accuracy([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0`,
      },
      {
        name: "Additional: balanced accuracy majority-class collapse yields 1/C",
        code: `assert abs(balanced_accuracy([0, 0, 0, 0, 1, 2], [0, 0, 0, 0, 0, 0]) - 1.0 / 3.0) < 1e-12`,
      },
      {
        name: "Additional: balanced accuracy ignores sample class imbalance",
        code: `assert abs(balanced_accuracy([0]*9 + [1], [0]*9 + [0]) - 0.5) < 1e-12`,
      },
      {
        name: "Additional: balanced accuracy zero on all wrong binary predictions",
        code: `assert balanced_accuracy([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0`,
      },
      {
        name: "Additional: balanced accuracy supports string labels cleanly",
        code: `assert abs(balanced_accuracy(["cat", "cat", "dog", "bird"], ["cat", "dog", "dog", "cat"]) - (0.5 + 1.0 + 0.0) / 3.0) < 1e-12`,
      },
      {
        name: "Additional: balanced accuracy handles single class present",
        code: `assert balanced_accuracy([5, 5, 5], [5, 5, 4]) == 2.0 / 3.0`,
      },
      {
        name: "Additional: balanced accuracy penalizes false predicted labels only via missed true class",
        code: `assert abs(balanced_accuracy([0, 1], [0, 2]) - 0.5) < 1e-12`,
      },
      {
        name: "Additional: balanced accuracy permutation invariance across sample ordering",
        code: `y1 = [0, 1, 2, 0, 1]; p1 = [0, 2, 2, 1, 1]
assert abs(balanced_accuracy(y1, p1) - balanced_accuracy(list(reversed(y1)), list(reversed(p1)))) < 1e-12`,
      },
      {
        name: "Additional: balanced accuracy bounds always lie in [0, 1]",
        code: `val = balanced_accuracy([0, 1, 2, 3], [1, 2, 3, 0])
assert 0.0 <= val <= 1.0 and isinstance(val, float)`,
      },
      {
        name: "Additional: balanced accuracy preserves input lists unchanged",
        code: `yt = ["x", "y"]; yp = ["x", "x"]
_ = balanced_accuracy(yt, yp)
assert yt == ["x", "y"] and yp == ["x", "x"]`,
      },
    ],
    hints: ["Compute recall = hits[c] / count[c] strictly over classes c occurring in y_true, then average."],
  },
  {
    id: 120,
    title: "Language Model Perplexity from Log-Probs",
    topic: "Metrics",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["nlp", "llm", "perplexity"],
    prerequisites: [31],
    learningGoal: "Convert average token negative log-likelihood into effective branching factor perplexity.",
    prompt: "Perplexity (`PPL = exp(-mean(log_probs))`) measures how surprised a language model is across held-out text tokens, interpreted intuitively as the effective number of equally likely choices at each token.\n\nImplement `perplexity_from_log_probs(log_probs)` for a nonempty 1D sequence of natural log-probabilities returning perplexity as a Python float without mutating `log_probs`.",
    constraints: ["log_probs is a nonempty 1D sequence of finite non-positive natural log-probabilities.", "Return Python float >= 1.0.", "Do not mutate log_probs."],
    signature: "perplexity_from_log_probs(log_probs)",
    example: "Input:  log_probs = [-math.log(2.0), -math.log(2.0)]\nOutput: 2.0",
    runSnippet: "perplexity_from_log_probs([-0.69314718, -0.69314718])",
    starterCode: `import numpy as np

def perplexity_from_log_probs(log_probs):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def perplexity_from_log_probs(log_probs):
    lp = np.asarray(log_probs, dtype=float)
    return float(np.exp(-np.mean(lp)))
`,
    explanation: "Average the natural log-probabilities, negate to get cross-entropy, and exponentiate via np.exp.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Exponentiating individual log_probs first before averaging instead of exp(-mean(log_probs))."],
    tests: [
      {
        name: "Matches uniform 2-choice branching perplexity",
        code: `import math
assert abs(perplexity_from_log_probs([-math.log(2.0), -math.log(2.0)]) - 2.0) < 1e-12`,
      },
      {
        name: "Returns 1.0 for certain predictions (log_prob == 0)",
        code: `assert perplexity_from_log_probs([0.0, 0.0, 0.0]) == 1.0`,
      },
      {
        name: "Equals geometric inverse of probabilities",
        code: `import math
p = [0.5, 0.25, 0.25]
assert abs(perplexity_from_log_probs([math.log(x) for x in p]) - ((1 / (0.5 * 0.25 * 0.25)) ** (1/3))) < 1e-12`,
      },
      {
        name: "Matches vocab size V for uniform distribution across V classes",
        code: `import math
assert abs(perplexity_from_log_probs([-math.log(10.0)] * 5) - 10.0) < 1e-12`,
      },
      {
        name: "Handles single token cleanly",
        code: `import math
assert abs(perplexity_from_log_probs([-math.log(4.0)]) - 4.0) < 1e-12`,
      },
      {
        name: "Increases strictly as log probabilities become more negative",
        code: `assert perplexity_from_log_probs([-2.0, -1.0]) > perplexity_from_log_probs([-1.0, -0.5])`,
      },
      {
        name: "Accepts NumPy arrays",
        code: `import math, numpy as np
assert abs(perplexity_from_log_probs(np.array([-math.log(3.0)])) - 3.0) < 1e-12`,
      },
      {
        name: "Insensitive to token ordering",
        code: `assert abs(perplexity_from_log_probs([-0.2, -1.5, -0.7]) - perplexity_from_log_probs([-1.5, -0.7, -0.2])) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(perplexity_from_log_probs([-1.0]), float)`,
      },
      {
        name: "Does not mutate input",
        code: `import numpy as np
lp = np.array([-0.5, -1.0])
_ = perplexity_from_log_probs(lp)
assert np.array_equal(lp, [-0.5, -1.0])`,
      },
      {
        name: "Additional: perplexity unit probability gives 1.0",
        code: `assert perplexity_from_log_probs([0.0, 0.0, 0.0]) == 1.0`,
      },
      {
        name: "Additional: perplexity uniform K-way distribution equals K",
        code: `import math
assert abs(perplexity_from_log_probs([-math.log(5.0)] * 4) - 5.0) < 1e-12`,
      },
      {
        name: "Additional: perplexity geometric mean across distinct log-probs",
        code: `import math
# exp(-(-1 - 3)/2) = exp(2)
assert abs(perplexity_from_log_probs([-1.0, -3.0]) - math.exp(2.0)) < 1e-12`,
      },
      {
        name: "Additional: perplexity strictly increases as log-probabilities become more negative",
        code: `assert perplexity_from_log_probs([-0.5, -0.5]) < perplexity_from_log_probs([-1.5, -1.5])`,
      },
      {
        name: "Additional: perplexity accepts numpy array input cleanly",
        code: `import numpy as np
assert abs(perplexity_from_log_probs(np.array([-2.0, -2.0])) - np.exp(2.0)) < 1e-12`,
      },
      {
        name: "Additional: perplexity single-token exact formula",
        code: `import math
assert abs(perplexity_from_log_probs([-1.25]) - math.exp(1.25)) < 1e-12`,
      },
      {
        name: "Additional: perplexity handles tiny negative underflow-safe values cleanly",
        code: `assert abs(perplexity_from_log_probs([-1e-9, -1e-9]) - 1.0) < 1e-8`,
      },
      {
        name: "Additional: perplexity permutation invariance across sequence",
        code: `assert abs(perplexity_from_log_probs([-0.2, -1.8, -0.7]) - perplexity_from_log_probs([-0.7, -0.2, -1.8])) < 1e-12`,
      },
      {
        name: "Additional: perplexity handles moderately confident tokens stably without overflow",
        code: `import math
assert abs(perplexity_from_log_probs([-10.0, -20.0]) - math.exp(15.0)) < 1e-6`,
      },
      {
        name: "Additional: perplexity returns Python float >= 1.0",
        code: `val = perplexity_from_log_probs([-0.3, -0.9])
assert isinstance(val, float) and val >= 1.0`,
      },
    ],
    hints: ["Compute float(np.exp(-np.mean(log_probs)))."],
  },
  {
    id: 121,
    title: "Micro-F1 Across Multiclass Predictions",
    topic: "Metrics",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["metrics", "classification", "f1"],
    prerequisites: [54],
    learningGoal: "Pool global TP, FP, and FN counts across classes to compute Micro-F1.",
    prompt: "Micro-F1 aggregates true positives, false positives, and false negatives globally across all classes inside a specified label set before calculating a single overall F1 score.\n\nImplement `micro_f1(y_true, y_pred, labels)` accumulating total TP, FP, and FN over every class in `labels`, returning `2*TP / (2*TP + FP + FN)` (`0.0` when `2*TP + FP + FN == 0`) without mutating inputs.",
    constraints: ["y_true and y_pred are equal-length sequences; labels contains distinct candidate classes.", "Return Python float in [0.0, 1.0].", "Do not mutate inputs."],
    signature: "micro_f1(y_true, y_pred, labels)",
    example: "Input:  y_true = [\"a\", \"a\", \"b\"], y_pred = [\"a\", \"b\", \"b\"], labels = [\"a\", \"b\"]\nOutput: 0.6666666666666666",
    runSnippet: "micro_f1([\"a\", \"a\", \"b\", \"c\"], [\"a\", \"b\", \"b\", \"c\"], [\"a\", \"b\", \"c\"])",
    starterCode: `def micro_f1(y_true, y_pred, labels):
    raise NotImplementedError
`,
    referenceSolution: `def micro_f1(y_true, y_pred, labels):
    tp = fp = fn = 0
    for lbl in labels:
        for yt, yp in zip(y_true, y_pred):
            if yt == lbl and yp == lbl:
                tp += 1
            elif yp == lbl and yt != lbl:
                fp += 1
            elif yt == lbl and yp != lbl:
                fn += 1
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else float((2.0 * tp) / denom)
`,
    explanation: "Sum TP, FP, FN globally across all classes in labels and evaluate 2*TP / (2*TP + FP + FN) once.",
    complexity: "Time O(|labels| * n), Space O(1)",
    commonMistakes: ["Averaging per-class F1 scores (Macro-F1) instead of pooling counts (Micro-F1)."],
    tests: [
      {
        name: "Matches overall accuracy when labels cover every prediction and truth value",
        code: `assert abs(micro_f1(["a", "a", "b"], ["a", "b", "b"], ["a", "b"]) - (2.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Differs cleanly from Macro-F1 under class imbalance",
        code: `yt = ["maj"] * 8 + ["min"] * 2
yp = ["maj"] * 10
assert abs(micro_f1(yt, yp, ["maj", "min"]) - 0.8) < 1e-12`,
      },
      {
        name: "Restricts evaluation strictly to specified label subset",
        code: `yt = ["a", "ignore"]; yp = ["a", "a"]
# Only label "a": TP=1, FP=1, FN=0 -> F1 = 2 / 3
assert abs(micro_f1(yt, yp, ["a"]) - (2.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Returns zero when denominator is zero",
        code: `assert micro_f1([], [], ["a"]) == 0.0
assert micro_f1(["x"], ["y"], ["a"]) == 0.0`,
      },
      {
        name: "Returns 1.0 on exact match",
        code: `assert micro_f1([0, 1, 2], [0, 1, 2], [0, 1, 2]) == 1.0`,
      },
      {
        name: "Handles empty labels sequence cleanly",
        code: `assert micro_f1(["a"], ["a"], []) == 0.0`,
      },
      {
        name: "Handles integer and negative labels cleanly",
        code: `assert abs(micro_f1([-1, 0, -1], [-1, -1, 0], [-1, 0]) - (1.0 / 3.0)) < 1e-12`,
      },
      {
        name: "Unaffected by ordering inside labels",
        code: `assert micro_f1([0, 1, 1], [0, 0, 1], [0, 1]) == micro_f1([0, 1, 1], [0, 0, 1], [1, 0])`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(micro_f1([1], [1], [1]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `yt = ["a"]; yp = ["a"]; lbl = ["a"]
_ = micro_f1(yt, yp, lbl)
assert yt == ["a"] and yp == ["a"] and lbl == ["a"]`,
      },
      {
        name: "Additional: micro F1 behavior edge 1",
        code: `assert micro_f1([0,1],[0,1],[0,1])==1.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 2",
        code: `assert micro_f1([0,1],[1,0],[0,1])==0.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 3",
        code: `assert abs(micro_f1(["a","b"],["a","a"],["a","b"]) - 0.5) < 1e-12`
      },
      {
        name: "Additional: micro F1 behavior edge 4",
        code: `assert micro_f1([],[],["a"])==0.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 5",
        code: `assert micro_f1(["a"],["x"],["a"])==0.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 6",
        code: `y=["a","b"]; p=["a","b"]; l=["a","b"]; micro_f1(y,p,l); assert y==["a","b"]`,
      },
      {
        name: "Additional: micro F1 behavior edge 7",
        code: `assert isinstance(micro_f1([1],[1],[1]),float)`,
      },
      {
        name: "Additional: micro F1 behavior edge 8",
        code: `assert micro_f1([0,1,1],[0,0,1],[0,1])==2.0/3.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 9",
        code: `assert micro_f1([1,2],[1,2],[1,2,3])==1.0`,
      },
      {
        name: "Additional: micro F1 behavior edge 10",
        code: `assert micro_f1([0,1],[0,1],[])==0.0`,
      },
    ],
    hints: ["Sum global TP, FP, FN over all labels before dividing 2 * TP by (2 * TP + FP + FN)."],
  },
]
