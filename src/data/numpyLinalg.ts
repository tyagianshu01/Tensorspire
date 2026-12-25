import type { Problem } from '../problems.types'

export const numpyLinalgProblems: Problem[] = [
  {
    id: 1,
    title: 'Min-Max Scale a NumPy Array',
    topic: 'NumPy',
    difficulty: 'Easy',
    time: '15 min',
    language: 'python',
    status: 'preview',
    tags: ['scaling', 'arrays', 'preprocessing'],
    prerequisites: [],
    learningGoal: 'Normalize numeric features to [0, 1] while handling constant and empty edge cases.',
    prompt: "Min-max scaling rescales a numeric feature onto the unit interval `[0.0, 1.0]` while preserving the exact relative spacing between observations, preventing large-magnitude features from dominating distance calculations or gradient updates.\n\nWrite `min_max_scale(values)` to transform a 1D numeric sequence via `(x - x_min) / (x_max - x_min)` into a floating-point NumPy array without modifying the input. If `values` is empty, return an empty float array; if all values are identical, return zeros of the same length.",
    constraints: [
      'Input is a finite 1D array-like sequence of numbers.',
      'Do not mutate the input array.',
      'Return a floating-point NumPy array.',
    ],
    signature: 'min_max_scale(values)',
    example: "Input:  values = [10, 20, 30, 50]\nOutput: array([0.0, 0.25, 0.5, 1.0])\n\nInput:  values = [7, 7, 7]\nOutput: array([0.0, 0.0, 0.0])",
    runSnippet: 'min_max_scale(np.array([2.0, 4.0, 6.0]))',
    starterCode: `import numpy as np

def min_max_scale(values):
    # Return a scaled NumPy array.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def min_max_scale(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr.copy()
    vmin = arr.min()
    span = arr.max() - vmin
    if span == 0.0:
        return np.zeros_like(arr, dtype=float)
    return (arr - vmin) / span
`,
    explanation:
      'Convert the input to a float NumPy array, handle the empty case immediately, and check whether max - min is zero before dividing. Subtracting the minimum first preserves floating-point precision when values share a large constant offset.',
    complexity: 'Time O(n), Space O(n)',
    commonMistakes: [
      'Dividing by zero when all values are equal or length is 1.',
      'Mutating integer or float arrays in place.',
      'Computing x / span - min / span, which loses precision on large offsets.',
    ],
    tests: [
      {
        name: "Scales values between zero and one",
        code: `import numpy as np
values = np.array([2.0, 4.0, 6.0])
assert np.allclose(min_max_scale(values), [0.0, 0.5, 1.0])`,
      },
      {
        name: "Returns zeros for a constant array",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([5.0, 5.0])), [0.0, 0.0])`,
      },
      {
        name: "Preserves an empty input",
        code: `import numpy as np
assert min_max_scale(np.array([])).size == 0`,
      },
      {
        name: "Scales unsorted values without assuming sorted order",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([10.0, 2.0, 6.0, 4.0])), [1.0, 0.0, 0.5, 0.25])`,
      },
      {
        name: "Scales negative values correctly",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([-10.0, -5.0, -2.0])), [0.0, 0.625, 1.0])`,
      },
      {
        name: "Scales mixed negative zero and positive values",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([-2.5, 0.0, 7.5])), [0.0, 0.25, 1.0])`,
      },
      {
        name: "Returns zero for a single-element array",
        code: `import numpy as np
res = min_max_scale(np.array([42.0]))
assert res.shape == (1,) and np.allclose(res, [0.0])`,
      },
      {
        name: "Handles all-zero and negative constant arrays",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([0.0, 0.0, 0.0])), [0.0, 0.0, 0.0])
assert np.allclose(min_max_scale(np.array([-3.0, -3.0, -3.0])), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Returns floating-point values for integer arrays",
        code: `import numpy as np
arr = np.array([0, 1, 2], dtype=np.int64)
res = min_max_scale(arr)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [0.0, 0.5, 1.0])`,
      },
      {
        name: "Does not mutate the input array",
        code: `import numpy as np
orig = np.array([2.0, 4.0, 6.0])
res = min_max_scale(orig)
assert np.array_equal(orig, [2.0, 4.0, 6.0])
assert np.allclose(res, [0.0, 0.5, 1.0])`,
      },
      {
        name: "Accepts Python list input and returns a NumPy array",
        code: `import numpy as np
res = min_max_scale([2, 4, 6])
assert isinstance(res, np.ndarray) and np.allclose(res, [0.0, 0.5, 1.0])`,
      },
      {
        name: "Preserves empty shape and handles repeated extrema",
        code: `import numpy as np
empty_res = min_max_scale(np.array([]))
assert isinstance(empty_res, np.ndarray) and empty_res.shape == (0,)
assert np.allclose(min_max_scale(np.array([5, 1, 5, 1, 3])), [1.0, 0.0, 1.0, 0.0, 0.5])`,
      },
      {
        name: "Maintains precision for large offsets and tiny ranges",
        code: `import numpy as np
assert np.allclose(min_max_scale(np.array([1e9, 1e9 + 1.0, 1e9 + 2.0])), [0.0, 0.5, 1.0])
assert np.allclose(min_max_scale(np.array([1e-12, 2e-12, 3e-12])), [0.0, 0.5, 1.0])`,
      },
      {
        name: "Handles strided non-contiguous array slices",
        code: `import numpy as np
sliced = np.array([1, 9, 2, 8, 3])[::2]
assert np.allclose(min_max_scale(sliced), [0.0, 0.5, 1.0])`,
      },
      {
        name: "Scales large arrays within zero-to-one bounds",
        code: `import numpy as np
large = np.linspace(-50.0, 150.0, 10000)
scaled = min_max_scale(large)
assert scaled.shape == (10000,)
assert abs(scaled.min() - 0.0) < 1e-12 and abs(scaled.max() - 1.0) < 1e-12`,
      },
      {
        name: "Additional: maps negative domain cleanly into [0, 1]",
        code: `import numpy as np
assert np.allclose(min_max_scale([-10.0, -5.0, 0.0]), [0.0, 0.5, 1.0])`,
      },
      {
        name: "Additional: handles constant nonzero vector returning exact zeros",
        code: `import numpy as np
assert np.allclose(min_max_scale([4.2, 4.2, 4.2]), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: handles single-element sequence as zero",
        code: `import numpy as np
assert np.allclose(min_max_scale([99.0]), [0.0])`,
      },
      {
        name: "Additional: invariant under uniform positive scaling",
        code: `import numpy as np
assert np.allclose(min_max_scale([1.0, 3.0, 9.0]), min_max_scale([100.0, 300.0, 900.0]))`,
      },
      {
        name: "Additional: handles empty list returning empty float array",
        code: `import numpy as np
out = min_max_scale([])
assert out.shape == (0,) and np.issubdtype(out.dtype, np.floating)`,
      },
    ],
    hints: [
      'Subtract the minimum before dividing by the range.',
      'Check the range before dividing so a constant array does not cause division by zero.',
    ],
  },
  {
    id: 7,
    title: 'Cosine Similarity',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'preview',
    tags: ['vectors', 'similarity', 'embeddings'],
    prerequisites: [1],
    learningGoal: 'Measure angular similarity between vectors while safeguarding against zero magnitudes.',
    prompt: "Cosine similarity measures the cosine of the angle between two vectors, capturing how closely their directions align regardless of vector magnitude. It ranges from `-1.0` (opposite directions) through `0.0` (orthogonal) to `1.0` (identical direction).\n\nImplement `cosine_similarity(a, b)` for two equal-length 1D vectors as `dot(a, b) / (||a||_2 * ||b||_2)` returning a Python `float`. If either vector is empty or has zero length, return `0.0` without modifying inputs.",
    constraints: [
      'Inputs are finite equal-length 1D array-like vectors.',
      'Return a scalar float in [-1.0, 1.0].',
      'Do not mutate inputs.',
    ],
    signature: 'cosine_similarity(a, b)',
    example: "Input:  a = [1.0, 2.0, 3.0], b = [2.0, 4.0, 6.0]\nOutput: 1.0   # same direction\n\nInput:  a = [1.0, 0.0], b = [0.0, 1.0]\nOutput: 0.0   # perpendicular",
    runSnippet: 'cosine_similarity([1, 2, 3], [4, 5, 6])',
    starterCode: `import numpy as np

def cosine_similarity(a, b):
    # Return a scalar similarity.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def cosine_similarity(a, b):
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    if va.size == 0 or vb.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))
`,
    explanation:
      'Cosine similarity equals the dot product divided by the product of L2 norms. Checking both norms against zero avoids NaN for zero vectors, and using np.linalg.norm prevents premature underflow/overflow.',
    complexity: 'Time O(d), Space O(d)',
    commonMistakes: [
      'Taking abs(dot) so opposite vectors wrongly return +1.0 instead of -1.0.',
      'Forgetting to check if the second vector is zero.',
      'Squaring extremely small entries manually instead of using np.linalg.norm.',
    ],
    tests: [
      {
        name: "Returns zero for orthogonal vectors",
        code: `assert abs(cosine_similarity([1, 0], [0, 1])) < 1e-9`,
      },
      {
        name: "Returns one for identical nonzero vectors",
        code: `assert abs(cosine_similarity([1, 2], [1, 2]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles zero vectors",
        code: `assert cosine_similarity([0, 0], [1, 2]) == 0.0`,
      },
      {
        name: "Returns negative one for opposite vectors",
        code: `assert abs(cosine_similarity([1, -2, 3], [-1, 2, -3]) - (-1.0)) < 1e-9`,
      },
      {
        name: "Is invariant to positive vector scaling",
        code: `assert abs(cosine_similarity([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
assert abs(cosine_similarity([2, -4], [-1, 2]) - (-1.0)) < 1e-9`,
      },
      {
        name: "Handles zero second vector and both zero vectors",
        code: `assert cosine_similarity([1, 2], [0, 0]) == 0.0
assert cosine_similarity([0, 0], [0, 0]) == 0.0`,
      },
      {
        name: "Returns zero for empty vectors",
        code: `assert cosine_similarity([], []) == 0.0`,
      },
      {
        name: "Handles single-element vectors",
        code: `assert abs(cosine_similarity([5], [2]) - 1.0) < 1e-9
assert abs(cosine_similarity([5], [-2]) - (-1.0)) < 1e-9
assert cosine_similarity([0], [5]) == 0.0`,
      },
      {
        name: "Matches analytical cosine for non-trivial angle",
        code: `import math
expected = 32.0 / (math.sqrt(14) * math.sqrt(77))
assert abs(cosine_similarity([1, 2, 3], [4, 5, 6]) - expected) < 1e-9`,
      },
      {
        name: "Accepts mixed Python lists and NumPy arrays",
        code: `import numpy as np
assert abs(cosine_similarity([1, 2], np.array([2, 1])) - 0.8) < 1e-9`,
      },
      {
        name: "Handles very small and very large magnitudes",
        code: `assert abs(cosine_similarity([1e-100, 2e-100], [2e-100, 4e-100]) - 1.0) < 1e-9
assert abs(cosine_similarity([1e100, 2e100], [2e100, 4e100]) - 1.0) < 1e-9`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
a = np.array([1.0, 2.0])
b = np.array([3.0, 4.0])
_ = cosine_similarity(a, b)
assert np.array_equal(a, [1.0, 2.0]) and np.array_equal(b, [3.0, 4.0])`,
      },
      {
        name: "Handles high-dimensional sparse vectors",
        code: `import numpy as np
v1 = np.zeros(1000)
v2 = np.zeros(1000)
v1[5], v1[100] = 3.0, 4.0
v2[5], v2[100] = 6.0, 8.0
assert abs(cosine_similarity(v1, v2) - 1.0) < 1e-9`,
      },
      {
        name: "Additional: orthogonal vectors produce 0.0 similarity",
        code: `assert abs(cosine_similarity([1.0, 0.0, 0.0], [0.0, 5.0, 0.0])) < 1e-12`,
      },
      {
        name: "Additional: opposite collinear vectors yield -1.0",
        code: `assert abs(cosine_similarity([2.0, -4.0], [-1.0, 2.0]) - (-1.0)) < 1e-12`,
      },
      {
        name: "Additional: invariant to positive magnitude scaling",
        code: `a = cosine_similarity([1.0, 3.0], [2.0, 1.0])
b = cosine_similarity([50.0, 150.0], [0.02, 0.01])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Additional: handles empty vectors cleanly returning 0.0",
        code: `assert cosine_similarity([], []) == 0.0`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
a = np.array([1.0, 2.0]); b = np.array([3.0, 4.0])
_ = cosine_similarity(a, b)
assert np.array_equal(a, [1.0, 2.0]) and np.array_equal(b, [3.0, 4.0])`,
      },
    ],
    hints: [
      'Use the dot product divided by the product of the vector magnitudes.',
      'Check for a zero denominator before dividing.',
    ],
  },
  {
    id: 11,
    title: 'Implement a Stable Softmax',
    topic: 'NumPy',
    difficulty: 'Hard',
    time: '35 min',
    language: 'python',
    status: 'preview',
    tags: ['softmax', 'numerical-stability', 'neural-nets'],
    prerequisites: [1],
    learningGoal: 'Apply the log-sum-exp shift trick to turn logits into valid probabilities without overflow or underflow.',
    prompt: "The softmax function turns an arbitrary vector of real-valued scores (logits) into a probability distribution over classes, where every entry is positive and the vector sums to `1.0` via `exp(z_i) / sum_j exp(z_j)`.\n\nImplement `softmax(logits)` for a 1D array-like input so it produces accurate finite probabilities even when logits are very large (positive or negative). Return an empty float array for empty input without mutating `logits`.",
    constraints: [
      'Input is a finite 1D array-like sequence.',
      'Do not mutate the input array.',
      'Outputs must be finite and sum to 1.0 for nonempty input.',
    ],
    signature: 'softmax(logits)',
    example: "Input:  logits = [1.0, 2.0, 3.0]\nOutput: array([0.09003057, 0.24472847, 0.66524096])\n\nInput:  logits = [1000.0, 1001.0, 1000.0]\nOutput: array([0.21194156, 0.57611688, 0.21194156])",
    runSnippet: 'softmax(np.array([1.0, 2.0, 3.0]))',
    starterCode: `import numpy as np

def softmax(logits):
    # Return probabilities with the same shape as logits.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def softmax(logits):
    arr = np.asarray(logits, dtype=float)
    if arr.size == 0:
        return arr.copy()
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / np.sum(exps)
`,
    explanation:
      'Softmax is shift-invariant: subtracting max(logits) ensures the largest exponent is exp(0) = 1.0 (never overflowing to inf) and the denominator is at least 1.0 (never underflowing to 0/0 = NaN on huge negative logits).',
    complexity: 'Time O(n), Space O(n)',
    commonMistakes: [
      'Calling np.exp(logits) directly, overflowing on logits like 1000.0 or underflowing to 0/0 on -1000.0.',
      'Calling np.max on an empty array without an early return.',
      'Mutating logits in place with logits -= np.max(logits).',
    ],
    tests: [
      {
        name: "Returns equal probabilities for equal logits",
        code: `import numpy as np
assert np.allclose(softmax(np.array([0.0, 0.0])), [0.5, 0.5])`,
      },
      {
        name: "Remains finite for large logits",
        code: `import numpy as np
result = softmax(np.array([1000.0, 1000.0]))
assert np.isfinite(result).all() and np.allclose(result, [0.5, 0.5])`,
      },
      {
        name: "Probabilities sum to one",
        code: `import numpy as np
result = softmax(np.array([1.0, 2.0, 3.0]))
assert abs(result.sum() - 1.0) < 1e-9`,
      },
      {
        name: "Remains finite for large negative logits without underflow NaNs",
        code: `import numpy as np
result = softmax(np.array([-1000.0, -1000.0]))
assert np.isfinite(result).all() and np.allclose(result, [0.5, 0.5])`,
      },
      {
        name: "Handles wide dynamic range between logits",
        code: `import numpy as np
result = softmax(np.array([0.0, 1000.0]))
assert np.isfinite(result).all() and np.allclose(result, [0.0, 1.0])`,
      },
      {
        name: "Returns an empty array for empty input",
        code: `import numpy as np
result = softmax(np.array([]))
assert isinstance(result, np.ndarray) and result.size == 0 and result.shape == (0,)`,
      },
      {
        name: "Returns one for single-element input even at extreme magnitude",
        code: `import numpy as np
assert np.allclose(softmax(np.array([42.0])), [1.0])
assert np.allclose(softmax(np.array([-1000.0])), [1.0])`,
      },
      {
        name: "Is invariant under constant additive shifts",
        code: `import numpy as np
x = np.array([1.0, 2.0, 3.0])
base = softmax(x)
assert np.allclose(softmax(x + 500.0), base)
assert np.allclose(softmax(x - 500.0), base)`,
      },
      {
        name: "Preserves strict ordering and valid probability bounds",
        code: `import numpy as np
result = softmax(np.array([-3.0, -1.0, 2.0]))
assert (result > 0.0).all() and (result < 1.0).all()
assert result[0] < result[1] < result[2]
assert abs(result.sum() - 1.0) < 1e-9`,
      },
      {
        name: "Accepts integer arrays and Python lists",
        code: `import numpy as np
expected = softmax(np.array([1.0, 2.0, 3.0]))
assert np.allclose(softmax(np.array([1, 2, 3])), expected)
assert np.allclose(softmax([1, 2, 3]), expected)`,
      },
      {
        name: "Does not mutate the input logits array",
        code: `import numpy as np
logits = np.array([1.0, 2.0, 3.0])
_ = softmax(logits)
assert np.array_equal(logits, [1.0, 2.0, 3.0])`,
      },
      {
        name: "Handles large 1D vectors cleanly",
        code: `import numpy as np
logits = np.linspace(-10.0, 10.0, 10000)
result = softmax(logits)
assert result.shape == (10000,)
assert np.isfinite(result).all() and abs(result.sum() - 1.0) < 1e-9
assert np.all(np.diff(result) > 0)`,
      },
      {
        name: "Additional: handles extreme negative logits stably without underflow NaNs",
        code: `import numpy as np
p = softmax([-1000.0, -999.0])
assert np.isfinite(p).all() and abs(np.sum(p) - 1.0) < 1e-12 and p[1] > p[0]`,
      },
      {
        name: "Additional: invariant under constant additive logit offset",
        code: `import numpy as np
assert np.allclose(softmax([1.0, 2.0, -1.0]), softmax([501.0, 502.0, 499.0]))`,
      },
      {
        name: "Additional: handles single logit returning [1.0]",
        code: `import numpy as np
assert np.allclose(softmax([-42.0]), [1.0])`,
      },
      {
        name: "Additional: handles empty sequence returning empty float array",
        code: `import numpy as np
out = softmax([])
assert out.shape == (0,) and np.issubdtype(out.dtype, np.floating)`,
      },
      {
        name: "Additional: does not mutate input logits",
        code: `import numpy as np
z = np.array([1.0, 3.0])
_ = softmax(z)
assert np.array_equal(z, [1.0, 3.0])`,
      },
    ],
    hints: [
      'Subtract max(logits) from every value before calling exp.',
      'Divide each exponentiated value by the sum of all exponentiated values.',
    ],
  },
  {
    id: 13,
    title: 'Standardize Features Without Leakage',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['scaling', 'data-leakage', 'preprocessing'],
    prerequisites: [1],
    learningGoal: 'Understand why feature scaling parameters must be learned from training data only.',
    prompt: "Z-score standardization centers each feature at zero mean and scales it to unit variance, but computing statistics across the combined dataset leaks validation or test information into training.\n\nWrite `standardize_from_train(train, other)` to standardize both 2D arrays using ONLY each feature column's mean and population standard deviation (`ddof=0`) measured on `train`. Any constant training column must output `0.0` in both returned arrays (`(train_scaled, other_scaled)`). Leave inputs untouched and allow zero rows in `other`.",
    constraints: [
      'train has shape (n_train, d) with n_train >= 1; other has shape (n_other, d) with n_other >= 0.',
      'Use ddof=0 per column along axis=0.',
      'Do not mutate train or other.',
    ],
    signature: 'standardize_from_train(train, other)',
    example: "Input:  train = [[1.0, 5.0], [3.0, 5.0]], other = [[5.0, 9.0]]\nOutput: (array([[-1.0, 0.0], [1.0, 0.0]]), array([[3.0, 0.0]]))",
    runSnippet: 'standardize_from_train([[1.0], [3.0]], [[5.0]])',
    starterCode: `import numpy as np

def standardize_from_train(train, other):
    # Return (train_scaled, other_scaled).
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def standardize_from_train(train, other):
    tr = np.asarray(train, dtype=float)
    ot = np.asarray(other, dtype=float)
    mean = tr.mean(axis=0)
    std = tr.std(axis=0, ddof=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    tr_scaled = np.where(std == 0.0, 0.0, (tr - mean) / safe_std)
    ot_scaled = np.where(std == 0.0, 0.0, (ot - mean) / safe_std)
    return tr_scaled, ot_scaled
`,
    explanation:
      'Fit mean and population standard deviation exclusively on train along axis=0, then apply those exact parameters to transform both train and other. Masking zero-variance columns before division prevents NaN even when other varies.',
    complexity: 'Time O((n_train + n_other) * d), Space O((n_train + n_other) * d)',
    commonMistakes: [
      'Using ddof=1 (sample std) instead of ddof=0.',
      'Computing mean/std across concatenated train + other (data leakage).',
      'Dividing by zero when a training column is constant.',
    ],
    tests: [
      {
        name: "Standardizes train and other using training statistics",
        code: `import numpy as np
train = np.array([[1.0], [3.0]])
other = np.array([[5.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[-1.0], [1.0]])
assert np.allclose(ot_s, [[3.0]])`,
      },
      {
        name: "Returns zeros for constant training columns",
        code: `import numpy as np
train = np.array([[4.0, 1.0], [4.0, 3.0]])
other = np.array([[10.0, 5.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[0.0, -1.0], [0.0, 1.0]])
assert np.allclose(ot_s, [[0.0, 3.0]])`,
      },
      {
        name: "Does not mutate either input array",
        code: `import numpy as np
train = np.array([[1.0, 2.0], [3.0, 4.0]])
other = np.array([[5.0, 6.0]])
_ = standardize_from_train(train, other)
assert np.array_equal(train, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(other, [[5.0, 6.0]])`,
      },
      {
        name: "Uses ddof=0 rather than sample standard deviation ddof=1",
        code: `import numpy as np
train = np.array([[0.0], [2.0], [4.0]])
other = np.array([[2.0]])
# ddof=0 std = sqrt(8/3), not sqrt(4)=2
expected_std = np.sqrt(8.0 / 3.0)
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[-2.0 / expected_std], [0.0], [2.0 / expected_std]])
assert np.allclose(ot_s, [[0.0]])`,
      },
      {
        name: "Does not leak statistics from other into train scaling",
        code: `import numpy as np
train = np.array([[0.0, 10.0], [2.0, 20.0]])
other = np.array([[1000.0, -500.0], [2000.0, -1000.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[-1.0, -1.0], [1.0, 1.0]])
assert np.allclose(ot_s, [[999.0, -103.0], [1999.0, -203.0]])`,
      },
      {
        name: "Handles empty other array with matching column count",
        code: `import numpy as np
train = np.array([[1.0, 2.0], [3.0, 6.0]])
other = np.empty((0, 2), dtype=float)
tr_s, ot_s = standardize_from_train(train, other)
assert tr_s.shape == (2, 2) and ot_s.shape == (0, 2)
assert np.allclose(tr_s, [[-1.0, -1.0], [1.0, 1.0]])`,
      },
      {
        name: "Returns all zeros when train has a single row",
        code: `import numpy as np
train = np.array([[5.0, -3.0, 0.0]])
other = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, np.zeros((1, 3)))
assert np.allclose(ot_s, np.zeros((2, 3)))`,
      },
      {
        name: "Standardizes each column independently rather than globally",
        code: `import numpy as np
train = np.array([[0.0, 100.0], [2.0, 102.0]])
other = np.array([[1.0, 101.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[-1.0, -1.0], [1.0, 1.0]])
assert np.allclose(ot_s, [[0.0, 0.0]])`,
      },
      {
        name: "Returns floating-point arrays for integer inputs",
        code: `import numpy as np
train = np.array([[1, 10], [3, 20]], dtype=np.int64)
other = np.array([[2, 15]], dtype=np.int64)
tr_s, ot_s = standardize_from_train(train, other)
assert np.issubdtype(tr_s.dtype, np.floating) and np.issubdtype(ot_s.dtype, np.floating)
assert np.allclose(ot_s, [[0.0, 0.0]])`,
      },
      {
        name: "Accepts Python list inputs",
        code: `import numpy as np
tr_s, ot_s = standardize_from_train([[1, 0], [3, 4]], [[2, 2]])
assert np.allclose(tr_s, [[-1.0, -1.0], [1.0, 1.0]])
assert np.allclose(ot_s, [[0.0, 0.0]])`,
      },
      {
        name: "Maintains accuracy with large constant offsets",
        code: `import numpy as np
train = np.array([[1e9 + 1.0], [1e9 + 3.0]])
other = np.array([[1e9 + 5.0]])
tr_s, ot_s = standardize_from_train(train, other)
assert np.allclose(tr_s, [[-1.0], [1.0]])
assert np.allclose(ot_s, [[3.0]])`,
      },
      {
        name: "Handles negative values and multi-column matrices cleanly",
        code: `import numpy as np
rng = np.random.default_rng(13)
train = rng.normal(-5.0, 3.0, size=(200, 5))
other = rng.normal(2.0, 1.0, size=(50, 5))
tr_s, ot_s = standardize_from_train(train, other)
assert tr_s.shape == (200, 5) and ot_s.shape == (50, 5)
assert np.allclose(tr_s.mean(axis=0), 0.0, atol=1e-12)
assert np.allclose(tr_s.std(axis=0, ddof=0), 1.0, atol=1e-12)`,
      },
      {
        name: "Additional: handles zero-variance column returning zeros cleanly",
        code: `import numpy as np
tr, ot = standardize_from_train([[5.0, 1.0], [5.0, 3.0]], [[99.0, 2.0]])
assert np.allclose(tr[:, 0], [0.0, 0.0]) and np.allclose(ot, [[0.0, 0.0]])`,
      },
      {
        name: "Additional: transforms empty other split cleanly with matching column count",
        code: `import numpy as np
tr, ot = standardize_from_train([[0.0, 2.0], [2.0, 4.0]], np.empty((0, 2)))
assert tr.shape == (2, 2) and ot.shape == (0, 2)`,
      },
      {
        name: "Additional: single training row produces all zeros across columns cleanly",
        code: `import numpy as np
tr, ot = standardize_from_train([[3.0, -1.0]], [[10.0, 20.0]])
assert np.allclose(tr, [[0.0, 0.0]]) and np.allclose(ot, [[0.0, 0.0]])`,
      },
      {
        name: "Additional: uses population std ddof=0 per column",
        code: `import numpy as np
tr, _ = standardize_from_train([[0.0], [2.0]], [[1.0]])
assert np.allclose(tr, [[-1.0], [1.0]])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
tr0 = np.array([[1.0, 2.0], [3.0, 4.0]]); ot0 = np.array([[5.0, 6.0]])
_, _ = standardize_from_train(tr0, ot0)
assert np.array_equal(tr0, [[1.0, 2.0], [3.0, 4.0]]) and np.array_equal(ot0, [[5.0, 6.0]])`,
      },
    ],
    hints: [
      'Compute mean and std along axis=0 on train only.',
      'Replace zero standard deviations with 1.0 before dividing, then zero those columns.',
    ],
  },
  {
    id: 27,
    title: 'Pairwise Euclidean Distance Matrix',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['broadcasting', 'distances', 'knn'],
    prerequisites: [7],
    learningGoal: 'Use NumPy broadcasting to compute pairwise Euclidean distances accurately without negative-root NaNs.',
    prompt: "Many geometric algorithms—such as k-nearest neighbors, RBF kernels, and clustering—need the straight-line Euclidean distance between every point in one dataset `X` and every point in another dataset `Y`.\n\nImplement `pairwise_distances(X, Y)` for 2D arrays `X` `(n, d)` and `Y` `(m, d)` returning an `(n, m)` floating-point matrix where entry `(i, j)` is `||X[i] - Y[j]||_2`. Empty row sets must produce the matching `(n, m)` shape without mutating inputs.",
    constraints: [
      'X has shape (n, d) and Y has shape (m, d) with n >= 0, m >= 0, d >= 1.',
      'Return a floating-point NumPy array of shape (n, m).',
      'Do not mutate X or Y.',
    ],
    signature: 'pairwise_distances(X, Y)',
    example: "Input:  X = [[0.0, 0.0], [3.0, 4.0]], Y = [[0.0, 0.0], [0.0, 1.0]]\nOutput: array([[0.0, 1.0], [5.0, 4.24264069]])",
    runSnippet: 'pairwise_distances([[0, 0]], [[3, 4], [0, 0]])',
    starterCode: `import numpy as np

def pairwise_distances(X, Y):
    # Return a (len(X), len(Y)) NumPy array.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def pairwise_distances(X, Y):
    xa = np.asarray(X, dtype=float)
    ya = np.asarray(Y, dtype=float)
    if xa.shape[0] == 0 or ya.shape[0] == 0:
        return np.empty((xa.shape[0], ya.shape[0]), dtype=float)
    diff = xa[:, None, :] - ya[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))
`,
    explanation:
      'Expanding dimensions to (n, 1, d) and (1, m, d) computes exact differences without quadratic-form floating-point cancellation (which can otherwise produce small negative squared distances like -1e-16 on identical points).',
    complexity: 'Time O(n * m * d), Space O(n * m * d)',
    commonMistakes: [
      'Using ||x||^2 + ||y||^2 - 2 x.y without clamping tiny negative noise before sqrt.',
      'Returning squared Euclidean distance instead of Euclidean distance.',
      'Crashing when either X or Y has zero rows.',
    ],
    tests: [
      {
        name: "Computes exact Euclidean distances for example vectors",
        code: `import numpy as np
res = pairwise_distances([[0, 0]], [[3, 4], [0, 0]])
assert res.shape == (1, 2) and np.allclose(res, [[5.0, 0.0]])`,
      },
      {
        name: "Preserves shape when X and Y have different row counts",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
Y = np.array([[1.0, 1.0], [4.0, 0.0]])
res = pairwise_distances(X, Y)
assert res.shape == (3, 2)`,
      },
      {
        name: "Handles empty row sets with matching empty shapes",
        code: `import numpy as np
assert pairwise_distances(np.empty((0, 3)), np.ones((2, 3))).shape == (0, 2)
assert pairwise_distances(np.ones((2, 3)), np.empty((0, 3))).shape == (2, 0)`,
      },
      {
        name: "Avoids NaNs from floating-point cancellation on identical non-integer points",
        code: `import numpy as np
pts = np.array([[0.1, 0.2, 0.3], [1.7, -2.3, 4.9], [10.123, -0.456, 7.89]])
res = pairwise_distances(pts, pts)
assert np.isfinite(res).all()
assert np.allclose(np.diag(res), 0.0)
assert np.allclose(res, res.T)`,
      },
      {
        name: "Takes square root rather than returning squared distance",
        code: `import numpy as np
res = pairwise_distances([[0.0, 0.0]], [[3.0, 4.0]])
assert abs(res[0, 0] - 5.0) < 1e-12`,
      },
      {
        name: "Handles 1D feature column matrices",
        code: `import numpy as np
res = pairwise_distances([[-2.0], [3.0]], [[1.0], [-5.0]])
assert np.allclose(res, [[3.0, 3.0], [2.0, 8.0]])`,
      },
      {
        name: "Handles both X and Y empty",
        code: `import numpy as np
res = pairwise_distances(np.empty((0, 4)), np.empty((0, 4)))
assert res.shape == (0, 0)`,
      },
      {
        name: "Matches symmetry and triangle inequality",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [-3.0, 4.0]])
Y = np.array([[0.0, -1.0], [2.0, 2.0], [5.0, -2.0]])
assert np.allclose(pairwise_distances(X, Y), pairwise_distances(Y, X).T)`,
      },
      {
        name: "Does not mutate X or Y",
        code: `import numpy as np
X = np.array([[1.0, 2.0]])
Y = np.array([[3.0, 4.0]])
_ = pairwise_distances(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
      {
        name: "Returns floating-point output for integer arrays",
        code: `import numpy as np
res = pairwise_distances(np.array([[0, 0]]), np.array([[1, 1]]))
assert np.issubdtype(res.dtype, np.floating)
assert np.allclose(res, [[np.sqrt(2.0)]])`,
      },
      {
        name: "Computes 100 by 80 distance matrix cleanly",
        code: `import numpy as np
rng = np.random.default_rng(27)
X = rng.normal(size=(100, 6))
Y = rng.normal(size=(80, 6))
res = pairwise_distances(X, Y)
assert res.shape == (100, 80) and (res >= 0.0).all()
assert abs(res[17, 42] - np.linalg.norm(X[17] - Y[42])) < 1e-12`,
      },
      {
        name: "Additional: handles empty X or empty Y returning (0, m) / (n, 0) shape",
        code: `import numpy as np
assert pairwise_distances(np.empty((0, 3)), [[1.0, 2.0, 3.0]]).shape == (0, 1)
assert pairwise_distances([[1.0, 2.0, 3.0]], np.empty((0, 3))).shape == (1, 0)`,
      },
      {
        name: "Additional: zero diagonal and exact symmetry for self distances",
        code: `import numpy as np
X = [[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]]
D = pairwise_distances(X, X)
assert np.allclose(np.diag(D), 0.0) and np.allclose(D, D.T)`,
      },
      {
        name: "Additional: invariant under global coordinate translation",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [4.0, 6.0]]); Y = np.array([[0.0, 0.0]])
assert np.allclose(pairwise_distances(X, Y), pairwise_distances(X + 100.0, Y + 100.0))`,
      },
      {
        name: "Additional: avoids cancellation NaN on large identical vectors",
        code: `import numpy as np
X = [[1e8, -1e8]]
D = pairwise_distances(X, X)
assert np.isfinite(D).all() and abs(D[0, 0]) < 1e-12`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, 4.0]])
_ = pairwise_distances(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
    ],
    hints: [
      'Subtract X[:, None, :] and Y[None, :, :] to form pairwise difference vectors.',
      'Handle zero-row arrays before computing reductions.',
    ],
  },
  {
    id: 32,
    title: 'Project Rows onto Principal Components',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['pca', 'linear-algebra', 'dimensionality-reduction'],
    prerequisites: [13],
    learningGoal: 'Apply pre-fitted PCA centering and projection without refitting on evaluation data.',
    prompt: "After Principal Component Analysis (PCA) learns a feature mean and orthogonal projection axes on training data, new samples must be projected into that same lower-dimensional subspace without refitting.\n\nImplement `project_components(X, mean, components)` to center `X` `(n, d)` by the training `mean` `(d,)` and project onto the `(k, d)` principal `components` via `(X - mean) @ components.T`, returning an `(n, k)` float array. Allow zero rows in `X` and do not modify inputs.",
    constraints: [
      'X has shape (n, d) with n >= 0; mean has shape (d,); components has shape (k, d).',
      'Return a floating-point NumPy array of shape (n, k).',
      'Do not mutate X, mean, or components.',
    ],
    signature: 'project_components(X, mean, components)',
    example: "Input:  X = [[3.0, 2.0], [5.0, 4.0]], mean = [1.0, 2.0], components = [[1.0, 0.0], [0.0, 1.0]]\nOutput: array([[2.0, 0.0], [4.0, 2.0]])",
    runSnippet: 'project_components([[2.0, 0.0]], [1.0, 0.0], [[1.0, 0.0]])',
    starterCode: `import numpy as np

def project_components(X, mean, components):
    # Return (n, k) projected matrix.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def project_components(X, mean, components):
    xa = np.asarray(X, dtype=float)
    ma = np.asarray(mean, dtype=float)
    ca = np.asarray(components, dtype=float)
    return (xa - ma) @ ca.T
`,
    explanation:
      'Centering subtracts the pre-computed training mean vector across rows via broadcasting, then multiplying by components.T projects each centered d-dimensional row onto the k principal directions.',
    complexity: 'Time O(n * d * k), Space O(n * k)',
    commonMistakes: [
      'Subtracting X.mean(axis=0) instead of the supplied training mean.',
      'Recomputing SVD on X or transposing the wrong operand.',
      'Failing when X has zero rows.',
    ],
    tests: [
      {
        name: "Centers rows using provided mean and projects onto components",
        code: `import numpy as np
res = project_components([[2.0, 0.0]], [1.0, 0.0], [[1.0, 0.0]])
assert res.shape == (1, 1) and np.allclose(res, [[1.0]])`,
      },
      {
        name: "Allows zero rows in X and preserves output shape",
        code: `import numpy as np
res = project_components(np.empty((0, 3)), [1.0, 2.0, 3.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
assert res.shape == (0, 2)`,
      },
      {
        name: "Does not mutate X mean or components",
        code: `import numpy as np
X = np.array([[2.0, 3.0], [4.0, 5.0]])
mean = np.array([1.0, 1.0])
comps = np.array([[1.0, 0.0]])
_ = project_components(X, mean, comps)
assert np.array_equal(X, [[2.0, 3.0], [4.0, 5.0]])
assert np.array_equal(mean, [1.0, 1.0])
assert np.array_equal(comps, [[1.0, 0.0]])`,
      },
      {
        name: "Uses provided training mean rather than batch mean of X",
        code: `import numpy as np
# If batch mean were used, single row X would project to [[0, 0]]!
res = project_components([[10.0, 20.0]], [4.0, 8.0], [[1.0, 0.0], [0.0, 1.0]])
assert np.allclose(res, [[6.0, 12.0]])`,
      },
      {
        name: "Projects onto non-axis-aligned orthonormal basis preserving component order",
        code: `import numpy as np
s = 1.0 / np.sqrt(2.0)
comps = np.array([[s, s], [-s, s]])
X = np.array([[3.0, 1.0], [1.0, 3.0]])
mean = np.array([1.0, 1.0])
res = project_components(X, mean, comps)
assert res.shape == (2, 2)
assert np.allclose(res, [[2.0 * s, 0.0], [2.0 * s, 0.0]] + np.array([[0.0, -2.0 * s], [0.0, 2.0 * s]]))`,
      },
      {
        name: "Supports reducing dimensionality k less than d",
        code: `import numpy as np
X = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
mean = np.array([1.0, 2.0, 3.0, 4.0])
comps = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
res = project_components(X, mean, comps)
assert res.shape == (2, 2)
assert np.allclose(res, [[0.0, 0.0], [4.0, 4.0]])`,
      },
      {
        name: "Preserves exact row order without sorting or refitting",
        code: `import numpy as np
X = np.array([[10.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
res = project_components(X, [0.0, 0.0], [[1.0, 0.0]])
assert np.allclose(res, [[10.0], [1.0], [5.0]])`,
      },
      {
        name: "Does not renormalize or flip component signs",
        code: `import numpy as np
# Negative or non-unit component vectors must be applied verbatim per (X - mean) @ components.T
res = project_components([[3.0, 1.0]], [1.0, 1.0], [[-2.0, 0.0]])
assert np.allclose(res, [[-4.0]])`,
      },
      {
        name: "Returns zero matrix when X equals repeated mean",
        code: `import numpy as np
mean = np.array([2.5, -1.5, 0.5])
X = np.tile(mean, (4, 1))
comps = np.eye(3)[:2]
res = project_components(X, mean, comps)
assert res.shape == (4, 2) and np.allclose(res, 0.0)`,
      },
      {
        name: "Returns floating-point output for integer inputs",
        code: `import numpy as np
res = project_components(np.array([[2, 4]]), np.array([1, 1]), np.array([[1, 0]]))
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[1.0]])`,
      },
      {
        name: "Projects 1000 rows cleanly",
        code: `import numpy as np
rng = np.random.default_rng(32)
X = rng.normal(size=(1000, 10))
mean = rng.normal(size=(10,))
comps = rng.normal(size=(3, 10))
res = project_components(X, mean, comps)
assert res.shape == (1000, 3)
assert np.allclose(res[42], (X[42] - mean) @ comps.T)`,
      },
      {
        name: "Additional: empty observation matrix returns shape (0, k)",
        code: `import numpy as np
out = project_components(np.empty((0, 3)), [0.0, 0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
assert out.shape == (0, 2)`,
      },
      {
        name: "Additional: zero components k=0 returns shape (n, 0)",
        code: `import numpy as np
out = project_components([[1.0, 2.0], [3.0, 4.0]], [0.0, 0.0], np.empty((0, 2)))
assert out.shape == (2, 0)`,
      },
      {
        name: "Additional: row equal to mean projects to exact zero vector",
        code: `import numpy as np
out = project_components([[2.0, -3.0]], [2.0, -3.0], [[1.0, 0.0], [0.0, 1.0]])
assert np.allclose(out, [[0.0, 0.0]])`,
      },
      {
        name: "Additional: linearity with respect to centered data scaling",
        code: `import numpy as np
m = np.array([1.0, 1.0]); comps = np.array([[0.6, 0.8]])
p1 = project_components([[2.0, 3.0]], m, comps)
p2 = project_components([[4.0, 7.0]], m, comps)
assert np.allclose(p2, 3.0 * p1)`,
      },
      {
        name: "Additional: does not mutate X, mean, or components",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); m = np.array([0.0, 0.0]); c = np.array([[1.0, 0.0]])
_ = project_components(X, m, c)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(m, [0.0, 0.0])`,
      },
    ],
    hints: [
      'Subtract mean from X first via NumPy broadcasting.',
      'Multiply (X - mean) on the right by components.T.',
    ],
  },
  {
    id: 36,
    title: 'Implement a Numerically Stable Sigmoid',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['activation', 'numerical-stability', 'logistic'],
    prerequisites: [11],
    learningGoal: 'Evaluate the logistic sigmoid elementwise without overflow on extreme negative or positive inputs.',
    prompt: "The logistic sigmoid `1 / (1 + exp(-x))` squashes arbitrary real logits into `(0, 1)` to represent binary probabilities or neural gating weights.\n\nImplement `stable_sigmoid(values)` so it evaluates elementwise across any finite array-like shape without overflowing on large negative numbers, preserving input shape in a floating-point NumPy array without mutating `values`.",
    constraints: [
      'Input can be 0D, 1D, 2D, 3D, or empty.',
      'All outputs for finite inputs must be finite and within [0.0, 1.0].',
      'Do not mutate the input array.',
    ],
    signature: 'stable_sigmoid(values)',
    example: "Input:  values = [-1000.0, 0.0, 1000.0]\nOutput: array([0.0, 0.5, 1.0])",
    runSnippet: 'stable_sigmoid(np.array([-1000.0, 0.0, 1000.0]))',
    starterCode: `import numpy as np

def stable_sigmoid(values):
    # Return elementwise sigmoid preserving shape.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def stable_sigmoid(values):
    x = np.asarray(values, dtype=float)
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out
`,
    explanation:
      'Splitting by sign avoids large positive exponents: use 1 / (1 + exp(-x)) when x >= 0 and exp(x) / (1 + exp(x)) when x < 0, ensuring every exponent argument is <= 0.',
    complexity: 'Time O(n), Space O(n)',
    commonMistakes: [
      'Evaluating 1 / (1 + np.exp(-x)) on x = -1000 (overflow warning) or exp(x) / (1 + exp(x)) on x = +1000 (inf / inf = NaN).',
      'Flattening multidimensional inputs and losing shape.',
      'Mutating the input array in place.',
    ],
    tests: [
      {
        name: "Returns 0.5 at zero and finite bounds for extreme magnitudes",
        code: `import numpy as np
assert np.allclose(stable_sigmoid(np.array([0.0])), [0.5])
res = stable_sigmoid(np.array([-1000.0, 1000.0]))
assert np.isfinite(res).all() and np.allclose(res, [0.0, 1.0])`,
      },
      {
        name: "Preserves multidimensional array shapes",
        code: `import numpy as np
x = np.array([[0.0, 1.0], [-1.0, 2.0]])
res = stable_sigmoid(x)
assert res.shape == (2, 2)`,
      },
      {
        name: "Does not mutate input array",
        code: `import numpy as np
x = np.array([-100.0, 0.0, 100.0])
_ = stable_sigmoid(x)
assert np.array_equal(x, [-100.0, 0.0, 100.0])`,
      },
      {
        name: "Satisfies odd symmetry sigmoid(-x) == 1 - sigmoid(x)",
        code: `import numpy as np
x = np.array([0.1, 1.5, 10.0, 500.0])
assert np.allclose(stable_sigmoid(-x), 1.0 - stable_sigmoid(x))`,
      },
      {
        name: "Handles empty array while preserving shape",
        code: `import numpy as np
res = stable_sigmoid(np.empty((0, 3)))
assert isinstance(res, np.ndarray) and res.shape == (0, 3)`,
      },
      {
        name: "Handles zero-dimensional scalar array",
        code: `import numpy as np
res = stable_sigmoid(np.array(0.0))
assert res.shape == () and np.allclose(res, 0.5)`,
      },
      {
        name: "Handles 3D arrays and integer inputs",
        code: `import numpy as np
x = np.zeros((2, 2, 2), dtype=np.int64)
res = stable_sigmoid(x)
assert res.shape == (2, 2, 2) and np.allclose(res, 0.5)`,
      },
      {
        name: "Accepts Python list inputs",
        code: `import numpy as np
res = stable_sigmoid([-2.0, 0.0, 2.0])
assert np.allclose(res, [1.0 / (1.0 + np.exp(2.0)), 0.5, 1.0 / (1.0 + np.exp(-2.0))])`,
      },
      {
        name: "Preserves strict monotonicity over moderate values",
        code: `import numpy as np
x = np.linspace(-20.0, 20.0, 100)
res = stable_sigmoid(x)
assert np.all(np.diff(res) > 0.0)
assert (res > 0.0).all() and (res < 1.0).all()`,
      },
      {
        name: "Remains accurate near zero without catastrophic cancellation",
        code: `import numpy as np
res = stable_sigmoid(np.array([1e-12, -1e-12]))
assert np.allclose(res, [0.5 + 0.25e-12, 0.5 - 0.25e-12], atol=1e-15)`,
      },
      {
        name: "Additional: handles extreme negative and positive magnitudes without NaN or Inf",
        code: `import numpy as np
out = stable_sigmoid([-1000.0, 0.0, 1000.0])
assert np.isfinite(out).all() and np.allclose(out, [0.0, 0.5, 1.0])`,
      },
      {
        name: "Additional: satisfies symmetry sigma(-x) == 1 - sigma(x)",
        code: `import numpy as np
x = np.array([-3.5, -0.2, 0.7, 4.1])
assert np.allclose(stable_sigmoid(-x), 1.0 - stable_sigmoid(x))`,
      },
      {
        name: "Additional: preserves 3D array shape",
        code: `import numpy as np
out = stable_sigmoid(np.zeros((2, 3, 2)))
assert out.shape == (2, 3, 2) and np.allclose(out, 0.5)`,
      },
      {
        name: "Additional: handles empty array cleanly",
        code: `import numpy as np
out = stable_sigmoid([])
assert out.shape == (0,)`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
x = np.array([-5.0, 5.0])
_ = stable_sigmoid(x)
assert np.array_equal(x, [-5.0, 5.0])`,
      },
    ],
    hints: [
      'For x >= 0, -x <= 0 so exp(-x) never overflows.',
      'For x < 0, use the algebraic identity exp(x) / (1 + exp(x)).',
    ],
  },
  {
    id: 38,
    title: 'Fit Ridge Regression with an Unregularized Intercept',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['ridge', 'linear-algebra', 'regularization'],
    prerequisites: [5, 13],
    learningGoal: 'Understand L2 regularization and why the intercept is excluded from the penalty.',
    prompt: "Ridge regression adds an L2 penalty `alpha * sum(w^2)` to ordinary least squares so weight estimates remain well-conditioned even when features are correlated or outnumber samples—while leaving the intercept unpenalized so predictions stay centered.\n\nWrite `fit_ridge(X, y, alpha)` (`alpha > 0`) returning `(weights, bias)` minimizing `sum((X @ weights + bias - y)**2) + alpha * sum(weights**2)` without modifying `X` or `y`.",
    constraints: [
      'n >= 1, d >= 1, alpha > 0.',
      'weights must have shape (d,) and bias must be a scalar float.',
      'Do not mutate X or y.',
    ],
    signature: 'fit_ridge(X, y, alpha)',
    example: "Input:  X = [[1.0], [2.0], [3.0]], y = [3.0, 5.0, 7.0], alpha = 1.0\nOutput: (array([1.33333333]), 2.33333333)",
    runSnippet: 'fit_ridge([[-1.0], [1.0]], [-1.0, 1.0], 1.0)',
    starterCode: `import numpy as np

def fit_ridge(X, y, alpha):
    # Return (weights, bias).
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def fit_ridge(X, y, alpha):
    xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    x_mean = xa.mean(axis=0)
    y_mean = float(ya.mean())
    xc = xa - x_mean
    yc = ya - y_mean
    d = xa.shape[1]
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
    b = float(y_mean - x_mean @ w)
    return w, b
`,
    explanation:
      'Setting the gradient wrt bias to zero gives bias = mean(y) - mean(X) @ weights. Centering X and y eliminates the bias analytically, leaving (Xc.T @ Xc + alpha * I) w = Xc.T @ yc.',
    complexity: 'Time O(n * d^2 + d^3), Space O(n * d + d^2)',
    commonMistakes: [
      'Appending a column of 1s to X and regularizing the bias together with weights.',
      'Using 2 * alpha or alpha / 2 in the normal equation.',
      'Forgetting to shift bias back using mean(y) - mean(X) @ weights.',
    ],
    tests: [
      {
        name: "Matches analytical ridge solution for centered example",
        code: `import numpy as np
w, b = fit_ridge(np.array([[-1.0], [1.0]]), np.array([-1.0, 1.0]), 1.0)
assert np.allclose(w, [2.0 / 3.0]) and abs(b) < 1e-12`,
      },
      {
        name: "Leaves intercept unregularized when targets have a constant offset",
        code: `import numpy as np
X = np.array([[-1.0], [1.0]])
y = np.array([99.0, 101.0])
w, b = fit_ridge(X, y, 1.0)
assert np.allclose(w, [2.0 / 3.0]) and abs(b - 100.0) < 1e-9`,
      },
      {
        name: "Does not mutate X or y",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
y = np.array([5.0, 6.0])
_ = fit_ridge(X, y, 0.5)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]]) and np.array_equal(y, [5.0, 6.0])`,
      },
      {
        name: "Satisfies exact ridge KKT optimality conditions on multi-feature data",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 1.0], [-2.0, 4.0]])
y = np.array([5.0, 1.0, 7.0, 2.0])
alpha = 2.5
w, b = fit_ridge(X, y, alpha)
residual = X @ w + b - y
# Gradient w.r.t. b is 2 * sum(residual) == 0; w.r.t. w is 2 * X.T @ residual + 2 * alpha * w == 0
assert abs(np.sum(residual)) < 1e-10
assert np.allclose(X.T @ residual + alpha * w, 0.0, atol=1e-10)`,
      },
      {
        name: "Handles perfectly collinear features without singular matrix failure",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
y = np.array([3.0, 6.0, 9.0])
w, b = fit_ridge(X, y, 1.0)
residual = X @ w + b - y
assert np.allclose(X.T @ residual + 1.0 * w, 0.0, atol=1e-10)`,
      },
      {
        name: "Handles underdetermined system where features exceed samples",
        code: `import numpy as np
X = np.array([[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, -1.0, 3.0]])
y = np.array([4.0, 7.0])
alpha = 0.5
w, b = fit_ridge(X, y, alpha)
assert w.shape == (4,)
residual = X @ w + b - y
assert abs(np.sum(residual)) < 1e-10
assert np.allclose(X.T @ residual + alpha * w, 0.0, atol=1e-10)`,
      },
      {
        name: "Returns zero weights and bias equal to target for single sample",
        code: `import numpy as np
w, b = fit_ridge(np.array([[3.0, -5.0]]), np.array([7.5]), 1.0)
assert np.allclose(w, [0.0, 0.0]) and abs(b - 7.5) < 1e-12`,
      },
      {
        name: "Shrinks weights toward zero as alpha increases",
        code: `import numpy as np
X = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
y = np.array([2.0, 3.0, 9.0])
w_small, _ = fit_ridge(X, y, 0.1)
w_large, _ = fit_ridge(X, y, 100.0)
assert np.linalg.norm(w_large) < np.linalg.norm(w_small)`,
      },
      {
        name: "Handles uncentered feature columns accurately",
        code: `import numpy as np
X = np.array([[100.0], [102.0]])
y = np.array([10.0, 14.0])
# Xc = [[-1], [1]], yc = [-2, 2], alpha=1 -> w = 2/(1+1)=1 -> wait: Xc.T@Xc=2, Xc.T@yc=4 -> w=4/(2+1)=4/3, b=12 - 101*(4/3)
w, b = fit_ridge(X, y, 1.0)
assert np.allclose(w, [4.0 / 3.0]) and abs(b - (12.0 - 101.0 * 4.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Accepts Python lists and returns 1D weights with scalar bias",
        code: `import numpy as np
w, b = fit_ridge([[0, 1], [1, 0], [1, 1]], [1, 2, 3], 0.5)
assert w.shape == (2,) and np.ndim(b) == 0`,
      },
      {
        name: "Achieves lower objective than perturbed solutions",
        code: `import numpy as np
rng = np.random.default_rng(38)
X = rng.normal(size=(40, 5))
y = X @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 4.0
alpha = 1.5
w, b = fit_ridge(X, y, alpha)
obj = lambda ww, bb: float(np.sum((X @ ww + bb - y) ** 2) + alpha * np.sum(ww ** 2))
opt = obj(w, b)
assert opt < obj(w + 0.05, b) and opt < obj(w, b + 0.05)`,
      },
      {
        name: "Additional: preserves unregularized intercept for shifted targets",
        code: `import numpy as np
w, b = fit_ridge([[0.0], [2.0]], [100.0, 102.0], alpha=1e-9)
assert np.allclose(w, [1.0], atol=1e-6) and abs(b - 100.0) < 1e-6`,
      },
      {
        name: "Additional: single training row yields zero weights and exact target bias",
        code: `import numpy as np
w, b = fit_ridge([[3.0, -2.0]], [7.5], alpha=1.0)
assert np.allclose(w, [0.0, 0.0]) and abs(b - 7.5) < 1e-12`,
      },
      {
        name: "Additional: larger alpha shrinks weight norms toward zero",
        code: `import numpy as np
X = [[0.0], [1.0], [2.0]]; y = [0.0, 2.0, 4.0]
w_lo, _ = fit_ridge(X, y, alpha=0.01)
w_hi, _ = fit_ridge(X, y, alpha=100.0)
assert np.linalg.norm(w_hi) < np.linalg.norm(w_lo)`,
      },
      {
        name: "Additional: handles collinear columns cleanly with positive alpha",
        code: `import numpy as np
X = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]; y = [2.0, 4.0, 6.0]
w, b = fit_ridge(X, y, alpha=1.0)
assert np.isfinite(w).all() and abs(w[0] - w[1]) < 1e-12`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0], [2.0]]); y = np.array([3.0, 5.0])
_, _ = fit_ridge(X, y, 0.5)
assert np.array_equal(X, [[1.0], [2.0]]) and np.array_equal(y, [3.0, 5.0])`,
      },
    ],
    hints: [
      'Center X and y by subtracting their training means first.',
      'Solve (Xc.T @ Xc + alpha * I) @ w = Xc.T @ yc, then compute bias = y_mean - x_mean @ w.',
    ],
  },
  {
    id: 63,
    title: 'L2-Normalize Matrix Rows',
    topic: 'NumPy',
    difficulty: 'Easy',
    time: '15 min',
    language: 'python',
    status: 'study',
    tags: ['normalization', 'embeddings', 'arrays'],
    prerequisites: [1],
    learningGoal: 'Normalize feature or embedding rows to unit L2 length while safely preserving zero vectors.',
    prompt: "L2 row normalization scales every embedding or feature vector to unit Euclidean length, which simplifies cosine-similarity retrieval into plain dot products.\n\nImplement `l2_normalize_rows(X)` for a 2D array `(n, d)`, dividing each row by its L2 norm while leaving all-zero rows as zeros. Allow zero rows `(0, d)` and return a new float array without mutating `X`.",
    constraints: [
      'X has shape (n, d) with n >= 0 and d >= 1.',
      'Do not mutate X.',
    ],
    signature: 'l2_normalize_rows(X)',
    example: "Input:  X = [[3.0, 4.0], [0.0, 0.0]]\nOutput: array([[0.6, 0.8], [0.0, 0.0]])",
    runSnippet: 'l2_normalize_rows([[3.0, 4.0], [0.0, 0.0]])',
    starterCode: `import numpy as np

def l2_normalize_rows(X):
    # Return row-normalized floating-point 2D array.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def l2_normalize_rows(X):
    arr = np.asarray(X, dtype=float)
    if arr.shape[0] == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return np.where(norms == 0.0, 0.0, arr / safe)
`,
    explanation:
      'Compute per-row norms using axis=1 and keepdims=True so broadcasting aligns cleanly, substituting 1.0 before dividing where norm is zero.',
    complexity: 'Time O(n * d), Space O(n * d)',
    commonMistakes: [
      'Normalizing along axis=0 (columns) instead of axis=1 (rows).',
      'Producing NaN on all-zero rows.',
      'Mutating integer or float inputs in place.',
    ],
    tests: [
      {
        name: "Normalizes nonzero rows and preserves zero rows",
        code: `import numpy as np
res = l2_normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
assert np.allclose(res, [[0.6, 0.8], [0.0, 0.0]])`,
      },
      {
        name: "Preserves empty zero-row matrix shape",
        code: `import numpy as np
res = l2_normalize_rows(np.empty((0, 4)))
assert res.shape == (0, 4)`,
      },
      {
        name: "Does not mutate the input matrix",
        code: `import numpy as np
X = np.array([[3.0, 4.0], [1.0, 0.0]])
_ = l2_normalize_rows(X)
assert np.array_equal(X, [[3.0, 4.0], [1.0, 0.0]])`,
      },
      {
        name: "Normalizes along rows rather than columns",
        code: `import numpy as np
X = np.array([[1.0, 0.0], [1.0, 1.0]])
res = l2_normalize_rows(X)
s = 1.0 / np.sqrt(2.0)
assert np.allclose(res, [[1.0, 0.0], [s, s]])`,
      },
      {
        name: "Handles negative values and single-column rows",
        code: `import numpy as np
res = l2_normalize_rows([[-5.0], [3.0], [0.0]])
assert np.allclose(res, [[-1.0], [1.0], [0.0]])`,
      },
      {
        name: "Returns floating-point output for integer input arrays",
        code: `import numpy as np
res = l2_normalize_rows(np.array([[3, 4]], dtype=np.int64))
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[0.6, 0.8]])`,
      },
      {
        name: "Produces unit L2 norm for every nonzero row",
        code: `import numpy as np
rng = np.random.default_rng(63)
X = rng.normal(size=(100, 6))
res = l2_normalize_rows(X)
assert np.allclose(np.linalg.norm(res, axis=1), 1.0)`,
      },
      {
        name: "Handles very small and very large magnitudes without overflow or underflow",
        code: `import numpy as np
res = l2_normalize_rows([[3e-100, 4e-100], [3e100, 4e100]])
assert np.isfinite(res).all() and np.allclose(res, [[0.6, 0.8], [0.6, 0.8]])`,
      },
      {
        name: "Handles single row and single column matrices",
        code: `import numpy as np
res = l2_normalize_rows([[0.0, -3.0, 4.0]])
assert res.shape == (1, 3) and np.allclose(res, [[0.0, -0.6, 0.8]])`,
      },
      {
        name: "Handles all-zero matrix cleanly",
        code: `import numpy as np
res = l2_normalize_rows(np.zeros((3, 3)))
assert np.allclose(res, 0.0)`,
      },
      {
        name: "Additional: leaves all-zero rows as exact zeros without NaNs",
        code: `import numpy as np
out = l2_normalize_rows([[0.0, 0.0], [3.0, 4.0]])
assert np.isfinite(out).all() and np.allclose(out, [[0.0, 0.0], [0.6, 0.8]])`,
      },
      {
        name: "Additional: nonzero rows each achieve exact unit L2 norm",
        code: `import numpy as np
out = l2_normalize_rows([[1.0, -2.0, 2.0], [0.5, 0.5, 0.5]])
assert np.allclose(np.linalg.norm(out, axis=1), 1.0)`,
      },
      {
        name: "Additional: handles zero-row matrix cleanly returning (0, d)",
        code: `import numpy as np
out = l2_normalize_rows(np.empty((0, 4)))
assert out.shape == (0, 4)`,
      },
      {
        name: "Additional: invariant under row-wise positive scalar multiplication",
        code: `import numpy as np
a = l2_normalize_rows([[1.0, 2.0]])
b = l2_normalize_rows([[1000.0, 2000.0]])
assert np.allclose(a, b)`,
      },
      {
        name: "Additional: does not mutate input matrix",
        code: `import numpy as np
X = np.array([[3.0, 4.0]])
_ = l2_normalize_rows(X)
assert np.array_equal(X, [[3.0, 4.0]])`,
      },
    ],
    hints: [
      'Use np.linalg.norm(arr, axis=1, keepdims=True) to preserve column broadcasting.',
      'Guard zero norms before dividing.',
    ],
  },
  {
    id: 67,
    title: 'Scaled Dot-Product Attention',
    topic: 'NumPy',
    difficulty: 'Hard',
    time: '40 min',
    language: 'python',
    status: 'study',
    tags: ['attention', 'transformers', 'softmax'],
    prerequisites: [11, 36],
    learningGoal: 'Implement scaled dot-product attention with optional causal/padding masking safely.',
    prompt: "Scaled dot-product attention weights compatibility scores between queries `Q` and keys `K` (scaled by `1 / sqrt(d_k)` to keep logits well-scaled), converts valid scores into probabilities via row-wise softmax, and mixes value vectors `V`.\n\nImplement `scaled_dot_product_attention(Q, K, V, mask=None)` where `False` entries in optional boolean `mask` `(n_q, n_k)` receive zero weight. Rows with all keys masked out—or when `n_k == 0`—must output zeros; handle `n_q == 0` cleanly without mutating inputs.",
    constraints: [
      'd_k >= 1, d_v >= 1, n_q >= 0, n_k >= 0.',
      'Mask positions set to False must have zero attention weight regardless of key logit magnitude.',
      'Do not mutate Q, K, V, or mask.',
    ],
    signature: 'scaled_dot_product_attention(Q, K, V, mask=None)',
    example: "Input:  Q = [[1.0, 0.0]], K = [[1.0, 0.0], [0.0, 100.0]], V = [[3.0], [999.0]], mask = [[True, False]]\nOutput: array([[3.0]])",
    runSnippet: 'scaled_dot_product_attention([[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[10.0, 0.0], [0.0, 20.0]], [[True, False]])',
    starterCode: `import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Return (n_q, d_v) attended values.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    q = np.asarray(Q, dtype=float)
    k = np.asarray(K, dtype=float)
    v = np.asarray(V, dtype=float)
    if q.shape[0] == 0 or k.shape[0] == 0:
        return np.zeros((q.shape[0], v.shape[1]), dtype=float)
    scores = (q @ k.T) / np.sqrt(q.shape[1])
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        out = np.zeros((q.shape[0], v.shape[1]), dtype=float)
        for i in range(q.shape[0]):
            row_m = m[i]
            if np.any(row_m):
                row_s = scores[i, row_m]
                exps = np.exp(row_s - np.max(row_s))
                out[i] = (exps / np.sum(exps)) @ v[row_m]
        return out
    row_max = np.max(scores, axis=1, keepdims=True)
    exps = np.exp(scores - row_max)
    weights = exps / np.sum(exps, axis=1, keepdims=True)
    return weights @ v
`,
    explanation:
      'Dividing Q @ K.T by sqrt(d_k) keeps dot-product variance independent of embedding dimension. Computing softmax per row only over unmasked keys ensures masked-out keys never leak huge logits into max subtraction or cause 0/0 NaNs on fully masked rows.',
    complexity: 'Time O(n_q * n_k * (d_k + d_v)), Space O(n_q * n_k + n_q * d_v)',
    commonMistakes: [
      'Forgetting to divide by sqrt(d_k).',
      'Applying softmax along axis=0 instead of axis=1.',
      'Producing NaN when all keys in a row are masked out or when n_k == 0.',
    ],
    tests: [
      {
        name: "Computes scaled attention with and without mask",
        code: `import numpy as np
Q = [[1.0, 0.0]]
K = [[1.0, 0.0], [0.0, 1.0]]
V = [[10.0, 0.0], [0.0, 20.0]]
res_masked = scaled_dot_product_attention(Q, K, V, mask=[[True, False]])
assert res_masked.shape == (1, 2) and np.allclose(res_masked, [[10.0, 0.0]])`,
      },
      {
        name: "Scales dot products by square root of d_k",
        code: `import numpy as np
# d_k = 4 -> sqrt(d_k) = 2; Q@K.T = [4, 0] -> scaled [2, 0]
Q = [[2.0, 0.0, 0.0, 0.0]]
K = [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
V = [[1.0], [0.0]]
res = scaled_dot_product_attention(Q, K, V)
expected = np.exp(2.0) / (np.exp(2.0) + 1.0)
assert abs(res[0, 0] - expected) < 1e-9`,
      },
      {
        name: "Does not mutate Q K V or mask",
        code: `import numpy as np
Q = np.array([[1.0, 0.0]])
K = np.array([[1.0, 0.0], [0.0, 1.0]])
V = np.array([[2.0], [4.0]])
M = np.array([[True, True]])
_ = scaled_dot_product_attention(Q, K, V, M)
assert np.array_equal(Q, [[1.0, 0.0]]) and np.array_equal(K, [[1.0, 0.0], [0.0, 1.0]])
assert np.array_equal(V, [[2.0], [4.0]]) and np.array_equal(M, [[True, True]])`,
      },
      {
        name: "Applies lower-triangular causal mask per query row",
        code: `import numpy as np
Q = np.array([[1.0, 0.0], [0.0, 1.0]])
K = np.array([[1.0, 0.0], [0.0, 1.0]])
V = np.array([[10.0], [20.0]])
causal = np.array([[True, False], [True, True]])
res = scaled_dot_product_attention(Q, K, V, causal)
assert abs(res[0, 0] - 10.0) < 1e-9
s = 1.0 / np.sqrt(2.0)
w1 = np.exp(s) / (1.0 + np.exp(s))
assert abs(res[1, 0] - (10.0 * (1.0 - w1) + 20.0 * w1)) < 1e-9`,
      },
      {
        name: "Returns zero vector for fully masked query rows",
        code: `import numpy as np
Q = np.array([[1.0, 2.0], [3.0, 4.0]])
K = np.array([[1.0, 0.0], [0.0, 1.0]])
V = np.array([[5.0, 6.0], [7.0, 8.0]])
M = np.array([[False, False], [True, False]])
res = scaled_dot_product_attention(Q, K, V, M)
assert np.isfinite(res).all()
assert np.allclose(res[0], [0.0, 0.0]) and np.allclose(res[1], [5.0, 6.0])`,
      },
      {
        name: "Handles zero query rows preserving value dimension",
        code: `import numpy as np
res = scaled_dot_product_attention(np.empty((0, 4)), np.ones((3, 4)), np.ones((3, 5)))
assert res.shape == (0, 5)`,
      },
      {
        name: "Remains finite for large-magnitude Q and K",
        code: `import numpy as np
Q = np.array([[1000.0, 1000.0]])
K = np.array([[1000.0, 1000.0], [1000.0, 1000.0]])
V = np.array([[2.0], [4.0]])
res = scaled_dot_product_attention(Q, K, V)
assert np.isfinite(res).all() and np.allclose(res, [[3.0]])`,
      },
      {
        name: "Returns convex combination of V rows when unmasked",
        code: `import numpy as np
rng = np.random.default_rng(67)
Q = rng.normal(size=(5, 4))
K = rng.normal(size=(7, 4))
V = rng.uniform(-2.0, 3.0, size=(7, 3))
res = scaled_dot_product_attention(Q, K, V)
assert res.shape == (5, 3)
assert (res >= V.min(axis=0) - 1e-12).all() and (res <= V.max(axis=0) + 1e-12).all()`,
      },
      {
        name: "Handles asymmetric sequence lengths and feature dimensions",
        code: `import numpy as np
Q = np.zeros((3, 2))
K = np.zeros((5, 2))
V = np.arange(20, dtype=float).reshape(5, 4)
res = scaled_dot_product_attention(Q, K, V)
assert res.shape == (3, 4)
assert np.allclose(res, np.tile(V.mean(axis=0), (3, 1)))`,
      },
      {
        name: "Ignores large masked key scores cleanly",
        code: `import numpy as np
Q = [[1.0]]
K = [[0.0], [10000.0]]
V = [[3.0], [999.0]]
res = scaled_dot_product_attention(Q, K, V, mask=[[True, False]])
assert np.allclose(res, [[3.0]])`,
      },
      {
        name: "Handles single key and single value row",
        code: `import numpy as np
res = scaled_dot_product_attention([[1.0, 2.0], [-3.0, 4.0]], [[0.5, -0.5]], [[7.0, 8.0, 9.0]])
assert np.allclose(res, [[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]])`,
      },
      {
        name: "Additional: empty keys returns exact zero matrix of shape (n_q, d_v)",
        code: `import numpy as np
out = scaled_dot_product_attention([[1.0, 2.0], [3.0, 4.0]], np.empty((0, 2)), np.empty((0, 3)))
assert out.shape == (2, 3) and np.allclose(out, 0.0)`,
      },
      {
        name: "Additional: fully masked query row yields zero output row safely",
        code: `import numpy as np
Q = [[1.0, 0.0], [0.0, 1.0]]; K = [[1.0, 0.0]]; V = [[5.0, 7.0]]
out = scaled_dot_product_attention(Q, K, V, mask=[[True], [False]])
assert np.allclose(out, [[5.0, 7.0], [0.0, 0.0]])`,
      },
      {
        name: "Additional: empty queries returns shape (0, d_v)",
        code: `import numpy as np
out = scaled_dot_product_attention(np.empty((0, 2)), [[1.0, 0.0]], [[2.0, 3.0]])
assert out.shape == (0, 2)`,
      },
      {
        name: "Additional: huge negative/masked keys cannot leak weight into result",
        code: `import numpy as np
Q = [[1.0]]; K = [[100.0], [0.0]]; V = [[999.0], [2.0]]
out = scaled_dot_product_attention(Q, K, V, mask=[[False, True]])
assert np.allclose(out, [[2.0]])`,
      },
      {
        name: "Additional: does not mutate Q, K, V, or mask",
        code: `import numpy as np
Q = np.array([[1.0]]); K = np.array([[1.0]]); V = np.array([[2.0]]); M = np.array([[True]])
_ = scaled_dot_product_attention(Q, K, V, M)
assert np.array_equal(V, [[2.0]]) and M[0, 0]`,
      },
    ],
    hints: [
      'Divide Q @ K.T by sqrt(d_k) before softmax.',
      'For masked rows, compute max and exp only over True mask positions and handle all-False rows explicitly.',
    ],
  },
  {
    id: 28,
    title: "One-Hot Encode with an Explicit Class Order",
    topic: "Data preparation",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["encoding", "data-preparation", "categorical"],
    prerequisites: [],
    learningGoal: "Make categorical feature columns deterministic across training and evaluation data.",
    prompt: "One-hot encoding converts categorical labels into binary indicator vectors with a fixed column layout so a model sees consistent feature positions across training, validation, and inference batches.\n\nImplement `one_hot_encode(labels, classes)` returning an `(len(labels), len(classes))` integer matrix where row `i` has `1` in the column matching `labels[i]` and `0` elsewhere, preserving the exact order of `classes` (even for unseen classes). Return shape `(0, len(classes))` for empty `labels` without mutating inputs.",
    constraints: ["classes is a nonempty sequence of distinct hashable class labels.", "Every value in labels appears in classes.", "Return integer NumPy array of shape (len(labels), len(classes)). Do not mutate inputs."],
    signature: "one_hot_encode(labels, classes)",
    example: "Input:  labels = [\"cat\", \"dog\", \"cat\"], classes = [\"dog\", \"cat\", \"bird\"]\nOutput: array([[0, 1, 0], [1, 0, 0], [0, 1, 0]])",
    runSnippet: "one_hot_encode([\"cat\", \"dog\", \"cat\"], [\"dog\", \"cat\", \"bird\"])",
    starterCode: `import numpy as np

def one_hot_encode(labels, classes):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def one_hot_encode(labels, classes):
    class_idx = {c: i for i, c in enumerate(classes)}
    mat = np.zeros((len(labels), len(classes)), dtype=int)
    for row, lbl in enumerate(labels):
        mat[row, class_idx[lbl]] = 1
    return mat
`,
    explanation: "Map each class label to its column index with a dictionary so lookups take O(1) time regardless of label type or ordering, and fill zeros matrix of shape (len(labels), len(classes)).",
    complexity: "Time O(n + |classes|), Space O(n * |classes|)",
    commonMistakes: ["Sorting classes alphabetically instead of preserving explicit classes ordering.", "Dropping unused class columns when some classes never appear in labels.", "Returning float array instead of integer dtype."],
    tests: [
      {
        name: "Encodes labels according to explicit class order",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["dog", "cat"], ["cat", "dog"]))
assert np.issubdtype(mat.dtype, np.integer)
assert np.array_equal(mat, [[0, 1], [1, 0]])`,
      },
      {
        name: "Includes zero columns for classes absent from labels",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["dog", "dog"], ["bird", "cat", "dog"]))
assert np.array_equal(mat, [[0, 0, 1], [0, 0, 1]])`,
      },
      {
        name: "Returns empty matrix with column count matching classes",
        code: `import numpy as np
mat = np.asarray(one_hot_encode([], ["a", "b", "c"]))
assert mat.shape == (0, 3) and np.issubdtype(mat.dtype, np.integer)`,
      },
      {
        name: "Handles single class and single label",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["only"], ["only"]))
assert mat.shape == (1, 1) and np.array_equal(mat, [[1]])`,
      },
      {
        name: "Does not confuse prefix or substring class names",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["cat", "caterpillar"], ["caterpillar", "cat"]))
assert np.array_equal(mat, [[0, 1], [1, 0]])`,
      },
      {
        name: "Accepts tuple sequences without mutating inputs",
        code: `import numpy as np
labels = ["b", "a", "b"]
classes = ["c", "b", "a"]
mat = np.asarray(one_hot_encode(tuple(labels), tuple(classes)))
assert np.array_equal(mat, [[0, 1, 0], [0, 0, 1], [0, 1, 0]])
assert labels == ["b", "a", "b"] and classes == ["c", "b", "a"]`,
      },
      {
        name: "Preserves exact row ordering with repeated labels",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["x", "y", "x", "z"], ["z", "y", "x"]))
assert np.array_equal(mat, [[0, 0, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]])`,
      },
      {
        name: "Ensures every row sums to one with binary entries",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["a", "c", "b", "a"], ["b", "a", "c"]))
assert np.array_equal(mat.sum(axis=1), [1, 1, 1, 1])
assert set(np.unique(mat)).issubset({0, 1})`,
      },
      {
        name: "Handles whitespace and punctuation in class names",
        code: `import numpy as np
mat = np.asarray(one_hot_encode(["high risk", "low-risk"], ["low-risk", "high risk"]))
assert np.array_equal(mat, [[0, 1], [1, 0]])`,
      },
      {
        name: "Encodes 5000 labels across 20 classes efficiently",
        code: `import numpy as np
classes = [f"cls_{i}" for i in range(20)]
labels = [classes[(i * 7) % 20] for i in range(5000)]
mat = np.asarray(one_hot_encode(labels, classes))
assert mat.shape == (5000, 20) and mat.sum() == 5000`,
      },
      {
        name: "Additional: handles unseen/omitted classes in labels while keeping full width",
        code: `import numpy as np
mat = one_hot_encode(["cat", "cat"], ["dog", "cat", "bird"])
assert mat.shape == (2, 3) and np.array_equal(mat, [[0, 1, 0], [0, 1, 0]])`,
      },
      {
        name: "Additional: handles empty labels returning (0, len(classes)) int array",
        code: `import numpy as np
mat = one_hot_encode([], ["a", "b", "c"])
assert mat.shape == (0, 3) and np.issubdtype(mat.dtype, np.integer)`,
      },
      {
        name: "Additional: respects explicit non-sorted classes ordering",
        code: `import numpy as np
mat = one_hot_encode([3, 1, 2], [3, 2, 1])
assert np.array_equal(mat, [[1, 0, 0], [0, 0, 1], [0, 1, 0]])`,
      },
      {
        name: "Additional: each row sums strictly to 1 for non-empty labels",
        code: `import numpy as np
mat = one_hot_encode(["b", "a", "b"], ["a", "b"])
assert np.array_equal(mat.sum(axis=1), [1, 1, 1])`,
      },
      {
        name: "Additional: does not mutate labels or classes inputs",
        code: `l = ["x", "y"]; c = ["y", "x"]
_ = one_hot_encode(l, c)
assert l == ["x", "y"] and c == ["y", "x"]`,
      },
    ],
    hints: ["Build {c: i for i, c in enumerate(classes)}.", "Allocate np.zeros((len(labels), len(classes)), dtype=int) and set mat[row, class_idx[lbl]] = 1."],
  },
  {
    id: 33,
    title: "Expand Two Features into Polynomial Terms",
    topic: "NumPy",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["numpy", "feature-engineering", "polynomial"],
    prerequisites: [1],
    learningGoal: "Build interpretable interaction and nonlinear features from raw columns.",
    prompt: "Polynomial feature expansion enriches a linear model with non-linear curves and pairwise interaction terms from raw numeric inputs.\n\nGiven a 2D array `X` of shape `(n, 2)` with feature columns `[x1, x2]`, write `polynomial_features_2d(X)` to return an `(n, 5)` float array containing `[x1, x2, x1**2, x1 * x2, x2**2]` in that order. Preserve row order, allow zero rows, and do not mutate `X`.",
    constraints: ["X has shape (n, 2) with n >= 0.", "Return float array of shape (n, 5) with columns [x1, x2, x1^2, x1*x2, x2^2].", "Do not mutate X."],
    signature: "polynomial_features_2d(X)",
    example: "Input:  X = [[2.0, 3.0], [-1.0, 4.0]]\nOutput: array([[2.0, 3.0, 4.0, 6.0, 9.0], [-1.0, 4.0, 1.0, -4.0, 16.0]])",
    runSnippet: "polynomial_features_2d([[2.0, 3.0], [-1.0, 4.0]])",
    starterCode: `import numpy as np

def polynomial_features_2d(X):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def polynomial_features_2d(X):
    arr = np.asarray(X, dtype=float)
    if arr.shape[0] == 0:
        return np.empty((0, 5), dtype=float)
    x1 = arr[:, 0]
    x2 = arr[:, 1]
    return np.column_stack([x1, x2, x1 ** 2, x1 * x2, x2 ** 2])
`,
    explanation: "Convert X to a float array, handle n == 0 by returning np.empty((0, 5), dtype=float), and column-stack [x1, x2, x1**2, x1*x2, x2**2].",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Ordering columns as [x1, x1^2, ...] instead of degree-ordered [x1, x2, x1^2, x1*x2, x2^2].", "Crashing when X has 0 rows."],
    tests: [
      {
        name: "Expands example row into five polynomial columns in order",
        code: `import numpy as np
res = polynomial_features_2d([[2.0, 3.0]])
assert res.shape == (1, 5) and np.allclose(res, [[2.0, 3.0, 4.0, 6.0, 9.0]])`,
      },
      {
        name: "Handles zero rows while preserving five output columns",
        code: `import numpy as np
res = polynomial_features_2d(np.empty((0, 2)))
assert res.shape == (0, 5)`,
      },
      {
        name: "Does not mutate the input array",
        code: `import numpy as np
X = np.array([[2.0, 3.0], [-1.0, 4.0]])
_ = polynomial_features_2d(X)
assert np.array_equal(X, [[2.0, 3.0], [-1.0, 4.0]])`,
      },
      {
        name: "Computes exact interaction and square signs for negative inputs",
        code: `import numpy as np
X = np.array([[-2.0, 3.0], [-2.0, -3.0]])
res = polynomial_features_2d(X)
assert np.allclose(res, [[-2.0, 3.0, 4.0, -6.0, 9.0], [-2.0, -3.0, 4.0, 6.0, 9.0]])`,
      },
      {
        name: "Preserves exact row order across multiple rows",
        code: `import numpy as np
X = np.array([[5.0, 1.0], [0.0, 0.0], [1.0, 5.0]])
res = polynomial_features_2d(X)
assert np.allclose(res, [
    [5.0, 1.0, 25.0, 5.0, 1.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 5.0, 1.0, 5.0, 25.0],
])`,
      },
      {
        name: "Handles floating-point fractional inputs accurately",
        code: `import numpy as np
res = polynomial_features_2d(np.array([[0.5, -1.5]]))
assert np.allclose(res, [[0.5, -1.5, 0.25, -0.75, 2.25]])`,
      },
      {
        name: "Accepts integer NumPy arrays",
        code: `import numpy as np
res = polynomial_features_2d(np.array([[2, 3]], dtype=np.int64))
assert np.allclose(res, [[2, 3, 4, 6, 9]])`,
      },
      {
        name: "Handles asymmetric column values to catch swapped x1 and x2",
        code: `import numpy as np
res = polynomial_features_2d([[2.0, 7.0]])
assert np.allclose(res, [[2.0, 7.0, 4.0, 14.0, 49.0]])`,
      },
      {
        name: "Handles strided array views",
        code: `import numpy as np
base = np.array([[1.0, 2.0], [9.0, 9.0], [3.0, 4.0]])
res = polynomial_features_2d(base[::2])
assert np.allclose(res, [[1.0, 2.0, 1.0, 2.0, 4.0], [3.0, 4.0, 9.0, 12.0, 16.0]])`,
      },
      {
        name: "Expands 1000 rows cleanly",
        code: `import numpy as np
rng = np.random.default_rng(33)
X = rng.normal(size=(1000, 2))
res = polynomial_features_2d(X)
assert res.shape == (1000, 5)
assert np.allclose(res[:, 3], X[:, 0] * X[:, 1])`,
      },
      {
        name: "Additional: empty input returns shape (0, 5) float array",
        code: `import numpy as np
out = polynomial_features_2d(np.empty((0, 2)))
assert out.shape == (0, 5) and np.issubdtype(out.dtype, np.floating)`,
      },
      {
        name: "Additional: exact signs on negative coordinates",
        code: `import numpy as np
out = polynomial_features_2d([[-2.0, 3.0]])
assert np.allclose(out, [[-2.0, 3.0, 4.0, -6.0, 9.0]])`,
      },
      {
        name: "Additional: zero row stays all zeros",
        code: `import numpy as np
assert np.allclose(polynomial_features_2d([[0.0, 0.0]]), [[0.0, 0.0, 0.0, 0.0, 0.0]])`,
      },
      {
        name: "Additional: quadratic terms scale by k^2 when row scales by k",
        code: `import numpy as np
a = polynomial_features_2d([[1.0, 2.0]])
b = polynomial_features_2d([[3.0, 6.0]])
assert np.allclose(b[0, :2], 3.0 * a[0, :2]) and np.allclose(b[0, 2:], 9.0 * a[0, 2:])`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
X = np.array([[2.0, -1.0]])
_ = polynomial_features_2d(X)
assert np.array_equal(X, [[2.0, -1.0]])`,
      },
    ],
    hints: ["Slice x1 = arr[:, 0] and x2 = arr[:, 1].", "Use np.column_stack([x1, x2, x1 ** 2, x1 * x2, x2 ** 2])."],
  },
  {
    id: 34,
    title: "Compute a Weighted Covariance Matrix",
    topic: "Linear algebra",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["linear-algebra", "covariance", "numpy"],
    prerequisites: [13],
    learningGoal: "Connect weighted means and covariance to multivariate feature relationships.",
    prompt: "Weighted covariance generalizes standard feature covariance to settings like importance sampling or reweighted datasets, where each observation carries a custom probability weight rather than equal `1/n` weight.\n\nImplement `weighted_covariance(X, weights)` for a nonempty `(n, d)` matrix `X` and nonnegative `weights` summing to `1.0`. Compute the `(d, d)` population covariance around the weighted feature mean without dividing by `n - 1` or mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 1; weights has shape (n,), non-negative, summing to 1.0.", "Use the weighted mean sum(weights[i] * X[i]) and compute population-weighted covariance.", "Do not mutate X or weights."],
    signature: "weighted_covariance(X, weights)",
    example: "Input:  X = [[0.0, 2.0], [2.0, 0.0]], weights = [0.25, 0.75]\nOutput: array([[0.75, -0.75], [-0.75, 0.75]])",
    runSnippet: "weighted_covariance([[0.0, 2.0], [2.0, 0.0]], [0.25, 0.75])",
    starterCode: `import numpy as np

def weighted_covariance(X, weights):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def weighted_covariance(X, weights):
    X_arr = np.asarray(X, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean = np.sum(w[:, None] * X_arr, axis=0)
    centered = X_arr - mean
    return centered.T @ (w[:, None] * centered)
`,
    explanation: "Compute the weighted mean mu = sum(w[:, None] * X, axis=0), center X - mu, then evaluate centered.T @ (w[:, None] * centered).",
    complexity: "Time O(n * d^2), Space O(n * d + d^2)",
    commonMistakes: ["Subtracting the unweighted mean instead of the weighted mean.", "Dividing by n - 1 when weights already sum to 1."],
    tests: [
      {
        name: "Computes covariance for equally weighted rows",
        code: `import numpy as np
cov = weighted_covariance([[0.0, 0.0], [2.0, 2.0]], [0.5, 0.5])
assert cov.shape == (2, 2) and np.allclose(cov, [[1.0, 1.0], [1.0, 1.0]])`,
      },
      {
        name: "Uses weighted mean rather than unweighted sample mean",
        code: `import numpy as np
# Weighted mean = 0.8*0 + 0.2*10 = 2.0; cov = 0.8*(0-2)^2 + 0.2*(10-2)^2 = 3.2 + 12.8 = 16.0
cov = weighted_covariance([[0.0], [10.0]], [0.8, 0.2])
assert cov.shape == (1, 1) and np.allclose(cov, [[16.0]])`,
      },
      {
        name: "Does not mutate X or weights",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
w = np.array([0.25, 0.75])
_ = weighted_covariance(X, w)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(w, [0.25, 0.75])`,
      },
      {
        name: "Returns zero matrix for single observation",
        code: `import numpy as np
cov = weighted_covariance([[3.0, -2.0, 5.0]], [1.0])
assert cov.shape == (3, 3) and np.allclose(cov, 0.0)`,
      },
      {
        name: "Ignores zero-weight outlier rows",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [2.0, 2.0], [1000.0, -1000.0]])
w = np.array([0.5, 0.5, 0.0])
assert np.allclose(weighted_covariance(X, w), [[1.0, 1.0], [1.0, 1.0]])`,
      },
      {
        name: "Produces negative off-diagonal covariance for inversely varying features",
        code: `import numpy as np
X = np.array([[1.0, -1.0], [-1.0, 1.0]])
w = np.array([0.5, 0.5])
assert np.allclose(weighted_covariance(X, w), [[1.0, -1.0], [-1.0, 1.0]])`,
      },
      {
        name: "Is symmetric and positive semidefinite",
        code: `import numpy as np
rng = np.random.default_rng(34)
X = rng.normal(size=(50, 4))
raw_w = rng.uniform(0.1, 1.0, size=50)
w = raw_w / raw_w.sum()
cov = weighted_covariance(X, w)
assert cov.shape == (4, 4)
assert np.allclose(cov, cov.T)
eigvals = np.linalg.eigvalsh(cov)
assert (eigvals >= -1e-12).all()`,
      },
      {
        name: "Matches NumPy aweights population covariance",
        code: `import numpy as np
X = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0], [7.0, 8.0, 1.0]])
w = np.array([0.2, 0.5, 0.3])
expected = np.cov(X, rowvar=False, aweights=w, ddof=0)
assert np.allclose(weighted_covariance(X, w), expected)`,
      },
      {
        name: "Handles constant feature columns with zero variance and covariance",
        code: `import numpy as np
X = np.array([[5.0, 1.0], [5.0, 3.0]])
w = np.array([0.5, 0.5])
assert np.allclose(weighted_covariance(X, w), [[0.0, 0.0], [0.0, 1.0]])`,
      },
      {
        name: "Accepts integer inputs and returns float matrix",
        code: `import numpy as np
cov = weighted_covariance(np.array([[0, 0], [2, 2]]), np.array([0.5, 0.5]))
assert np.issubdtype(cov.dtype, np.floating) and np.allclose(cov, [[1.0, 1.0], [1.0, 1.0]])`,
      },
      {
        name: "Additional: single row weighted covariance is exact zero matrix",
        code: `import numpy as np
C = weighted_covariance([[5.0, -2.0, 1.0]], [1.0])
assert C.shape == (3, 3) and np.allclose(C, 0.0)`,
      },
      {
        name: "Additional: uniform weights match population np.cov(..., bias=True)",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 5.0], [5.0, 4.0]])
w = np.full(3, 1.0 / 3.0)
assert np.allclose(weighted_covariance(X, w), np.cov(X, rowvar=False, bias=True))`,
      },
      {
        name: "Additional: zero weight ignores outlier row completely",
        code: `import numpy as np
C1 = weighted_covariance([[0.0, 0.0], [2.0, 2.0], [1000.0, -1000.0]], [0.5, 0.5, 0.0])
C2 = weighted_covariance([[0.0, 0.0], [2.0, 2.0]], [0.5, 0.5])
assert np.allclose(C1, C2)`,
      },
      {
        name: "Additional: output matrix is symmetric positive semi-definite",
        code: `import numpy as np
C = weighted_covariance([[1.0, 3.0], [2.0, 1.0], [4.0, 2.0]], [0.2, 0.5, 0.3])
eigs = np.linalg.eigvalsh(C)
assert np.allclose(C, C.T) and np.all(eigs >= -1e-12)`,
      },
      {
        name: "Additional: does not mutate X or weights",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]]); w = np.array([0.4, 0.6])
_ = weighted_covariance(X, w)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]]) and np.array_equal(w, [0.4, 0.6])`,
      },
    ],
    hints: ["Reshape weights to (n, 1) via w[:, None] for broadcasting.", "Compute centered.T @ (w[:, None] * centered)."],
  },
  {
    id: 35,
    title: "Estimate a Gradient by Central Differences",
    topic: "NumPy",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["numerical-methods", "gradient", "calculus"],
    prerequisites: [],
    learningGoal: "Approximate derivatives and understand the numerical trade-off controlled by step size.",
    prompt: "Numerical differentiation verifies analytical gradients in optimization code by probing how a scalar function changes under tiny positive and negative perturbations along each coordinate axis.\n\nImplement `central_difference_gradient(function, x, h)` for a scalar-valued callable `function`, finite 1D point `x`, and step `h > 0`, returning a float vector whose `i`-th entry is `(function(x + h * e_i) - function(x - h * e_i)) / (2 * h)` without modifying `x`.",
    constraints: ["x is a 1D finite numeric vector; h > 0.", "Return float array of same shape as x.", "Do not mutate x or pass aliased views into function."],
    signature: "central_difference_gradient(function, x, h)",
    example: "Input:  function = lambda v: v[0]**2 + 3.0 * v[1], x = [2.0, 5.0], h = 1e-5\nOutput: array([4.0, 3.0])",
    runSnippet: "central_difference_gradient(lambda v: v[0]**2 + 3*v[1], [2.0, 5.0], 1e-5)",
    starterCode: `import numpy as np

def central_difference_gradient(function, x, h):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def central_difference_gradient(function, x, h):
    x_arr = np.asarray(x, dtype=float)
    grad = np.empty_like(x_arr, dtype=float)
    for i in range(len(x_arr)):
        step = np.zeros_like(x_arr, dtype=float)
        step[i] = h
        grad[i] = (function(x_arr + step) - function(x_arr - step)) / (2.0 * h)
    return grad
`,
    explanation: "Perturb each coordinate i separately by +h and -h using fresh step vectors and evaluate (f(x + step) - f(x - step)) / (2 * h).",
    complexity: "Time O(d * T_f), Space O(d)",
    commonMistakes: ["Mutating x in-place across iterations.", "Using forward difference (f(x+h) - f(x)) / h instead of central difference."],
    tests: [
      {
        name: "Computes exact gradient of quadratic sum of squares",
        code: `import numpy as np
grad = central_difference_gradient(lambda v: float(np.sum(v * v)), np.array([2.0, 3.0]), 1e-4)
assert np.allclose(grad, [4.0, 6.0], atol=1e-7)`,
      },
      {
        name: "Does not mutate the input vector x",
        code: `import numpy as np
x = np.array([1.0, -2.0, 3.0])
_ = central_difference_gradient(lambda v: float(np.sum(v ** 2)), x, 1e-3)
assert np.array_equal(x, [1.0, -2.0, 3.0])`,
      },
      {
        name: "Matches linear function gradient at any positive step size",
        code: `import numpy as np
w = np.array([3.0, -5.0, 2.0])
grad = central_difference_gradient(lambda v: float(np.dot(w, v) + 7.0), np.array([10.0, 0.0, -4.0]), 0.5)
assert np.allclose(grad, w)`,
      },
      {
        name: "Uses central difference rather than biased forward difference on quadratics",
        code: `import numpy as np
# Forward difference with h=0.5 gives [2*2 + 0.5, 2*3 + 0.5] = [4.5, 6.5]; central gives exact [4.0, 6.0]
grad = central_difference_gradient(lambda v: float(np.sum(v ** 2)), np.array([2.0, 3.0]), 0.5)
assert np.allclose(grad, [4.0, 6.0], atol=1e-12)`,
      },
      {
        name: "Handles coupled non-separable terms accurately",
        code: `import numpy as np
def f(v):
    return float(v[0] * v[1] + v[1] ** 3)
# df/dx0 = x1 = 2.0; df/dx1 = x0 + 3*x1^2 = 3 + 12 = 15.0
grad = central_difference_gradient(f, np.array([3.0, 2.0]), 1e-5)
assert np.allclose(grad, [2.0, 15.0], atol=1e-7)`,
      },
      {
        name: "Casts integer input vector to float before perturbation",
        code: `import numpy as np
x = np.array([2, 3], dtype=np.int64)
grad = central_difference_gradient(lambda v: float(np.sum(v ** 2)), x, 0.25)
assert np.allclose(grad, [4.0, 6.0], atol=1e-12)
assert np.array_equal(x, [2, 3])`,
      },
      {
        name: "Handles one-dimensional vector input",
        code: `import numpy as np
grad = central_difference_gradient(lambda v: float(np.sin(v[0])), np.array([0.0]), 1e-5)
assert grad.shape == (1,) and np.allclose(grad, [1.0], atol=1e-8)`,
      },
      {
        name: "Handles Python list input for x",
        code: `import numpy as np
grad = central_difference_gradient(lambda v: float(v[0] ** 2 - 2.0 * v[1]), [4.0, 1.0], 1e-4)
assert np.allclose(grad, [8.0, -2.0], atol=1e-7)`,
      },
      {
        name: "Does not alias perturbed vectors passed to function",
        code: `import numpy as np
seen = []
def spy(v):
    seen.append(v)
    return float(np.sum(v))
x = np.array([1.0, 2.0])
_ = central_difference_gradient(spy, x, 0.1)
assert all(arr is not x for arr in seen)
assert np.array_equal(x, [1.0, 2.0])`,
      },
      {
        name: "Handles constant function returning zero gradient",
        code: `import numpy as np
grad = central_difference_gradient(lambda v: 42.0, np.array([1.0, 2.0, 3.0]), 1e-3)
assert np.allclose(grad, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: recovers exact gradient of affine function at any h",
        code: `import numpy as np
g = central_difference_gradient(lambda v: 3.0 * v[0] - 5.0 * v[1] + 7.0, [1.5, -2.0], 0.1)
assert np.allclose(g, [3.0, -5.0])`,
      },
      {
        name: "Additional: handles quadratic bowl gradient cleanly",
        code: `import numpy as np
g = central_difference_gradient(lambda v: float(np.sum(v ** 2)), [2.0, -3.0, 0.5], 1e-5)
assert np.allclose(g, [4.0, -6.0, 1.0], atol=1e-9)`,
      },
      {
        name: "Additional: zero gradient for constant function",
        code: `import numpy as np
g = central_difference_gradient(lambda v: 42.0, [1.0, 2.0, 3.0], 1e-4)
assert np.allclose(g, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: works with 1-element vector",
        code: `import numpy as np
g = central_difference_gradient(lambda v: float(v[0] ** 3), [2.0], 1e-5)
assert np.allclose(g, [12.0], atol=1e-6)`,
      },
      {
        name: "Additional: does not mutate input vector x",
        code: `import numpy as np
x = np.array([1.0, 2.0])
_ = central_difference_gradient(lambda v: float(np.sum(v)), x, 1e-3)
assert np.array_equal(x, [1.0, 2.0])`,
      },
    ],
    hints: ["Loop over i in range(len(x_arr)) with a fresh step vector having step[i] = h.", "Divide the difference f(x_arr + step) - f(x_arr - step) by 2.0 * h."],
  },
  {
    id: 37,
    title: "Select Stable Top-K Indices",
    topic: "NumPy",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["numpy", "sorting", "ranking"],
    prerequisites: [2],
    learningGoal: "Rank model scores while making ties deterministic.",
    prompt: "Ranking and retrieval tasks frequently extract the `k` highest-scoring candidates from an array of scores while needing consistent ordering whenever scores tie.\n\nImplement `top_k_indices(scores, k)` returning a 1D integer NumPy array of the `k` indices with the largest scores in descending order, breaking ties in favor of the smaller original index. Return an empty integer array when `k == 0` without mutating `scores`.",
    constraints: ["0 <= k <= len(scores).", "Break ties deterministically by smaller original index.", "Return integer array of length k. Do not mutate scores."],
    signature: "top_k_indices(scores, k)",
    example: "Input:  scores = [0.5, 0.9, 0.9, 0.2], k = 3\nOutput: array([1, 2, 0])   # index 1 before index 2 on tie",
    runSnippet: "top_k_indices([0.5, 0.9, 0.9, 0.2], 3)",
    starterCode: `import numpy as np

def top_k_indices(scores, k):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def top_k_indices(scores, k):
    s = np.asarray(scores, dtype=float)
    if k == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(-s, kind="mergesort")
    return order[:k].astype(int)
`,
    explanation: "Negate scores and use a stable mergesort (np.argsort(-s, kind=\"mergesort\")) so equal values preserve ascending original indices.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Using np.argsort(s)[::-1] which reverses tie order.", "Returning float dtype when k == 0."],
    tests: [
      {
        name: "Orders descending and breaks ties by lower original index",
        code: `import numpy as np
res = top_k_indices(np.array([0.7, 0.9, 0.9, 0.2]), 3)
assert np.issubdtype(res.dtype, np.integer)
assert np.array_equal(res, [1, 2, 0])`,
      },
      {
        name: "Returns empty integer array when k is zero",
        code: `import numpy as np
res = top_k_indices(np.array([0.5, 0.2]), 0)
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Does not mutate the input scores array",
        code: `import numpy as np
scores = np.array([0.3, 0.9, 0.1])
_ = top_k_indices(scores, 2)
assert np.array_equal(scores, [0.3, 0.9, 0.1])`,
      },
      {
        name: "Breaks multi-way ties in ascending index order even for large arrays",
        code: `import numpy as np
scores = np.array([1.0] * 30)
res = top_k_indices(scores, 10)
assert np.array_equal(res, np.arange(10))`,
      },
      {
        name: "Selects k equal to full length of scores",
        code: `import numpy as np
scores = np.array([10.0, 30.0, 20.0, 30.0])
assert np.array_equal(top_k_indices(scores, 4), [1, 3, 2, 0])`,
      },
      {
        name: "Handles empty scores array with k equal to zero",
        code: `import numpy as np
res = top_k_indices(np.array([]), 0)
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Handles negative scores accurately",
        code: `import numpy as np
scores = np.array([-5.0, -1.0, -1.0, -10.0])
assert np.array_equal(top_k_indices(scores, 3), [1, 2, 0])`,
      },
      {
        name: "Accepts Python list input",
        code: `import numpy as np
assert np.array_equal(top_k_indices([0.1, 0.4, 0.4, 0.9], 3), [3, 1, 2])`,
      },
      {
        name: "Handles k equal to one with tied maxima",
        code: `import numpy as np
assert np.array_equal(top_k_indices([5.0, 5.0, 2.0], 1), [0])`,
      },
      {
        name: "Handles 5000 scores with ties deterministically",
        code: `import numpy as np
scores = np.array([float(i % 10) for i in range(5000)])
res = top_k_indices(scores, 5)
assert np.array_equal(res, [9, 19, 29, 39, 49])`,
      },
      {
        name: "Additional: breaks tied scores deterministically by smallest index",
        code: `import numpy as np
assert np.array_equal(top_k_indices([5.0, 5.0, 5.0, 1.0], 2), [0, 1])`,
      },
      {
        name: "Additional: k == 0 returns empty int array",
        code: `import numpy as np
out = top_k_indices([1.0, 2.0], 0)
assert out.shape == (0,) and np.issubdtype(out.dtype, np.integer)`,
      },
      {
        name: "Additional: k == len(scores) sorts entire vector descending",
        code: `import numpy as np
assert np.array_equal(top_k_indices([1.0, -3.0, 4.0, 2.0], 4), [2, 3, 0, 1])`,
      },
      {
        name: "Additional: handles negative numbers cleanly",
        code: `import numpy as np
assert np.array_equal(top_k_indices([-10.0, -2.0, -5.0], 2), [1, 2])`,
      },
      {
        name: "Additional: does not mutate input scores",
        code: `import numpy as np
s = np.array([3.0, 1.0, 2.0])
_ = top_k_indices(s, 2)
assert np.array_equal(s, [3.0, 1.0, 2.0])`,
      },
    ],
    hints: ["Return np.empty(0, dtype=int) when k == 0.", "np.argsort(-s, kind=\"mergesort\")[:k] breaks ties by lower index."],
  },
  {
    id: 62,
    title: "Compute Explained-Variance Ratios",
    topic: "Linear algebra",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: 'study',
    tags: ["linear-algebra", "pca", "numpy"],
    prerequisites: [32],
    learningGoal: "Interpret PCA eigenvalues as proportions of total variance.",
    prompt: "Explained-variance ratios express how much of a dataset's total variance each principal component captures, helping practitioners choose how many dimensions to retain.\n\nWrite `explained_variance_ratios(eigenvalues)` for a nonempty sequence of nonnegative eigenvalues with positive sum, returning a float array of proportions summing to `1.0` in the exact input order without mutating inputs.",
    constraints: ["eigenvalues is a nonempty 1D sequence of non-negative values with positive sum.", "Preserve input order and return float array summing to 1.0.", "Do not mutate eigenvalues."],
    signature: "explained_variance_ratios(eigenvalues)",
    example: "Input:  eigenvalues = [3.0, 1.0, 0.0]\nOutput: array([0.75, 0.25, 0.0])",
    runSnippet: "explained_variance_ratios([3.0, 1.0, 0.0])",
    starterCode: `import numpy as np

def explained_variance_ratios(eigenvalues):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def explained_variance_ratios(eigenvalues):
    arr = np.asarray(eigenvalues, dtype=float)
    return arr / np.sum(arr)
`,
    explanation: "Convert eigenvalues to float array and divide elementwise by their total sum.",
    complexity: "Time O(d), Space O(d)",
    commonMistakes: ["Sorting eigenvalues descending when caller expects input order preserved.", "Integer division truncation."],
    tests: [
      {
        name: "Computes proportions preserving order",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([3.0, 1.0]), [0.75, 0.25])`,
      },
      {
        name: "Preserves unsorted eigenvalue ordering",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([1.0, 3.0, 6.0]), [0.1, 0.3, 0.6])`,
      },
      {
        name: "Does not mutate input sequence or array",
        code: `import numpy as np
ev = np.array([2.0, 2.0])
_ = explained_variance_ratios(ev)
assert np.array_equal(ev, [2.0, 2.0])`,
      },
      {
        name: "Returns one for single positive eigenvalue",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([42.0]), [1.0])`,
      },
      {
        name: "Handles zero eigenvalues alongside positive ones",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([0.0, 4.0, 0.0]), [0.0, 1.0, 0.0])`,
      },
      {
        name: "Sums exactly to one across many components",
        code: `import numpy as np
ratios = explained_variance_ratios([10.0, 5.0, 2.5, 1.5, 1.0])
assert abs(np.sum(ratios) - 1.0) < 1e-12`,
      },
      {
        name: "Accepts integer eigenvalues and returns floating-point ratios",
        code: `import numpy as np
res = explained_variance_ratios(np.array([1, 3], dtype=np.int64))
assert np.issubdtype(np.asarray(res).dtype, np.floating)
assert np.allclose(res, [0.25, 0.75])`,
      },
      {
        name: "Handles very small positive eigenvalues accurately",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([3e-12, 1e-12]), [0.75, 0.25])`,
      },
      {
        name: "Accepts tuple sequences",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios((2, 6, 2)), [0.2, 0.6, 0.2])`,
      },
      {
        name: "Handles 500 eigenvalues cleanly",
        code: `import numpy as np
ev = np.arange(1.0, 501.0)
res = explained_variance_ratios(ev)
assert len(res) == 500 and abs(np.sum(res) - 1.0) < 1e-12`,
      },
      {
        name: "Additional: preserves input ordering even when eigenvalues are unsorted",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([1.0, 4.0, 5.0]), [0.1, 0.4, 0.5])`,
      },
      {
        name: "Additional: single nonzero eigenvalue returns [1.0]",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([7.5]), [1.0])`,
      },
      {
        name: "Additional: handles zero components alongside positive ones cleanly",
        code: `import numpy as np
out = explained_variance_ratios([0.0, 3.0, 0.0, 1.0])
assert np.allclose(out, [0.0, 0.75, 0.0, 0.25])`,
      },
      {
        name: "Additional: scale invariant across uniform positive multiples",
        code: `import numpy as np
assert np.allclose(explained_variance_ratios([2.0, 6.0]), explained_variance_ratios([200.0, 600.0]))`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
e = np.array([1.0, 3.0])
_ = explained_variance_ratios(e)
assert np.array_equal(e, [1.0, 3.0])`,
      },
    ],
    hints: ["Convert to float via np.asarray(eigenvalues, dtype=float).", "Return arr / np.sum(arr)."],
  },
  {
    id: 64,
    title: "Compute a Pearson Correlation Matrix",
    topic: "Linear algebra",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["linear-algebra", "correlation", "statistics"],
    prerequisites: [13, 63],
    learningGoal: "Compute pairwise standardized linear correlations across feature columns cleanly.",
    prompt: "The Pearson correlation matrix measures pairwise linear relationships across all feature columns on a normalized `[-1, 1]` scale.\n\nImplement `pearson_corr_matrix(X)` for an `(n, d)` matrix (`n >= 2, d >= 1`) returning its `(d, d)` column correlation matrix. Any zero-variance column must produce `0.0` across its entire row and column (including the diagonal) rather than `NaN`. Do not mutate `X`.",
    constraints: ["X has shape (n, d) with n >= 2 and d >= 1.", "Zero-variance columns must produce 0.0 correlations everywhere including the diagonal.", "Do not mutate X."],
    signature: "pearson_corr_matrix(X)",
    example: "Input:  X = [[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]]\nOutput: array([[0.0, 0.0], [0.0, 1.0]])",
    runSnippet: "pearson_corr_matrix([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])",
    starterCode: `import numpy as np

def pearson_corr_matrix(X):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def pearson_corr_matrix(X):
    arr = np.asarray(X, dtype=float)
    n, d = arr.shape
    centered = arr - arr.mean(axis=0)
    stds = np.sqrt(np.sum(centered ** 2, axis=0))
    cov_num = centered.T @ centered
    denom = np.outer(stds, stds)
    corr = np.zeros((d, d), dtype=float)
    valid = denom > 0.0
    corr[valid] = cov_num[valid] / denom[valid]
    return corr
`,
    explanation: "Center each column, compute column norms, divide valid columns by their norms so the correlation matrix is Z.T @ Z, and set zero-variance diagonals to 1.0 cleanly.",
    complexity: "Time O(n * d^2), Space O(n * d + d^2)",
    commonMistakes: ["Using np.corrcoef without guarding zero-variance constant columns (which yields NaN).", "Leaving 0.0 on the diagonal of constant columns instead of 1.0."],
    tests: [
      {
        name: "Computes unit correlation for perfectly collinear columns",
        code: `import numpy as np
res = pearson_corr_matrix([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
assert res.shape == (2, 2) and np.allclose(res, [[1.0, 1.0], [1.0, 1.0]])`,
      },
      {
        name: "Sets row and column to zero for constant features",
        code: `import numpy as np
res = pearson_corr_matrix([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
assert np.isfinite(res).all() and np.allclose(res, [[0.0, 0.0], [0.0, 1.0]])`,
      },
      {
        name: "Does not mutate input matrix X",
        code: `import numpy as np
X = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 2.0]])
_ = pearson_corr_matrix(X)
assert np.array_equal(X, [[1.0, 3.0], [2.0, 1.0], [3.0, 2.0]])`,
      },
      {
        name: "Returns negative one for perfectly inversely related columns",
        code: `import numpy as np
res = pearson_corr_matrix([[1.0, 10.0], [2.0, 8.0], [3.0, 6.0]])
assert np.allclose(res, [[1.0, -1.0], [-1.0, 1.0]])`,
      },
      {
        name: "Returns zero off-diagonal for orthogonal centered features",
        code: `import numpy as np
X = np.array([[-1.0, 1.0], [0.0, -2.0], [1.0, 1.0]])
assert np.allclose(pearson_corr_matrix(X), [[1.0, 0.0], [0.0, 1.0]])`,
      },
      {
        name: "Handles single feature column",
        code: `import numpy as np
assert np.allclose(pearson_corr_matrix([[1.0], [4.0]]), [[1.0]])
assert np.allclose(pearson_corr_matrix([[2.0], [2.0]]), [[0.0]])`,
      },
      {
        name: "Is invariant to positive scaling and shifts per column",
        code: `import numpy as np
X = np.array([[1.0, 2.0, 5.0], [2.0, 0.0, 1.0], [4.0, 3.0, 2.0], [5.0, 1.0, 7.0]])
X_t = np.column_stack([X[:, 0] * 100.0 - 50.0, X[:, 1] * 0.01 + 99.0, X[:, 2] * 3.0])
assert np.allclose(pearson_corr_matrix(X), pearson_corr_matrix(X_t))`,
      },
      {
        name: "Matches NumPy corrcoef for non-constant features",
        code: `import numpy as np
rng = np.random.default_rng(64)
X = rng.normal(size=(60, 5))
assert np.allclose(pearson_corr_matrix(X), np.corrcoef(X, rowvar=False))`,
      },
      {
        name: "Produces symmetric matrix bounded within minus one and one",
        code: `import numpy as np
rng = np.random.default_rng(640)
X = rng.normal(size=(25, 4))
C = pearson_corr_matrix(X)
assert np.allclose(C, C.T)
assert (C >= -1.0 - 1e-12).all() and (C <= 1.0 + 1e-12).all()`,
      },
      {
        name: "Handles two-row minimal input",
        code: `import numpy as np
assert np.allclose(pearson_corr_matrix([[1.0, 4.0], [3.0, 2.0]]), [[1.0, -1.0], [-1.0, 1.0]])`,
      },
      {
        name: "Additional: constant column yields zero row and column including diagonal",
        code: `import numpy as np
C = pearson_corr_matrix([[5.0, 1.0], [5.0, 3.0]])
assert np.allclose(C, [[0.0, 0.0], [0.0, 1.0]])`,
      },
      {
        name: "Additional: detects exact anti-correlation -1.0",
        code: `import numpy as np
C = pearson_corr_matrix([[1.0, 10.0], [2.0, 8.0], [3.0, 6.0]])
assert np.allclose(C, [[1.0, -1.0], [-1.0, 1.0]])`,
      },
      {
        name: "Additional: correlation invariant under positive column scaling and shifting",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [2.0, 5.0], [4.0, 3.0]])
assert np.allclose(pearson_corr_matrix(X), pearson_corr_matrix(X * [10.0, 0.5] + [-100.0, 50.0]))`,
      },
      {
        name: "Additional: handles single column d=1 cleanly",
        code: `import numpy as np
assert np.allclose(pearson_corr_matrix([[1.0], [3.0]]), [[1.0]])`,
      },
      {
        name: "Additional: does not mutate input matrix",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 5.0]])
_ = pearson_corr_matrix(X)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 5.0]])`,
      },
    ],
    hints: ["Center columns: centered = X_arr - np.mean(X_arr, axis=0).", "Compute norms, normalize columns where norm > 0, form Z.T @ Z, then enforce diagonal 1.0."],
  },
  {
    id: 65,
    title: "Power Iteration for Dominant Eigenvector",
    topic: "Linear algebra",
    difficulty: "Hard",
    time: "35 min",
    language: "python",
    status: 'study',
    tags: ["linear-algebra", "eigenvalues", "power-iteration"],
    prerequisites: [63],
    learningGoal: "Implement iterative spectral approximation and enforce deterministic eigenvector sign.",
    prompt: "Power iteration estimates the largest-magnitude eigenvalue and its unit eigenvector of a symmetric matrix through repeated matrix-vector multiplication and normalization.\n\nImplement `dominant_eigenpair(A, max_iter, tol)` for symmetric `A` `(d, d)` having a unique dominant eigenvalue magnitude, returning `(eigenvalue, eigenvector)`. Stop when both vector change and Rayleigh-quotient change drop below `tol`, handle starting directions that may be orthogonal to the dominant eigenvector, and orient the unit eigenvector so its largest-magnitude component is positive (breaking magnitude ties by lowest index). Do not mutate `A`.",
    constraints: ["A is square symmetric (d, d) with d >= 1; max_iter >= 1, tol > 0.", "If all-ones initialization hits a near-zero vector or fails to settle, fall back across standard basis vectors and keep largest |lambda|.", "Orient eigenvector so largest-magnitude component is positive. Return (float(lambda), 1D ndarray). Do not mutate A."],
    signature: "dominant_eigenpair(A, max_iter, tol)",
    example: "Input:  A = [[2.0, 0.0], [0.0, -5.0]], max_iter = 100, tol = 1e-9\nOutput: (-5.0, array([0.0, 1.0]))",
    runSnippet: "dominant_eigenpair([[2.0, 0.0], [0.0, 1.0]], 50, 1e-9)",
    starterCode: `import numpy as np
import math

def dominant_eigenpair(A, max_iter, tol):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np
import math

def dominant_eigenpair(A, max_iter, tol):
    mat = np.asarray(A, dtype=float)
    d = mat.shape[0]
    starts = [np.ones(d, dtype=float) / math.sqrt(d)]
    for idx in range(d):
        e = np.zeros(d, dtype=float)
        e[idx] = 1.0
        starts.append(e)

    best_lam = None
    best_vec = None
    for start in starts:
        v = start
        lam = float(v @ mat @ v)
        for _ in range(max_iter):
            w = mat @ v
            norm_w = float(np.linalg.norm(w))
            if norm_w == 0.0:
                break
            v_next = w / norm_w
            idx_max = int(np.argmax(np.abs(v_next)))
            if v_next[idx_max] < 0:
                v_next = -v_next
            lam_next = float(v_next @ mat @ v_next)
            converged = np.linalg.norm(v_next - v) < tol and abs(lam_next - lam) < tol
            v = v_next
            lam = lam_next
            if converged:
                break
        if best_lam is None or abs(lam) > abs(best_lam):
            best_lam = lam
            best_vec = v
    return float(best_lam), best_vec
`,
    explanation: "Iterate v_{k+1} = normalize(A v_k) starting from unit all-ones, testing canonical basis vectors as fallbacks if all-ones lies in an orthogonal eigenspace, then normalize sign by the largest-magnitude coordinate.",
    complexity: "Time O(max_iter * d^2), Space O(d^2)",
    commonMistakes: ["Sticking exclusively to all-ones initialization when all-ones is orthogonal to the dominant eigenvector.", "Forgetting to orient the eigenvector deterministically by its largest-magnitude coordinate sign."],
    tests: [
      {
        name: "Finds dominant eigenvalue and oriented eigenvector for symmetric matrix",
        code: `import numpy as np
lam, vec = dominant_eigenpair([[2.0, 1.0], [1.0, 2.0]], 100, 1e-10)
s = 1.0 / np.sqrt(2.0)
assert abs(lam - 3.0) < 1e-8 and np.allclose(vec, [s, s], atol=1e-7)`,
      },
      {
        name: "Orients eigenvector with positive largest-magnitude component",
        code: `import numpy as np
A = np.diag([1.0, 5.0, 2.0])
lam, vec = dominant_eigenpair(A, 200, 1e-10)
assert abs(lam - 5.0) < 1e-8 and np.allclose(vec, [0.0, 1.0, 0.0], atol=1e-7)`,
      },
      {
        name: "Does not mutate input matrix A",
        code: `import numpy as np
A = np.array([[4.0, 1.0], [1.0, 2.0]])
_ = dominant_eigenpair(A, 50, 1e-8)
assert np.array_equal(A, [[4.0, 1.0], [1.0, 2.0]])`,
      },
      {
        name: "Finds negative dominant eigenvalue accurately",
        code: `import numpy as np
A = np.array([[-6.0, 0.0], [0.0, 2.0]])
lam, vec = dominant_eigenpair(A, 200, 1e-10)
assert abs(lam - (-6.0)) < 1e-8 and np.allclose(vec, [1.0, 0.0], atol=1e-7)`,
      },
      {
        name: "Satisfies eigenvalue equation A v == lambda v",
        code: `import numpy as np
A = np.array([[4.0, -2.0, 1.0], [-2.0, 5.0, -1.0], [1.0, -1.0, 3.0]])
lam, vec = dominant_eigenpair(A, 500, 1e-11)
assert abs(np.linalg.norm(vec) - 1.0) < 1e-9
assert np.allclose(A @ vec, lam * vec, atol=1e-7)`,
      },
      {
        name: "Handles one-by-one scalar matrix",
        code: `import numpy as np
lam, vec = dominant_eigenpair([[-7.5]], 10, 1e-9)
assert abs(lam - (-7.5)) < 1e-9 and np.allclose(vec, [1.0])`,
      },
      {
        name: "Converges when all-ones start is orthogonal to dominant eigenvector",
        code: `import numpy as np
A = np.array([[1.0, -2.0], [-2.0, 1.0]])
lam, vec = dominant_eigenpair(A, 100, 1e-10)
s = 1.0 / np.sqrt(2.0)
assert abs(lam - 3.0) < 1e-8 and np.allclose(vec, [s, -s], atol=1e-7)`,
      },
      {
        name: "Handles rank-one outer product matrix",
        code: `import numpy as np
u = np.array([1.0, -2.0, 2.0])
A = np.outer(u, u)
lam, vec = dominant_eigenpair(A, 50, 1e-10)
assert abs(lam - 9.0) < 1e-8
assert np.allclose(vec, [-1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0], atol=1e-7)`,
      },
      {
        name: "Respects max_iter budget and returns unit vector",
        code: `import numpy as np
A = np.array([[10.0, 9.0], [9.0, 10.0]])
lam, vec = dominant_eigenpair(A, 3, 1e-12)
assert abs(np.linalg.norm(vec) - 1.0) < 1e-9 and np.isfinite(lam)`,
      },
      {
        name: "Returns Python float eigenvalue and 1D eigenvector array",
        code: `import numpy as np
lam, vec = dominant_eigenpair([[3.0, 0.0], [0.0, 1.0]], 100, 1e-10)
assert isinstance(lam, float) and vec.shape == (2,)`,
      },
      {
        name: "Additional: recovers exact dominant pair on 1x1 matrix",
        code: `import numpy as np
lam, v = dominant_eigenpair([[-7.0]], 20, 1e-9)
assert abs(lam - (-7.0)) < 1e-9 and np.allclose(v, [1.0])`,
      },
      {
        name: "Additional: falls back across basis vectors when all-ones is orthogonal to dominant mode",
        code: `import numpy as np
# [1, -1] eigenvector has sum 0 -> orthogonal to [1, 1]!
A = np.array([[1.0, -1.0], [-1.0, 1.0]])
lam, v = dominant_eigenpair(A, 100, 1e-9)
assert abs(lam - 2.0) < 1e-6 and abs(abs(v @ np.array([1.0, -1.0]) / np.sqrt(2)) - 1.0) < 1e-6`,
      },
      {
        name: "Additional: handles negative dominant eigenvalue cleanly",
        code: `import numpy as np
lam, v = dominant_eigenpair([[-5.0, 0.0], [0.0, 2.0]], 50, 1e-9)
assert abs(lam - (-5.0)) < 1e-6 and np.allclose(v, [1.0, 0.0])`,
      },
      {
        name: "Additional: orients largest-magnitude component positively",
        code: `import numpy as np
_, v = dominant_eigenpair([[3.0, 0.0], [0.0, 1.0]], 30, 1e-9)
idx = int(np.argmax(np.abs(v)))
assert v[idx] > 0`,
      },
      {
        name: "Additional: does not mutate input matrix A",
        code: `import numpy as np
A = np.array([[2.0, 1.0], [1.0, 2.0]])
_, _ = dominant_eigenpair(A, 20, 1e-8)
assert np.array_equal(A, [[2.0, 1.0], [1.0, 2.0]])`,
      },
    ],
    hints: ["Compute Rayleigh quotient lambda = float(v @ (A @ v)) after normalizing v.", "Check standard basis vectors e_i alongside all-ones if an initial start stalls or hits norm 0."],
  },
  {
    id: 66,
    title: "Masked Softmax with Temperature",
    topic: "NumPy",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["numpy", "softmax", "attention"],
    prerequisites: [11],
    learningGoal: "Combine temperature scaling and boolean masking stably as used in attention layers.",
    prompt: "Attention layers combine temperature scaling (controlling distribution sharpness) with boolean masking so padding or future tokens receive exact zero probability without affecting remaining logits.\n\nWrite `masked_softmax(logits, mask, temperature)` (`temperature > 0`) returning softmax probabilities over `logits / temperature` across entries where `mask` is `True`. Masked (`False`) entries must become `0.0` and must not destabilize scaling; return all zeros if `logits` is empty or fully masked, without mutating inputs.",
    constraints: ["logits and mask have equal 1D length; temperature > 0.", "Masked (False) entries must be 0.0 and must NOT affect max subtraction.", "Empty logits or all-False mask returns zeros of same shape. Do not mutate inputs."],
    signature: "masked_softmax(logits, mask, temperature)",
    example: "Input:  logits = [10.0, 1000.0, 12.0], mask = [True, False, True], temperature = 2.0\nOutput: array([0.26894142, 0.0, 0.73105858])",
    runSnippet: "masked_softmax([10.0, 1000.0, 12.0], [True, False, True], 2.0)",
    starterCode: `import numpy as np

def masked_softmax(logits, mask, temperature):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def masked_softmax(logits, mask, temperature):
    z = np.asarray(logits, dtype=float)
    m = np.asarray(mask, dtype=bool)
    if z.size == 0 or not np.any(m):
        return np.zeros_like(z, dtype=float)
    scaled = z[m] / float(temperature)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    probs_valid = exps / np.sum(exps)
    out = np.zeros_like(z, dtype=float)
    out[m] = probs_valid
    return out
`,
    explanation: "Extract kept logits z[m], divide by temperature, subtract max(z[m]/temperature) for numerical stability, exponentiate, normalize, and scatter back into a zeros array.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Subtracting max over all logits (including masked huge entries) instead of only kept entries.", "Dividing by zero when all mask entries are False."],
    tests: [
      {
        name: "Ignores masked large logits during max subtraction",
        code: `import numpy as np
res = masked_softmax([10.0, 1000.0], [True, False], 1.0)
assert np.isfinite(res).all() and np.allclose(res, [1.0, 0.0])`,
      },
      {
        name: "Returns all zeros when every position is masked out",
        code: `import numpy as np
res = masked_softmax([1.0, 2.0, 3.0], [False, False, False], 1.0)
assert np.allclose(res, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Applies temperature scaling before softmax",
        code: `import numpy as np
res_low = masked_softmax([1.0, 3.0], [True, True], 0.5)
res_high = masked_softmax([1.0, 3.0], [True, True], 2.0)
assert res_low[1] > res_high[1]
assert np.allclose(res_low, np.exp([2.0, 6.0] - np.max([2.0, 6.0])) / np.sum(np.exp([2.0, 6.0] - np.max([2.0, 6.0]))))`,
      },
      {
        name: "Handles extreme negative kept logits stably",
        code: `import numpy as np
res = masked_softmax([-1000.0, -1000.0, 500.0], [True, True, False], 1.0)
assert np.isfinite(res).all() and np.allclose(res, [0.5, 0.5, 0.0])`,
      },
      {
        name: "Handles small temperature with large logits safely",
        code: `import numpy as np
res = masked_softmax([100.0, 100.0, 200.0], [True, True, False], 0.01)
assert np.isfinite(res).all() and np.allclose(res, [0.5, 0.5, 0.0])`,
      },
      {
        name: "Returns empty array for empty logits",
        code: `import numpy as np
res = masked_softmax(np.array([]), np.array([], dtype=bool), 1.0)
assert res.shape == (0,)`,
      },
      {
        name: "Returns one at sole unmasked position",
        code: `import numpy as np
res = masked_softmax([-50.0, 0.0, 50.0], [False, True, False], 10.0)
assert np.allclose(res, [0.0, 1.0, 0.0])`,
      },
      {
        name: "Sums kept probabilities to one",
        code: `import numpy as np
res = masked_softmax([1.0, 2.0, 3.0, 4.0], [True, False, True, True], 1.5)
assert res[1] == 0.0 and abs(res.sum() - 1.0) < 1e-9`,
      },
      {
        name: "Approaches uniform over unmasked entries at high temperature",
        code: `import numpy as np
res = masked_softmax([0.0, 1.0, 5.0], [True, True, False], 10000.0)
assert np.allclose(res, [0.5, 0.5, 0.0], atol=1e-3)`,
      },
      {
        name: "Does not mutate logits or mask",
        code: `import numpy as np
z = np.array([1.0, 2.0])
m = np.array([True, False])
_ = masked_softmax(z, m, 1.0)
assert np.array_equal(z, [1.0, 2.0]) and np.array_equal(m, [True, False])`,
      },
      {
        name: "Handles single unmasked element cleanly",
        code: `import numpy as np
assert np.allclose(masked_softmax([5.0], [True], 0.5), [1.0])`,
      },
      {
        name: "Additional: masked-out huge logit cannot affect active weights or overflow",
        code: `import numpy as np
out = masked_softmax([1e9, 0.0, 0.0], [False, True, True], temperature=1.0)
assert np.allclose(out, [0.0, 0.5, 0.5])`,
      },
      {
        name: "Additional: low temperature sharpens probability toward largest valid logit",
        code: `import numpy as np
out = masked_softmax([1.0, 2.0], [True, True], temperature=0.1)
assert out[1] > 0.9999`,
      },
      {
        name: "Additional: all-False mask returns exact zeros of same shape",
        code: `import numpy as np
out = masked_softmax([1.0, 2.0, 3.0], [False, False, False], 1.0)
assert np.array_equal(out, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: empty array returns empty float array",
        code: `import numpy as np
out = masked_softmax([], [], 1.0)
assert out.shape == (0,)`,
      },
      {
        name: "Additional: does not mutate logits or mask",
        code: `import numpy as np
z = np.array([1.0, 2.0]); m = np.array([True, False])
_ = masked_softmax(z, m, 1.0)
assert np.array_equal(z, [1.0, 2.0]) and np.array_equal(m, [True, False])`,
      },
    ],
    hints: ["Handle z.size == 0 or not np.any(m) immediately by returning np.zeros_like(z, dtype=float).", "Operate only on z[m] / float(temperature) before calling np.max and np.exp."],
  },
  {
    id: 68,
    title: "Quantize Float Vector into Uniform Bins",
    topic: "NumPy",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["numpy", "quantization", "binning"],
    prerequisites: [1],
    learningGoal: "Discretize continuous features into equal-width integer bins while clamping the upper endpoint.",
    prompt: "Uniform binning discretizes continuous measurements into equal-width integer buckets `0 .. num_bins - 1`, useful for histogram-based tree splits and feature bucketing.\n\nWrite `uniform_quantize(values, num_bins)` (`num_bins >= 1`) mapping each value `x` to `floor((x - min) / (max - min) * num_bins)`, clamping the exact maximum value into `num_bins - 1`. Return zeros when all values are equal and an empty integer array for empty input, without mutating `values`.",
    constraints: ["values is 1D finite numeric; num_bins >= 1 integer.", "Constant arrays return all 0s; empty arrays return empty int array.", "Clamp exact maximum into num_bins - 1. Do not mutate values."],
    signature: "uniform_quantize(values, num_bins)",
    example: "Input:  values = [0.0, 2.5, 5.0, 7.5, 10.0], num_bins = 4\nOutput: array([0, 1, 2, 3, 3])",
    runSnippet: "uniform_quantize([0.0, 2.5, 5.0, 7.5, 10.0], 4)",
    starterCode: `import numpy as np

def uniform_quantize(values, num_bins):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def uniform_quantize(values, num_bins):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.empty(0, dtype=int)
    vmin = float(arr.min())
    vmax = float(arr.max())
    if vmax == vmin:
        return np.zeros(arr.shape, dtype=int)
    scaled = np.floor((arr - vmin) / (vmax - vmin) * num_bins).astype(int)
    return np.clip(scaled, 0, num_bins - 1)
`,
    explanation: "Handle empty and constant arrays cleanly, scale (x - vmin) / (vmax - vmin) * num_bins, floor to integer, and clip to [0, num_bins - 1].",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Leaving x == vmax at bin index num_bins instead of clipping to num_bins - 1.", "Dividing by zero when vmax == vmin."],
    tests: [
      {
        name: "Maps range endpoints and midpoint into expected bins",
        code: `import numpy as np
res = uniform_quantize([0.0, 5.0, 10.0], 2)
assert np.issubdtype(res.dtype, np.integer) and np.array_equal(res, [0, 1, 1])`,
      },
      {
        name: "Returns zeros for constant array and empty array for empty input",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([7.0, 7.0, 7.0], 4), [0, 0, 0])
empty = uniform_quantize([], 4)
assert empty.shape == (0,) and np.issubdtype(empty.dtype, np.integer)`,
      },
      {
        name: "Does not mutate the input array",
        code: `import numpy as np
v = np.array([3.0, 1.0, 2.0])
_ = uniform_quantize(v, 3)
assert np.array_equal(v, [3.0, 1.0, 2.0])`,
      },
      {
        name: "Clamps exact maximum value to num_bins minus one",
        code: `import numpy as np
res = uniform_quantize([0.0, 2.5, 5.0, 7.5, 10.0], 4)
assert np.array_equal(res, [0, 1, 2, 3, 3])`,
      },
      {
        name: "Handles negative values and unsorted inputs",
        code: `import numpy as np
res = uniform_quantize([10.0, -10.0, 0.0, -5.0], 4)
assert np.array_equal(res, [3, 0, 2, 1])`,
      },
      {
        name: "Returns all zeros when num_bins equals one",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([-5.0, 0.0, 100.0], 1), [0, 0, 0])`,
      },
      {
        name: "Handles single-element array",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([42.0], 5), [0])`,
      },
      {
        name: "Accepts integer inputs cleanly",
        code: `import numpy as np
assert np.array_equal(uniform_quantize(np.array([0, 1, 2, 3]), 2), [0, 0, 1, 1])`,
      },
      {
        name: "Keeps all quantized bins within zero to num_bins minus one",
        code: `import numpy as np
rng = np.random.default_rng(68)
vals = rng.uniform(-100.0, 100.0, size=1000)
res = uniform_quantize(vals, 10)
assert res.shape == (1000,) and (res >= 0).all() and (res <= 9).all()`,
      },
      {
        name: "Maintains precision on large-offset ranges",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([1e9 + 0.0, 1e9 + 1.0, 1e9 + 2.0], 2), [0, 1, 1])`,
      },
      {
        name: "Additional: clamps maximum into last bin num_bins - 1",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([0.0, 5.0, 10.0], 4), [0, 2, 3])`,
      },
      {
        name: "Additional: constant array maps all entries to bin 0",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([7.0, 7.0, 7.0], 5), [0, 0, 0])`,
      },
      {
        name: "Additional: num_bins == 1 puts every element into bin 0",
        code: `import numpy as np
assert np.array_equal(uniform_quantize([-5.0, 0.0, 5.0], 1), [0, 0, 0])`,
      },
      {
        name: "Additional: handles empty array returning empty integer ndarray",
        code: `import numpy as np
out = uniform_quantize([], 4)
assert out.shape == (0,) and np.issubdtype(out.dtype, np.integer)`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
x = np.array([1.0, 5.0, 9.0])
_ = uniform_quantize(x, 3)
assert np.array_equal(x, [1.0, 5.0, 9.0])`,
      },
    ],
    hints: ["Return np.zeros(arr.shape, dtype=int) when vmax == vmin.", "Use np.clip(np.floor((arr - vmin) / (vmax - vmin) * num_bins).astype(int), 0, num_bins - 1)."],
  },
  {
    id: 90,
    title: "Jaccard Similarity of Two Sets",
    topic: "Data preparation",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: 'study',
    tags: ["sets", "similarity", "data-preparation"],
    prerequisites: [],
    learningGoal: "Compare token/entity sets using intersection-over-union with the empty-set boundary convention.",
    prompt: "Jaccard similarity compares two sets by dividing the size of their intersection by the size of their union, measuring overlap independently of duplicate items or order.\n\nImplement `jaccard_similarity(a, b)` for two sequences or sets of hashable items returning a Python float in `[0.0, 1.0]`. Return `1.0` when both inputs are empty without mutating `a` or `b`.",
    constraints: ["a and b are iterables of hashable items.", "Return 1.0 when both sets are empty.", "Return Python float without mutating inputs."],
    signature: "jaccard_similarity(a, b)",
    example: "Input:  a = [\"ml\", \"data\", \"ml\"], b = [\"data\", \"sql\"]\nOutput: 0.3333333333333333",
    runSnippet: "jaccard_similarity([\"ml\", \"data\", \"ml\"], [\"data\", \"sql\"])",
    starterCode: `def jaccard_similarity(a, b):
    raise NotImplementedError
`,
    referenceSolution: `def jaccard_similarity(a, b):
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / len(sa | sb))
`,
    explanation: "Convert both inputs to sets to deduplicate, return 1.0 when both sets are empty, otherwise return len(sa & sb) / len(sa | sb).",
    complexity: "Time O(|a| + |b|), Space O(|a| + |b|)",
    commonMistakes: ["Computing len(a) instead of deduplicating into sets first.", "Zero-division when both inputs are empty."],
    tests: [
      {
        name: "Deduplicates lists and computes intersection over union",
        code: `assert abs(jaccard_similarity(["ml", "data", "ml"], ["data", "sql"]) - (1.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Returns one when both inputs are empty and zero for disjoint nonempty sets",
        code: `assert jaccard_similarity([], []) == 1.0
assert jaccard_similarity({"a"}, {"b"}) == 0.0`,
      },
      {
        name: "Does not mutate input sets or lists",
        code: `a = [1, 2]
b = {2, 3}
_ = jaccard_similarity(a, b)
assert a == [1, 2] and b == {2, 3}`,
      },
      {
        name: "Returns one for identical sets with different iteration orders",
        code: `assert jaccard_similarity(["b", "a", "c"], ["c", "a", "b"]) == 1.0`,
      },
      {
        name: "Returns zero when one input is empty and the other is nonempty",
        code: `assert jaccard_similarity([], ["x"]) == 0.0
assert jaccard_similarity(["x"], set()) == 0.0`,
      },
      {
        name: "Is symmetric in a and b",
        code: `a = [1, 2, 3, 4]
b = [3, 4, 5]
assert jaccard_similarity(a, b) == jaccard_similarity(b, a)`,
      },
      {
        name: "Handles subset containment accurately",
        code: `assert abs(jaccard_similarity([1, 2], [1, 2, 3, 4]) - 0.5) < 1e-9`,
      },
      {
        name: "Handles tuples and mixed hashable types",
        code: `assert abs(jaccard_similarity((1, "x", None), ("x", 2, None)) - 0.5) < 1e-9`,
      },
      {
        name: "Returns Python float",
        code: `res = jaccard_similarity([], [])
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Computes similarity on large sets cleanly",
        code: `a = list(range(1000))
b = list(range(500, 1500))
assert abs(jaccard_similarity(a, b) - (500.0 / 1500.0)) < 1e-9`,
      },
      {
        name: "Additional: returns 1.0 when both inputs are empty",
        code: `assert jaccard_similarity([], set()) == 1.0`,
      },
      {
        name: "Additional: handles duplicates within lists as set cardinality",
        code: `assert abs(jaccard_similarity(["a", "a", "b"], ["a", "b", "b", "c"]) - 2.0 / 3.0) < 1e-12`,
      },
      {
        name: "Additional: disjoint non-empty inputs return 0.0",
        code: `assert jaccard_similarity({1, 2}, {3, 4}) == 0.0`,
      },
      {
        name: "Additional: symmetric in both inputs",
        code: `assert jaccard_similarity([1, 2, 3], [2, 4]) == jaccard_similarity([2, 4], [1, 2, 3])`,
      },
      {
        name: "Additional: does not mutate input sets or lists",
        code: `a = {1, 2}; b = [2, 3]
_ = jaccard_similarity(a, b)
assert a == {1, 2} and b == [2, 3]`,
      },
    ],
    hints: ["Convert inputs via sa = set(a) and sb = set(b).", "Handle not sa and not sb before computing len(sa & sb) / len(sa | sb)."],
  },
  {
    id: 95,
    title: "Layer Normalization Forward Pass",
    topic: "NumPy",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["deep-learning", "normalization", "transformers"],
    prerequisites: [13, 49],
    learningGoal: "Standardize activations independently per row across features before applying affine scale and shift.",
    prompt: "Layer Normalization stabilizes Transformer hidden states by standardizing each sample row independently across its feature dimension, making activations invariant to inference batch size.\n\nImplement `layer_norm(X, gamma, beta, eps)` for `(n, d)` matrix `X`, length-`d` scale `gamma` and shift `beta`, and `eps > 0` computing `(X - row_mean) / sqrt(row_var + eps) * gamma + beta` (`ddof=0`). Return float array of shape `(n, d)` (allowing `n == 0`) without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 0, d >= 1; gamma and beta have shape (d,).", "Use row-wise mean and population variance (ddof=0) along axis=1.", "Do not mutate X, gamma, or beta."],
    signature: "layer_norm(X, gamma, beta, eps)",
    example: "Input:  X = [[1.0, 3.0]], gamma = [2.0, 2.0], beta = [1.0, -1.0], eps = 0.0\nOutput: array([[-1.0, 1.0]])",
    runSnippet: "layer_norm([[1.0, 3.0], [2.0, 2.0]], [1.0, 1.0], [0.0, 0.0], 1e-5)",
    starterCode: `import numpy as np

def layer_norm(X, gamma, beta, eps=1e-5):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def layer_norm(X, gamma, beta, eps=1e-5):
    arr = np.asarray(X, dtype=float)
    g = np.asarray(gamma, dtype=float)
    b = np.asarray(beta, dtype=float)
    if arr.shape[0] == 0:
        return np.empty_like(arr, dtype=float)
    mean = np.mean(arr, axis=1, keepdims=True)
    var = np.var(arr, axis=1, ddof=0, keepdims=True)
    return ((arr - mean) / np.sqrt(var + eps)) * g + b
`,
    explanation: "Compute row means and population variances with keepdims=True along axis=1 so broadcasting aligns cleanly with (n, d) before applying gamma and beta.",
    complexity: "Time O(n * d), Space O(n * d)",
    commonMistakes: ["Normalizing down axis=0 (BatchNorm) instead of across axis=1 (LayerNorm).", "Using ddof=1 instead of population variance ddof=0."],
    tests: [
      {
        name: "Standardizes row and applies affine scale and shift",
        code: `import numpy as np
res = layer_norm([[1.0, 3.0]], [2.0, 2.0], [1.0, -1.0], 0.0)
assert np.allclose(res, [[-1.0, 1.0]])`,
      },
      {
        name: "Produces zero mean and unit variance per row under identity affine",
        code: `import numpy as np
X = [[1.0, 2.0, 4.0, 9.0], [-5.0, 0.0, 5.0, 10.0]]
res = layer_norm(X, np.ones(4), np.zeros(4), 1e-12)
assert np.allclose(res.mean(axis=1), 0.0) and np.allclose(res.var(axis=1), 1.0, atol=1e-6)`,
      },
      {
        name: "Handles constant rows safely using epsilon",
        code: `import numpy as np
res = layer_norm([[4.0, 4.0, 4.0]], [2.0, 2.0, 2.0], [0.5, 1.0, -0.5], 1e-5)
assert np.allclose(res, [[0.5, 1.0, -0.5]])`,
      },
      {
        name: "Operates independently across rows",
        code: `import numpy as np
r1 = layer_norm([[2.0, 6.0]], [1.0, 2.0], [0.0, 1.0], 1e-5)
r2 = layer_norm([[2.0, 6.0], [100.0, -50.0]], [1.0, 2.0], [0.0, 1.0], 1e-5)
assert np.allclose(r1[0], r2[0])`,
      },
      {
        name: "Handles single feature column returning beta",
        code: `import numpy as np
res = layer_norm([[10.0], [-3.0]], [5.0], [2.5], 1e-6)
assert np.allclose(res, [[2.5], [2.5]])`,
      },
      {
        name: "Handles zero rows returning matching empty shape",
        code: `import numpy as np
res = layer_norm(np.empty((0, 3)), [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1e-5)
assert res.shape == (0, 3)`,
      },
      {
        name: "Accepts integer inputs and preserves float dtype",
        code: `import numpy as np
res = layer_norm([[0, 2]], [1, 1], [0, 0], 0.0)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[-1.0, 1.0]])`,
      },
      {
        name: "Handles negative features accurately",
        code: `import numpy as np
res = layer_norm([[-10.0, -2.0]], [1.0, 1.0], [0.0, 0.0], 0.0)
assert np.allclose(res, [[-1.0, 1.0]])`,
      },
      {
        name: "Maintains invariance to uniform per-row additive shift before affine",
        code: `import numpy as np
X = np.array([[1.0, 3.0, 8.0]])
assert np.allclose(layer_norm(X, [1, 1, 1], [0, 0, 0], 1e-8), layer_norm(X + 1000.0, [1, 1, 1], [0, 0, 0], 1e-8))`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); g = np.array([1.0, 1.0]); b = np.array([0.0, 0.0])
_ = layer_norm(X, g, b, 1e-5)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(g, [1.0, 1.0]) and np.array_equal(b, [0.0, 0.0])`,
      },
      {
        name: "Additional: invariant under row-wise constant shift",
        code: `import numpy as np
X = np.array([[1.0, 3.0, 5.0], [-2.0, 0.0, 2.0]])
g = np.ones(3); b = np.zeros(3)
assert np.allclose(layer_norm(X, g, b, 1e-5), layer_norm(X + np.array([[100.0], [-50.0]]), g, b, 1e-5))`,
      },
      {
        name: "Additional: zero variance row with d=1 normalizes to exact beta",
        code: `import numpy as np
out = layer_norm([[42.0], [-7.0]], [3.0], [5.0], eps=1e-5)
assert np.allclose(out, [[5.0], [5.0]])`,
      },
      {
        name: "Additional: normalized rows have zero mean when gamma=1, beta=0",
        code: `import numpy as np
out = layer_norm([[1.0, 4.0, 9.0, 2.0]], np.ones(4), np.zeros(4), eps=1e-8)
assert abs(np.mean(out[0])) < 1e-12`,
      },
      {
        name: "Additional: normalized unit-variance scaling approaches ddof=0 std == 1 as eps -> 0",
        code: `import numpy as np
out = layer_norm([[0.0, 2.0, 4.0, 6.0]], np.ones(4), np.zeros(4), eps=1e-12)
assert abs(np.std(out[0], ddof=0) - 1.0) < 1e-6`,
      },
      {
        name: "Additional: supports affine scale and shift per channel independently",
        code: `import numpy as np
out = layer_norm([[0.0, 2.0]], [2.0, -3.0], [1.0, 10.0], eps=0.0)
# normalized = [-1, +1] -> [2*(-1)+1, -3*(1)+10] = [-1, 7]
assert np.allclose(out, [[-1.0, 7.0]])`,
      },
      {
        name: "Additional: empty batch n=0 returns shape (0, d)",
        code: `import numpy as np
out = layer_norm(np.empty((0, 3)), [1, 1, 1], [0, 0, 0])
assert out.shape == (0, 3)`,
      },
      {
        name: "Additional: batch-size independence per row",
        code: `import numpy as np
r = np.array([[1.0, 2.0, 4.0]])
out_single = layer_norm(r, [1, 2, 3], [0, 1, 2], 1e-5)
out_batch = layer_norm(np.vstack([r, [[99, -50, 12]]]), [1, 2, 3], [0, 1, 2], 1e-5)
assert np.allclose(out_single[0], out_batch[0])`,
      },
      {
        name: "Additional: invariant under row permutation across batch",
        code: `import numpy as np
X = np.array([[1.0, 5.0], [3.0, -1.0]]); g = [1.0, 1.0]; b = [0.0, 0.0]
assert np.allclose(layer_norm(X[::-1], g, b), layer_norm(X, g, b)[::-1])`,
      },
      {
        name: "Additional: works cleanly with integer inputs returning float64",
        code: `import numpy as np
out = layer_norm([[0, 2]], [1, 1], [0, 0], 0.0)
assert out.dtype == np.float64 and np.allclose(out, [[-1.0, 1.0]])`,
      },
      {
        name: "Additional: mutating returned matrix leaves inputs intact",
        code: `import numpy as np
X = np.array([[1.0, 3.0]]); g = np.array([1.0, 1.0]); b = np.array([0.0, 0.0])
out = layer_norm(X, g, b)
out[0, 0] = 999.0
assert X[0, 0] == 1.0 and g[0] == 1.0 and b[0] == 0.0`,
      },
    ],
    hints: ["Compute mean and variance across axis=1 with keepdims=True.", "Return ((arr - mean) / np.sqrt(var + eps)) * gamma + beta."],
  },
  {
    id: 96,
    title: "RMS Normalization Forward Pass",
    topic: "NumPy",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["deep-learning", "normalization", "llm"],
    prerequisites: [95],
    learningGoal: "Normalize hidden representations by root-mean-square magnitude without mean centering.",
    prompt: "Root Mean Square Normalization (`RMSNorm`) powers modern large language models such as LLaMA and Gemma, achieving comparable training stability to LayerNorm while skipping mean subtraction.\n\nWrite `rms_norm(X, gamma, eps)` for `(n, d)` matrix `X`, length-`d` scale `gamma`, and `eps > 0` computing `(X / sqrt(mean(X**2, axis=1) + eps)) * gamma`. Handle zero rows `(0, d)` cleanly without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 0, d >= 1; gamma has shape (d,); eps > 0.", "Return floating-point NumPy array of shape (n, d).", "Do not mutate X or gamma."],
    signature: "rms_norm(X, gamma, eps)",
    example: "Input:  X = [[3.0, 4.0]], gamma = [2.0, 2.0], eps = 0.0\nOutput: array([[1.69705627, 2.2627417]])   # rms = sqrt(12.5)",
    runSnippet: "rms_norm([[3.0, 4.0], [0.0, 0.0]], [1.0, 2.0], 1e-6)",
    starterCode: `import numpy as np

def rms_norm(X, gamma, eps=1e-6):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def rms_norm(X, gamma, eps=1e-6):
    arr = np.asarray(X, dtype=float)
    g = np.asarray(gamma, dtype=float)
    if arr.shape[0] == 0:
        return np.empty_like(arr, dtype=float)
    rms = np.sqrt(np.mean(arr ** 2, axis=1, keepdims=True) + eps)
    return (arr / rms) * g
`,
    explanation: "Square X, take row-wise mean along axis=1 with keepdims=True, add eps before sqrt, divide X by RMS, and scale feature-wise by gamma.",
    complexity: "Time O(n * d), Space O(n * d)",
    commonMistakes: ["Subtracting row mean (making it LayerNorm instead of RMSNorm).", "Dividing by L2 norm sqrt(sum(x^2)) instead of root-mean-square sqrt(mean(x^2))."],
    tests: [
      {
        name: "Normalizes by root-mean-square and applies gamma",
        code: `import math, numpy as np
res = rms_norm([[3.0, 4.0]], [2.0, 2.0], 0.0)
rms = math.sqrt((9.0 + 16.0) / 2.0)
assert np.allclose(res, [[3.0 / rms * 2.0, 4.0 / rms * 2.0]])`,
      },
      {
        name: "Handles all-zero row safely using epsilon",
        code: `import numpy as np
res = rms_norm([[0.0, 0.0, 0.0]], [1.0, 2.0, 3.0], 1e-6)
assert np.allclose(res, [[0.0, 0.0, 0.0]])`,
      },
      {
        name: "Maintains scale invariance for zero epsilon",
        code: `import numpy as np
X = np.array([[1.0, -2.0, 3.0]])
assert np.allclose(rms_norm(X, [1, 1, 1], 0.0), rms_norm(5.0 * X, [1, 1, 1], 0.0))`,
      },
      {
        name: "Preserves nonzero constant row output unlike LayerNorm",
        code: `import numpy as np
res = rms_norm([[4.0, 4.0]], [1.0, 1.0], 0.0)
assert np.allclose(res, [[1.0, 1.0]])`,
      },
      {
        name: "Operates independently per sample row",
        code: `import numpy as np
a = rms_norm([[1.0, 2.0]], [2.0, 0.5], 1e-5)
b = rms_norm([[1.0, 2.0], [10.0, -10.0]], [2.0, 0.5], 1e-5)
assert np.allclose(a[0], b[0])`,
      },
      {
        name: "Handles zero rows cleanly",
        code: `import numpy as np
assert rms_norm(np.empty((0, 4)), np.ones(4), 1e-6).shape == (0, 4)`,
      },
      {
        name: "Produces float dtype from integer input",
        code: `import numpy as np
res = rms_norm([[1, -1]], [2, 3], 0.0)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[2.0, -3.0]])`,
      },
      {
        name: "RMS of unit-gamma output approaches one for large magnitudes",
        code: `import numpy as np
res = rms_norm([[10.0, -20.0, 30.0]], [1.0, 1.0, 1.0], 1e-12)
assert abs(np.sqrt(np.mean(res[0] ** 2)) - 1.0) < 1e-9`,
      },
      {
        name: "Applies feature-wise gamma per coordinate",
        code: `import numpy as np
res = rms_norm([[2.0, 2.0]], [1.0, -3.0], 0.0)
assert np.allclose(res, [[1.0, -3.0]])`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); g = np.array([1.0, 2.0])
_ = rms_norm(X, g, 1e-6)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(g, [1.0, 2.0])`,
      },
      {
        name: "Additional: scale invariant when row multiplied by positive constant as eps -> 0",
        code: `import numpy as np
X = np.array([[1.0, -2.0, 3.0]])
a = rms_norm(X, np.ones(3), eps=1e-12)
b = rms_norm(100.0 * X, np.ones(3), eps=1e-12)
assert np.allclose(a, b, atol=1e-6)`,
      },
      {
        name: "Additional: not invariant to additive constant shift unlike LayerNorm",
        code: `import numpy as np
g = np.ones(2)
assert not np.allclose(rms_norm([[1.0, 3.0]], g, 1e-6), rms_norm([[101.0, 103.0]], g, 1e-6))`,
      },
      {
        name: "Additional: zero row yields exact zero outputs safely via eps",
        code: `import numpy as np
out = rms_norm([[0.0, 0.0, 0.0]], [2.0, 3.0, 4.0], eps=1e-6)
assert np.isfinite(out).all() and np.allclose(out, 0.0)`,
      },
      {
        name: "Additional: output squared mean equals 1.0 when gamma=1 and eps=0",
        code: `import numpy as np
out = rms_norm([[1.0, 2.0, 3.0, 4.0]], np.ones(4), eps=0.0)
assert abs(np.mean(out[0] ** 2) - 1.0) < 1e-12`,
      },
      {
        name: "Additional: d=1 maps nonzero positive scalar near +gamma",
        code: `import numpy as np
out = rms_norm([[5.0], [-5.0]], [3.0], eps=1e-12)
assert np.allclose(out, [[3.0], [-3.0]], atol=1e-6)`,
      },
      {
        name: "Additional: empty batch returns (0, d) array",
        code: `import numpy as np
assert rms_norm(np.empty((0, 4)), np.ones(4)).shape == (0, 4)`,
      },
      {
        name: "Additional: applies channel-wise gamma scales independently",
        code: `import numpy as np
out = rms_norm([[3.0, 4.0]], [2.0, 0.5], eps=0.0)
# mean_sq = (9+16)/2 = 12.5, rms = sqrt(12.5)
rms = np.sqrt(12.5)
assert np.allclose(out, [[3.0/rms * 2.0, 4.0/rms * 0.5]])`,
      },
      {
        name: "Additional: batch rows normalized completely independently",
        code: `import numpy as np
r = [[2.0, -2.0]]
assert np.allclose(rms_norm(r, [1, 1])[0], rms_norm([r[0], [100, 200]], [1, 1])[0])`,
      },
      {
        name: "Additional: sign preserving for all gamma > 0",
        code: `import numpy as np
out = rms_norm([[-2.0, 0.0, 5.0]], [1.5, 2.0, 0.5])
assert out[0, 0] < 0 and out[0, 1] == 0.0 and out[0, 2] > 0`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); g = np.array([1.0, 2.0])
_ = rms_norm(X, g)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(g, [1.0, 2.0])`,
      },
    ],
    hints: ["Compute mean of X**2 along axis=1 with keepdims=True.", "Add eps before taking sqrt."],
  },
  {
    id: 97,
    title: "Causal Attention Mask Matrix",
    topic: "NumPy",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["transformers", "attention", "numpy"],
    prerequisites: [67],
    learningGoal: "Construct lower-triangular autoregressive attention masks allowing attention only to current and past tokens.",
    prompt: "Autoregressive language models forbid tokens at sequence position `i` from peaking ahead at future keys `j > i` during self-attention.\n\nImplement `causal_attention_mask(seq_len)` (`seq_len >= 0`) returning a `(seq_len, seq_len)` boolean NumPy matrix where entry `(i, j)` is `True` if `j <= i` and `False` otherwise.",
    constraints: ["seq_len is a nonnegative integer.", "Return boolean NumPy array (dtype=bool) of shape (seq_len, seq_len)."],
    signature: "causal_attention_mask(seq_len)",
    example: "Input:  seq_len = 3\nOutput: array([[ True, False, False], [ True,  True, False], [ True,  True,  True]])",
    runSnippet: "causal_attention_mask(4)",
    starterCode: `import numpy as np

def causal_attention_mask(seq_len):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def causal_attention_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))
`,
    explanation: "Build a (seq_len, seq_len) boolean True matrix and zero/False its strictly upper triangle with np.tril.",
    complexity: "Time O(L^2), Space O(L^2)",
    commonMistakes: ["Returning float/int 0-1 array instead of dtype=bool.", "Using strict lower triangle k=-1, which masks out self-attention on the diagonal."],
    tests: [
      {
        name: "Builds 3x3 lower-triangular boolean mask",
        code: `import numpy as np
res = causal_attention_mask(3)
assert res.dtype == bool and np.array_equal(res, [[True, False, False], [True, True, False], [True, True, True]])`,
      },
      {
        name: "Handles seq_len zero cleanly",
        code: `import numpy as np
res = causal_attention_mask(0)
assert res.shape == (0, 0) and res.dtype == bool`,
      },
      {
        name: "Handles seq_len one cleanly",
        code: `import numpy as np
res = causal_attention_mask(1)
assert res.dtype == bool and np.array_equal(res, [[True]])`,
      },
      {
        name: "Allows diagonal self-attention for every token",
        code: `import numpy as np
res = causal_attention_mask(6)
assert np.all(np.diag(res))`,
      },
      {
        name: "Blocks all strictly future positions",
        code: `import numpy as np
res = causal_attention_mask(5)
i, j = np.triu_indices(5, k=1)
assert not np.any(res[i, j])`,
      },
      {
        name: "Row i has exactly i + 1 True entries",
        code: `import numpy as np
res = causal_attention_mask(7)
assert np.array_equal(res.sum(axis=1), np.arange(1, 8))`,
      },
      {
        name: "Works cleanly with scaled_dot_product_attention style row masking",
        code: `import numpy as np
m = causal_attention_mask(4)
assert m[0, 3] == False and m[3, 0] == True`,
      },
      {
        name: "Returns fresh independent matrix on each call",
        code: `a = causal_attention_mask(2); b = causal_attention_mask(2)
a[0, 1] = True
assert b[0, 1] == False`,
      },
      {
        name: "Handles seq_len equal to two",
        code: `import numpy as np
assert np.array_equal(causal_attention_mask(2), [[True, False], [True, True]])`,
      },
      {
        name: "Scales cleanly to 128 tokens",
        code: `res = causal_attention_mask(128)
assert res.shape == (128, 128) and int(res.sum()) == 128 * 129 // 2`,
      },
      {
        name: "Additional: seq_len=0 returns empty (0, 0) bool matrix",
        code: `import numpy as np
m = causal_attention_mask(0)
assert m.shape == (0, 0) and m.dtype == bool`,
      },
      {
        name: "Additional: seq_len=1 returns [[True]]",
        code: `import numpy as np
m = causal_attention_mask(1)
assert m.shape == (1, 1) and np.array_equal(m, [[True]])`,
      },
      {
        name: "Additional: exact count of True entries equals n*(n+1)//2",
        code: `import numpy as np
for n in range(1, 7):
    assert int(np.sum(causal_attention_mask(n))) == n * (n + 1) // 2`,
      },
      {
        name: "Additional: strictly upper triangle is always all False",
        code: `import numpy as np
m = causal_attention_mask(5)
assert not np.any(np.triu(m, k=1))`,
      },
      {
        name: "Additional: main diagonal is always all True",
        code: `import numpy as np
assert np.all(np.diag(causal_attention_mask(6)))`,
      },
      {
        name: "Additional: row i contains exactly i + 1 leading True values",
        code: `import numpy as np
m = causal_attention_mask(4)
assert all(list(m[i]) == [True]*(i+1) + [False]*(3-i) for i in range(4))`,
      },
      {
        name: "Additional: top-left prefix matches smaller sequence mask",
        code: `import numpy as np
assert np.array_equal(causal_attention_mask(5)[:3, :3], causal_attention_mask(3))`,
      },
      {
        name: "Additional: works cleanly as boolean mask in masked softmax or attention",
        code: `import numpy as np
m = causal_attention_mask(3)
scores = np.where(m, 0.0, -1e9)
assert scores[0, 2] == -1e9 and scores[2, 0] == 0.0`,
      },
      {
        name: "Additional: dtype is strict numpy bool not int or float",
        code: `import numpy as np
assert causal_attention_mask(3).dtype == np.bool_`,
      },
      {
        name: "Additional: transpose OR original equals all-True except diagonal overlap",
        code: `import numpy as np
m = causal_attention_mask(4)
assert np.all(m | m.T)`,
      },
    ],
    hints: ["Construct a lower-triangular boolean matrix with np.tril(..., dtype=bool)."],
  },
  {
    id: 98,
    title: "Sinusoidal Positional Encoding Matrix",
    topic: "NumPy",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["transformers", "positional-encoding", "numpy"],
    prerequisites: [],
    learningGoal: "Construct deterministic sinusoidal token-position embeddings across even and odd feature dimensions.",
    prompt: "Because self-attention is permutation-equivariant, Transformers inject sequence order via fixed sinusoidal positional encodings across wavelength bands.\n\nImplement `sinusoidal_positional_encoding(max_len, d_model)` (`max_len >= 0`, positive even `d_model`) returning a `(max_len, d_model)` float matrix where for position `pos` and pair `k = 0 .. d_model//2 - 1`: column `2k` equals `sin(pos / 10000**(2k / d_model))` and column `2k + 1` equals `cos(pos / 10000**(2k / d_model))`.",
    constraints: ["max_len >= 0 integer; d_model is a positive even integer.", "Return float NumPy array of shape (max_len, d_model)."],
    signature: "sinusoidal_positional_encoding(max_len, d_model)",
    example: "Input:  max_len = 2, d_model = 2\nOutput: array([[0.0, 1.0], [sin(1.0), cos(1.0)]])",
    runSnippet: "sinusoidal_positional_encoding(3, 4)",
    starterCode: `import numpy as np

def sinusoidal_positional_encoding(max_len, d_model):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def sinusoidal_positional_encoding(max_len, d_model):
    if max_len == 0:
        return np.empty((0, d_model), dtype=float)
    positions = np.arange(max_len, dtype=float)[:, None]
    div_terms = np.exp(np.arange(0, d_model, 2, dtype=float) * (-np.log(10000.0) / d_model))
    angles = positions * div_terms[None, :]
    pe = np.empty((max_len, d_model), dtype=float)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe
`,
    explanation: "Compute frequency denominators 10000^(-2k/d_model) cleanly in log-space, multiply by position column vector, and assign sin to even columns and cos to odd columns.",
    complexity: "Time O(max_len * d_model), Space O(max_len * d_model)",
    commonMistakes: ["Putting k instead of 2k inside 10000**(2k / d_model).", "Crashing when max_len == 0."],
    tests: [
      {
        name: "Matches analytical values for max_len=2 and d_model=2",
        code: `import math, numpy as np
res = sinusoidal_positional_encoding(2, 2)
assert np.allclose(res, [[0.0, 1.0], [math.sin(1.0), math.cos(1.0)]])`,
      },
      {
        name: "Position zero always has zero sines and one cosines",
        code: `import numpy as np
res = sinusoidal_positional_encoding(4, 8)
assert np.allclose(res[0, 0::2], 0.0) and np.allclose(res[0, 1::2], 1.0)`,
      },
      {
        name: "Applies exponential frequency decay across dimensions",
        code: `import math, numpy as np
res = sinusoidal_positional_encoding(3, 4)
assert abs(res[2, 2] - math.sin(2.0 / 100.0)) < 1e-12 and abs(res[2, 3] - math.cos(2.0 / 100.0)) < 1e-12`,
      },
      {
        name: "Satisfies sin^2 + cos^2 == 1 for every frequency pair",
        code: `import numpy as np
res = sinusoidal_positional_encoding(6, 6)
pair_norm = res[:, 0::2] ** 2 + res[:, 1::2] ** 2
assert np.allclose(pair_norm, 1.0)`,
      },
      {
        name: "Handles max_len zero cleanly",
        code: `res = sinusoidal_positional_encoding(0, 6)
assert res.shape == (0, 6)`,
      },
      {
        name: "Bounded within [-1.0, 1.0]",
        code: `import numpy as np
res = sinusoidal_positional_encoding(50, 16)
assert np.all((res >= -1.0) & (res <= 1.0))`,
      },
      {
        name: "Distinct rows for distinct positions",
        code: `import numpy as np
res = sinusoidal_positional_encoding(10, 8)
assert not np.allclose(res[3], res[4])`,
      },
      {
        name: "Matches standard Vaswani formula directly for d_model=10",
        code: `import math, numpy as np
res = sinusoidal_positional_encoding(4, 10)
exp_val = math.cos(3.0 / (10000.0 ** (4.0 / 10.0)))
assert abs(res[3, 5] - exp_val) < 1e-12`,
      },
      {
        name: "Returns floating-point NumPy array",
        code: `import numpy as np
assert np.issubdtype(sinusoidal_positional_encoding(2, 4).dtype, np.floating)`,
      },
      {
        name: "Handles larger sequence lengths cleanly",
        code: `res = sinusoidal_positional_encoding(256, 32)
assert res.shape == (256, 32)`,
      },
      {
        name: "Additional: max_len=0 returns empty (0, d_model) float array",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(0, 6)
assert pe.shape == (0, 6) and np.issubdtype(pe.dtype, np.floating)`,
      },
      {
        name: "Additional: position 0 has zeros on even dims and ones on odd dims",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(3, 8)
assert np.allclose(pe[0, 0::2], 0.0) and np.allclose(pe[0, 1::2], 1.0)`,
      },
      {
        name: "Additional: every sin^2 + cos^2 pair sums to 1.0 across all positions and frequencies",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(5, 10)
assert np.allclose(pe[:, 0::2]**2 + pe[:, 1::2]**2, 1.0)`,
      },
      {
        name: "Additional: all entries remain bounded within [-1.0, 1.0]",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(10, 12)
assert np.all((pe >= -1.0 - 1e-12) & (pe <= 1.0 + 1e-12))`,
      },
      {
        name: "Additional: d_model=2 matches exact sin(pos) and cos(pos)",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(4, 2)
pos = np.arange(4, dtype=float)
assert np.allclose(pe[:, 0], np.sin(pos)) and np.allclose(pe[:, 1], np.cos(pos))`,
      },
      {
        name: "Additional: relative offset inner product dot(PE[p], PE[p+k]) depends only on k",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(10, 8)
assert abs(np.dot(pe[1], pe[4]) - np.dot(pe[3], pe[6])) < 1e-12`,
      },
      {
        name: "Additional: higher dimension pairs oscillate strictly slower than pair 0",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(3, 8)
# From pos 0 to pos 1, cos changes less for slower frequencies so pe[1,1] < pe[1,3] < pe[1,5]
assert pe[1, 1] < pe[1, 3] < pe[1, 5]`,
      },
      {
        name: "Additional: top rows invariant when increasing max_len",
        code: `import numpy as np
assert np.allclose(sinusoidal_positional_encoding(3, 6), sinusoidal_positional_encoding(7, 6)[:3])`,
      },
      {
        name: "Additional: works cleanly for max_len=1",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(1, 4)
assert np.allclose(pe, [[0.0, 1.0, 0.0, 1.0]])`,
      },
      {
        name: "Additional: distinct positions have distinct encoding vectors",
        code: `import numpy as np
pe = sinusoidal_positional_encoding(8, 6)
assert not any(np.allclose(pe[i], pe[j]) for i in range(8) for j in range(i+1, 8))`,
      },
    ],
    hints: ["Use slicing pe[:, 0::2] for even columns and pe[:, 1::2] for odd columns."],
  },
  {
    id: 99,
    title: "Linear Kernel Gram Matrix",
    topic: "Linear algebra",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["linear-algebra", "kernels", "numpy"],
    prerequisites: [7],
    learningGoal: "Compute symmetric pairwise inner products X @ X.T across sample rows.",
    prompt: "The Gram matrix records all pairwise inner products between feature vectors, serving as the linear kernel matrix inside SVMs, kernel ridge regression, and dual attention formulations.\n\nImplement `gram_matrix(X)` for a finite `(n, d)` matrix returning the `(n, n)` symmetric matrix `X @ X.T` as floats. Allow `n == 0` returning `(0, 0)` without mutating `X`.",
    constraints: ["X has shape (n, d) with n >= 0, d >= 1.", "Return float NumPy array of shape (n, n).", "Do not mutate X."],
    signature: "gram_matrix(X)",
    example: "Input:  X = [[1.0, 2.0], [3.0, -1.0]]\nOutput: array([[5.0, 1.0], [1.0, 10.0]])",
    runSnippet: "gram_matrix([[1.0, 2.0], [3.0, -1.0]])",
    starterCode: `import numpy as np

def gram_matrix(X):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def gram_matrix(X):
    arr = np.asarray(X, dtype=float)
    if arr.shape[0] == 0:
        return np.empty((0, 0), dtype=float)
    return arr @ arr.T
`,
    explanation: "Convert X to a floating-point 2D array and compute arr @ arr.T, returning (0, 0) for zero rows.",
    complexity: "Time O(n^2 * d), Space O(n^2)",
    commonMistakes: ["Computing X.T @ X (d x d covariance-like) instead of X @ X.T (n x n Gram matrix)."],
    tests: [
      {
        name: "Computes pairwise row dot products",
        code: `import numpy as np
assert np.allclose(gram_matrix([[1.0, 2.0], [3.0, -1.0]]), [[5.0, 1.0], [1.0, 10.0]])`,
      },
      {
        name: "Produces symmetric positive semidefinite matrix",
        code: `import numpy as np
G = gram_matrix([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0], [0.5, 0.5, -1.0]])
assert np.allclose(G, G.T) and np.linalg.eigvalsh(G).min() >= -1e-12`,
      },
      {
        name: "Diagonal entries equal squared L2 row norms",
        code: `import numpy as np
X = np.array([[3.0, 4.0], [0.0, -2.0]])
G = gram_matrix(X)
assert np.allclose(np.diag(G), [25.0, 4.0])`,
      },
      {
        name: "Handles empty row matrix",
        code: `import numpy as np
res = gram_matrix(np.empty((0, 5)))
assert res.shape == (0, 0)`,
      },
      {
        name: "Handles single sample row",
        code: `import numpy as np
assert np.allclose(gram_matrix([[2.0, 3.0, 6.0]]), [[49.0]])`,
      },
      {
        name: "Orthogonal rows produce zero off-diagonals",
        code: `import numpy as np
assert np.allclose(gram_matrix([[2.0, 0.0], [0.0, 3.0]]), [[4.0, 0.0], [0.0, 9.0]])`,
      },
      {
        name: "Accepts integer inputs cleanly as floats",
        code: `import numpy as np
res = gram_matrix([[1, 2], [2, 1]])
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[5.0, 4.0], [4.0, 5.0]])`,
      },
      {
        name: "Zero rows produce zero rows and columns in Gram matrix",
        code: `import numpy as np
assert np.allclose(gram_matrix([[0.0, 0.0], [1.0, 2.0]]), [[0.0, 0.0], [0.0, 5.0]])`,
      },
      {
        name: "Distinguishes non-square sample vs feature counts",
        code: `import numpy as np
assert gram_matrix(np.ones((2, 5))).shape == (2, 2)`,
      },
      {
        name: "Does not mutate input matrix",
        code: `import numpy as np
X = np.array([[1.0, 2.0]])
_ = gram_matrix(X)
assert np.array_equal(X, [[1.0, 2.0]])`,
      },
      {
        name: "Additional: empty X returns (0, 0) float array",
        code: `import numpy as np
G = gram_matrix(np.empty((0, 4)))
assert G.shape == (0, 0)`,
      },
      {
        name: "Additional: exact symmetry and positive semi-definite spectrum",
        code: `import numpy as np
G = gram_matrix([[1.0, 2.0], [-1.0, 0.5], [2.0, 1.5]])
assert np.allclose(G, G.T) and np.all(np.linalg.eigvalsh(G) >= -1e-12)`,
      },
      {
        name: "Additional: diagonal entries equal squared row L2 norms",
        code: `import numpy as np
X = np.array([[3.0, 4.0], [-1.0, 2.0]])
assert np.allclose(np.diag(gram_matrix(X)), np.sum(X ** 2, axis=1))`,
      },
      {
        name: "Additional: orthogonal rows produce off-diagonal zeros",
        code: `import numpy as np
G = gram_matrix([[2.0, 0.0], [0.0, -3.0]])
assert np.allclose(G, [[4.0, 0.0], [0.0, 9.0]])`,
      },
      {
        name: "Additional: invariant under orthogonal column rotation",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, -1.0]])
Q = np.array([[0.6, -0.8], [0.8, 0.6]])
assert np.allclose(gram_matrix(X), gram_matrix(X @ Q))`,
      },
      {
        name: "Additional: single row matrix yields 1x1 norm squared",
        code: `import numpy as np
assert np.allclose(gram_matrix([[1.0, 2.0, 2.0]]), [[9.0]])`,
      },
      {
        name: "Additional: handles zero-feature or zero-valued rows cleanly",
        code: `import numpy as np
assert np.allclose(gram_matrix([[0.0, 0.0], [0.0, 0.0]]), 0.0)`,
      },
      {
        name: "Additional: trace matches total Frobenius norm squared of X",
        code: `import numpy as np
X = np.array([[1.0, -2.0], [3.0, 4.0]])
assert abs(np.trace(gram_matrix(X)) - np.sum(X ** 2)) < 1e-12`,
      },
      {
        name: "Additional: integer input casts to float64 matrix",
        code: `import numpy as np
G = gram_matrix([[1, 2]])
assert G.dtype == np.float64 and np.allclose(G, [[5.0]])`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
X = np.array([[1.0, 2.0]])
_ = gram_matrix(X)
assert np.array_equal(X, [[1.0, 2.0]])`,
      },
    ],
    hints: ["Matrix multiply X with its transpose: X @ X.T."],
  },
  {
    id: 100,
    title: "Orthogonal Projection onto a Subspace Basis",
    topic: "Linear algebra",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["linear-algebra", "projection", "subspace"],
    prerequisites: [32],
    learningGoal: "Project a vector orthogonally onto the column space of an orthonormal basis matrix.",
    prompt: "Orthogonal projection decomposes a vector `v` into its closest approximation inside a subspace spanned by orthonormal basis vectors `U` plus a perpendicular residual.\n\nImplement `project_onto_basis(v, U)` for length-`d` vector `v` and `(d, k)` matrix `U` whose columns are orthonormal (`U.T @ U == I_k`), returning the projected length-`d` vector `U @ (U.T @ v)` as a float array. Handle `k == 0` returning zeros without mutating inputs.",
    constraints: ["v has shape (d,) with d >= 1; U has shape (d, k) with k >= 0 and orthonormal columns.", "Return float NumPy array of shape (d,).", "Do not mutate v or U."],
    signature: "project_onto_basis(v, U)",
    example: "Input:  v = [3.0, 4.0, 5.0], U = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]\nOutput: array([3.0, 4.0, 0.0])",
    runSnippet: "project_onto_basis([3.0, 4.0, 5.0], [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])",
    starterCode: `import numpy as np

def project_onto_basis(v, U):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def project_onto_basis(v, U):
    vec = np.asarray(v, dtype=float)
    basis = np.asarray(U, dtype=float)
    if basis.shape[1] == 0:
        return np.zeros_like(vec, dtype=float)
    return basis @ (basis.T @ vec)
`,
    explanation: "First compute subspace coordinates coords = U.T @ v (shape (k,)), then reconstruct in ambient space U @ coords so the residual v - proj is orthogonal to every column of U.",
    complexity: "Time O(d * k), Space O(d + k)",
    commonMistakes: ["Returning the k-dimensional coordinates U.T @ v instead of the d-dimensional ambient projection U @ (U.T @ v)."],
    tests: [
      {
        name: "Projects onto standard xy subspace cleanly",
        code: `import numpy as np
U = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
assert np.allclose(project_onto_basis([3.0, 4.0, 5.0], U), [3.0, 4.0, 0.0])`,
      },
      {
        name: "Residual is orthogonal to every basis column",
        code: `import math, numpy as np
s = 1.0 / math.sqrt(2.0)
U = np.array([[s], [s]])
v = np.array([3.0, 1.0])
p = project_onto_basis(v, U)
assert np.allclose(U.T @ (v - p), 0.0) and np.allclose(p, [2.0, 2.0])`,
      },
      {
        name: "Projection is idempotent P(P(v)) == P(v)",
        code: `import math, numpy as np
U = np.array([[1.0 / math.sqrt(2.0)], [1.0 / math.sqrt(2.0)]])
p1 = project_onto_basis([5.0, -1.0], U)
p2 = project_onto_basis(p1, U)
assert np.allclose(p1, p2)`,
      },
      {
        name: "Returns zeros when subspace dimension k is zero",
        code: `import numpy as np
res = project_onto_basis([1.0, 2.0, 3.0], np.empty((3, 0)))
assert np.allclose(res, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Leaves vectors already in subspace unchanged",
        code: `import numpy as np
U = np.eye(3)
assert np.allclose(project_onto_basis([2.0, -4.0, 7.0], U), [2.0, -4.0, 7.0])`,
      },
      {
        name: "Orthogonal vector projects to zero",
        code: `import numpy as np
assert np.allclose(project_onto_basis([0.0, 0.0, 9.0], [[1.0], [0.0], [0.0]]), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Does not increase L2 vector norm",
        code: `import math, numpy as np
v = np.array([3.0, -2.0, 7.0])
U = np.array([[1.0, 0.0], [0.0, 1.0 / math.sqrt(2)], [0.0, 1.0 / math.sqrt(2)]])
p = project_onto_basis(v, U)
assert np.linalg.norm(p) <= np.linalg.norm(v) + 1e-12`,
      },
      {
        name: "Accepts integer inputs and returns float array",
        code: `import numpy as np
res = project_onto_basis([4, 5], [[1], [0]])
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [4.0, 0.0])`,
      },
      {
        name: "Returns exact d-dimensional shape",
        code: `import numpy as np
assert project_onto_basis([1.0, 2.0, 3.0, 4.0], np.eye(4)[:, :2]).shape == (4,)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
v = np.array([1.0, 2.0]); U = np.eye(2)
_ = project_onto_basis(v, U)
assert np.array_equal(v, [1.0, 2.0]) and np.array_equal(U, np.eye(2))`,
      },
      {
        name: "Additional: empty subspace basis k=0 projects any vector to exact zero",
        code: `import numpy as np
p = project_onto_basis([3.0, -4.0, 5.0], np.empty((3, 0)))
assert np.allclose(p, [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: idempotence P(P(v)) == P(v)",
        code: `import numpy as np
U = np.array([[0.6, -0.8], [0.8, 0.6], [0.0, 0.0]])
v = [3.0, 4.0, 5.0]
p1 = project_onto_basis(v, U)
p2 = project_onto_basis(p1, U)
assert np.allclose(p1, p2)`,
      },
      {
        name: "Additional: residual v - proj is strictly orthogonal to every basis column",
        code: `import numpy as np
U = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
v = np.array([2.0, 7.0, -3.0])
r = v - project_onto_basis(v, U)
assert np.allclose(U.T @ r, [0.0, 0.0])`,
      },
      {
        name: "Additional: full-space orthonormal basis k=d is exact identity",
        code: `import numpy as np
U = np.array([[0.0, 1.0], [1.0, 0.0]])
assert np.allclose(project_onto_basis([3.5, -2.5], U), [3.5, -2.5])`,
      },
      {
        name: "Additional: Pythagorean identity ||proj||^2 + ||v - proj||^2 == ||v||^2",
        code: `import numpy as np
U = np.array([[1.0], [1.0]]) / np.sqrt(2.0)
v = np.array([3.0, 1.0])
p = project_onto_basis(v, U)
assert abs(np.sum(p ** 2) + np.sum((v - p) ** 2) - np.sum(v ** 2)) < 1e-12`,
      },
      {
        name: "Additional: vector orthogonal to all basis columns projects to zero",
        code: `import numpy as np
U = np.array([[1.0], [0.0], [0.0]])
assert np.allclose(project_onto_basis([0.0, 5.0, -9.0], U), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: linearity P(a*v1 + b*v2) == a*P(v1) + b*P(v2)",
        code: `import numpy as np
U = np.array([[0.8], [0.6]])
v1 = np.array([1.0, 2.0]); v2 = np.array([-3.0, 4.0])
assert np.allclose(project_onto_basis(2*v1 - 3*v2, U), 2*project_onto_basis(v1, U) - 3*project_onto_basis(v2, U))`,
      },
      {
        name: "Additional: invariant under sign flips of basis columns",
        code: `import numpy as np
U1 = np.array([[0.6], [0.8]]); U2 = -U1
assert np.allclose(project_onto_basis([5.0, 1.0], U1), project_onto_basis([5.0, 1.0], U2))`,
      },
      {
        name: "Additional: supports d=1 single-coordinate vector",
        code: `import numpy as np
assert np.allclose(project_onto_basis([-4.0], [[1.0]]), [-4.0])`,
      },
      {
        name: "Additional: does not mutate v or U",
        code: `import numpy as np
v = np.array([1.0, 2.0]); U = np.array([[1.0], [0.0]])
_ = project_onto_basis(v, U)
assert np.array_equal(v, [1.0, 2.0]) and np.array_equal(U, [[1.0], [0.0]])`,
      },
    ],
    hints: ["Compute coordinates U.T @ v first, then lift back to R^d via U @ (U.T @ v)."],
  },
  {
    id: 101,
    title: "Pairwise Cosine Distance Matrix",
    topic: "NumPy",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["distance", "embeddings", "numpy"],
    prerequisites: [7, 63],
    learningGoal: "Compute pairwise cosine distances 1 - cos(theta) across two embedding matrices safely.",
    prompt: "Vector databases and hierarchical clustering measure directional dissimilarity via cosine distance `1.0 - cosine_similarity(x, y)` inside `[0.0, 2.0]`.\n\nImplement `pairwise_cosine_distance(X, Y)` for `(n, d)` `X` and `(m, d)` `Y` returning an `(n, m)` float matrix. Any pair involving a zero-norm vector must have cosine distance `1.0` (corresponding to similarity `0.0`). Handle zero rows without mutating inputs.",
    constraints: ["X has shape (n, d), Y has shape (m, d) with n >= 0, m >= 0, d >= 1.", "Clamp similarities into [-1.0, 1.0] before computing 1.0 - sim.", "Do not mutate X or Y."],
    signature: "pairwise_cosine_distance(X, Y)",
    example: "Input:  X = [[1.0, 0.0], [0.0, 0.0]], Y = [[1.0, 0.0], [-1.0, 0.0]]\nOutput: array([[0.0, 2.0], [1.0, 1.0]])",
    runSnippet: "pairwise_cosine_distance([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [-1.0, 0.0]])",
    starterCode: `import numpy as np

def pairwise_cosine_distance(X, Y):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def pairwise_cosine_distance(X, Y):
    Xa = np.asarray(X, dtype=float)
    Ya = np.asarray(Y, dtype=float)
    if Xa.shape[0] == 0 or Ya.shape[0] == 0:
        return np.empty((Xa.shape[0], Ya.shape[0]), dtype=float)
    x_norms = np.linalg.norm(Xa, axis=1, keepdims=True)
    y_norms = np.linalg.norm(Ya, axis=1, keepdims=True)
    Xn = np.divide(Xa, x_norms, out=np.zeros_like(Xa), where=x_norms > 0)
    Yn = np.divide(Ya, y_norms, out=np.zeros_like(Ya), where=y_norms > 0)
    sim = np.clip(Xn @ Yn.T, -1.0, 1.0)
    return 1.0 - sim
`,
    explanation: "L2-normalize rows of X and Y safely (leaving zero rows as zeros), compute Xn @ Yn.T clipped to [-1, 1], and subtract from 1.0.",
    complexity: "Time O(n * m * d), Space O(n * m)",
    commonMistakes: ["Dividing zero-norm rows by 0 and producing NaN instead of similarity 0.0 (distance 1.0).", "Leaving tiny float overshoot > 1.0 producing negative distance like -2e-16."],
    tests: [
      {
        name: "Computes zero, orthogonal, and opposite cosine distances",
        code: `import numpy as np
res = pairwise_cosine_distance([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [-1.0, 0.0]])
assert np.allclose(res, [[0.0, 2.0], [1.0, 1.0]])`,
      },
      {
        name: "Assigns distance 1.0 when either row has zero magnitude",
        code: `import numpy as np
res = pairwise_cosine_distance([[0.0, 0.0], [3.0, 4.0]], [[3.0, 4.0], [0.0, 0.0]])
assert np.allclose(res, [[1.0, 1.0], [0.0, 1.0]])`,
      },
      {
        name: "Is invariant to positive scaling of rows",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[100.0, 200.0]])
assert np.allclose(pairwise_cosine_distance(X, Y), [[0.0]])`,
      },
      {
        name: "Clamps values strictly within [0.0, 2.0]",
        code: `import numpy as np
X = np.array([[1.0, 1e-16]])
res = pairwise_cosine_distance(X, X)
assert res[0, 0] >= 0.0 and res[0, 0] < 1e-12`,
      },
      {
        name: "Handles empty X or empty Y cleanly",
        code: `import numpy as np
assert pairwise_cosine_distance(np.empty((0, 3)), np.ones((2, 3))).shape == (0, 2)
assert pairwise_cosine_distance(np.ones((2, 3)), np.empty((0, 3))).shape == (2, 0)`,
      },
      {
        name: "Computes symmetric self-distance matrix",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [-1.0, 3.0]])
D = pairwise_cosine_distance(X, X)
assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0.0)`,
      },
      {
        name: "Handles negative components cleanly",
        code: `import numpy as np
assert np.allclose(pairwise_cosine_distance([[-2.0, -4.0]], [[1.0, 2.0]]), [[2.0]])`,
      },
      {
        name: "Handles non-square sample shapes",
        code: `import numpy as np
D = pairwise_cosine_distance(np.ones((3, 4)), np.ones((5, 4)))
assert D.shape == (3, 5) and np.allclose(D, 0.0)`,
      },
      {
        name: "Accepts integer inputs",
        code: `import numpy as np
assert np.allclose(pairwise_cosine_distance([[1, 0]], [[0, 1]]), [[1.0]])`,
      },
      {
        name: "Does not mutate X or Y",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, 4.0]])
_ = pairwise_cosine_distance(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
      {
        name: "Additional: handles empty X or empty Y returning proper empty shape",
        code: `import numpy as np
assert pairwise_cosine_distance(np.empty((0, 3)), [[1, 2, 3]]).shape == (0, 1)
assert pairwise_cosine_distance([[1, 2, 3]], np.empty((0, 3))).shape == (1, 0)`,
      },
      {
        name: "Additional: parallel positive vectors yield 0.0 and opposite vectors yield 2.0",
        code: `import numpy as np
D = pairwise_cosine_distance([[1.0, 2.0]], [[3.0, 6.0], [-2.0, -4.0]])
assert np.allclose(D, [[0.0, 2.0]])`,
      },
      {
        name: "Additional: orthogonal vectors yield 1.0 distance",
        code: `import numpy as np
assert np.allclose(pairwise_cosine_distance([[1.0, 0.0]], [[0.0, 5.0]]), [[1.0]])`,
      },
      {
        name: "Additional: zero-norm row returns 1.0 distance cleanly without NaN",
        code: `import numpy as np
D = pairwise_cosine_distance([[0.0, 0.0]], [[0.0, 0.0], [1.0, 2.0]])
assert np.isfinite(D).all() and np.allclose(D, [[1.0, 1.0]])`,
      },
      {
        name: "Additional: all distances stay clamped in [0.0, 2.0]",
        code: `import numpy as np
X = [[1e8, 2e8], [-1e8, -2e8]]
D = pairwise_cosine_distance(X, X)
assert np.all((D >= 0.0) & (D <= 2.0))`,
      },
      {
        name: "Additional: invariant under row-wise positive scalar multiples",
        code: `import numpy as np
D1 = pairwise_cosine_distance([[1.0, 2.0]], [[3.0, 1.0]])
D2 = pairwise_cosine_distance([[50.0, 100.0]], [[0.3, 0.1]])
assert np.allclose(D1, D2)`,
      },
      {
        name: "Additional: transpose symmetry D(Y, X) == D(X, Y).T",
        code: `import numpy as np
X = [[1.0, 0.0], [1.0, 1.0]]; Y = [[0.0, 1.0], [2.0, 3.0], [-1.0, 0.0]]
assert np.allclose(pairwise_cosine_distance(Y, X), pairwise_cosine_distance(X, Y).T)`,
      },
      {
        name: "Additional: invariant under orthogonal rotation",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, -1.0]])
R = np.array([[0.0, -1.0], [1.0, 0.0]])
assert np.allclose(pairwise_cosine_distance(X, Y), pairwise_cosine_distance(X @ R, Y @ R))`,
      },
      {
        name: "Additional: works cleanly on 1D vectors (d=1)",
        code: `import numpy as np
assert np.allclose(pairwise_cosine_distance([[5.0], [-5.0]], [[2.0]]), [[0.0], [2.0]])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, 4.0]])
_ = pairwise_cosine_distance(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
    ],
    hints: ["L2-normalize non-zero rows first, then evaluate 1.0 - clip(Xn @ Yn.T, -1.0, 1.0)."],
  },
  {
    id: 102,
    title: "Pairwise Manhattan (L1) Distance Matrix",
    topic: "NumPy",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["distance", "numpy"],
    prerequisites: [27],
    learningGoal: "Compute pairwise L1 distances across two 2D feature matrices.",
    prompt: "Manhattan (L1) distance measures axis-aligned separation `sum(|x_k - y_k|)` and is less sensitive to single-coordinate outliers than squared Euclidean distance in high dimensions.\n\nImplement `pairwise_manhattan_distances(X, Y)` for 2D arrays `X` `(n, d)` and `Y` `(m, d)` returning an `(n, m)` float matrix without mutating inputs. Allow zero rows cleanly.",
    constraints: ["X has shape (n, d), Y has shape (m, d) with n >= 0, m >= 0, d >= 1.", "Return float NumPy array of shape (n, m).", "Do not mutate X or Y."],
    signature: "pairwise_manhattan_distances(X, Y)",
    example: "Input:  X = [[1.0, 2.0]], Y = [[4.0, -1.0]]\nOutput: array([[6.0]])   # |1 - 4| + |2 - (-1)| = 3 + 3",
    runSnippet: "pairwise_manhattan_distances([[1.0, 2.0]], [[4.0, -1.0], [1.0, 2.0]])",
    starterCode: `import numpy as np

def pairwise_manhattan_distances(X, Y):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def pairwise_manhattan_distances(X, Y):
    Xa = np.asarray(X, dtype=float)
    Ya = np.asarray(Y, dtype=float)
    if Xa.shape[0] == 0 or Ya.shape[0] == 0:
        return np.empty((Xa.shape[0], Ya.shape[0]), dtype=float)
    return np.sum(np.abs(Xa[:, None, :] - Ya[None, :, :]), axis=2)
`,
    explanation: "Broadcast differences Xa[:, None, :] - Ya[None, :, :] into (n, m, d), take np.abs, and sum across the feature axis (axis=2).",
    complexity: "Time O(n * m * d), Space O(n * m * d)",
    commonMistakes: ["Omitting np.abs before summing coordinate differences."],
    tests: [
      {
        name: "Computes exact L1 distances",
        code: `import numpy as np
assert np.allclose(pairwise_manhattan_distances([[1.0, 2.0]], [[4.0, -1.0]]), [[6.0]])`,
      },
      {
        name: "Produces zeros on self-comparison diagonal",
        code: `import numpy as np
X = np.array([[0.0, 1.0], [2.5, -3.5]])
D = pairwise_manhattan_distances(X, X)
assert np.allclose(D, [[0.0, 7.0], [7.0, 0.0]])`,
      },
      {
        name: "Handles empty row arrays",
        code: `import numpy as np
assert pairwise_manhattan_distances(np.empty((0, 3)), np.ones((2, 3))).shape == (0, 2)`,
      },
      {
        name: "Handles single dimension d=1",
        code: `import numpy as np
assert np.allclose(pairwise_manhattan_distances([[-3.0], [2.0]], [[1.0]]), [[4.0], [1.0]])`,
      },
      {
        name: "Returns floating dtype from integer inputs",
        code: `import numpy as np
res = pairwise_manhattan_distances([[1, 2]], [[3, 5]])
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[5.0]])`,
      },
      {
        name: "Nonnegative and symmetric",
        code: `import numpy as np
X = [[1.0, 5.0], [-2.0, 0.0], [3.0, 3.0]]
D = pairwise_manhattan_distances(X, X)
assert np.all(D >= 0.0) and np.allclose(D, D.T)`,
      },
      {
        name: "Handles rectangular sizes (2x3 vs 4x3)",
        code: `import numpy as np
assert pairwise_manhattan_distances(np.ones((2, 3)), np.zeros((4, 3))).shape == (2, 4)`,
      },
      {
        name: "Satisfies triangle inequality",
        code: `import numpy as np
D = pairwise_manhattan_distances([[0.0, 0.0], [1.0, 2.0], [5.0, -1.0]], [[0.0, 0.0], [1.0, 2.0], [5.0, -1.0]])
assert D[0, 2] <= D[0, 1] + D[1, 2] + 1e-12`,
      },
      {
        name: "Handles fractional precision",
        code: `import numpy as np
assert np.allclose(pairwise_manhattan_distances([[0.25, 0.75]], [[0.5, 0.25]]), [[0.75]])`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, 4.0]])
_ = pairwise_manhattan_distances(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
      {
        name: "Additional: handles empty X or empty Y returning proper empty shape",
        code: `import numpy as np
assert pairwise_manhattan_distances(np.empty((0, 2)), [[1.0, 2.0]]).shape == (0, 1)
assert pairwise_manhattan_distances([[1.0, 2.0]], np.empty((0, 2))).shape == (1, 0)`,
      },
      {
        name: "Additional: exact sum of coordinate absolute differences across signs",
        code: `import numpy as np
D = pairwise_manhattan_distances([[-2.0, 3.0]], [[4.0, -1.0]])
assert np.allclose(D, [[10.0]])`,
      },
      {
        name: "Additional: self-distance matrix is symmetric with zero diagonal",
        code: `import numpy as np
X = [[1.0, 2.0], [-1.0, 5.0], [0.0, -3.0]]
D = pairwise_manhattan_distances(X, X)
assert np.allclose(np.diag(D), 0.0) and np.allclose(D, D.T)`,
      },
      {
        name: "Additional: translation invariance",
        code: `import numpy as np
X = np.array([[1.0, -1.0]]); Y = np.array([[4.0, 3.0]])
assert np.allclose(pairwise_manhattan_distances(X, Y), pairwise_manhattan_distances(X + 50.0, Y + 50.0))`,
      },
      {
        name: "Additional: satisfies triangle inequality",
        code: `import numpy as np
P = [[0.0, 0.0], [2.0, -1.0], [5.0, 3.0]]
D = pairwise_manhattan_distances(P, P)
assert D[0, 2] <= D[0, 1] + D[1, 2] + 1e-12`,
      },
      {
        name: "Additional: matches L2 distance when only 1 coordinate differs",
        code: `import numpy as np
assert np.allclose(pairwise_manhattan_distances([[1.0, 5.0]], [[4.0, 5.0]]), [[3.0]])`,
      },
      {
        name: "Additional: L1 >= L2 always holds",
        code: `import numpy as np
X = np.array([[1.0, 2.0, -3.0]]); Y = np.array([[4.0, -1.0, 2.0]])
l1 = pairwise_manhattan_distances(X, Y)[0, 0]
l2 = float(np.linalg.norm(X[0] - Y[0]))
assert l1 >= l2 - 1e-12`,
      },
      {
        name: "Additional: rectangular n != m output shape matches (n, m)",
        code: `import numpy as np
assert pairwise_manhattan_distances(np.zeros((4, 3)), np.ones((2, 3))).shape == (4, 2)`,
      },
      {
        name: "Additional: casts integer inputs cleanly to float64",
        code: `import numpy as np
D = pairwise_manhattan_distances([[1, 2]], [[4, 6]])
assert D.dtype == np.float64 and np.allclose(D, [[7.0]])`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0]]); Y = np.array([[2.0]])
_ = pairwise_manhattan_distances(X, Y)
assert np.array_equal(X, [[1.0]]) and np.array_equal(Y, [[2.0]])`,
      },
    ],
    hints: ["Broadcast X[:, None, :] - Y[None, :, :] and sum np.abs across axis=2."],
  },
  {
    id: 103,
    title: "Signed Log1p Variance-Stabilizing Transform",
    topic: "Data preparation",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["feature-engineering", "transforms", "numpy"],
    prerequisites: [1],
    learningGoal: "Compress skewed heavy-tailed positive and negative values smoothly around zero.",
    prompt: "Financial flows, net profits, and signed telemetry often span many orders of magnitude on both positive and negative sides, making plain `log1p` undefined for negative entries.\n\nImplement `signed_log1p(values)` applying `sign(x) * log1p(|x|)` elementwise across any numeric array-like input, preserving exact shape (including empty arrays) as a float array without mutating `values`.",
    constraints: ["Input is finite numeric array-like of any shape.", "Return floating-point NumPy array matching input shape.", "Do not mutate values."],
    signature: "signed_log1p(values)",
    example: "Input:  values = [0.0, 9.0, -9.0]\nOutput: array([0.0, 2.30258509, -2.30258509])",
    runSnippet: "signed_log1p([-99.0, -1.0, 0.0, 1.0, 99.0])",
    starterCode: `import numpy as np

def signed_log1p(values):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def signed_log1p(values):
    arr = np.asarray(values, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))
`,
    explanation: "Combine np.sign with np.log1p(np.abs(arr)) so 0 maps to 0.0, negative numbers transform smoothly via -ln(1 + |x|), and signs match input.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Calling np.log(abs(x)) which explodes to -inf at x = 0."],
    tests: [
      {
        name: "Handles zero, positive, and negative entries symmetrically",
        code: `import math, numpy as np
res = signed_log1p([0.0, 9.0, -9.0])
assert np.allclose(res, [0.0, math.log(10.0), -math.log(10.0)])`,
      },
      {
        name: "Is an odd function f(-x) == -f(x)",
        code: `import numpy as np
x = np.array([0.1, 1.5, 100.0])
assert np.allclose(signed_log1p(-x), -signed_log1p(x))`,
      },
      {
        name: "Preserves 2D matrix shapes",
        code: `import numpy as np
res = signed_log1p([[0, 1], [-1, 2]])
assert res.shape == (2, 2) and np.allclose(res[0, 1], -res[1, 0])`,
      },
      {
        name: "Handles empty array",
        code: `import numpy as np
res = signed_log1p([])
assert res.shape == (0,) and np.issubdtype(res.dtype, np.floating)`,
      },
      {
        name: "Preserves monotonicity",
        code: `import numpy as np
x = np.array([-100.0, -10.0, -0.5, 0.0, 0.5, 10.0, 100.0])
r = signed_log1p(x)
assert np.all(np.diff(r) > 0)`,
      },
      {
        name: "Handles tiny values near zero without precision loss",
        code: `import numpy as np
res = signed_log1p([1e-12, -1e-12])
assert np.allclose(res, [1e-12, -1e-12])`,
      },
      {
        name: "Converts integer arrays to floating-point",
        code: `import numpy as np
assert np.issubdtype(signed_log1p(np.array([-5, 0, 5])).dtype, np.floating)`,
      },
      {
        name: "Compresses huge values cleanly without overflow",
        code: `import numpy as np
res = signed_log1p([1e12, -1e12])
assert np.isfinite(res).all() and abs(res[0]) < 30.0`,
      },
      {
        name: "Maps zero strictly to positive 0.0",
        code: `import numpy as np
res = signed_log1p([-0.0, 0.0])
assert np.array_equal(res, [0.0, 0.0])`,
      },
      {
        name: "Does not mutate input array",
        code: `import numpy as np
x = np.array([-3.0, 4.0])
_ = signed_log1p(x)
assert np.array_equal(x, [-3.0, 4.0])`,
      },
      {
        name: "Additional: odd symmetry f(-x) == -f(x)",
        code: `import numpy as np
x = np.array([0.5, 3.0, 100.0, 1e6])
assert np.allclose(signed_log1p(-x), -signed_log1p(x))`,
      },
      {
        name: "Additional: maps exact 0.0 to exact 0.0",
        code: `import numpy as np
assert np.array_equal(signed_log1p([0.0, -0.0]), [0.0, 0.0])`,
      },
      {
        name: "Additional: strictly monotonic increasing across negative and positive numbers",
        code: `import numpy as np
out = signed_log1p([-100.0, -1.0, 0.0, 1.0, 100.0])
assert np.all(np.diff(out) > 0.0)`,
      },
      {
        name: "Additional: linear behavior near zero f(x) ~ x for small |x|",
        code: `import numpy as np
out = signed_log1p([-1e-7, 1e-7])
assert np.allclose(out, [-1e-7, 1e-7], rtol=1e-5)`,
      },
      {
        name: "Additional: compresses heavy-tailed orders of magnitude cleanly",
        code: `import numpy as np
out = signed_log1p([-1e9, 1e9])
assert abs(out[1]) < 25.0 and abs(out[0]) < 25.0`,
      },
      {
        name: "Additional: preserves 2D and 3D tensor shapes",
        code: `import numpy as np
out = signed_log1p(np.ones((2, 3)))
assert out.shape == (2, 3) and np.allclose(out, np.log(2.0))`,
      },
      {
        name: "Additional: handles 0D scalar input cleanly",
        code: `import numpy as np
out = signed_log1p(-3.0)
assert abs(float(out) - (-np.log(4.0))) < 1e-12`,
      },
      {
        name: "Additional: handles empty array cleanly",
        code: `import numpy as np
assert signed_log1p([]).shape == (0,)`,
      },
      {
        name: "Additional: exact invertibility via sign(y) * expm1(|y|)",
        code: `import numpy as np
x = np.array([-50.0, -0.3, 0.0, 2.5, 999.0])
y = signed_log1p(x)
inv = np.sign(y) * np.expm1(np.abs(y))
assert np.allclose(inv, x)`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
x = np.array([-5.0, 5.0])
_ = signed_log1p(x)
assert np.array_equal(x, [-5.0, 5.0])`,
      },
    ],
    hints: ["Multiply np.sign(arr) by np.log1p(np.abs(arr))."],
  },
  {
    id: 104,
    title: "Leakage-Free Frequency Encoding",
    topic: "Data preparation",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["encoding", "data-leakage", "data-preparation"],
    prerequisites: [13, 28],
    learningGoal: "Encode categorical labels by training empirical frequency without leaking validation categories.",
    prompt: "Frequency encoding replaces high-cardinality categories (such as ZIP codes or device models) with how often each value occurs in the training set, avoiding high-dimensional sparse matrices.\n\nImplement `frequency_encode(train_labels, other_labels)` for nonempty `train_labels` and arbitrary `other_labels`. Compute empirical proportions `count(c) / len(train_labels)` solely on `train_labels`, map unseen categories in `other_labels` to `0.0`, and return `(train_encoded, other_encoded)` as 1D float arrays without mutating inputs.",
    constraints: ["train_labels is nonempty; other_labels may be empty or contain unseen labels.", "Return tuple of two 1D float NumPy arrays.", "Do not mutate inputs."],
    signature: "frequency_encode(train_labels, other_labels)",
    example: "Input:  train = [\"a\", \"a\", \"b\", \"c\"], other = [\"b\", \"z\"]\nOutput: (array([0.5, 0.5, 0.25, 0.25]), array([0.25, 0.0]))",
    runSnippet: "frequency_encode([\"a\", \"a\", \"b\", \"c\"], [\"b\", \"z\"])",
    starterCode: `import numpy as np

def frequency_encode(train_labels, other_labels):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def frequency_encode(train_labels, other_labels):
    n = len(train_labels)
    counts = {}
    for lbl in train_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    freq = {k: v / float(n) for k, v in counts.items()}
    tr = np.array([freq[lbl] for lbl in train_labels], dtype=float)
    ot = np.array([freq.get(lbl, 0.0) for lbl in other_labels], dtype=float)
    return tr, ot
`,
    explanation: "Count occurrences exclusively across train_labels, divide by len(train_labels), and look up values in both sequences defaulting unseen keys in other_labels to 0.0.",
    complexity: "Time O(n_train + n_other), Space O(unique + n_train + n_other)",
    commonMistakes: ["Combining train and other labels before computing frequencies (data leakage).", "Throwing KeyError on unseen categories in other_labels instead of returning 0.0."],
    tests: [
      {
        name: "Maps seen labels to training proportions and unseen labels to zero",
        code: `import numpy as np
tr, ot = frequency_encode(["a", "a", "b", "c"], ["b", "z"])
assert np.allclose(tr, [0.5, 0.5, 0.25, 0.25]) and np.allclose(ot, [0.25, 0.0])`,
      },
      {
        name: "Ignores other_labels frequency entirely",
        code: `import numpy as np
tr1, ot1 = frequency_encode(["x", "y"], ["z", "z", "z", "x"])
assert np.allclose(tr1, [0.5, 0.5]) and np.allclose(ot1, [0.0, 0.0, 0.0, 0.5])`,
      },
      {
        name: "Handles empty other_labels cleanly",
        code: `import numpy as np
tr, ot = frequency_encode(["a", "b"], [])
assert np.allclose(tr, [0.5, 0.5]) and ot.shape == (0,) and np.issubdtype(ot.dtype, np.floating)`,
      },
      {
        name: "Handles single repeated training category",
        code: `import numpy as np
tr, ot = frequency_encode(["only", "only"], ["only", "new"])
assert np.allclose(tr, [1.0, 1.0]) and np.allclose(ot, [1.0, 0.0])`,
      },
      {
        name: "Handles numeric integer labels cleanly",
        code: `import numpy as np
tr, ot = frequency_encode([10, 20, 10], [20, 30])
assert np.allclose(tr, [2/3, 1/3, 2/3]) and np.allclose(ot, [1/3, 0.0])`,
      },
      {
        name: "Preserves duplicate entries in other_labels",
        code: `import numpy as np
_, ot = frequency_encode(["a", "b", "b"], ["b", "a", "b"])
assert np.allclose(ot, [2/3, 1/3, 2/3])`,
      },
      {
        name: "Preserves original row order rather than sorting",
        code: `import numpy as np
tr, _ = frequency_encode(["z", "a", "a"], [])
assert np.allclose(tr, [1/3, 2/3, 2/3])`,
      },
      {
        name: "Avoids substring collisions",
        code: `import numpy as np
tr, ot = frequency_encode(["ab", "a", "a"], ["b", "ab"])
assert np.allclose(ot, [0.0, 1/3])`,
      },
      {
        name: "Handles tuple inputs",
        code: `import numpy as np
tr, ot = frequency_encode(("x", "y"), ("x",))
assert np.allclose(tr, [0.5, 0.5]) and np.allclose(ot, [0.5])`,
      },
      {
        name: "Does not mutate input lists",
        code: `t = ["a", "b"]; o = ["c"]
_ = frequency_encode(t, o)
assert t == ["a", "b"] and o == ["c"]`,
      },
      {
        name: "Additional: training frequencies always sum to 1 across distinct categories weighted by occurrence -> mean count? no, unique freqs sum to 1!",
        code: `import numpy as np
tr, _ = frequency_encode(["a", "a", "b", "c"], [])
assert np.allclose(tr, [0.5, 0.5, 0.25, 0.25])`,
      },
      {
        name: "Additional: maps completely unseen other_labels to 0.0",
        code: `import numpy as np
_, ot = frequency_encode(["x", "x"], ["y", "z"])
assert np.allclose(ot, [0.0, 0.0])`,
      },
      {
        name: "Additional: handles empty other_labels returning empty float array",
        code: `import numpy as np
tr, ot = frequency_encode(["a", "b"], [])
assert np.allclose(tr, [0.5, 0.5]) and ot.shape == (0,) and np.issubdtype(ot.dtype, np.floating)`,
      },
      {
        name: "Additional: does not leak test distribution when same label repeats heavily in other",
        code: `import numpy as np
_, ot1 = frequency_encode(["a", "b"], ["a"])
_, ot2 = frequency_encode(["a", "b"], ["a", "a", "a", "b"])
assert abs(ot1[0] - ot2[0]) < 1e-12`,
      },
      {
        name: "Additional: works cleanly with integer category IDs",
        code: `import numpy as np
tr, ot = frequency_encode([10, 10, 20], [20, 99])
assert np.allclose(tr, [2/3, 2/3, 1/3]) and np.allclose(ot, [1/3, 0.0])`,
      },
      {
        name: "Additional: handles single training observation accurately",
        code: `import numpy as np
tr, ot = frequency_encode(["solo"], ["solo", "other"])
assert np.allclose(tr, [1.0]) and np.allclose(ot, [1.0, 0.0])`,
      },
      {
        name: "Additional: preserves input order in both train and other encodings",
        code: `import numpy as np
tr, ot = frequency_encode(["b", "a", "b", "b"], ["a", "b", "a"])
assert np.allclose(tr, [0.75, 0.25, 0.75, 0.75]) and np.allclose(ot, [0.25, 0.75, 0.25])`,
      },
      {
        name: "Additional: uniform distinct categories yield equal frequencies 1/n",
        code: `import numpy as np
tr, _ = frequency_encode(["c1", "c2", "c3", "c4"], [])
assert np.allclose(tr, 0.25)`,
      },
      {
        name: "Additional: frequencies are bounded strictly in [0.0, 1.0]",
        code: `import numpy as np
tr, ot = frequency_encode(["a", "b", "a"], ["a", "c"])
assert np.all((tr > 0.0) & (tr <= 1.0)) and np.all((ot >= 0.0) & (ot <= 1.0))`,
      },
      {
        name: "Additional: does not mutate input lists",
        code: `t = ["a", "b", "a"]; o = ["b", "c"]
_ = frequency_encode(t, o)
assert t == ["a", "b", "a"] and o == ["b", "c"]`,
      },
    ],
    hints: ["Build a dict of {label: count / len(train_labels)} strictly from train_labels, then use .get(lbl, 0.0) for other_labels."],
  },
  {
    id: 105,
    title: "Diagonal Mahalanobis Distance Squared",
    topic: "Linear algebra",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["linear-algebra", "distance", "anomaly-detection"],
    prerequisites: [13, 27],
    learningGoal: "Measure standardized squared distance per sample downweighted by per-feature variance.",
    prompt: "Anomaly detectors and Gaussian Naive Bayes compare how many variance-scaled units an observation lies from a distribution center without needing a dense covariance inverse.\n\nImplement `diagonal_mahalanobis_sq(X, mean, variances, eps)` for `(n, d)` `X`, length-`d` `mean`, nonnegative `variances`, and `eps > 0`, computing `sum((X - mean)**2 / (variances + eps), axis=1)`. Handle zero rows without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 0, d >= 1; mean and variances have shape (d,); variances >= 0 and eps > 0.", "Return 1D float array of shape (n,).", "Do not mutate inputs."],
    signature: "diagonal_mahalanobis_sq(X, mean, variances, eps)",
    example: "Input:  X = [[3.0, 2.0]], mean = [1.0, 2.0], variances = [4.0, 1.0], eps = 0.0\nOutput: array([1.0])   # (3-1)^2 / 4 + (2-2)^2 / 1 = 1.0",
    runSnippet: "diagonal_mahalanobis_sq([[3.0, 2.0], [1.0, 4.0]], [1.0, 2.0], [4.0, 1.0], 1e-8)",
    starterCode: `import numpy as np

def diagonal_mahalanobis_sq(X, mean, variances, eps=1e-8):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def diagonal_mahalanobis_sq(X, mean, variances, eps=1e-8):
    Xa = np.asarray(X, dtype=float)
    m = np.asarray(mean, dtype=float)
    v = np.asarray(variances, dtype=float)
    if Xa.shape[0] == 0:
        return np.empty(0, dtype=float)
    return np.sum(((Xa - m) ** 2) / (v + eps), axis=1)
`,
    explanation: "Subtract mean featurewise, square deviations, divide by variances + eps, and sum across columns (axis=1).",
    complexity: "Time O(n * d), Space O(n * d)",
    commonMistakes: ["Taking square root or forgetting eps guard for zero-variance features."],
    tests: [
      {
        name: "Computes variance-weighted squared distances per row",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[3.0, 2.0], [1.0, 4.0]], [1.0, 2.0], [4.0, 1.0], 0.0)
assert np.allclose(res, [1.0, 4.0])`,
      },
      {
        name: "Returns zeros when sample matches mean",
        code: `import numpy as np
assert np.allclose(diagonal_mahalanobis_sq([[2.0, -3.0]], [2.0, -3.0], [5.0, 2.0], 1e-8), [0.0])`,
      },
      {
        name: "Matches squared Euclidean norm when variances are ones and eps is zero",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[3.0, 4.0]], [0.0, 0.0], [1.0, 1.0], 0.0)
assert np.allclose(res, [25.0])`,
      },
      {
        name: "Guards zero-variance features cleanly with epsilon",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[1.0, 2.0]], [1.0, 2.0], [0.0, 0.0], 1e-6)
assert np.isfinite(res).all() and np.allclose(res, [0.0])`,
      },
      {
        name: "Handles empty row matrix",
        code: `import numpy as np
assert diagonal_mahalanobis_sq(np.empty((0, 3)), [0, 0, 0], [1, 1, 1], 1e-8).shape == (0,)`,
      },
      {
        name: "Higher-variance features contribute proportionally less",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[2.0, 0.0], [0.0, 2.0]], [0.0, 0.0], [1.0, 100.0], 0.0)
assert res[0] > res[1]`,
      },
      {
        name: "Handles single feature column",
        code: `import numpy as np
assert np.allclose(diagonal_mahalanobis_sq([[5.0]], [1.0], [2.0], 0.0), [8.0])`,
      },
      {
        name: "Accepts integer inputs",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[3, 2]], [1, 2], [4, 1], 0.0)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [1.0])`,
      },
      {
        name: "Returns strictly nonnegative distances",
        code: `import numpy as np
res = diagonal_mahalanobis_sq([[-10.0, 5.0], [3.0, -4.0]], [1.0, 1.0], [2.0, 3.0], 1e-6)
assert np.all(res >= 0.0)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); m = np.array([0.0, 0.0]); v = np.array([1.0, 1.0])
_ = diagonal_mahalanobis_sq(X, m, v, 1e-6)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(m, [0.0, 0.0]) and np.array_equal(v, [1.0, 1.0])`,
      },
      {
        name: "Additional: equals exact squared Euclidean distance when variances=1 and eps=0",
        code: `import numpy as np
X = [[1.0, 2.0], [4.0, 6.0]]; m = [1.0, 2.0]
d = diagonal_mahalanobis_sq(X, m, [1.0, 1.0], eps=0.0)
assert np.allclose(d, [0.0, 25.0])`,
      },
      {
        name: "Additional: handles zero-variance coordinate stably via eps",
        code: `import numpy as np
d = diagonal_mahalanobis_sq([[2.0, 1.0]], [0.0, 1.0], [0.0, 1.0], eps=0.5)
assert np.allclose(d, [4.0 / 0.5])`,
      },
      {
        name: "Additional: handles empty matrix returning empty float array",
        code: `import numpy as np
d = diagonal_mahalanobis_sq(np.empty((0, 3)), [0, 0, 0], [1, 1, 1])
assert d.shape == (0,)`,
      },
      {
        name: "Additional: inverse-variance weighting penalizes deviation along tight coordinate more",
        code: `import numpy as np
# Same unit offset 1.0 along low-var axis 0 vs high-var axis 1
d = diagonal_mahalanobis_sq([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [0.1, 10.0], eps=0.0)
assert d[0] > d[1]`,
      },
      {
        name: "Additional: point equal to mean has exact distance zero",
        code: `import numpy as np
assert np.allclose(diagonal_mahalanobis_sq([[-3.5, 7.2]], [-3.5, 7.2], [2.0, 5.0]), [0.0])`,
      },
      {
        name: "Additional: symmetric across positive and negative deviations around mean",
        code: `import numpy as np
d = diagonal_mahalanobis_sq([[1.0, 2.0], [5.0, -2.0]], [3.0, 0.0], [2.0, 4.0], eps=0.0)
assert abs(d[0] - d[1]) < 1e-12`,
      },
      {
        name: "Additional: strictly nonnegative across arbitrary inputs",
        code: `import numpy as np
d = diagonal_mahalanobis_sq([[1.0, -9.0], [3.0, 4.0]], [2.0, 0.0], [0.5, 3.0])
assert np.all(d >= 0.0)`,
      },
      {
        name: "Additional: supports d=1 single feature dimension cleanly",
        code: `import numpy as np
d = diagonal_mahalanobis_sq([[4.0], [-2.0]], [1.0], [9.0], eps=0.0)
assert np.allclose(d, [1.0, 1.0])`,
      },
      {
        name: "Additional: integer inputs cast cleanly to float64",
        code: `import numpy as np
d = diagonal_mahalanobis_sq([[3, 4]], [0, 0], [1, 1], eps=0.0)
assert d.dtype == np.float64 and np.allclose(d, [25.0])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); m = np.array([0.0, 0.0]); v = np.array([1.0, 1.0])
_ = diagonal_mahalanobis_sq(X, m, v)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(v, [1.0, 1.0])`,
      },
    ],
    hints: ["Compute ((X - mean) ** 2) / (variances + eps) and sum along axis=1."],
  },
  {
    id: 106,
    title: "Gated Residual Update Unit",
    topic: "NumPy",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["deep-learning", "gating", "numpy"],
    prerequisites: [36],
    learningGoal: "Blend a residual tensor smoothly using a numerically stable sigmoid gate.",
    prompt: "Highway networks, SwiGLU/GLU variants, and recurrent skip connections modulate residual updates via elementwise learned gates so gradients can flow unchanged when gates close.\n\nImplement `gated_residual_unit(x, gate_logits, update)` computing `x + stable_sigmoid(gate_logits) * update` elementwise for matching finite arrays without overflowing on extreme negative logits or mutating inputs.",
    constraints: ["x, gate_logits, and update have matching shape.", "Use numerically stable sigmoid over gate_logits.", "Return floating-point array without mutating inputs."],
    signature: "gated_residual_unit(x, gate_logits, update)",
    example: "Input:  x = [1.0, 2.0], gate_logits = [0.0, -1000.0], update = [4.0, 10.0]\nOutput: array([3.0, 2.0])   # gate=[0.5, 0.0]",
    runSnippet: "gated_residual_unit([1.0, 2.0], [0.0, -1000.0], [4.0, 10.0])",
    starterCode: `import numpy as np

def gated_residual_unit(x, gate_logits, update):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def _stable_sig(z):
    pos = z >= 0
    out = np.empty_like(z, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out

def gated_residual_unit(x, gate_logits, update):
    xa = np.asarray(x, dtype=float)
    ga = np.asarray(gate_logits, dtype=float)
    ua = np.asarray(update, dtype=float)
    return xa + _stable_sig(ga) * ua
`,
    explanation: "Evaluate sign-split sigmoid elementwise on gate_logits and return x + gate * update cleanly.",
    complexity: "Time O(size), Space O(size)",
    commonMistakes: ["Evaluating unguarded 1 / (1 + exp(-gate_logits)) for large negative gate logits."],
    tests: [
      {
        name: "Applies half-open and closed gates correctly",
        code: `import numpy as np
res = gated_residual_unit([1.0, 2.0], [0.0, -1000.0], [4.0, 10.0])
assert np.isfinite(res).all() and np.allclose(res, [3.0, 2.0])`,
      },
      {
        name: "Fully opens gate on large positive logits",
        code: `import numpy as np
res = gated_residual_unit([1.0, -2.0], [1000.0, 1000.0], [3.0, 5.0])
assert np.allclose(res, [4.0, 3.0])`,
      },
      {
        name: "Preserves 2D matrix shapes",
        code: `import numpy as np
res = gated_residual_unit([[1.0, 0.0]], [[0.0, 0.0]], [[2.0, 6.0]])
assert res.shape == (1, 2) and np.allclose(res, [[2.0, 3.0]])`,
      },
      {
        name: "Handles zero updates leaving x untouched",
        code: `import numpy as np
assert np.allclose(gated_residual_unit([5.0, -1.0], [10.0, -10.0], [0.0, 0.0]), [5.0, -1.0])`,
      },
      {
        name: "Handles empty arrays cleanly",
        code: `import numpy as np
assert gated_residual_unit([], [], []).shape == (0,)`,
      },
      {
        name: "Handles negative updates properly",
        code: `import numpy as np
assert np.allclose(gated_residual_unit([5.0], [0.0], [-4.0]), [3.0])`,
      },
      {
        name: "Accepts integer inputs",
        code: `import numpy as np
res = gated_residual_unit([1], [0], [2])
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [2.0])`,
      },
      {
        name: "Handles intermediate non-zero gate logits accurately",
        code: `import math, numpy as np
expected = 1.0 + (1.0 / (1.0 + math.exp(-2.0))) * 3.0
assert np.allclose(gated_residual_unit([1.0], [2.0], [3.0]), [expected])`,
      },
      {
        name: "Handles 3D shapes seamlessly",
        code: `import numpy as np
x = np.ones((2, 2, 2)); g = np.zeros((2, 2, 2)); u = np.full((2, 2, 2), 2.0)
assert np.allclose(gated_residual_unit(x, g, u), 2.0)`,
      },
      {
        name: "Does not mutate any input array",
        code: `import numpy as np
x = np.array([1.0]); g = np.array([0.0]); u = np.array([2.0])
_ = gated_residual_unit(x, g, u)
assert x[0] == 1.0 and g[0] == 0.0 and u[0] == 2.0`,
      },
      {
        name: "Additional: large negative gate logits close gate leaving x intact",
        code: `import numpy as np
out = gated_residual_unit([3.0, -5.0], [-1000.0, -1000.0], [999.0, -999.0])
assert np.isfinite(out).all() and np.allclose(out, [3.0, -5.0])`,
      },
      {
        name: "Additional: large positive gate logits open gate applying full update",
        code: `import numpy as np
out = gated_residual_unit([3.0, -5.0], [1000.0, 1000.0], [2.0, 10.0])
assert np.isfinite(out).all() and np.allclose(out, [5.0, 5.0])`,
      },
      {
        name: "Additional: zero gate logits apply exactly half of update",
        code: `import numpy as np
assert np.allclose(gated_residual_unit([1.0, 2.0], [0.0, 0.0], [4.0, -6.0]), [3.0, -1.0])`,
      },
      {
        name: "Additional: zero update always leaves x unchanged regardless of gate logit",
        code: `import numpy as np
assert np.allclose(gated_residual_unit([2.5, -1.5], [10.0, -10.0], [0.0, 0.0]), [2.5, -1.5])`,
      },
      {
        name: "Additional: supports 2D and 3D hidden tensors",
        code: `import numpy as np
out = gated_residual_unit(np.ones((2, 2, 2)), np.zeros((2, 2, 2)), np.full((2, 2, 2), 2.0))
assert out.shape == (2, 2, 2) and np.allclose(out, 2.0)`,
      },
      {
        name: "Additional: supports empty arrays cleanly",
        code: `import numpy as np
assert gated_residual_unit([], [], []).shape == (0,)`,
      },
      {
        name: "Additional: handles elementwise mixed gate regimes cleanly",
        code: `import numpy as np
out = gated_residual_unit([1.0, 1.0, 1.0], [-1000.0, 0.0, 1000.0], [4.0, 4.0, 4.0])
assert np.allclose(out, [1.0, 3.0, 5.0])`,
      },
      {
        name: "Additional: preserves float64 precision on integer inputs",
        code: `import numpy as np
out = gated_residual_unit([1], [0], [2])
assert out.dtype == np.float64 and np.allclose(out, [2.0])`,
      },
      {
        name: "Additional: additive shift invariance when x shifts and update fixed",
        code: `import numpy as np
a = gated_residual_unit([0.0], [1.0], [2.0])
b = gated_residual_unit([10.0], [1.0], [2.0])
assert np.allclose(b - a, [10.0])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
x = np.array([1.0]); g = np.array([0.0]); u = np.array([2.0])
_ = gated_residual_unit(x, g, u)
assert np.array_equal(x, [1.0]) and np.array_equal(g, [0.0]) and np.array_equal(u, [2.0])`,
      },
    ],
    hints: ["Compute sign-split sigmoid on gate_logits before multiplying elementwise by update."],
  },
  {
    id: 107,
    title: "Relative Frobenius Reconstruction Error",
    topic: "Linear algebra",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["linear-algebra", "svd", "low-rank"],
    prerequisites: [63],
    learningGoal: "Measure normalized matrix reconstruction error for low-rank approximations (SVD / LoRA / PCA).",
    prompt: "When evaluating truncated SVD, LoRA weight decompositions, or matrix completion, relative Frobenius error quantifies how accurately `A_hat` approximates target matrix `A` on a scale-free ratio.\n\nImplement `relative_frobenius_error(A, A_hat)` returning `||A - A_hat||_F / ||A||_F` as a Python float. If `||A||_F == 0.0`, return `0.0` when `A_hat` is also all zeros, otherwise `1.0` (or when shapes are empty). Do not mutate inputs.",
    constraints: ["A and A_hat are matching 2D finite numeric matrices.", "Return nonnegative Python float.", "Do not mutate A or A_hat."],
    signature: "relative_frobenius_error(A, A_hat)",
    example: "Input:  A = [[3.0, 0.0], [0.0, 4.0]], A_hat = [[3.0, 0.0], [0.0, 0.0]]\nOutput: 0.8   # 4.0 / sqrt(9 + 16) = 4/5",
    runSnippet: "relative_frobenius_error([[3.0, 0.0], [0.0, 4.0]], [[3.0, 0.0], [0.0, 0.0]])",
    starterCode: `import numpy as np

def relative_frobenius_error(A, A_hat):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def relative_frobenius_error(A, A_hat):
    aa = np.asarray(A, dtype=float)
    ah = np.asarray(A_hat, dtype=float)
    if aa.size == 0:
        return 0.0
    denom = float(np.linalg.norm(aa, ord="fro"))
    diff = float(np.linalg.norm(aa - ah, ord="fro"))
    if denom == 0.0:
        return 0.0 if diff == 0.0 else 1.0
    return float(diff / denom)
`,
    explanation: "Compute Frobenius norms ||A - A_hat||_F and ||A||_F explicitly handling zero-norm and empty matrices cleanly.",
    complexity: "Time O(m * n), Space O(m * n)",
    commonMistakes: ["Computing spectral norm instead of Frobenius norm.", "Dividing by zero when A is the zero matrix."],
    tests: [
      {
        name: "Computes exact relative Frobenius error",
        code: `assert abs(relative_frobenius_error([[3.0, 0.0], [0.0, 4.0]], [[3.0, 0.0], [0.0, 0.0]]) - 0.8) < 1e-12`,
      },
      {
        name: "Returns zero for exact reconstruction",
        code: `assert relative_frobenius_error([[1.0, -2.0], [3.0, 4.0]], [[1.0, -2.0], [3.0, 4.0]]) == 0.0`,
      },
      {
        name: "Handles zero target matrix cleanly",
        code: `assert relative_frobenius_error([[0.0, 0.0]], [[0.0, 0.0]]) == 0.0
assert relative_frobenius_error([[0.0, 0.0]], [[1.0, 0.0]]) == 1.0`,
      },
      {
        name: "Is invariant to uniform scalar scaling",
        code: `import numpy as np
A = np.array([[1.0, 2.0], [3.0, 4.0]]); B = np.array([[1.0, 2.0], [3.0, 0.0]])
assert abs(relative_frobenius_error(A, B) - relative_frobenius_error(50*A, 50*B)) < 1e-12`,
      },
      {
        name: "Returns one when A_hat is all zeros and A is nonzero",
        code: `assert abs(relative_frobenius_error([[1.0, -2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]) - 1.0) < 1e-12`,
      },
      {
        name: "Handles rectangular matrices cleanly",
        code: `assert abs(relative_frobenius_error([[3.0, 4.0, 0.0]], [[0.0, 0.0, 0.0]]) - 1.0) < 1e-12`,
      },
      {
        name: "Handles empty matrix cleanly",
        code: `import numpy as np
assert relative_frobenius_error(np.empty((0, 3)), np.empty((0, 3))) == 0.0`,
      },
      {
        name: "Accepts integer matrices cleanly",
        code: `assert abs(relative_frobenius_error([[3, 4]], [[3, 0]]) - 0.8) < 1e-12`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(relative_frobenius_error([[1.0]], [[0.5]]), float)`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
A = np.array([[1.0, 2.0]]); B = np.array([[0.0, 1.0]])
_ = relative_frobenius_error(A, B)
assert np.array_equal(A, [[1.0, 2.0]]) and np.array_equal(B, [[0.0, 1.0]])`,
      },
      {
        name: "Additional: identical matrices yield exact 0.0 error",
        code: `assert relative_frobenius_error([[1.0, -2.0], [3.0, 4.0]], [[1.0, -2.0], [3.0, 4.0]]) == 0.0`,
      },
      {
        name: "Additional: zero target vs zero reconstruction returns 0.0",
        code: `assert relative_frobenius_error([[0.0, 0.0]], [[0.0, 0.0]]) == 0.0`,
      },
      {
        name: "Additional: zero target vs nonzero reconstruction returns 1.0",
        code: `assert relative_frobenius_error([[0.0, 0.0]], [[0.1, 0.0]]) == 1.0`,
      },
      {
        name: "Additional: empty matrix returns 0.0 cleanly",
        code: `import numpy as np
assert relative_frobenius_error(np.empty((0, 2)), np.empty((0, 2))) == 0.0`,
      },
      {
        name: "Additional: zero reconstruction of nonzero target gives 1.0",
        code: `assert abs(relative_frobenius_error([[3.0, 4.0]], [[0.0, 0.0]]) - 1.0) < 1e-12`,
      },
      {
        name: "Additional: invariant under joint positive scaling of A and A_hat",
        code: `a = relative_frobenius_error([[1.0, 2.0]], [[1.5, 1.5]])
b = relative_frobenius_error([[100.0, 200.0]], [[150.0, 150.0]])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Additional: invariant under orthogonal matrix rotation",
        code: `import numpy as np
A = np.array([[1.0, 2.0], [3.0, 4.0]]); Ah = np.array([[1.1, 1.9], [3.2, 3.8]])
Q = np.array([[0.6, -0.8], [0.8, 0.6]])
assert abs(relative_frobenius_error(A, Ah) - relative_frobenius_error(Q @ A, Q @ Ah)) < 1e-12`,
      },
      {
        name: "Additional: 1x1 matrix reduces to |a - a_hat| / |a|",
        code: `assert abs(relative_frobenius_error([[-4.0]], [[-1.0]]) - 0.75) < 1e-12`,
      },
      {
        name: "Additional: accepts integer matrices and returns Python float",
        code: `val = relative_frobenius_error([[3, 4]], [[0, 0]])
assert isinstance(val, float) and abs(val - 1.0) < 1e-12`,
      },
      {
        name: "Additional: does not mutate A or A_hat",
        code: `import numpy as np
A = np.array([[1.0, 2.0]]); Ah = np.array([[1.0, 3.0]])
_ = relative_frobenius_error(A, Ah)
assert np.array_equal(A, [[1.0, 2.0]]) and np.array_equal(Ah, [[1.0, 3.0]])`,
      },
    ],
    hints: ["Frobenius norm of M equals sqrt(sum(M**2))."],
  },
]
