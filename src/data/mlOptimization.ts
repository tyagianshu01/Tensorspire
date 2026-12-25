import type { Problem } from '../problems.types'

export const mlOptimizationProblems: Problem[] = [
  {
    id: 5,
    title: 'One Gradient Descent Update',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'preview',
    tags: ['gradient-descent', 'linear-regression', 'optimization'],
    prerequisites: [1],
    learningGoal: 'Compute simultaneous batch MSE parameter updates without mutating input arrays.',
    prompt: "Batch gradient descent minimizes Mean Squared Error `(1/n) * sum((X @ w + b - y)^2)` by nudging both weights and intercept simultaneously down the loss surface.\n\nImplement `gradient_step(X, y, weights, bias, learning_rate)` using gradients `2/n * X.T @ (pred - y)` and `2/n * sum(pred - y)` computed from the initial parameters, returning `(updated_weights, updated_bias)` without mutating inputs.",
    constraints: [
      'X has shape (n, d) with n >= 1; y has shape (n,); weights has shape (d,).',
      'Inputs may be NumPy arrays or nested Python lists.',
      'Return updated_weights with shape (d,) and updated_bias as a scalar float.',
    ],
    signature: 'gradient_step(X, y, weights, bias, learning_rate)',
    example: "Input:  X = [[1.0], [2.0]], y = [2.0, 4.0], weights = [0.0], bias = 0.0, learning_rate = 0.1\nOutput: (array([1.0]), 0.6)",
    runSnippet: 'gradient_step([[1.0], [2.0]], [2.0, 4.0], [0.0], 0.0, 0.1)',
    starterCode: `import numpy as np

def gradient_step(X, y, weights, bias, learning_rate):
    # Return (updated_weights, updated_bias).
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def gradient_step(X, y, weights, bias, learning_rate):
    xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    wa = np.asarray(weights, dtype=float)
    n = xa.shape[0]
    errors = (xa @ wa + bias) - ya
    dw = (2.0 / n) * (xa.T @ errors)
    db = (2.0 / n) * float(np.sum(errors))
    return wa - learning_rate * dw, float(bias - learning_rate * db)
`,
    explanation:
      'Compute predictions and residual errors before modifying either parameter, then update weights and bias simultaneously using the factor 2/n.',
    complexity: 'Time O(n * d), Space O(n + d)',
    commonMistakes: [
      'Updating weights in place before computing bias error, or mutating weights.',
      'Omitting the 2/n factor on the bias gradient.',
      'Assuming X, y, weights are always NumPy arrays instead of converting Python lists.',
    ],
    tests: [
      {
        name: "Performs one batch update",
        code: `import numpy as np
X = np.array([[1.0], [2.0]])
y = np.array([2.0, 4.0])
new_weights, new_bias = gradient_step(X, y, np.array([0.0]), 0.0, 0.1)
assert np.allclose(new_weights, [1.0])
assert abs(new_bias - 0.6) < 1e-9`,
      },
      {
        name: "Does not mutate the provided weights",
        code: `import numpy as np
weights = np.array([0.0])
gradient_step(np.array([[1.0]]), np.array([1.0]), weights, 0.0, 0.1)
assert np.array_equal(weights, [0.0])`,
      },
      {
        name: "Handles multiple features and non-zero initial parameters",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
y = np.array([1.0, 2.0, 3.0])
w = np.array([0.5, -0.5])
nw, nb = gradient_step(X, y, w, 1.0, 0.05)
expected_w = w - 0.05 * (2.0 / 3.0) * np.array([-17.5, -22.0])
expected_b = 1.0 - 0.05 * (-3.0)
assert np.allclose(nw, expected_w)
assert abs(nb - expected_b) < 1e-9`,
      },
      {
        name: "Works when features exceed samples",
        code: `import numpy as np
X = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
y = np.array([1.0, 3.0])
w = np.array([1.0, 1.0, 1.0])
nw, nb = gradient_step(X, y, w, 0.0, 0.1)
assert nw.shape == (3,)
assert np.allclose(nw, [1.1, 1.0, 0.9])
assert abs(nb - 0.1) < 1e-9`,
      },
      {
        name: "Leaves parameters unchanged at exact zero residual",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
y = np.array([5.0, 11.0])
nw, nb = gradient_step(X, y, np.array([1.0, 2.0]), 0.0, 0.1)
assert np.allclose(nw, [1.0, 2.0])
assert abs(nb) < 1e-12`,
      },
      {
        name: "Leaves parameters unchanged when learning rate is zero",
        code: `import numpy as np
X = np.array([[1.0], [2.0]])
y = np.array([2.0, 4.0])
nw, nb = gradient_step(X, y, np.array([3.0]), -2.0, 0.0)
assert np.allclose(nw, [3.0]) and nb == -2.0`,
      },
      {
        name: "Computes exact update for a single observation",
        code: `import numpy as np
nw, nb = gradient_step(np.array([[3.0, -1.0]]), np.array([5.0]), np.array([1.0, 2.0]), 0.0, 0.1)
assert np.allclose(nw, [3.4, 1.2])
assert abs(nb - 0.8) < 1e-9`,
      },
      {
        name: "Handles negative targets negative features and negative bias",
        code: `import numpy as np
X = np.array([[-2.0], [1.0]])
y = np.array([-3.0, 0.0])
nw, nb = gradient_step(X, y, np.array([1.0]), -1.0, 0.1)
# pred = [-3, 0] -> exact match; test shifted y:
nw2, nb2 = gradient_step(X, np.array([-5.0, 2.0]), np.array([1.0]), -1.0, 0.1)
# err = [2, -2], dw = 2/2 * (-4 + -2) = -6, db = 0
assert np.allclose(nw2, [1.6]) and abs(nb2 - (-1.0)) < 1e-9`,
      },
      {
        name: "Accepts Python list inputs as shown in example",
        code: `import numpy as np
nw, nb = gradient_step([[1, 0], [2, 0]], [2, 4], [0, 0], 0, 0.1)
assert np.allclose(nw, [1.0, 0.0])
assert abs(nb - 0.6) < 1e-9`,
      },
      {
        name: "Does not mutate X y or weights",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
y = np.array([5.0, 6.0])
w = np.array([0.5, -0.5])
_ = gradient_step(X, y, w, 1.0, 0.1)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(y, [5.0, 6.0])
assert np.array_equal(w, [0.5, -0.5])`,
      },
      {
        name: "Returns 1D weights and scalar bias",
        code: `import numpy as np
nw, nb = gradient_step(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([1.0, 2.0]), np.array([0.0, 0.0]), 0.0, 0.01)
assert nw.shape == (2,)
assert np.ndim(nb) == 0`,
      },
      {
        name: "Reduces MSE after a small gradient step",
        code: `import numpy as np
X = np.array([[1.0, 0.5], [2.0, -1.0], [-1.5, 3.0]])
y = np.array([2.0, 1.0, 4.0])
w = np.array([0.0, 0.0])
b = 0.0
loss_before = np.mean((X @ w + b - y) ** 2)
nw, nb = gradient_step(X, y, w, b, 0.05)
loss_after = np.mean((X @ nw + nb - y) ** 2)
assert loss_after < loss_before`,
      },
      {
        name: "Additional: handles multiple feature dimensions cleanly",
        code: `import numpy as np
w, b = gradient_step([[1.0, -2.0], [3.0, 0.0]], [0.0, 6.0], [0.0, 0.0], 0.0, 0.1)
# errors=[0,-6], dw=(2/2)*([3* -6, 0])=[-18,0], db=-6
assert np.allclose(w, [1.8, 0.0]) and abs(b - 0.6) < 1e-12`,
      },
      {
        name: "Additional: leaves parameters fixed when predictions match targets",
        code: `import numpy as np
w, b = gradient_step([[2.0], [4.0]], [5.0, 9.0], [2.0], 1.0, 0.5)
assert np.allclose(w, [2.0]) and abs(b - 1.0) < 1e-12`,
      },
      {
        name: "Additional: leaves parameters unchanged when learning_rate is zero",
        code: `import numpy as np
w, b = gradient_step([[1.0]], [10.0], [3.0], -1.0, 0.0)
assert np.allclose(w, [3.0]) and abs(b - (-1.0)) < 1e-12`,
      },
      {
        name: "Additional: single sample updates match analytical factor 2",
        code: `import numpy as np
w, b = gradient_step([[2.0]], [1.0], [1.0], 1.0, 0.1)
# err = 3 - 1 = 2; dw = 2*2*2 = 8 -> 0.2; db = 4 -> 0.6
assert np.allclose(w, [0.2]) and abs(b - 0.6) < 1e-12`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); y = np.array([2.0]); w0 = np.array([3.0])
_, _ = gradient_step(X, y, w0, 0.0, 0.1)
assert np.array_equal(X, [[1.0]]) and np.array_equal(w0, [3.0])`,
      },
    ],
    hints: [
      'Compute predictions and errors before changing either parameter.',
      'The bias gradient is 2/n times the sum of errors; it is not multiplied by X.',
    ],
  },
  {
    id: 9,
    title: 'Split Data Without Group Leakage',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'preview',
    tags: ['validation', 'data-leakage', 'splitting'],
    prerequisites: [],
    learningGoal: 'Prevent group-level leakage across train and validation splits with deterministic seeding.',
    prompt: "Group-aware dataset splitting prevents data leakage whenever related records—such as multiple visits from the same patient or clicks from the same user—must never be split across training and validation.\n\nWrite `grouped_split(group_ids, validation_fraction, seed)` returning sorted `(train_indices, validation_indices)` so every group stays intact inside one split. Keep all indices in train when `validation_fraction == 0.0`, keep at least one group in both splits when `0 < validation_fraction < 1` and multiple groups exist, and remain reproducible per `seed` without mutating `group_ids`.",
    constraints: [
      '0.0 <= validation_fraction <= 1.0.',
      'Every index 0..len(group_ids)-1 appears exactly once across train + validation.',
      'Do not depend on external global random state or mutate group_ids.',
    ],
    signature: 'grouped_split(group_ids, validation_fraction, seed)',
    example: "Input:  group_ids = ['u1', 'u2', 'u1', 'u3'], validation_fraction = 0.34, seed = 42\nOutput: rows 0 and 2 ('u1') land together in the same split",
    runSnippet: 'grouped_split(["a", "a", "b", "b", "c", "c", "d", "d"], 0.25, 7)',
    starterCode: `import random

def grouped_split(group_ids, validation_fraction, seed):
    # Return (train_indices, validation_indices).
    raise NotImplementedError
`,
    referenceSolution: `import random

def grouped_split(group_ids, validation_fraction, seed):
    unique_groups = list(dict.fromkeys(group_ids))
    rng = random.Random(seed)
    shuffled = unique_groups[:]
    rng.shuffle(shuffled)
    if len(unique_groups) > 1 and validation_fraction > 0.0:
        n_val = max(1, round(len(unique_groups) * validation_fraction))
        if validation_fraction < 1.0:
            n_val = min(n_val, len(unique_groups) - 1)
    elif len(unique_groups) == 1:
        n_val = 1 if validation_fraction >= 1.0 else 0
    else:
        n_val = 0
    val_groups = set(shuffled[:n_val])
    train_idx = [i for i, g in enumerate(group_ids) if g not in val_groups]
    val_idx = [i for i, g in enumerate(group_ids) if g in val_groups]
    return train_idx, val_idx
`,
    explanation:
      'Deduplicate group IDs preserving insertion order, shuffle the unique group IDs with an isolated random.Random(seed) instance, and map group assignments back to row indices.',
    complexity: 'Time O(n + G log G), Space O(n + G)',
    commonMistakes: [
      'Shuffling row indices instead of unique group IDs (causes group leakage).',
      'Using int(G * frac), which drops validation groups to 0 for small positive fractions.',
      'Assuming identical group IDs are always contiguous.',
    ],
    tests: [
      {
        name: "Keeps groups intact and covers every row",
        code: `groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
train, validation = grouped_split(groups, 0.25, 7)
assert sorted(train + validation) == list(range(len(groups)))
assert set(groups[i] for i in train).isdisjoint(set(groups[i] for i in validation))
assert len(validation) > 0`,
      },
      {
        name: "Produces a repeatable split for the same seed",
        code: `groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
assert grouped_split(groups, 0.25, 7) == grouped_split(groups, 0.25, 7)`,
      },
      {
        name: "Produces different splits for different seeds when groups are many",
        code: `many_groups = [g for g in range(20) for _ in range(3)]
assert grouped_split(many_groups, 0.2, 1) != grouped_split(many_groups, 0.2, 2)`,
      },
      {
        name: "Does not depend on prior global random state",
        code: `import random
groups = [g for g in range(15) for _ in range(2)]
random.seed(111)
s1 = grouped_split(groups, 0.25, 7)
random.seed(999)
s2 = grouped_split(groups, 0.25, 7)
assert s1 == s2`,
      },
      {
        name: "Assigns at least one group to validation for tiny positive fraction",
        code: `many_groups = [g for g in range(20) for _ in range(2)]
train, val = grouped_split(many_groups, 0.01, 42)
assert len(val) > 0 and len(train) > 0
assert sorted(train + val) == list(range(len(many_groups)))
assert set(many_groups[i] for i in train).isdisjoint(set(many_groups[i] for i in val))`,
      },
      {
        name: "Keeps train non-empty when validation fraction is below one",
        code: `groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]
train, val = grouped_split(groups, 0.99, 5)
assert len(train) > 0 and len(val) > 0
assert set(groups[i] for i in train).isdisjoint(set(groups[i] for i in val))`,
      },
      {
        name: "Handles interleaved non-contiguous group IDs",
        code: `interleaved = ["a", "b", "a", "c", "b", "c", "d", "a"]
train, val = grouped_split(interleaved, 0.25, 3)
assert sorted(train + val) == list(range(len(interleaved)))
assert set(interleaved[i] for i in train).isdisjoint(set(interleaved[i] for i in val))
assert len(val) > 0`,
      },
      {
        name: "Handles highly skewed group sizes without leakage",
        code: `unequal = ["a"] * 10 + ["b", "c", "d"]
train, val = grouped_split(unequal, 0.25, 9)
assert sorted(train + val) == list(range(len(unequal)))
assert set(unequal[i] for i in train).isdisjoint(set(unequal[i] for i in val))`,
      },
      {
        name: "Handles zero validation fraction",
        code: `groups = ["a", "a", "b", "b"]
train, val = grouped_split(groups, 0.0, 7)
assert sorted(train) == list(range(len(groups))) and val == []`,
      },
      {
        name: "Supports integer and tuple group IDs",
        code: `groups = [(1, "x"), (2, "y"), (1, "x"), (3, "z"), (2, "y"), (3, "z")]
train, val = grouped_split(groups, 0.34, 11)
assert sorted(train + val) == list(range(len(groups)))
assert set(groups[i] for i in train).isdisjoint(set(groups[i] for i in val))`,
      },
      {
        name: "Does not mutate the group_ids list",
        code: `groups = ["c", "a", "b", "a", "c", "b"]
snapshot = list(groups)
_ = grouped_split(groups, 0.33, 4)
assert groups == snapshot`,
      },
      {
        name: "Partitions large grouped datasets efficiently",
        code: `large_groups = [i // 10 for i in range(5000)]
train, val = grouped_split(large_groups, 0.2, 123)
assert len(train) + len(val) == 5000
assert sorted(train + val) == list(range(5000))
assert set(large_groups[i] for i in train).isdisjoint(set(large_groups[i] for i in val))`,
      },
      {
        name: "Additional: deterministic split for fixed seed and independent of global RNG",
        code: `import random
random.seed(1)
a1, b1 = grouped_split(["g1", "g2", "g1", "g3", "g2"], 0.4, 99)
random.seed(999)
a2, b2 = grouped_split(["g1", "g2", "g1", "g3", "g2"], 0.4, 99)
assert a1 == a2 and b1 == b2`,
      },
      {
        name: "Additional: single group goes entirely to train when fraction < 1",
        code: `tr, va = grouped_split(["only", "only", "only"], 0.5, 0)
assert tr == [0, 1, 2] and va == []`,
      },
      {
        name: "Additional: single group goes entirely to validation when fraction == 1",
        code: `tr, va = grouped_split(["only", "only"], 1.0, 0)
assert tr == [] and va == [0, 1]`,
      },
      {
        name: "Additional: integer group IDs keep disjoint group partitions",
        code: `groups = [10, 20, 10, 30, 20, 40]
tr, va = grouped_split(groups, 0.25, 7)
assert set(tr).isdisjoint(va) and sorted(tr + va) == list(range(len(groups)))
assert {groups[i] for i in tr}.isdisjoint({groups[i] for i in va})`,
      },
      {
        name: "Additional: does not mutate input group list",
        code: `g = ["a", "b", "a", "c"]
_ = grouped_split(g, 0.5, 3)
assert g == ["a", "b", "a", "c"]`,
      },
    ],
    hints: [
      'Shuffle unique group IDs with random.Random(seed), not row indices.',
      'Clamp the validation group count between 1 and n_groups - 1 when 0 < fraction < 1 and multiple groups exist.',
    ],
  },
  {
    id: 17,
    title: 'Classify with K-Nearest Neighbors',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['knn', 'classification', 'distance'],
    prerequisites: [27],
    learningGoal: 'Implement Euclidean distance ranking, neighbor selection, and deterministic vote tie-breaking.',
    prompt: "K-Nearest Neighbors (KNN) predicts a query sample's label by looking up the `k` closest labeled training points in Euclidean space and holding a majority vote.\n\nWrite `knn_predict(X_train, y_train, query, k)` (`1 <= k <= len(y_train)`) breaking distance ties by earlier row index in `X_train` and breaking vote ties among the `k` selected neighbors by lexicographically smallest label.",
    constraints: [
      'X_train is nonempty (n, d); query has length d; 1 <= k <= n.',
      'Use Euclidean (L2) distance.',
      'Do not mutate inputs.',
    ],
    signature: 'knn_predict(X_train, y_train, query, k)',
    example: "Input:  X_train = [[0, 0], [0, 1], [10, 10]], y_train = ['cat', 'dog', 'bird'], query = [0, 0.4], k = 2\nOutput: 'cat'",
    runSnippet: 'knn_predict([[0], [2], [4]], ["birch", "oak", "oak"], [1], 2)',
    starterCode: `import numpy as np

def knn_predict(X_train, y_train, query, k):
    # Return predicted string label.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def knn_predict(X_train, y_train, query, k):
    X = np.asarray(X_train, dtype=float)
    q = np.asarray(query, dtype=float)
    dists = np.linalg.norm(X - q, axis=1)
    order = np.argsort(dists, kind="mergesort")[:k]
    counts = {}
    for idx in order:
        lbl = y_train[int(idx)]
        counts[lbl] = counts.get(lbl, 0) + 1
    return min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
`,
    explanation:
      'Compute Euclidean distances to all training rows, use a stable sort (mergesort) so equal distances preserve row order, tally the top-k neighbor labels, and pick the minimum of (-count, label).',
    complexity: 'Time O(n * d + n log n), Space O(n)',
    commonMistakes: [
      'Using Manhattan distance instead of Euclidean distance.',
      'Using unstable quicksort on equal distances or breaking vote ties in reverse string order.',
      'Weighting votes by inverse distance when unweighted majority voting is specified.',
    ],
    tests: [
      {
        name: "Breaks equal distance and vote ties by row order and lexicographic label",
        code: `assert knn_predict([[0], [2], [4]], ["birch", "oak", "oak"], [1], 2) == "birch"`,
      },
      {
        name: "Selects majority label in multi-dimensional feature space",
        code: `X = [[0.0, 0.0], [1.0, 1.0], [0.2, 0.1], [5.0, 5.0]]
y = ["cat", "dog", "cat", "dog"]
assert knn_predict(X, y, [0.1, 0.2], 3) == "cat"`,
      },
      {
        name: "Breaks vote tie using lexicographically smallest string",
        code: `X = [[0.0], [0.1], [10.0]]
y = ["zebra", "apple", "zebra"]
assert knn_predict(X, y, [0.05], 2) == "apple"`,
      },
      {
        name: "Uses Euclidean distance rather than Manhattan distance",
        code: `# Query [0, 0]: point [3, 4] has L2=5, L1=7; point [0, 6] has L2=6, L1=6 -> L2 picks [3, 4]
X = [[0.0, 6.0], [3.0, 4.0]]
y = ["l1_win", "l2_win"]
assert knn_predict(X, y, [0.0, 0.0], 1) == "l2_win"`,
      },
      {
        name: "Breaks equal-distance ties by earlier training row order",
        code: `# All 3 rows are distance 1 from [0, 0]; k=2 must select rows 0 and 1 ("b", "b")
X = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]
y = ["b", "b", "a"]
assert knn_predict(X, y, [0.0, 0.0], 2) == "b"`,
      },
      {
        name: "Uses unweighted neighbor votes rather than inverse-distance weighting",
        code: `# Nearest is [0.0] ("near") at dist 0.1, but next two are [2.0] and [2.1] ("far") -> k=3 votes 2-to-1 for "far"
X = [[0.0], [2.0], [2.1]]
y = ["near", "far", "far"]
assert knn_predict(X, y, [0.1], 3) == "far"`,
      },
      {
        name: "Handles exact zero-distance match and duplicate training points",
        code: `X = [[1.0, 2.0], [1.0, 2.0], [5.0, 5.0]]
y = ["match", "other", "far"]
assert knn_predict(X, y, [1.0, 2.0], 1) == "match"`,
      },
      {
        name: "Handles k equal to the entire training set",
        code: `X = [[-1.0], [0.0], [1.0], [2.0]]
y = ["b", "a", "b", "a"]
# 2 "a" and 2 "b" -> lexicographically smallest is "a"
assert knn_predict(X, y, [0.0], 4) == "a"`,
      },
      {
        name: "Follows Python case-sensitive lexicographical string ordering",
        code: `# Uppercase ASCII "Zebra" < lowercase "apple" in Python string order
X = [[0.0], [0.1]]
y = ["apple", "Zebra"]
assert knn_predict(X, y, [0.05], 2) == "Zebra"`,
      },
      {
        name: "Accepts NumPy arrays without mutating inputs",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
y = ["a", "b", "b"]
q = np.array([2.5, 0.1])
res = knn_predict(X, y, q, 3)
assert res == "b"
assert np.array_equal(X, [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
assert y == ["a", "b", "b"]
assert np.array_equal(q, [2.5, 0.1])`,
      },
      {
        name: "Handles negative coordinates and higher dimensions",
        code: `X = [[-2.0, -2.0, -2.0], [-1.0, -1.0, -1.0], [5.0, 5.0, 5.0]]
y = ["neg", "neg", "pos"]
assert knn_predict(X, y, [-1.5, -1.5, -1.5], 2) == "neg"`,
      },
      {
        name: "Additional: k equals n uses full dataset majority vote",
        code: `res = knn_predict([[0.0], [10.0], [20.0]], ["a", "b", "a"], [9.0], 3)
assert res == "a"`,
      },
      {
        name: "Additional: breaks exact class count ties toward smaller label",
        code: `res = knn_predict([[0.0], [2.0]], ["zeta", "alpha"], [1.0], 2)
assert res == "alpha"`,
      },
      {
        name: "Additional: works cleanly with integer class IDs and multi-dim points",
        code: `X = [[0.0, 0.0], [0.1, 0.1], [5.0, 5.0]]
assert knn_predict(X, [2, 2, 1], [0.05, 0.05], 2) == 2`,
      },
      {
        name: "Additional: breaks distance ties deterministically toward earlier sample",
        code: `assert knn_predict([[-1.0], [1.0]], [9, 3], [0.0], 1) == 9`,
      },
      {
        name: "Additional: does not mutate training arrays or query",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]]); y = ["a", "b"]; q = np.array([1.0, 2.0])
_ = knn_predict(X, y, q, 1)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]]) and y == ["a", "b"]`,
      },
    ],
    hints: [
      'Use np.argsort(dists, kind="mergesort") so equal distances keep earlier row indices first.',
      'Sort candidate labels by (-vote_count, label).',
    ],
  },
  {
    id: 18,
    title: 'Clip Gradients by Global Norm',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['optimization', 'gradient-clipping', 'deep-learning'],
    prerequisites: [5],
    learningGoal: 'Apply consistent global L2 norm clipping across multiple parameter tensors.',
    prompt: "Global gradient norm clipping prevents exploding updates in deep neural networks by scaling the entire gradient collection uniformly whenever its combined Euclidean magnitude exceeds a cap—preserving relative update directions across all layers.\n\nImplement `clip_gradients(gradients, max_norm)` (`max_norm > 0`) for a list of NumPy gradient arrays, rescaling all tensors by `max_norm / global_norm` only when `global_norm > max_norm`. Preserve list order and tensor shapes (`[]` returns `[]`) without mutating inputs.",
    constraints: [
      'max_norm > 0.',
      'Return new arrays so modifying outputs never mutates inputs.',
      'Handle zero gradients and empty lists safely.',
    ],
    signature: 'clip_gradients(gradients, max_norm)',
    example: "Input:  gradients = [array([3.0]), array([4.0])], max_norm = 2.5\nOutput: [array([1.5]), array([2.0])]",
    runSnippet: 'clip_gradients([np.array([3.0, 4.0]), np.array([[12.0]])], 6.5)',
    starterCode: `import numpy as np

def clip_gradients(gradients, max_norm):
    # Return a new list of NumPy arrays.
    raise NotImplementedError
`,
    referenceSolution: `import math
import numpy as np

def clip_gradients(gradients, max_norm):
    if not gradients:
        return []
    arrays = [np.asarray(g, dtype=float) for g in gradients]
    norm = math.sqrt(sum(float(np.sum(a ** 2)) for a in arrays))
    if norm > max_norm:
        scale = max_norm / norm
        return [a * scale for a in arrays]
    return [a.copy() for a in arrays]
`,
    explanation:
      'Sum squared entries across all tensors to obtain one global L2 norm, then multiply all tensors by max_norm / norm if norm > max_norm, otherwise return copies.',
    complexity: 'Time O(total elements), Space O(total elements)',
    commonMistakes: [
      'Clipping each tensor by its own local norm instead of one global norm.',
      'Returning original array references when norm <= max_norm, risking accidental aliasing.',
      'Mutating input arrays in place.',
    ],
    tests: [
      {
        name: "Scales a single gradient array exceeding max_norm",
        code: `import numpy as np
out = clip_gradients([np.array([3.0, 4.0])], 2.0)
assert len(out) == 1 and np.allclose(out[0], [1.2, 1.6])`,
      },
      {
        name: "Leaves gradients unchanged when global norm does not exceed max_norm",
        code: `import numpy as np
out = clip_gradients([np.array([1.0, 2.0]), np.array([[2.0]])], 5.0)
assert np.allclose(out[0], [1.0, 2.0]) and np.allclose(out[1], [[2.0]])`,
      },
      {
        name: "Returns empty list for empty input",
        code: `assert clip_gradients([], 1.0) == []`,
      },
      {
        name: "Clips by global L2 norm across multiple tensors using identical scale",
        code: `import numpy as np
# Global norm = sqrt(3^2 + 4^2 + 12^2) = 13; max_norm = 6.5 -> scale = 0.5
g1 = np.array([[3.0, 4.0]])
g2 = np.array([12.0])
out = clip_gradients([g1, g2], 6.5)
assert np.allclose(out[0], [[1.5, 2.0]]) and np.allclose(out[1], [6.0])
total_norm = np.sqrt(sum(np.sum(a ** 2) for a in out))
assert abs(total_norm - 6.5) < 1e-9`,
      },
      {
        name: "Returns new arrays and never aliases or mutates inputs",
        code: `import numpy as np
g1 = np.array([1.0, 1.0])
g2 = np.array([0.0])
out = clip_gradients([g1, g2], 10.0)
out[0][0] = 999.0
assert np.array_equal(g1, [1.0, 1.0]) and np.array_equal(g2, [0.0])`,
      },
      {
        name: "Does not mutate inputs when clipping occurs",
        code: `import numpy as np
g = np.array([[6.0, 8.0]])
out = clip_gradients([g], 5.0)
assert np.array_equal(g, [[6.0, 8.0]])
assert np.allclose(out[0], [[3.0, 4.0]])`,
      },
      {
        name: "Handles all-zero gradients without division by zero",
        code: `import numpy as np
out = clip_gradients([np.zeros((2, 2)), np.zeros(3)], 1.0)
assert np.allclose(out[0], np.zeros((2, 2))) and np.allclose(out[1], np.zeros(3))`,
      },
      {
        name: "Leaves values unchanged at exact boundary norm == max_norm",
        code: `import numpy as np
out = clip_gradients([np.array([3.0]), np.array([4.0])], 5.0)
assert np.allclose(out[0], [3.0]) and np.allclose(out[1], [4.0])`,
      },
      {
        name: "Preserves shapes including 0D scalars and zero-size arrays",
        code: `import numpy as np
grads = [np.array(3.0), np.empty((0, 2)), np.array([[4.0]])]
out = clip_gradients(grads, 2.5)
assert out[0].shape == () and out[1].shape == (0, 2) and out[2].shape == (1, 1)
assert np.allclose(out[0], 1.5) and np.allclose(out[2], [[2.0]])`,
      },
      {
        name: "Handles integer gradient arrays cleanly when scaling",
        code: `import numpy as np
grads = [np.array([3, 4], dtype=np.int64)]
out = clip_gradients(grads, 2.5)
assert np.allclose(out[0], [1.5, 2.0])
assert np.array_equal(grads[0], [3, 4])`,
      },
      {
        name: "Preserves list ordering across many tensors",
        code: `import numpy as np
grads = [np.ones((2, 2)), np.full((3,), 2.0), np.array([[-1.0, 0.0]])]
out = clip_gradients(grads, 1.0)
assert [a.shape for a in out] == [(2, 2), (3,), (1, 2)]
global_norm = np.sqrt(sum(np.sum(a ** 2) for a in out))
assert abs(global_norm - 1.0) < 1e-9`,
      },
      {
        name: "Additional: scales down multi-tensor gradients proportionally preserving ratios",
        code: `import numpy as np
out = clip_gradients([[3.0], [4.0]], 2.5)
assert np.allclose(out[0], [1.5]) and np.allclose(out[1], [2.0])`,
      },
      {
        name: "Additional: leaves gradients at exact max_norm unchanged as copies",
        code: `import numpy as np
g = [np.array([3.0, 4.0])]
out = clip_gradients(g, 5.0)
assert np.allclose(out[0], [3.0, 4.0])
out[0][0] = 0.0
assert g[0][0] == 3.0`,
      },
      {
        name: "Additional: handles empty gradient list cleanly",
        code: `assert clip_gradients([], 1.0) == []`,
      },
      {
        name: "Additional: handles all-zero gradients without NaN",
        code: `import numpy as np
out = clip_gradients([[0.0, 0.0], [0.0]], 1.0)
assert np.allclose(out[0], [0.0, 0.0]) and np.allclose(out[1], [0.0])`,
      },
      {
        name: "Additional: handles 2D tensor gradients cleanly",
        code: `import numpy as np
out = clip_gradients([[[6.0, 0.0], [0.0, 8.0]]], 5.0)
assert out[0].shape == (2, 2) and np.allclose(out[0], [[3.0, 0.0], [0.0, 4.0]])`,
      },
    ],
    hints: [
      'Sum np.sum(arr ** 2) over every array before taking the square root.',
      'Always copy arrays even when no scaling is needed.',
    ],
  },
  {
    id: 29,
    title: 'Cosine Learning-Rate Schedule with Warmup',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['lr-schedule', 'warmup', 'optimization'],
    prerequisites: [],
    learningGoal: 'Implement the standard linear-warmup plus cosine-decay learning-rate schedule.',
    prompt: "Cosine learning-rate schedules with warmup gradually ramp step sizes up during early noisy iterations before smoothly tapering down toward zero along a half-cosine curve.\n\nWrite `learning_rate_at(step, base_lr, total_steps, warmup_steps)` (`0 <= step <= total_steps`, `0 <= warmup_steps < total_steps`): ramp linearly via `base_lr * (step + 1) / warmup_steps` when `step < warmup_steps`, and decay via `0.5 * base_lr * (1 + cos(pi * (step - warmup_steps) / (total_steps - warmup_steps)))` afterward.",
    constraints: [
      '0 <= step <= total_steps; 0 <= warmup_steps < total_steps.',
      'Return a scalar float.',
    ],
    signature: 'learning_rate_at(step, base_lr, total_steps, warmup_steps)',
    example: "Input:  base_lr = 0.1, total_steps = 10, warmup_steps = 2\nOutput: step=0 -> 0.05, step=2 -> 0.1, step=6 -> 0.05, step=10 -> 0.0",
    runSnippet: '[learning_rate_at(s, 0.6, 6, 2) for s in range(7)]',
    starterCode: `import math

def learning_rate_at(step, base_lr, total_steps, warmup_steps):
    # Return scalar learning rate at step.
    raise NotImplementedError
`,
    referenceSolution: `import math

def learning_rate_at(step, base_lr, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(base_lr * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return float(0.5 * base_lr * (1.0 + math.cos(math.pi * progress)))
`,
    explanation:
      'Steps strictly below warmup_steps increase linearly using (step + 1) / warmup_steps so step 0 starts above zero. Starting at step == warmup_steps, progress moves from 0 to 1 across total_steps - warmup_steps.',
    complexity: 'Time O(1), Space O(1)',
    commonMistakes: [
      'Using step / warmup_steps so step 0 returns 0.0 during warmup.',
      'Dividing progress by total_steps instead of (total_steps - warmup_steps).',
      'Dividing by zero when warmup_steps == 0.',
    ],
    tests: [
      {
        name: "Matches cosine decay endpoints without warmup",
        code: `assert abs(learning_rate_at(0, 1.0, 4, 0) - 1.0) < 1e-12
assert abs(learning_rate_at(4, 1.0, 4, 0) - 0.0) < 1e-12`,
      },
      {
        name: "Applies linear warmup starting at step zero",
        code: `assert abs(learning_rate_at(0, 0.1, 10, 4) - 0.025) < 1e-12
assert abs(learning_rate_at(3, 0.1, 10, 4) - 0.1) < 1e-12`,
      },
      {
        name: "Hits base_lr at warmup boundary and zero at final step",
        code: `assert abs(learning_rate_at(4, 0.1, 10, 4) - 0.1) < 1e-12
assert abs(learning_rate_at(10, 0.1, 10, 4) - 0.0) < 1e-12`,
      },
      {
        name: "Returns half base_lr at decay midpoint",
        code: `# warmup=2, total=6 -> decay runs steps 2..6; midpoint is step 4 (progress=0.5)
assert abs(learning_rate_at(4, 0.8, 6, 2) - 0.4) < 1e-12`,
      },
      {
        name: "Matches exact cosine formula at quarter and three-quarter progress",
        code: `import math
# warmup=0, total=4: step 1 -> progress=0.25, step 3 -> progress=0.75
assert abs(learning_rate_at(1, 2.0, 4, 0) - (1.0 + math.cos(math.pi * 0.25))) < 1e-12
assert abs(learning_rate_at(3, 2.0, 4, 0) - (1.0 + math.cos(math.pi * 0.75))) < 1e-12`,
      },
      {
        name: "Handles single-step schedule total_steps=1 warmup_steps=0",
        code: `assert abs(learning_rate_at(0, 0.5, 1, 0) - 0.5) < 1e-12
assert abs(learning_rate_at(1, 0.5, 1, 0) - 0.0) < 1e-12`,
      },
      {
        name: "Handles warmup_steps equal to total_steps minus one",
        code: `assert abs(learning_rate_at(0, 0.4, 4, 3) - (0.4 / 3.0)) < 1e-12
assert abs(learning_rate_at(2, 0.4, 4, 3) - 0.4) < 1e-12
assert abs(learning_rate_at(3, 0.4, 4, 3) - 0.4) < 1e-12
assert abs(learning_rate_at(4, 0.4, 4, 3) - 0.0) < 1e-12`,
      },
      {
        name: "Returns zero across all steps when base_lr is zero",
        code: `for s in range(6):
    assert learning_rate_at(s, 0.0, 5, 2) == 0.0`,
      },
      {
        name: "Increases during warmup and decreases monotonically during decay",
        code: `lrs = [learning_rate_at(s, 1.0, 20, 5) for s in range(21)]
assert all(lrs[i] < lrs[i + 1] for i in range(4))
assert lrs[4] == lrs[5] == 1.0
assert all(lrs[i] > lrs[i + 1] for i in range(5, 20))
assert abs(lrs[20]) < 1e-12`,
      },
      {
        name: "Accepts integer base_lr and returns float",
        code: `res = learning_rate_at(1, 1, 4, 2)
assert isinstance(res, float) and abs(res - 1.0) < 1e-12`,
      },
      {
        name: "Handles warmup_steps equal to one",
        code: `assert abs(learning_rate_at(0, 0.2, 5, 1) - 0.2) < 1e-12
assert abs(learning_rate_at(1, 0.2, 5, 1) - 0.2) < 1e-12
assert abs(learning_rate_at(3, 0.2, 5, 1) - 0.1) < 1e-12`,
      },
      {
        name: "Additional: warmup step 0 starts at base_lr / warmup_steps",
        code: `assert abs(learning_rate_at(0, 0.4, 10, 4) - 0.1) < 1e-12`,
      },
      {
        name: "Additional: end of warmup hits exact base_lr",
        code: `assert abs(learning_rate_at(4, 0.4, 10, 4) - 0.4) < 1e-12`,
      },
      {
        name: "Additional: midpoint of cosine decay equals half base_lr",
        code: `assert abs(learning_rate_at(7, 0.4, 10, 4) - 0.2) < 1e-12`,
      },
      {
        name: "Additional: reaches zero at step == total_steps",
        code: `assert abs(learning_rate_at(10, 0.4, 10, 4) - 0.0) < 1e-12`,
      },
      {
        name: "Additional: zero warmup starts directly at base_lr at step 0",
        code: `assert abs(learning_rate_at(0, 0.5, 8, 0) - 0.5) < 1e-12`,
      },
    ],
    hints: [
      'Check step < warmup_steps first so warmup_steps == 0 never divides by zero.',
      'Decay progress runs from 0 at warmup_steps to 1 at total_steps.',
    ],
  },
  {
    id: 45,
    title: 'Perform One Adam Optimizer Update',
    topic: 'Machine learning',
    difficulty: 'Hard',
    time: '40 min',
    language: 'python',
    status: 'study',
    tags: ['adam', 'optimizer', 'deep-learning'],
    prerequisites: [5, 18],
    learningGoal: 'Implement adaptive first/second moment updates with step-dependent bias correction.',
    prompt: "The Adam optimizer maintains decaying running averages of both first moments (gradients) and second moments (squared gradients), correcting their zero-initialization bias at each step to yield adaptive per-parameter learning rates.\n\nImplement `adam_step(weights, gradient, first_moment, second_moment, step, learning_rate, beta1, beta2, epsilon)` (`step >= 1`), updating `m_t`, `v_t`, bias-corrected estimates `m_hat` / `v_hat`, and returning `(new_weights, m_t, v_t)` without mutating inputs.",
    constraints: [
      'step >= 1; arrays may be 1D, 2D, or empty with matching shapes.',
      'epsilon is added OUTSIDE sqrt(v_hat).',
      'Do not mutate weights, gradient, first_moment, or second_moment.',
    ],
    signature: 'adam_step(weights, gradient, first_moment, second_moment, step, learning_rate, beta1, beta2, epsilon)',
    example: "Input:  w = [1.0], g = [2.0], m = [0.0], v = [0.0], step = 1, lr = 0.1, beta1 = 0.9, beta2 = 0.999, eps = 1e-8\nOutput: (array([0.9]), array([0.2]), array([0.004]))",
    runSnippet: 'adam_step([0.0], [1.0], [0.0], [0.0], 1, 0.1, 0.9, 0.999, 1e-8)',
    starterCode: `import numpy as np

def adam_step(weights, gradient, first_moment, second_moment, step, learning_rate, beta1, beta2, epsilon):
    # Return (new_weights, new_first_moment, new_second_moment).
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def adam_step(weights, gradient, first_moment, second_moment, step, learning_rate, beta1, beta2, epsilon):
    w = np.asarray(weights, dtype=float)
    g = np.asarray(gradient, dtype=float)
    m = np.asarray(first_moment, dtype=float)
    v = np.asarray(second_moment, dtype=float)
    new_m = beta1 * m + (1.0 - beta1) * g
    new_v = beta2 * v + (1.0 - beta2) * (g ** 2)
    m_hat = new_m / (1.0 - (beta1 ** step))
    v_hat = new_v / (1.0 - (beta2 ** step))
    new_w = w - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
    return new_w, new_m, new_v
`,
    explanation:
      'Update the exponential moving averages new_m and new_v first, compute bias-corrected estimates m_hat and v_hat using step, and divide by sqrt(v_hat) + epsilon.',
    complexity: 'Time O(n), Space O(n)',
    commonMistakes: [
      'Putting + epsilon inside np.sqrt(v_hat + epsilon) instead of np.sqrt(v_hat) + epsilon.',
      'Forgetting bias correction (1 - beta**step).',
      'Mutating input arrays in place.',
    ],
    tests: [
      {
        name: "Matches step-one example update from zero moments",
        code: `import numpy as np
nw, nm, nv = adam_step([0.0], [1.0], [0.0], [0.0], 1, 0.1, 0.9, 0.999, 1e-8)
assert np.allclose(nw, [-0.1], atol=1e-7)
assert np.allclose(nm, [0.1]) and np.allclose(nv, [0.001])`,
      },
      {
        name: "Does not mutate weights gradient or moment arrays",
        code: `import numpy as np
w = np.array([1.0, 2.0])
g = np.array([0.5, -0.5])
m = np.array([0.1, 0.2])
v = np.array([0.01, 0.04])
_ = adam_step(w, g, m, v, 3, 0.01, 0.9, 0.999, 1e-8)
assert np.array_equal(w, [1.0, 2.0]) and np.array_equal(g, [0.5, -0.5])
assert np.array_equal(m, [0.1, 0.2]) and np.array_equal(v, [0.01, 0.04])`,
      },
      {
        name: "Applies bias correction accurately at step greater than one",
        code: `import numpy as np
# step=2, beta1=0.5, beta2=0.5, m0=[1], v0=[1], g=[1], lr=0.1, eps=0.0 -> m_t=1, v_t=1, m_hat=4/3, v_hat=4/3
# update = 0.1 * (4/3) / sqrt(4/3) = 0.1 * 2 / sqrt(3)
nw, nm, nv = adam_step([0.0], [1.0], [1.0], [1.0], 2, 0.1, 0.5, 0.5, 1e-12)
expected = -0.1 * (4.0 / 3.0) / (np.sqrt(4.0 / 3.0) + 1e-12)
assert np.allclose(nw, [expected])`,
      },
      {
        name: "Adds epsilon outside sqrt rather than inside sqrt",
        code: `import numpy as np
# When g=[0], m=[1], v=[0], step=1, beta1=0.5 -> m_t=0.5 -> m_hat=1.0, v_hat=0.0.
# Outside sqrt: lr * 1.0 / (0 + 0.01) = lr * 100. Inside sqrt: lr * 1.0 / 0.1 = lr * 10!
nw, nm, nv = adam_step([0.0], [0.0], [1.0], [0.0], 1, 0.01, 0.5, 0.9, 0.01)
assert np.allclose(nw, [-1.0]) and np.allclose(nm, [0.5]) and np.allclose(nv, [0.0])`,
      },
      {
        name: "Leaves weights unchanged when gradient and first moment are zero",
        code: `import numpy as np
nw, nm, nv = adam_step([3.0, -4.0], [0.0, 0.0], [0.0, 0.0], [1.0, 2.0], 5, 0.1, 0.9, 0.999, 1e-8)
assert np.allclose(nw, [3.0, -4.0]) and np.allclose(nm, [0.0, 0.0])`,
      },
      {
        name: "Handles zero beta1 and beta2 reducing to RMS-like step",
        code: `import numpy as np
# beta1=0, beta2=0 -> m_hat = g, v_hat = g^2 -> step = lr * g / (|g| + eps)
nw, nm, nv = adam_step([1.0], [2.0], [5.0], [5.0], 1, 0.1, 0.0, 0.0, 1e-8)
assert np.allclose(nm, [2.0]) and np.allclose(nv, [4.0])
assert np.allclose(nw, [1.0 - 0.1 * 2.0 / (2.0 + 1e-8)])`,
      },
      {
        name: "Preserves 2D matrix shapes across all outputs",
        code: `import numpy as np
w = np.ones((2, 3))
g = np.full((2, 3), -0.5)
m = np.zeros((2, 3))
v = np.zeros((2, 3))
nw, nm, nv = adam_step(w, g, m, v, 1, 0.01, 0.9, 0.999, 1e-8)
assert nw.shape == (2, 3) and nm.shape == (2, 3) and nv.shape == (2, 3)
assert (nw > 1.0).all()`,
      },
      {
        name: "Matches sequential multi-step trajectory",
        code: `import numpy as np
w, m, v = np.array([2.0]), np.array([0.0]), np.array([0.0])
for step in range(1, 5):
    g = 2.0 * w
    w, m, v = adam_step(w, g, m, v, step, 0.2, 0.9, 0.999, 1e-8)
assert abs(w[0]) < 2.0 and np.isfinite(w).all()`,
      },
      {
        name: "Handles negative gradients by increasing weights",
        code: `import numpy as np
nw, _, _ = adam_step([0.0], [-2.0], [0.0], [0.0], 1, 0.05, 0.9, 0.999, 1e-8)
assert nw[0] > 0.0`,
      },
      {
        name: "Applies separate beta1 and beta2 decay factors",
        code: `import numpy as np
nw, nm, nv = adam_step([0.0], [2.0], [1.0], [1.0], 2, 0.1, 0.8, 0.5, 1e-8)
# nm = 0.8*1 + 0.2*2 = 1.2; nv = 0.5*1 + 0.5*4 = 2.5
assert np.allclose(nm, [1.2]) and np.allclose(nv, [2.5])`,
      },
      {
        name: "Handles empty array shapes gracefully",
        code: `import numpy as np
e = np.array([])
nw, nm, nv = adam_step(e, e, e, e, 1, 0.1, 0.9, 0.999, 1e-8)
assert nw.shape == (0,) and nm.shape == (0,) and nv.shape == (0,)`,
      },
      {
        name: "Additional: first step bias correction produces +-lr updates regardless of gradient magnitude when eps is tiny",
        code: `import numpy as np
w, m, v = adam_step([0.0, 0.0], [5.0, -0.01], [0.0, 0.0], [0.0, 0.0], step=1, learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=0.0)
assert np.allclose(w, [-0.1, 0.1])`,
      },
      {
        name: "Additional: works cleanly on 2D matrices",
        code: `import numpy as np
w, m, v = adam_step(np.ones((2, 2)), np.full((2, 2), 2.0), np.zeros((2, 2)), np.zeros((2, 2)), 1, 0.1, 0.9, 0.999, 1e-8)
assert w.shape == (2, 2) and m.shape == (2, 2) and v.shape == (2, 2)`,
      },
      {
        name: "Additional: epsilon stays outside sqrt(v_hat)",
        code: `import numpy as np
w, _, _ = adam_step([1.0], [0.0], [1.0], [0.0], step=2, learning_rate=0.5, beta1=0.5, beta2=0.5, epsilon=0.5)
# m=0.5, m_hat=0.5/0.75=2/3; v=0 -> sqrt(0)+0.5=0.5 -> w = 1 - 0.5*(2/3)/0.5 = 1 - 2/3 = 1/3
assert np.allclose(w, [1.0 / 3.0])`,
      },
      {
        name: "Additional: handles empty arrays cleanly",
        code: `import numpy as np
w, m, v = adam_step([], [], [], [], 1, 0.1, 0.9, 0.999, 1e-8)
assert w.shape == (0,) and m.shape == (0,) and v.shape == (0,)`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
w0 = np.array([1.0]); g0 = np.array([2.0]); m0 = np.array([0.5]); v0 = np.array([0.25])
_, _, _ = adam_step(w0, g0, m0, v0, 2, 0.1, 0.9, 0.999, 1e-8)
assert np.array_equal(w0, [1.0]) and np.array_equal(m0, [0.5])`,
      },
    ],
    hints: [
      'Return the raw updated moments new_m and new_v, while using the bias-corrected m_hat and v_hat for the weight step.',
      'Ensure epsilon sits outside np.sqrt(v_hat).',
    ],
  },
  {
    id: 46,
    title: 'Find the Early-Stopping Epoch',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '25 min',
    language: 'python',
    status: 'study',
    tags: ['early-stopping', 'training-loop', 'regularization'],
    prerequisites: [],
    learningGoal: 'Track best checkpoints and stop training deterministically once patience runs out.',
    prompt: "Early stopping prevents overfitting by tracking validation loss each epoch and halting training once performance fails to meaningfully improve for several consecutive checks.\n\nImplement `early_stopping_epochs(validation_losses, patience, min_delta)` using zero-based indices: an epoch improves only if its loss drops strictly below `best_loss - min_delta`. Return `(best_epoch, stop_epoch)`, stopping as soon as `patience` consecutive non-improvements occur (or at the final epoch otherwise).",
    constraints: [
      'len(validation_losses) >= 1, patience >= 1, min_delta >= 0.',
      'Equality at best_loss - min_delta does NOT count as improvement.',
      'Do not mutate validation_losses.',
    ],
    signature: 'early_stopping_epochs(validation_losses, patience, min_delta)',
    example: "Input:  validation_losses = [1.0, 0.8, 0.8, 0.85], patience = 2, min_delta = 0.0\nOutput: (1, 3)",
    runSnippet: 'early_stopping_epochs([0.8, 0.6, 0.61, 0.62, 0.7], 2, 0.0)',
    starterCode: `def early_stopping_epochs(validation_losses, patience, min_delta):
    # Return (best_epoch, stop_epoch).
    raise NotImplementedError
`,
    referenceSolution: `def early_stopping_epochs(validation_losses, patience, min_delta):
    best_loss = validation_losses[0]
    best_epoch = 0
    no_improve = 0
    for epoch in range(1, len(validation_losses)):
        loss = validation_losses[epoch]
        if loss < best_loss - min_delta:
            best_loss = loss
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve == patience:
                return best_epoch, epoch
    return best_epoch, len(validation_losses) - 1
`,
    explanation:
      'Initialize best_loss at epoch 0 and iterate forward. Reset the stall counter only when loss < best_loss - min_delta; return immediately once the stall counter reaches patience.',
    complexity: 'Time O(n), Space O(1)',
    commonMistakes: [
      'Using <= instead of strict < when comparing against best_loss - min_delta.',
      'Continuing to inspect later epochs after patience has already triggered.',
      'Off-by-one stop index.',
    ],
    tests: [
      {
        name: "Stops at patience consecutive non-improvements",
        code: `assert early_stopping_epochs([0.8, 0.6, 0.61, 0.62, 0.7], 2, 0.0) == (1, 3)`,
      },
      {
        name: "Returns final epoch when patience is never exhausted",
        code: `assert early_stopping_epochs([1.0, 0.8, 0.85, 0.6, 0.65], 2, 0.0) == (3, 4)`,
      },
      {
        name: "Requires strict improvement beyond min_delta",
        code: `# Epoch 1: 0.95 is NOT < 1.0 - 0.1; Epoch 2: 0.91 is NOT < 0.9 -> stops at epoch 2
assert early_stopping_epochs([1.0, 0.95, 0.91, 0.5], 2, 0.1) == (0, 2)`,
      },
      {
        name: "Does not count equal loss as improvement when min_delta is zero",
        code: `assert early_stopping_epochs([0.5, 0.5, 0.5, 0.2], 2, 0.0) == (0, 2)`,
      },
      {
        name: "Stops permanently and ignores later improvements after stop_epoch",
        code: `assert early_stopping_epochs([1.0, 1.1, 1.2, 0.1, 0.05], 2, 0.0) == (0, 2)`,
      },
      {
        name: "Handles single-epoch validation history",
        code: `assert early_stopping_epochs([0.42], 3, 0.0) == (0, 0)
assert early_stopping_epochs([0.42], 1, 0.0) == (0, 0)`,
      },
      {
        name: "Handles patience equal to one",
        code: `assert early_stopping_epochs([1.0, 0.9, 0.9, 0.5], 1, 0.0) == (1, 2)
assert early_stopping_epochs([1.0, 1.1, 0.5], 1, 0.0) == (0, 1)`,
      },
      {
        name: "Treats exact boundary equal to best_loss minus min_delta as non-improvement",
        code: `# 1.0 - 0.2 = 0.8: 0.8 is NOT strictly < 0.8!
assert early_stopping_epochs([1.0, 0.8, 0.85], 2, 0.2) == (0, 2)`,
      },
      {
        name: "Resets patience counter on a genuine improvement",
        code: `# e0=1.0 (best), e1=1.05 (p=1), e2=0.8 (best, p=0), e3=0.85 (p=1), e4=0.7 (best, p=0) -> (4, 4)
assert early_stopping_epochs([1.0, 1.05, 0.8, 0.85, 0.7], 2, 0.0) == (4, 4)`,
      },
      {
        name: "Handles strictly decreasing sequence throughout",
        code: `assert early_stopping_epochs([5.0, 4.0, 3.0, 2.0, 1.0], 1, 0.5) == (4, 4)`,
      },
      {
        name: "Does not mutate the input sequence",
        code: `losses = [0.5, 0.6, 0.7]
_ = early_stopping_epochs(losses, 2, 0.0)
assert losses == [0.5, 0.6, 0.7]`,
      },
      {
        name: "Additional: equality at best_loss - min_delta does not reset patience",
        code: `assert early_stopping_epochs([1.0, 0.9, 0.95], 2, 0.1) == (0, 2)`,
      },
      {
        name: "Additional: strictly larger drop than min_delta resets patience counter",
        code: `assert early_stopping_epochs([1.0, 0.89, 0.95, 0.96], 2, 0.1) == (1, 3)`,
      },
      {
        name: "Additional: runs until last epoch when improvement continues or patience never exhausts",
        code: `assert early_stopping_epochs([1.0, 0.5, 0.6], 3, 0.0) == (1, 2)`,
      },
      {
        name: "Additional: single-element history stops at (0, 0)",
        code: `assert early_stopping_epochs([0.42], 2, 0.01) == (0, 0)`,
      },
      {
        name: "Additional: does not mutate validation_losses list",
        code: `losses = [1.0, 1.1, 1.2]
_ = early_stopping_epochs(losses, 1, 0.0)
assert losses == [1.0, 1.1, 1.2]`,
      },
    ],
    hints: [
      'Return immediately inside the loop once consecutive non-improvements reach patience.',
      'Test strictly < best_loss - min_delta.',
    ],
  },
  {
    id: 59,
    title: 'Predict with Gaussian Naive Bayes Parameters',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['naive-bayes', 'probabilistic', 'classification'],
    prerequisites: [15],
    learningGoal: 'Combine log priors and Gaussian feature log likelihoods safely without underflow.',
    prompt: "Gaussian Naive Bayes models each feature independently as a Normal distribution per class, combining class log-priors and summed feature Gaussian log-densities to pick the most likely class without floating-point underflow.\n\nImplement `gaussian_nb_predict(X, means, variances, priors)` returning an integer array of predicted class indices for `(n, d)` `X` (breaking ties by smaller class index and handling `n == 0` cleanly) without mutating inputs.",
    constraints: [
      'c >= 1, d >= 1, n >= 0.',
      'Include the -0.5 * log(2 * pi * var) normalization term so differing class variances score accurately.',
      'Do not mutate inputs.',
    ],
    signature: 'gaussian_nb_predict(X, means, variances, priors)',
    example: "Input:  X = [[0.0], [3.0]], means = [[0.0], [3.0]], variances = [[1.0], [1.0]], priors = [0.5, 0.5]\nOutput: array([0, 1])",
    runSnippet: 'gaussian_nb_predict([[0.0]], [[0.0], [5.0]], [[1.0], [1.0]], [0.5, 0.5])',
    starterCode: `import numpy as np

def gaussian_nb_predict(X, means, variances, priors):
    # Return 1D integer array of predicted class indices.
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def gaussian_nb_predict(X, means, variances, priors):
    xa = np.asarray(X, dtype=float)
    ma = np.asarray(means, dtype=float)
    va = np.asarray(variances, dtype=float)
    pa = np.asarray(priors, dtype=float)
    if xa.shape[0] == 0:
        return np.empty(0, dtype=int)
    log_priors = np.log(pa)
    diff_sq = (xa[:, None, :] - ma[None, :, :]) ** 2
    log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * va)[None, :, :] + diff_sq / va[None, :, :], axis=2)
    return np.argmax(log_priors[None, :] + log_lik, axis=1).astype(int)
`,
    explanation:
      'Evaluating posteriors in log space prevents underflow in high dimensions. np.argmax automatically breaks exact ties toward the lowest class index.',
    complexity: 'Time O(n * c * d), Space O(n * c * d)',
    commonMistakes: [
      'Omitting -0.5 * log(2 * pi * var), which breaks when classes have different variances.',
      'Adding raw priors instead of np.log(priors).',
      'Multiplying raw Gaussian densities, underflowing to 0.0 when d is large.',
    ],
    tests: [
      {
        name: "Predicts class zero on exact mean match with equal priors and variances",
        code: `import numpy as np
res = gaussian_nb_predict([[0.0]], [[0.0], [5.0]], [[1.0], [1.0]], [0.5, 0.5])
assert np.issubdtype(res.dtype, np.integer) and np.array_equal(res, [0])`,
      },
      {
        name: "Breaks exact score ties by choosing lower class index",
        code: `import numpy as np
res = gaussian_nb_predict([[1.0, 2.0]], [[1.0, 2.0], [1.0, 2.0]], [[1.0, 1.0], [1.0, 1.0]], [0.5, 0.5])
assert np.array_equal(res, [0])`,
      },
      {
        name: "Returns empty integer array when X has zero rows",
        code: `import numpy as np
res = gaussian_nb_predict(np.empty((0, 2)), [[0.0, 0.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [0.5, 0.5])
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Includes log-variance normalization term when class variances differ",
        code: `import numpy as np
# Both classes have mean 0 and prior 0.5; at x=0, narrower variance (1.0) has higher density than wider (4.0)
res = gaussian_nb_predict([[0.0]], [[0.0], [0.0]], [[4.0], [1.0]], [0.5, 0.5])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Respects unequal class priors when likelihoods are equal",
        code: `import numpy as np
res = gaussian_nb_predict([[0.0]], [[0.0], [0.0]], [[1.0], [1.0]], [0.2, 0.8])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Sums per-feature log likelihoods across multiple dimensions",
        code: `import numpy as np
means = [[0.0, 0.0], [3.0, 3.0], [-3.0, 3.0]]
variances = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
priors = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
X = [[0.1, -0.2], [2.9, 3.1], [-2.8, 2.7]]
assert np.array_equal(gaussian_nb_predict(X, means, variances, priors), [0, 1, 2])`,
      },
      {
        name: "Handles single class returning all zeros",
        code: `import numpy as np
res = gaussian_nb_predict([[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0]], [[2.0, 2.0]], [1.0])
assert np.array_equal(res, [0, 0])`,
      },
      {
        name: "Handles high-dimensional vectors without probability underflow",
        code: `import numpy as np
# In 500 dimensions, multiplying raw Gaussian densities underflows to 0.0; log-space succeeds cleanly!
d = 500
means = np.vstack([np.zeros(d), np.ones(d)])
variances = np.ones((2, d))
X = np.vstack([np.full(d, 0.1), np.full(d, 0.9)])
assert np.array_equal(gaussian_nb_predict(X, means, variances, [0.5, 0.5]), [0, 1])`,
      },
      {
        name: "Uses log(prior) rather than adding raw prior linearly",
        code: `import numpy as np
# Class 0: mean=0, var=1, prior=0.001 (log=-6.9); Class 1: mean=1, var=1, prior=0.999 (log=-0.001)
# At x=0: ll0=-0.919, ll1=-1.419 -> joint0=-7.826 vs joint1=-1.420 -> Class 1 wins!
# Linear prior addition would give -0.918 vs -0.420 (still 1); test x=-1 where ll0=-1.419, ll1=-2.919 -> joint0=-8.32 vs joint1=-2.92 -> 1 wins!
# Wait: test where linear prior gives WRONG answer: small difference in ll vs log(0.01)=-4.6 vs log(0.99)=-0.01:
# At x=0.0, var=1: ll0 - ll1 = 0.5; with priors [0.01, 0.99], log(p1)-log(p0)=4.59 > 0.5 -> class 1 wins,
# whereas raw prior difference 0.99 - 0.01 = 0.98 > 0.5 too; make ll0 - ll1 = 1.2 (x=-0.7, m0=-0.7, m1=0.84 -> d1^2/2=1.186 -> ll0-ll1=1.186)
# With priors [0.1, 0.9]: log(0.9)-log(0.1) = 2.197 > 1.186 (class 1 wins), while raw 0.9-0.1=0.8 < 1.186 (class 0 would wrongly win)!
res = gaussian_nb_predict([[-0.7]], [[-0.7], [0.84]], [[1.0], [1.0]], [0.1, 0.9])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Does not mutate X means variances or priors",
        code: `import numpy as np
X = np.array([[1.0], [2.0]])
m = np.array([[0.0], [3.0]])
v = np.array([[1.0], [1.0]])
p = np.array([0.4, 0.6])
_ = gaussian_nb_predict(X, m, v, p)
assert np.array_equal(X, [[1.0], [2.0]]) and np.array_equal(m, [[0.0], [3.0]])
assert np.array_equal(v, [[1.0], [1.0]]) and np.array_equal(p, [0.4, 0.6])`,
      },
      {
        name: "Handles small variances below one",
        code: `import numpy as np
res = gaussian_nb_predict([[0.05]], [[0.0], [1.0]], [[0.01], [0.01]], [0.5, 0.5])
assert np.array_equal(res, [0])`,
      },
      {
        name: "Additional: variance normalization log(2*pi*var) breaks tie at equal mean",
        code: `import numpy as np
# Both classes mean=0; priors equal; tight variance class 0 wins AT x=0, wide variance class 1 wins FAR away
means = [[0.0], [0.0]]; vars_ = [[0.1], [10.0]]; priors = [0.5, 0.5]
assert np.array_equal(gaussian_nb_predict([[0.0], [5.0]], means, vars_, priors), [0, 1])`,
      },
      {
        name: "Additional: priors tilt tie when likelihoods match",
        code: `import numpy as np
assert np.array_equal(gaussian_nb_predict([[0.0]], [[0.0], [0.0]], [[1.0], [1.0]], [0.2, 0.8]), [1])`,
      },
      {
        name: "Additional: handles empty query matrix returning empty int array",
        code: `import numpy as np
res = gaussian_nb_predict(np.empty((0, 2)), [[0, 0], [1, 1]], [[1, 1], [1, 1]], [0.5, 0.5])
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Additional: supports 3+ classes and multiple features",
        code: `import numpy as np
means = [[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]
vars_ = [[1.0, 1.0]] * 3
priors = [1/3, 1/3, 1/3]
assert np.array_equal(gaussian_nb_predict([[0.1, 4.8], [4.9, -0.2]], means, vars_, priors), [2, 1])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[0.0]]); M = np.array([[0.0]]); V = np.array([[1.0]]); P = np.array([1.0])
_ = gaussian_nb_predict(X, M, V, P)
assert np.array_equal(X, [[0.0]])`,
      },
    ],
    hints: [
      'Work completely in log space: log(prior) + sum of Gaussian log-likelihoods.',
      'Include -0.5 * log(2 * pi * var) for every feature and class.',
    ],
  },
  {
    id: 61,
    title: 'Find a One-Level Information-Gain Split',
    topic: 'Machine learning',
    difficulty: 'Hard',
    time: '35 min',
    language: 'python',
    status: 'study',
    tags: ['decision-trees', 'entropy', 'information-gain'],
    prerequisites: [4],
    learningGoal: 'Choose an optimal decision-stump split threshold by maximizing base-2 entropy reduction.',
    prompt: "Decision trees split continuous features by finding the threshold that yields the largest reduction in class uncertainty—measured by Shannon Information Gain `H(parent) - weighted_avg(H(left), H(right))` in bits.\n\nImplement `best_information_gain_split(values, labels)` testing midpoints between adjacent distinct sorted feature values (`value <= threshold` goes left), returning `(threshold, information_gain)` and breaking ties (within `1e-12`) by smallest threshold.",
    constraints: [
      'len(values) == len(labels) and at least 2 distinct values exist.',
      'Do not split between duplicate identical feature values.',
      'Do not mutate inputs.',
    ],
    signature: 'best_information_gain_split(values, labels)',
    example: "Input:  values = [1.0, 2.0, 3.0, 4.0], labels = ['a', 'a', 'b', 'b']\nOutput: (2.5, 1.0)",
    runSnippet: 'best_information_gain_split([0, 1, 2, 3], ["a", "a", "b", "b"])',
    starterCode: `import math

def best_information_gain_split(values, labels):
    # Return (best_threshold, best_information_gain).
    raise NotImplementedError
`,
    referenceSolution: `import math

def best_information_gain_split(values, labels):
    def entropy(seq):
        n = len(seq)
        if n == 0:
            return 0.0
        counts = {}
        for x in seq:
            counts[x] = counts.get(x, 0) + 1
        return -sum((c / n) * math.log2(c / n) for c in counts.values())

    n = len(values)
    parent_h = entropy(labels)
    distinct = sorted(set(values))
    candidates = [(distinct[i] + distinct[i + 1]) / 2.0 for i in range(len(distinct) - 1)]
    best_t = candidates[0]
    best_ig = -1.0
    for t in candidates:
        left = [lbl for v, lbl in zip(values, labels) if v <= t]
        right = [lbl for v, lbl in zip(values, labels) if v > t]
        ig = parent_h - (len(left) / n) * entropy(left) - (len(right) / n) * entropy(right)
        if ig > best_ig + 1e-12 or (abs(ig - best_ig) <= 1e-12 and t < best_t):
            best_ig = ig
            best_t = t
    return float(best_t), float(best_ig)
`,
    explanation:
      'Generate candidate midpoints strictly from distinct sorted feature values, evaluate base-2 Shannon entropy for the <= threshold and > threshold partitions, and keep the smallest threshold on exact ties.',
    complexity: 'Time O(U * n + U log U) (or O(n log n) via sorted prefix counts), Space O(n)',
    commonMistakes: [
      'Generating midpoints between duplicate identical values.',
      'Using Gini impurity or natural log instead of base-2 entropy.',
      'Breaking symmetric ties toward the largest threshold instead of the smallest.',
    ],
    tests: [
      {
        name: "Finds pure midpoint split with maximum information gain",
        code: `t, ig = best_information_gain_split([0, 1, 2, 3], ["a", "a", "b", "b"])
assert abs(t - 1.5) < 1e-9 and abs(ig - 1.0) < 1e-9`,
      },
      {
        name: "Breaks equal information gain ties in favor of the smallest threshold",
        code: `# Candidates 0.5 and 1.5 both separate one pure side and one 50/50 side -> identical IG!
t, ig = best_information_gain_split([0, 1, 2], ["a", "b", "a"])
assert abs(t - 0.5) < 1e-9 and ig > 0.0`,
      },
      {
        name: "Returns zero information gain when all labels are identical",
        code: `t, ig = best_information_gain_split([10, 20, 30], ["same", "same", "same"])
assert abs(t - 15.0) < 1e-9 and abs(ig) < 1e-12`,
      },
      {
        name: "Uses midpoints between distinct sorted values rather than splitting inside duplicates",
        code: `# Duplicate values at 1.0 have mixed labels; distinct values are [1.0, 3.0] -> single candidate 2.0
t, ig = best_information_gain_split([1.0, 1.0, 3.0], ["a", "b", "b"])
assert abs(t - 2.0) < 1e-9`,
      },
      {
        name: "Handles unsorted feature values accurately",
        code: `t, ig = best_information_gain_split([30, 10, 40, 20], ["b", "a", "b", "a"])
assert abs(t - 25.0) < 1e-9 and abs(ig - 1.0) < 1e-9`,
      },
      {
        name: "Uses base-2 entropy rather than natural log or Gini gain",
        code: `import math
# [0, 1, 2] with ["a", "b", "b"]: parent H = -(1/3 log2(1/3) + 2/3 log2(2/3)) = 0.918295834
# Best threshold 0.5 gives pure children -> IG = H(parent)
t, ig = best_information_gain_split([0, 1, 2], ["a", "b", "b"])
expected_ig = -(1.0 / 3.0) * math.log2(1.0 / 3.0) - (2.0 / 3.0) * math.log2(2.0 / 3.0)
assert abs(t - 0.5) < 1e-9 and abs(ig - expected_ig) < 1e-9`,
      },
      {
        name: "Supports multiclass categorical labels",
        code: `import math
# [0, 1, 2] with ["r", "g", "b"]: parent H = log2(3), split at 0.5 leaves [r] and [g,b] (H=1) -> IG = log2(3) - 2/3
t, ig = best_information_gain_split([0, 1, 2], ["r", "g", "b"])
assert abs(t - 0.5) < 1e-9 and abs(ig - (math.log2(3.0) - 2.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Handles negative and floating-point feature values",
        code: `t, ig = best_information_gain_split([-5.0, -1.0, 2.0, 4.0], ["neg", "neg", "pos", "pos"])
assert abs(t - 0.5) < 1e-9 and abs(ig - 1.0) < 1e-9`,
      },
      {
        name: "Breaks symmetric four-point tie toward smallest threshold",
        code: `# [0, 1, 2, 3] with ["a", "b", "b", "a"]:
# t=0.5 -> [a] | [b,b,a]; t=2.5 -> [a,b,b] | [a] -> symmetric equal IG; smallest is 0.5!
t, ig = best_information_gain_split([0, 1, 2, 3], ["a", "b", "b", "a"])
assert abs(t - 0.5) < 1e-9`,
      },
      {
        name: "Does not mutate input values or labels",
        code: `vals = [3, 1, 2]
lbls = ["b", "a", "b"]
_ = best_information_gain_split(vals, lbls)
assert vals == [3, 1, 2] and lbls == ["b", "a", "b"]`,
      },
      {
        name: "Handles minimal two-sample split",
        code: `t, ig = best_information_gain_split([10.0, 20.0], ["x", "y"])
assert abs(t - 15.0) < 1e-9 and abs(ig - 1.0) < 1e-9`,
      },
      {
        name: "Additional: never splits between duplicate feature values",
        code: `t, ig = best_information_gain_split([1.0, 1.0, 5.0], [0, 1, 1])
assert abs(t - 3.0) < 1e-12`,
      },
      {
        name: "Additional: yields zero gain when labels are already pure",
        code: `t, ig = best_information_gain_split([1.0, 2.0, 3.0], ["a", "a", "a"])
assert abs(ig) < 1e-12`,
      },
      {
        name: "Additional: breaks information gain ties toward smallest threshold",
        code: `t, ig = best_information_gain_split([0.0, 2.0, 4.0], [0, 0, 0])
assert abs(t - 1.0) < 1e-12 and abs(ig) < 1e-12`,
      },
      {
        name: "Additional: supports multiclass labels accurately",
        code: `t, ig = best_information_gain_split([0.0, 1.0, 2.0], [0, 1, 2])
assert ig > 0.5 and t in (0.5, 1.5)`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `v = [3.0, 1.0, 2.0]; y = [1, 0, 1]
_ = best_information_gain_split(v, y)
assert v == [3.0, 1.0, 2.0] and y == [1, 0, 1]`,
      },
    ],
    hints: [
      'Sort distinct values with sorted(set(values)) before computing adjacent midpoints.',
      'Use math.log2 for entropy and prefer the smaller threshold when gains tie.',
    ],
  },
  {
    id: 76,
    title: 'Stratified Train/Validation Split',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'study',
    tags: ['stratified', 'validation', 'splitting'],
    prerequisites: [9],
    learningGoal: 'Preserve class proportions across train and validation sets deterministically.',
    prompt: "Stratified splitting preserves each class's share across train and validation sets so imbalanced datasets keep representative examples of every class in both splits.\n\nImplement `stratified_split(labels, validation_fraction, seed)` returning sorted `(train_indices, validation_indices)`. Partition each class deterministically via `seed` into `round(count * validation_fraction)` validation rows, keeping at least 1 index in train and validation for any class with `>= 2` items when `0 < validation_fraction < 1`. Do not mutate `labels`.",
    constraints: [
      '0.0 <= validation_fraction <= 1.0.',
      'Return (sorted_train_indices, sorted_validation_indices).',
      'Do not mutate labels or global random state.',
    ],
    signature: 'stratified_split(labels, validation_fraction, seed)',
    example: "Input:  labels = ['a', 'a', 'b', 'b', 'b', 'b'], validation_fraction = 0.5, seed = 7\nOutput: 1 'a' + 2 'b' indices in validation, remaining in train",
    runSnippet: 'stratified_split(["a", "a", "a", "a", "b", "b"], 0.5, 7)',
    starterCode: `import random

def stratified_split(labels, validation_fraction, seed):
    # Return (train_indices, validation_indices).
    raise NotImplementedError
`,
    referenceSolution: `import random

def stratified_split(labels, validation_fraction, seed):
    rng = random.Random(seed)
    by_class = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(idx)
    train_idx = []
    val_idx = []
    for idxs in by_class.values():
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        if len(shuffled) >= 2 and validation_fraction > 0.0:
            n_val = max(1, round(len(shuffled) * validation_fraction))
            if validation_fraction < 1.0:
                n_val = min(n_val, len(shuffled) - 1)
        elif len(shuffled) == 1:
            n_val = 1 if validation_fraction >= 1.0 else 0
        else:
            n_val = 0
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])
    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx
`,
    explanation:
      'Bucket indices by class label, shuffle each bucket using random.Random(seed), take the clamped validation count per class, and sort the combined index lists.',
    complexity: 'Time O(n log n), Space O(n)',
    commonMistakes: [
      'Splitting globally without grouping by class label.',
      'Dropping minority classes from validation when round(count * frac) rounds to 0.',
      'Mutating global random state.',
    ],
    tests: [
      {
        name: "Covers all indices without overlap and preserves class proportions",
        code: `labels = ["a", "a", "a", "a", "b", "b"]
train, val = stratified_split(labels, 0.5, 7)
assert sorted(train + val) == list(range(len(labels)))
assert set(train).isdisjoint(set(val))
assert sum(1 for i in val if labels[i] == "a") == 2
assert sum(1 for i in val if labels[i] == "b") == 1`,
      },
      {
        name: "Is reproducible for the same seed",
        code: `labels = ["x", "y", "x", "y", "x", "y", "x", "y"]
assert stratified_split(labels, 0.25, 11) == stratified_split(labels, 0.25, 11)`,
      },
      {
        name: "Includes minority class in validation for small positive fraction",
        code: `labels = ["maj"] * 20 + ["min"] * 4
train, val = stratified_split(labels, 0.1, 3)
assert sorted(train + val) == list(range(len(labels)))
assert sum(1 for i in val if labels[i] == "min") >= 1
assert sum(1 for i in train if labels[i] == "min") >= 1`,
      },
      {
        name: "Handles zero and one validation fractions",
        code: `labels = ["a", "a", "b", "b"]
assert stratified_split(labels, 0.0, 5) == ([0, 1, 2, 3], [])
assert stratified_split(labels, 1.0, 5) == ([], [0, 1, 2, 3])`,
      },
      {
        name: "Handles empty label sequence",
        code: `assert stratified_split([], 0.2, 1) == ([], [])`,
      },
      {
        name: "Handles singleton class without crashing",
        code: `labels = ["a", "a", "a", "a", "rare"]
train, val = stratified_split(labels, 0.25, 42)
assert sorted(train + val) == [0, 1, 2, 3, 4]`,
      },
      {
        name: "Handles multiclass labels with integer IDs",
        code: `labels = [0, 1, 2] * 6
train, val = stratified_split(labels, 1.0 / 3.0, 9)
assert sorted(train + val) == list(range(18))
assert [sum(1 for i in val if labels[i] == c) for c in (0, 1, 2)] == [2, 2, 2]`,
      },
      {
        name: "Does not depend on prior global random state",
        code: `import random
labels = ["a", "b"] * 10
random.seed(1)
s1 = stratified_split(labels, 0.3, 17)
random.seed(999)
s2 = stratified_split(labels, 0.3, 17)
assert s1 == s2`,
      },
      {
        name: "Returns sorted ascending index lists",
        code: `labels = ["b", "a", "b", "a", "b", "a"]
train, val = stratified_split(labels, 0.34, 8)
assert train == sorted(train) and val == sorted(val)`,
      },
      {
        name: "Does not mutate the input labels list",
        code: `labels = ["b", "a", "b", "a"]
_ = stratified_split(labels, 0.5, 2)
assert labels == ["b", "a", "b", "a"]`,
      },
      {
        name: "Additional: preserves class ratios cleanly across two strata",
        code: `labels = ["a"] * 6 + ["b"] * 4
tr, va = stratified_split(labels, 0.5, 42)
assert sum(1 for i in va if labels[i] == "a") == 3
assert sum(1 for i in va if labels[i] == "b") == 2`,
      },
      {
        name: "Additional: validation_fraction == 0 puts all samples into train",
        code: `tr, va = stratified_split(["a", "a", "b", "b"], 0.0, 1)
assert tr == [0, 1, 2, 3] and va == []`,
      },
      {
        name: "Additional: validation_fraction == 1 puts all samples into validation",
        code: `tr, va = stratified_split(["a", "b", "b"], 1.0, 1)
assert tr == [] and va == [0, 1, 2]`,
      },
      {
        name: "Additional: singleton class stays in train when fraction < 1",
        code: `tr, va = stratified_split(["rare", "common", "common", "common"], 0.5, 0)
assert 0 in tr and 0 not in va`,
      },
      {
        name: "Additional: independent of external random state and returns sorted indices",
        code: `import random
random.seed(5)
t1, v1 = stratified_split([0, 0, 1, 1, 0, 1], 0.3, 12)
random.seed(999)
t2, v2 = stratified_split([0, 0, 1, 1, 0, 1], 0.3, 12)
assert t1 == t2 == sorted(t1) and v1 == v2 == sorted(v1)`,
      },
    ],
    hints: [
      'Group row indices by label first, then split within each class bucket.',
      'Use random.Random(seed) so global random state stays untouched.',
    ],
  },
  {
    id: 31,
    title: "Multiclass Cross-Entropy from Logits",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["deep-learning", "cross-entropy", "numerical-stability"],
    prerequisites: [11],
    learningGoal: "Compute classification loss directly from logits without numerically unstable softmax probabilities.",
    prompt: "Multiclass cross-entropy loss measures how sharply a classifier concentrates predicted probability mass (`softmax(logits)`) on the true class index, evaluating `-log(p_true)` averaged across samples.\n\nImplement `multiclass_cross_entropy(logits, labels)` for `(n, c)` `logits` and length-`n` integer `labels` returning the mean loss as a Python float. Keep evaluation numerically stable across extreme logit magnitudes without mutating inputs.",
    constraints: ["logits has shape (n, C) with n >= 1; labels has integer class indices in [0, C).", "Use per-row log-sum-exp stabilization without calling exp on raw logits.", "Return mean Python float loss. Do not mutate inputs."],
    signature: "multiclass_cross_entropy(logits, labels)",
    example: "Input:  logits = [[1000.0, 1000.0], [0.0, 2.0]], labels = [0, 1]\nOutput: 0.4100376",
    runSnippet: "multiclass_cross_entropy([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], [0, 1])",
    starterCode: `import numpy as np

def multiclass_cross_entropy(logits, labels):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def multiclass_cross_entropy(logits, labels):
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int)
    row_max = np.max(z, axis=1, keepdims=True)
    shifted = z - row_max
    log_sum_exp = row_max[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    correct_logits = z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - correct_logits))
`,
    explanation: "Compute log-sum-exp stably per row by shifting by row max m_i, then subtract the true-class logit z[i, y[i]] and average across rows.",
    complexity: "Time O(n * C), Space O(n * C)",
    commonMistakes: ["Computing softmax probabilities first and taking log(p), which underflows to log(0) = -inf on confident wrong predictions."],
    tests: [
      {
        name: "Matches analytical cross-entropy for example logits",
        code: `import math
loss = multiclass_cross_entropy([[0.0, math.log(3.0)]], [1])
assert abs(loss - (-math.log(0.75))) < 1e-9`,
      },
      {
        name: "Remains finite for extreme positive and negative logits",
        code: `import math
import numpy as np
logits = np.array([[1000.0, 1000.0], [-1000.0, -1000.0]])
loss = multiclass_cross_entropy(logits, [0, 1])
assert math.isfinite(loss) and abs(loss - math.log(2.0)) < 1e-9`,
      },
      {
        name: "Does not mutate logits or labels",
        code: `import numpy as np
logits = np.array([[1.0, 2.0], [3.0, 4.0]])
labels = np.array([0, 1])
_ = multiclass_cross_entropy(logits, labels)
assert np.array_equal(logits, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(labels, [0, 1])`,
      },
      {
        name: "Stabilizes per row when row scales differ widely",
        code: `import math
import numpy as np
# Row 0 is around -1000 while Row 1 is around +1000; global max subtraction underflows Row 0!
logits = np.array([[-1000.0, -1000.0, -1000.0], [1000.0, 1000.0, 1000.0]])
loss = multiclass_cross_entropy(logits, [0, 2])
assert math.isfinite(loss) and abs(loss - math.log(3.0)) < 1e-9`,
      },
      {
        name: "Returns zero for single-class logits",
        code: `import numpy as np
assert abs(multiclass_cross_entropy(np.array([[42.0], [-99.0]]), [0, 0])) < 1e-12`,
      },
      {
        name: "Is invariant to per-row constant logit shifts",
        code: `import numpy as np
base = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])
shifts = np.array([[500.0], [-500.0]])
labels = [1, 2]
assert abs(multiclass_cross_entropy(base, labels) - multiclass_cross_entropy(base + shifts, labels)) < 1e-9`,
      },
      {
        name: "Computes mean loss rather than sum across batch",
        code: `import math
import numpy as np
logits = np.zeros((4, 5))
assert abs(multiclass_cross_entropy(logits, [0, 1, 2, 3]) - math.log(5.0)) < 1e-9`,
      },
      {
        name: "Approaches zero when true class logit dominates strongly",
        code: `import numpy as np
logits = np.array([[100.0, 0.0, -50.0], [-50.0, 100.0, 0.0]])
assert abs(multiclass_cross_entropy(logits, [0, 1])) < 1e-12`,
      },
      {
        name: "Accepts integer logits and Python lists",
        code: `import math
loss = multiclass_cross_entropy([[0, 0], [0, 0]], [0, 1])
assert abs(loss - math.log(2.0)) < 1e-9`,
      },
      {
        name: "Returns a scalar Python float",
        code: `res = multiclass_cross_entropy([[1.0, 2.0]], [0])
assert isinstance(res, float) and res > 0.0`,
      },
      {
        name: "Handles large batch and class count cleanly",
        code: `import math
import numpy as np
logits = np.zeros((500, 20))
labels = np.arange(500) % 20
loss = multiclass_cross_entropy(logits, labels)
assert abs(loss - math.log(20.0)) < 1e-9`,
      },
      {
        name: "Additional: invariant under arbitrary per-row constant logit shift",
        code: `a = multiclass_cross_entropy([[1.0, 2.0, 3.0]], [2])
b = multiclass_cross_entropy([[1001.0, 1002.0, 1003.0]], [2])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Additional: extreme negative logits stay finite and exact",
        code: `import math
assert abs(multiclass_cross_entropy([[-1000.0, -1000.0]], [0]) - math.log(2.0)) < 1e-12`,
      },
      {
        name: "Additional: matches analytical binary logit pair",
        code: `import math
assert abs(multiclass_cross_entropy([[0.0, 0.0]], [1]) - math.log(2.0)) < 1e-12`,
      },
      {
        name: "Additional: averages loss cleanly over multi-sample batch",
        code: `import math
l = multiclass_cross_entropy([[0.0, 0.0], [100.0, 0.0]], [0, 0])
assert abs(l - math.log(2.0) / 2.0) < 1e-12`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `import numpy as np
z = np.array([[1.0, 2.0]]); y = np.array([1])
_ = multiclass_cross_entropy(z, y)
assert np.array_equal(z, [[1.0, 2.0]]) and np.array_equal(y, [1])`,
      },
    ],
    hints: ["row_max = np.max(z, axis=1, keepdims=True).", "log_sum_exp = row_max[:, 0] + np.log(np.sum(np.exp(z - row_max), axis=1))."],
  },
  {
    id: 39,
    title: "Assign Rows to Their Nearest Centroid",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["clustering", "kmeans", "numpy"],
    prerequisites: [27],
    learningGoal: "Implement the assignment step of k-means clustering.",
    prompt: "The assignment step of K-Means clusters each observation with whichever centroid lies closest in Euclidean distance.\n\nWrite `assign_clusters(X, centroids)` for `(n, d)` data `X` and `(k, d)` `centroids` (`k >= 1`), returning an integer cluster index per row based on squared Euclidean distance (breaking exact distance ties by smaller centroid index). Return an empty integer array when `X` has zero rows without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 0; centroids has shape (k, d) with k >= 1.", "Break ties toward the smaller centroid index.", "Return 1D integer array of shape (n,). Do not mutate inputs."],
    signature: "assign_clusters(X, centroids)",
    example: "Input:  X = [[0.0, 0.0], [9.0, 9.0]], centroids = [[0.0, 1.0], [10.0, 10.0]]\nOutput: array([0, 1])",
    runSnippet: "assign_clusters([[0.0, 0.0], [9.0, 9.0]], [[0.0, 1.0], [10.0, 10.0]])",
    starterCode: `import numpy as np

def assign_clusters(X, centroids):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def assign_clusters(X, centroids):
    X_arr = np.asarray(X, dtype=float)
    C_arr = np.asarray(centroids, dtype=float)
    if X_arr.shape[0] == 0:
        return np.empty(0, dtype=int)
    sq_dists = np.sum((X_arr[:, None, :] - C_arr[None, :, :]) ** 2, axis=2)
    return np.argmin(sq_dists, axis=1).astype(int)
`,
    explanation: "Compute squared Euclidean distances from every row of X to every centroid via broadcasting and take np.argmin(..., axis=1), which naturally picks the smallest index on ties.",
    complexity: "Time O(n * k * d), Space O(n * k * d)",
    commonMistakes: ["Breaking ties by last centroid instead of smallest index.", "Crashing when X has 0 rows."],
    tests: [
      {
        name: "Assigns each point to its nearest centroid",
        code: `import numpy as np
res = assign_clusters([[1.0], [3.0]], [[0.0], [4.0]])
assert np.issubdtype(res.dtype, np.integer) and np.array_equal(res, [0, 1])`,
      },
      {
        name: "Breaks equal distance ties by choosing the lowest centroid index",
        code: `import numpy as np
res = assign_clusters([[2.0, 2.0]], [[0.0, 2.0], [4.0, 2.0], [2.0, 0.0]])
assert np.array_equal(res, [0])`,
      },
      {
        name: "Returns empty integer array when X has zero rows",
        code: `import numpy as np
res = assign_clusters(np.empty((0, 3)), np.ones((2, 3)))
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Breaks tie when later centroid appears first in higher dimensions",
        code: `import numpy as np
C = np.array([[10.0, 10.0], [1.0, 0.0], [0.0, 1.0]])
res = assign_clusters([[0.0, 0.0]], C)
assert np.array_equal(res, [1])`,
      },
      {
        name: "Handles single centroid returning all zeros",
        code: `import numpy as np
res = assign_clusters([[1.0, 2.0], [-3.0, 4.0], [0.0, 0.0]], [[5.0, 5.0]])
assert np.array_equal(res, [0, 0, 0])`,
      },
      {
        name: "Assigns rows accurately in multi-dimensional negative space",
        code: `import numpy as np
X = np.array([[-5.0, -5.0], [5.0, 5.0], [0.1, 0.0]])
C = np.array([[0.0, 0.0], [6.0, 6.0], [-4.0, -4.0]])
assert np.array_equal(assign_clusters(X, C), [2, 1, 0])`,
      },
      {
        name: "Handles exact centroid matches",
        code: `import numpy as np
C = np.array([[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(assign_clusters(C, C), [0, 1])`,
      },
      {
        name: "Does not mutate X or centroids",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [5.0, 6.0]])
C = np.array([[0.0, 0.0], [4.0, 4.0]])
_ = assign_clusters(X, C)
assert np.array_equal(X, [[1.0, 2.0], [5.0, 6.0]])
assert np.array_equal(C, [[0.0, 0.0], [4.0, 4.0]])`,
      },
      {
        name: "Accepts integer inputs",
        code: `import numpy as np
res = assign_clusters(np.array([[1], [9]]), np.array([[0], [10]]))
assert np.issubdtype(res.dtype, np.integer) and np.array_equal(res, [0, 1])`,
      },
      {
        name: "Assigns 1000 points across 10 centroids cleanly",
        code: `import numpy as np
rng = np.random.default_rng(39)
C = np.eye(10) * 5.0
X = rng.normal(size=(1000, 10))
res = assign_clusters(X, C)
assert res.shape == (1000,) and (res >= 0).all() and (res < 10).all()`,
      },
      {
        name: "Additional: breaks equidistant centroid ties by smallest centroid index",
        code: `import numpy as np
assert np.array_equal(assign_clusters([[1.0, 0.0]], [[0.0, 0.0], [2.0, 0.0]]), [0])`,
      },
      {
        name: "Additional: handles empty observation matrix returning empty int array",
        code: `import numpy as np
res = assign_clusters(np.empty((0, 3)), [[0.0, 0.0, 0.0]])
assert res.shape == (0,) and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Additional: handles single centroid assigning every point to 0",
        code: `import numpy as np
assert np.array_equal(assign_clusters([[1.0], [99.0], [-5.0]], [[0.0]]), [0, 0, 0])`,
      },
      {
        name: "Additional: works cleanly in higher dimensions",
        code: `import numpy as np
X = [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
C = [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]
assert np.array_equal(assign_clusters(X, C), [1, 0])`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0]]); C = np.array([[0.0]])
_ = assign_clusters(X, C)
assert np.array_equal(X, [[1.0]]) and np.array_equal(C, [[0.0]])`,
      },
    ],
    hints: ["Handle X_arr.shape[0] == 0 by returning np.empty(0, dtype=int).", "sq_dists = np.sum((X_arr[:, None, :] - C_arr[None, :, :]) ** 2, axis=2)."],
  },
  {
    id: 44,
    title: "Calculate K-Means Inertia",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["clustering", "kmeans", "loss"],
    prerequisites: [39],
    learningGoal: "Interpret the k-means objective as within-cluster sum of squared distances.",
    prompt: "K-Means inertia (within-cluster sum of squares) quantifies cluster tightness as the total squared Euclidean distance from every point to its nearest cluster center.\n\nImplement `kmeans_inertia(X, centroids)` returning total inertia as a Python float (`0.0` when `X` has zero rows) without mutating `X` or `centroids`.",
    constraints: ["X has shape (n, d) with n >= 0; centroids has shape (k, d) with k >= 1.", "Return sum of squared distances from each point to its nearest centroid (0.0 if n == 0).", "Do not mutate inputs."],
    signature: "kmeans_inertia(X, centroids)",
    example: "Input:  X = [[0.0, 0.0], [3.0, 4.0]], centroids = [[0.0, 0.0]]\nOutput: 25.0",
    runSnippet: "kmeans_inertia([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0]])",
    starterCode: `import numpy as np

def kmeans_inertia(X, centroids):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def kmeans_inertia(X, centroids):
    X_arr = np.asarray(X, dtype=float)
    C_arr = np.asarray(centroids, dtype=float)
    if X_arr.shape[0] == 0:
        return 0.0
    sq_dists = np.sum((X_arr[:, None, :] - C_arr[None, :, :]) ** 2, axis=2)
    return float(np.sum(np.min(sq_dists, axis=1)))
`,
    explanation: "Compute squared distances to all centroids, take the minimum squared distance per row, and sum across rows (do NOT take square roots before summing).",
    complexity: "Time O(n * k * d), Space O(n * k)",
    commonMistakes: ["Summing Euclidean distances instead of SQUARED Euclidean distances.", "Taking mean instead of sum."],
    tests: [
      {
        name: "Sums squared distances to nearest centroids",
        code: `assert abs(kmeans_inertia([[0.0], [3.0]], [[0.0], [4.0]]) - 1.0) < 1e-9`,
      },
      {
        name: "Returns zero when X has no rows",
        code: `import numpy as np
assert kmeans_inertia(np.empty((0, 2)), [[1.0, 2.0]]) == 0.0`,
      },
      {
        name: "Does not mutate X or centroids",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
C = np.array([[0.0, 0.0], [3.0, 4.0]])
_ = kmeans_inertia(X, C)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(C, [[0.0, 0.0], [3.0, 4.0]])`,
      },
      {
        name: "Squares distances rather than summing Euclidean norms",
        code: `# Point [3, 4] from origin has distance 5, squared distance 25
assert abs(kmeans_inertia([[3.0, 4.0]], [[0.0, 0.0]]) - 25.0) < 1e-9`,
      },
      {
        name: "Returns sum rather than mean over observations",
        code: `assert abs(kmeans_inertia([[1.0], [1.0], [1.0], [1.0]], [[0.0]]) - 4.0) < 1e-9`,
      },
      {
        name: "Returns zero when every point coincides with a centroid",
        code: `assert abs(kmeans_inertia([[1.0, 2.0], [3.0, 4.0]], [[3.0, 4.0], [1.0, 2.0]])) < 1e-12`,
      },
      {
        name: "Ignores unused centroids",
        code: `assert abs(kmeans_inertia([[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [100.0, 100.0]]) - 1.0) < 1e-9`,
      },
      {
        name: "Handles equidistant tie rows cleanly",
        code: `assert abs(kmeans_inertia([[2.0, 0.0]], [[0.0, 0.0], [4.0, 0.0]]) - 4.0) < 1e-9`,
      },
      {
        name: "Returns Python float",
        code: `res = kmeans_inertia([[1, 2]], [[1, 2]])
assert isinstance(res, float) and res == 0.0`,
      },
      {
        name: "Computes inertia on 1000 points cleanly",
        code: `import numpy as np
rng = np.random.default_rng(44)
X = rng.normal(size=(1000, 4))
C = np.zeros((3, 4))
assert abs(kmeans_inertia(X, C) - float(np.sum(X ** 2))) < 1e-9`,
      },
      {
        name: "Additional: returns zero when points coincide with centroids",
        code: `assert kmeans_inertia([[1.0, 2.0], [3.0, 4.0]], [[3.0, 4.0], [1.0, 2.0]]) == 0.0`,
      },
      {
        name: "Additional: returns 0.0 for empty X",
        code: `import numpy as np
assert kmeans_inertia(np.empty((0, 2)), [[1.0, 2.0]]) == 0.0`,
      },
      {
        name: "Additional: sums squared Euclidean distances across clusters",
        code: `assert abs(kmeans_inertia([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0], [3.0, 0.0]]) - 16.0) < 1e-12`,
      },
      {
        name: "Additional: returns Python float",
        code: `assert isinstance(kmeans_inertia([[1.0]], [[2.0]]), float)`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); C = np.array([[2.0]])
_ = kmeans_inertia(X, C)
assert np.array_equal(X, [[1.0]]) and np.array_equal(C, [[2.0]])`,
      },
    ],
    hints: ["Compute squared norms without sqrt: np.sum((X[:, None, :] - C[None, :, :])**2, axis=2).", "Return float(np.sum(np.min(sq_dists, axis=1)))."],
  },
  {
    id: 47,
    title: "Create Label-Smoothed Targets",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["deep-learning", "regularization", "labels"],
    prerequisites: [28],
    learningGoal: "Understand how label smoothing changes one-hot classification targets.",
    prompt: "Label smoothing softens hard one-hot classification targets by shifting a small probability budget `smoothing` into a uniform distribution across all `n_classes` classes, curbing overconfident logit growth.\n\nImplement `label_smoothed_targets(class_ids, n_classes, smoothing)` (`n_classes >= 2`, `0 <= smoothing < 1`) returning an `(len(class_ids), n_classes)` float matrix where incorrect entries equal `smoothing / n_classes` and the true class entry equals `1 - smoothing + smoothing / n_classes`.",
    constraints: ["class_ids in [0, n_classes), 0 <= smoothing <= 1.", "Target row puts (1 - smoothing) + smoothing / n_classes on the true class and smoothing / n_classes on all others.", "Handle empty class_ids returning shape (0, n_classes). Do not mutate inputs."],
    signature: "label_smoothed_targets(class_ids, n_classes, smoothing)",
    example: "Input:  class_ids = [0, 2], n_classes = 3, smoothing = 0.1\nOutput: array([[0.93333333, 0.03333333, 0.03333333], [0.03333333, 0.03333333, 0.93333333]])",
    runSnippet: "label_smoothed_targets([0, 2], 3, 0.1)",
    starterCode: `import numpy as np

def label_smoothed_targets(class_ids, n_classes, smoothing):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def label_smoothed_targets(class_ids, n_classes, smoothing):
    n = len(class_ids)
    off = smoothing / n_classes
    on = 1.0 - smoothing + off
    mat = np.full((n, n_classes), off, dtype=float)
    if n > 0:
        mat[np.arange(n), np.asarray(class_ids, dtype=int)] = on
    return mat
`,
    explanation: "Fill a matrix of shape (n, n_classes) with off = smoothing / n_classes and overwrite the true class column per row with (1 - smoothing) + off.",
    complexity: "Time O(n * n_classes), Space O(n * n_classes)",
    commonMistakes: ["Putting (1 - smoothing) instead of (1 - smoothing) + smoothing / n_classes on the true class (which makes rows not sum to 1)."],
    tests: [
      {
        name: "Applies label smoothing across three classes",
        code: `import numpy as np
res = label_smoothed_targets([1], 3, 0.1)
expected = [[0.1 / 3.0, 0.9 + 0.1 / 3.0, 0.1 / 3.0]]
assert res.shape == (1, 3) and np.allclose(res, expected)`,
      },
      {
        name: "Matches standard one-hot targets when smoothing is zero",
        code: `import numpy as np
res = label_smoothed_targets([0, 2], 3, 0.0)
assert np.allclose(res, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])`,
      },
      {
        name: "Returns zero-row matrix with n_classes columns for empty input",
        code: `import numpy as np
res = label_smoothed_targets([], 4, 0.2)
assert res.shape == (0, 4)`,
      },
      {
        name: "Ensures every row sums to one",
        code: `import numpy as np
res = label_smoothed_targets([0, 1, 2, 1, 0], 5, 0.15)
assert np.allclose(res.sum(axis=1), 1.0)`,
      },
      {
        name: "Handles binary classification with two classes",
        code: `import numpy as np
res = label_smoothed_targets([0, 1], 2, 0.2)
assert np.allclose(res, [[0.9, 0.1], [0.1, 0.9]])`,
      },
      {
        name: "Handles repeated identical class IDs",
        code: `import numpy as np
res = label_smoothed_targets([2, 2, 2], 4, 0.4)
assert np.allclose(res, [[0.1, 0.1, 0.7, 0.1]] * 3)`,
      },
      {
        name: "Handles high smoothing near one",
        code: `import numpy as np
res = label_smoothed_targets([0], 2, 0.9)
assert np.allclose(res, [[0.55, 0.45]])`,
      },
      {
        name: "Accepts NumPy array of class IDs without mutating",
        code: `import numpy as np
ids = np.array([2, 0, 1])
res = label_smoothed_targets(ids, 3, 0.3)
assert np.array_equal(ids, [2, 0, 1])
assert np.allclose(res, [[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])`,
      },
      {
        name: "Returns floating-point matrix",
        code: `import numpy as np
res = label_smoothed_targets([0], 2, 0)
assert np.issubdtype(res.dtype, np.floating)`,
      },
      {
        name: "Encodes 2000 samples across 10 classes cleanly",
        code: `import numpy as np
ids = np.arange(2000) % 10
res = label_smoothed_targets(ids, 10, 0.1)
assert res.shape == (2000, 10) and np.allclose(res.sum(axis=1), 1.0)
assert np.allclose(res[3, 3], 0.91) and np.allclose(res[3, 4], 0.01)`,
      },
      {
        name: "Additional: zero smoothing gives exact one-hot rows",
        code: `import numpy as np
assert np.allclose(label_smoothed_targets([2, 0], 3, 0.0), [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])`,
      },
      {
        name: "Additional: full smoothing 1.0 yields uniform distribution 1/C",
        code: `import numpy as np
assert np.allclose(label_smoothed_targets([1, 2], 4, 1.0), 0.25)`,
      },
      {
        name: "Additional: rows always sum exactly to 1.0",
        code: `import numpy as np
mat = label_smoothed_targets([0, 3, 1], 5, 0.15)
assert np.allclose(mat.sum(axis=1), 1.0)`,
      },
      {
        name: "Additional: handles empty class_ids returning (0, n_classes)",
        code: `import numpy as np
mat = label_smoothed_targets([], 4, 0.1)
assert mat.shape == (0, 4)`,
      },
      {
        name: "Additional: does not mutate class_ids input",
        code: `ids = [1, 0]
_ = label_smoothed_targets(ids, 2, 0.2)
assert ids == [1, 0]`,
      },
    ],
    hints: ["off = smoothing / n_classes; on = 1.0 - smoothing + off.", "Initialize with np.full((n, n_classes), off, dtype=float)."],
  },
  {
    id: 48,
    title: "Perform One AdaGrad Update",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["optimization", "adagrad", "gradient-descent"],
    prerequisites: [5, 45],
    learningGoal: "Apply coordinate-wise adaptive learning rates from accumulated squared gradients.",
    prompt: "AdaGrad scales down learning rates for frequently updated parameters by accumulating historical squared gradients coordinate-wise.\n\nImplement `adagrad_step(weights, gradient, accumulated_squares, learning_rate, epsilon)` returning `(new_weights, new_accumulated_squares)`, where squared gradients are accumulated before dividing the step by `sqrt(new_accumulated_squares) + epsilon`. Do not mutate inputs.",
    constraints: ["weights, gradient, accumulated_squares have matching 1D shape.", "Return (new_weights, new_accumulated_squares) without mutating inputs."],
    signature: "adagrad_step(weights, gradient, accumulated_squares, learning_rate, epsilon)",
    example: "Input:  weights = [1.0, 2.0], gradient = [3.0, -4.0], acc = [0.0, 9.0], lr = 0.5, eps = 0.0\nOutput: (array([0.5, 2.4]), array([9.0, 25.0]))",
    runSnippet: "adagrad_step([1.0, -2.0], [0.5, -1.0], [0.0, 0.0], 0.1, 1e-8)",
    starterCode: `import numpy as np

def adagrad_step(weights, gradient, accumulated_squares, learning_rate, epsilon):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def adagrad_step(weights, gradient, accumulated_squares, learning_rate, epsilon):
    w = np.asarray(weights, dtype=float)
    g = np.asarray(gradient, dtype=float)
    acc = np.asarray(accumulated_squares, dtype=float)
    new_acc = acc + g ** 2
    new_w = w - learning_rate * g / (np.sqrt(new_acc) + epsilon)
    return new_w, new_acc
`,
    explanation: "Accumulate squared gradients new_acc = acc + g**2, then scale each parameter update by learning_rate / (sqrt(new_acc) + epsilon).",
    complexity: "Time O(d), Space O(d)",
    commonMistakes: ["Updating weights with old accumulated_squares before adding gradient**2.", "Mutating weights or accumulated_squares in-place."],
    tests: [
      {
        name: "Matches one-dimensional AdaGrad example update",
        code: `import numpy as np
nw, nacc = adagrad_step([1.0], [2.0], [0.0], 0.1, 1e-8)
assert np.allclose(nacc, [4.0])
assert np.allclose(nw, [1.0 - 0.1 * 2.0 / (2.0 + 1e-8)])`,
      },
      {
        name: "Does not mutate weights gradient or accumulated_squares",
        code: `import numpy as np
w = np.array([1.0, -1.0])
g = np.array([2.0, 3.0])
acc = np.array([0.5, 1.5])
_ = adagrad_step(w, g, acc, 0.05, 1e-8)
assert np.array_equal(w, [1.0, -1.0])
assert np.array_equal(g, [2.0, 3.0])
assert np.array_equal(acc, [0.5, 1.5])`,
      },
      {
        name: "Accumulates squared gradients per coordinate independently",
        code: `import numpy as np
nw, nacc = adagrad_step([0.0, 0.0], [3.0, 0.0], [16.0, 9.0], 1.0, 0.0 + 1e-12)
assert np.allclose(nacc, [25.0, 9.0])
assert np.allclose(nw, [-0.6, 0.0])`,
      },
      {
        name: "Adds epsilon outside sqrt rather than inside sqrt",
        code: `import numpy as np
# g=[1.0], acc=[0.0] -> new_acc=1.0 -> sqrt(1.0)+1.0=2.0 vs sqrt(1.0+1.0)=1.414
nw, nacc = adagrad_step([1.0], [1.0], [0.0], 1.0, 1.0)
assert np.allclose(nacc, [1.0]) and np.allclose(nw, [0.5])`,
      },
      {
        name: "Uses updated accumulated_squares in denominator",
        code: `import numpy as np
# old_acc=[0.0], g=[3.0], lr=1.0, eps=0 -> using new_acc=9 gives step -3/3=-1.0; old_acc would blow up
nw, nacc = adagrad_step([2.0], [3.0], [0.0], 1.0, 1e-12)
assert np.allclose(nacc, [9.0]) and np.allclose(nw, [1.0])`,
      },
      {
        name: "Leaves weights and accumulator unchanged for zero gradient",
        code: `import numpy as np
nw, nacc = adagrad_step([5.0, -2.0], [0.0, 0.0], [1.0, 4.0], 0.1, 1e-8)
assert np.allclose(nw, [5.0, -2.0]) and np.allclose(nacc, [1.0, 4.0])`,
      },
      {
        name: "Preserves 2D matrix shapes",
        code: `import numpy as np
w = np.zeros((2, 2))
g = np.ones((2, 2))
acc = np.zeros((2, 2))
nw, nacc = adagrad_step(w, g, acc, 0.2, 1e-8)
assert nw.shape == (2, 2) and nacc.shape == (2, 2)
assert np.allclose(nw, -0.2, atol=1e-7)`,
      },
      {
        name: "Applies smaller effective step to frequently updated coordinates",
        code: `import numpy as np
nw, _ = adagrad_step([0.0, 0.0], [1.0, 1.0], [100.0, 0.0], 0.1, 1e-8)
assert abs(nw[0]) < abs(nw[1])`,
      },
      {
        name: "Handles negative gradients by increasing weights",
        code: `import numpy as np
nw, nacc = adagrad_step([0.0], [-4.0], [0.0], 0.5, 1e-12)
assert np.allclose(nacc, [16.0]) and np.allclose(nw, [0.5])`,
      },
      {
        name: "Handles empty array shapes",
        code: `import numpy as np
e = np.array([])
nw, nacc = adagrad_step(e, e, e, 0.1, 1e-8)
assert nw.shape == (0,) and nacc.shape == (0,)`,
      },
      {
        name: "Additional: accumulates squared gradients across successive steps",
        code: `import numpy as np
w, acc = adagrad_step([1.0], [3.0], [7.0], 1.0, 1.0)
# acc = 7 + 9 = 16 -> sqrt = 4 -> den = 5 -> w = 1 - 3/5 = 0.4
assert np.allclose(acc, [16.0]) and np.allclose(w, [0.4])`,
      },
      {
        name: "Additional: handles zero gradients safely via epsilon",
        code: `import numpy as np
w, acc = adagrad_step([2.0], [0.0], [0.0], 0.5, 1e-8)
assert np.allclose(w, [2.0]) and np.allclose(acc, [0.0])`,
      },
      {
        name: "Additional: scales infrequent large coordinates gently compared to frequent ones",
        code: `import numpy as np
w, _ = adagrad_step([0.0, 0.0], [1.0, 1.0], [0.0, 99.0], 1.0, 0.0)
assert abs(w[0]) > abs(w[1])`,
      },
      {
        name: "Additional: leaves weights unchanged when learning rate is zero while updating accumulator",
        code: `import numpy as np
w, acc = adagrad_step([3.0], [2.0], [1.0], 0.0, 1e-8)
assert np.allclose(w, [3.0]) and np.allclose(acc, [5.0])`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `import numpy as np
w0 = np.array([1.0]); g0 = np.array([2.0]); a0 = np.array([3.0])
_, _ = adagrad_step(w0, g0, a0, 0.1, 1e-8)
assert np.array_equal(w0, [1.0]) and np.array_equal(a0, [3.0])`,
      },
    ],
    hints: ["new_acc = acc + g ** 2", "new_w = w - learning_rate * g / (np.sqrt(new_acc) + epsilon)"],
  },
  {
    id: 49,
    title: "Apply Batch Normalization at Inference Time",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["deep-learning", "normalization", "inference"],
    prerequisites: [13],
    learningGoal: "Distinguish inference-time normalization from batch-statistic fitting.",
    prompt: "At inference time, Batch Normalization standardizes features using frozen population `mean` and `variance` learned during training rather than mini-batch statistics, then applies learned affine parameters `scale` and `shift`.\n\nImplement `batch_norm_inference(X, mean, variance, scale, shift, epsilon)` computing `(X - mean) / sqrt(variance + epsilon) * scale + shift` across `(n, d)` matrix `X` without mutating inputs.",
    constraints: ["X has shape (n, d); mean, variance, scale, shift have shape (d,); epsilon > 0.", "Normalize using provided running mean and variance (NOT batch stats). Do not mutate inputs."],
    signature: "batch_norm_inference(X, mean, variance, scale, shift, epsilon)",
    example: "Input:  X = [[2.0, 5.0]], mean = [1.0, 2.0], var = [4.0, 9.0], scale = [2.0, 1.0], shift = [0.5, -1.0], eps = 0.0\nOutput: array([[1.5, 0.0]])",
    runSnippet: "batch_norm_inference([[2.0, 4.0]], [1.0, 2.0], [4.0, 9.0], [2.0, 1.0], [0.5, -1.0], 0.0)",
    starterCode: `import numpy as np

def batch_norm_inference(X, mean, variance, scale, shift, epsilon):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def batch_norm_inference(X, mean, variance, scale, shift, epsilon):
    X_arr = np.asarray(X, dtype=float)
    m = np.asarray(mean, dtype=float)
    v = np.asarray(variance, dtype=float)
    sc = np.asarray(scale, dtype=float)
    sh = np.asarray(shift, dtype=float)
    return (X_arr - m) / np.sqrt(v + epsilon) * sc + sh
`,
    explanation: "Standardize X using fixed inference mean and sqrt(variance + epsilon), then apply affine scale and shift featurewise.",
    complexity: "Time O(n * d), Space O(n * d)",
    commonMistakes: ["Recomputing mean/variance from X during inference instead of using passed running statistics.", "Adding epsilon outside sqrt instead of inside sqrt(variance + epsilon)."],
    tests: [
      {
        name: "Normalizes single feature using provided statistics",
        code: `import numpy as np
res = batch_norm_inference([[2.0]], [1.0], [0.0], [1.0], [0.0], 1.0)
assert res.shape == (1, 1) and np.allclose(res, [[1.0]])`,
      },
      {
        name: "Uses provided running statistics rather than batch statistics",
        code: `import numpy as np
# If batch stats were used, single row [[5, 10]] would normalize to [[0, 0]] + shift!
res = batch_norm_inference([[5.0, 10.0]], [1.0, 2.0], [4.0, 16.0], [2.0, 4.0], [1.0, -3.0], 0.0 + 1e-12)
# col0: (5-1)/2 * 2 + 1 = 5.0; col1: (10-2)/4 * 4 - 3 = 5.0
assert np.allclose(res, [[5.0, 5.0]])`,
      },
      {
        name: "Does not mutate any input array",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, 4.0]])
m = np.array([1.0, 2.0])
v = np.array([1.0, 1.0])
sc = np.array([2.0, 3.0])
sh = np.array([0.5, -0.5])
_ = batch_norm_inference(X, m, v, sc, sh, 1e-5)
assert np.array_equal(X, [[1.0, 2.0], [3.0, 4.0]])
assert np.array_equal(m, [1.0, 2.0]) and np.array_equal(v, [1.0, 1.0])
assert np.array_equal(sc, [2.0, 3.0]) and np.array_equal(sh, [0.5, -0.5])`,
      },
      {
        name: "Adds epsilon inside square root of variance",
        code: `import numpy as np
# variance=[0], epsilon=4.0 -> sqrt(0 + 4) = 2.0 -> (5 - 1)/2 * 1 + 0 = 2.0 (outside sqrt would give 4/4=1.0)
res = batch_norm_inference([[5.0]], [1.0], [0.0], [1.0], [0.0], 4.0)
assert np.allclose(res, [[2.0]])`,
      },
      {
        name: "Broadcasts feature vectors across multiple rows",
        code: `import numpy as np
X = np.array([[1.0, 0.0], [3.0, 4.0], [5.0, 8.0]])
res = batch_norm_inference(X, [3.0, 4.0], [4.0, 16.0], [1.0, 2.0], [10.0, -1.0], 1e-12)
assert res.shape == (3, 2)
assert np.allclose(res, [[9.0, -3.0], [10.0, -1.0], [11.0, 1.0]])`,
      },
      {
        name: "Handles zero rows in X preserving output shape",
        code: `import numpy as np
res = batch_norm_inference(np.empty((0, 3)), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1e-5)
assert res.shape == (0, 3)`,
      },
      {
        name: "Applies scale before shift",
        code: `import numpy as np
# (2 - 0) / 1 * 3 + 10 = 16, whereas (2 + 10) * 3 = 36
res = batch_norm_inference([[2.0]], [0.0], [1.0], [3.0], [10.0], 1e-12)
assert np.allclose(res, [[16.0]])`,
      },
      {
        name: "Handles zero scale returning constant shift per column",
        code: `import numpy as np
res = batch_norm_inference([[10.0, 20.0], [-5.0, 30.0]], [1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [7.0, -2.0], 1e-5)
assert np.allclose(res, [[7.0, -2.0], [7.0, -2.0]])`,
      },
      {
        name: "Handles negative inputs and shifts",
        code: `import numpy as np
res = batch_norm_inference([[-3.0]], [-1.0], [4.0], [-2.0], [-1.0], 1e-12)
# (-3 - (-1)) / 2 * (-2) - 1 = (-1)*(-2) - 1 = 1.0
assert np.allclose(res, [[1.0]])`,
      },
      {
        name: "Normalizes 500 by 8 batch cleanly",
        code: `import numpy as np
rng = np.random.default_rng(49)
X = rng.normal(size=(500, 8))
m = rng.normal(size=8)
v = rng.uniform(0.1, 2.0, size=8)
sc = rng.normal(size=8)
sh = rng.normal(size=8)
res = batch_norm_inference(X, m, v, sc, sh, 1e-5)
assert res.shape == (500, 8) and np.isfinite(res).all()`,
      },
      {
        name: "Additional: single-row inference uses supplied running stats not batch variance",
        code: `import numpy as np
out = batch_norm_inference([[5.0, 10.0]], [1.0, 2.0], [4.0, 9.0], [2.0, -3.0], [1.0, 0.0], 0.0)
assert np.allclose(out, [[5.0, -8.0]])`,
      },
      {
        name: "Additional: handles zero variance stably when epsilon > 0",
        code: `import numpy as np
out = batch_norm_inference([[2.0]], [2.0], [0.0], [3.0], [7.0], 1e-5)
assert np.allclose(out, [[7.0]])`,
      },
      {
        name: "Additional: preserves shape for multi-sample multi-channel input",
        code: `import numpy as np
out = batch_norm_inference(np.zeros((4, 3)), [0, 1, 2], [1, 1, 1], [1, 1, 1], [0, 0, 0], 0.0)
assert out.shape == (4, 3) and np.allclose(out[:, 2], -2.0)`,
      },
      {
        name: "Additional: invariant across different batch sizes containing identical row",
        code: `import numpy as np
a = batch_norm_inference([[1.0, 2.0]], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0], 0.0)
b = batch_norm_inference([[1.0, 2.0], [99.0, -50.0]], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0], 0.0)
assert np.allclose(a[0], b[0])`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0, 2.0]])
_ = batch_norm_inference(X, [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0], 1e-5)
assert np.array_equal(X, [[1.0, 2.0]])`,
      },
    ],
    hints: ["Broadcast (X_arr - m) / np.sqrt(v + epsilon) * sc + sh."],
  },
  {
    id: 57,
    title: "Perform One Logistic-Regression Gradient Update",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "35 min",
    language: "python",
    status: 'study',
    tags: ["machine-learning", "logistic-regression", "regularization"],
    prerequisites: [5, 36],
    learningGoal: "Derive and implement the batch gradient for binary cross-entropy.",
    prompt: "L2-regularized logistic regression trains linear binary classifiers while shrinking large weights toward zero—leaving the intercept `bias` unpenalized so base probability predictions stay unbiased.\n\nWrite `logistic_gradient_step(X, y, weights, bias, learning_rate, l2)` evaluating probabilities stably, weight gradient `X.T @ (p - y) / n + l2 * weights`, and bias gradient `mean(p - y)`, returning `(new_weights, new_bias)` without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 1; y in {0, 1}; l2 >= 0.", "Apply L2 penalty ONLY to weights (do not regularize bias).", "Use numerically stable sigmoid and return (new_weights, new_bias) without mutating inputs."],
    signature: "logistic_gradient_step(X, y, weights, bias, learning_rate, l2)",
    example: "Input:  X = [[0.0]], y = [1.0], weights = [0.0], bias = 0.0, lr = 1.0, l2 = 0.0\nOutput: (array([0.0]), 0.5)",
    runSnippet: "logistic_gradient_step([[1.0, 0.0], [0.0, 1.0]], [1, 0], [0.0, 0.0], 0.0, 0.5, 0.1)",
    starterCode: `import numpy as np

def logistic_gradient_step(X, y, weights, bias, learning_rate, l2):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def _stable_sigmoid(z):
    arr = np.asarray(z, dtype=float)
    pos = arr >= 0
    out = np.empty_like(arr, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_z = np.exp(arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out

def logistic_gradient_step(X, y, weights, bias, learning_rate, l2):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    z = X_arr @ w_arr + bias
    p = _stable_sigmoid(z)
    err = p - y_arr
    n = X_arr.shape[0]
    dw = (X_arr.T @ err) / n + l2 * w_arr
    db = float(np.mean(err))
    return w_arr - learning_rate * dw, float(bias - learning_rate * db)
`,
    explanation: "Compute stable sigmoid probabilities p, error = p - y, weight gradient (X.T @ error) / n + l2 * weights, and unregularized bias gradient mean(error).",
    complexity: "Time O(n * d), Space O(n + d)",
    commonMistakes: ["Regularizing bias alongside weights.", "Using unguarded 1 / (1 + exp(-z)) which overflows on large negative logits."],
    tests: [
      {
        name: "Matches zero-weight single-sample example update",
        code: `import numpy as np
nw, nb = logistic_gradient_step([[0.0]], [1.0], [0.0], 0.0, 0.2, 0.5)
assert np.allclose(nw, [0.0]) and abs(nb - 0.1) < 1e-9`,
      },
      {
        name: "Applies L2 penalty to weights only and not to bias",
        code: `import numpy as np
# The feature gradient includes L2 regularization; the bias gradient does not.
nw, nb = logistic_gradient_step([[0.0]], [1.0], [2.0], 0.0, 1.0, 0.5)
assert np.allclose(nw, [1.0]) and abs(nb - 0.5) < 1e-9
# At zero feature values, choosing the target equal to the current prediction leaves bias unchanged.
p_target = 1.0 / (1.0 + np.exp(-1.0))
nw2, nb2 = logistic_gradient_step([[0.0]], [p_target], [1.0], 1.0, 0.5, 10.0)
assert abs(nb2 - 1.0) < 1e-9`,
      },
      {
        name: "Does not mutate X y or weights",
        code: `import numpy as np
X = np.array([[1.0, -1.0], [2.0, 0.5]])
y = np.array([1.0, 0.0])
w = np.array([0.5, -0.5])
_ = logistic_gradient_step(X, y, w, 0.1, 0.1, 0.01)
assert np.array_equal(X, [[1.0, -1.0], [2.0, 0.5]])
assert np.array_equal(y, [1.0, 0.0]) and np.array_equal(w, [0.5, -0.5])`,
      },
      {
        name: "Computes exact batch gradient with nonzero L2 across multiple features",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [-1.0, 0.5]])
y = np.array([1.0, 0.0])
w = np.array([0.5, -0.25])
b = 0.25
lr = 0.1
l2 = 0.2
z = X @ w + b
p = 1.0 / (1.0 + np.exp(-z))
dw = (X.T @ (p - y)) / 2.0 + l2 * w
db = float(np.mean(p - y))
nw, nb = logistic_gradient_step(X, y, w, b, lr, l2)
assert np.allclose(nw, w - lr * dw) and abs(nb - (b - lr * db)) < 1e-9`,
      },
      {
        name: "Remains numerically stable for large-magnitude logits",
        code: `import numpy as np
X = np.array([[1000.0], [-1000.0]])
y = np.array([1.0, 0.0])
nw, nb = logistic_gradient_step(X, y, [1.0], 0.0, 0.1, 0.0)
assert np.isfinite(nw).all() and np.isfinite(nb)
assert np.allclose(nw, [1.0]) and abs(nb) < 1e-12`,
      },
      {
        name: "Handles zero L2 regularization",
        code: `import numpy as np
nw, nb = logistic_gradient_step([[2.0]], [0.0], [0.0], 0.0, 0.2, 0.0)
# p=0.5, err=0.5 -> dw=1.0, db=0.5 -> nw=[-0.2], nb=-0.1
assert np.allclose(nw, [-0.2]) and abs(nb - (-0.1)) < 1e-9`,
      },
      {
        name: "Decreases regularized binary cross-entropy loss on small step",
        code: `import numpy as np
X = np.array([[1.0, 0.5], [-1.0, 1.5], [0.5, -1.0], [-0.5, -0.5]])
y = np.array([1.0, 0.0, 1.0, 0.0])
w = np.array([0.0, 0.0])
b = 0.0
l2 = 0.1
def obj(ww, bb):
    z = X @ ww + bb
    bce = np.mean(np.logaddexp(0.0, z) - y * z)
    return float(bce + 0.5 * l2 * np.sum(ww ** 2))
nw, nb = logistic_gradient_step(X, y, w, b, 0.1, l2)
assert obj(nw, nb) < obj(w, b)`,
      },
      {
        name: "Handles features exceeding sample count",
        code: `import numpy as np
X = np.array([[1.0, 0.0, -1.0, 2.0]])
y = np.array([1.0])
nw, nb = logistic_gradient_step(X, y, [0.0, 0.0, 0.0, 0.0], 0.0, 0.2, 0.0)
assert nw.shape == (4,) and np.allclose(nw, [0.1, 0.0, -0.1, 0.2])`,
      },
      {
        name: "Returns 1D weights and scalar bias",
        code: `import numpy as np
nw, nb = logistic_gradient_step([[1.0, 2.0]], [0.0], [0.0, 0.0], 0.0, 0.1, 0.0)
assert nw.shape == (2,) and np.ndim(nb) == 0`,
      },
      {
        name: "Handles integer input arrays",
        code: `import numpy as np
nw, nb = logistic_gradient_step(np.array([[0], [0]]), np.array([1, 1]), np.array([0]), 0, 0.2, 0.0)
assert np.allclose(nw, [0.0]) and abs(nb - 0.1) < 1e-9`,
      },
      {
        name: "Additional: handles extreme negative and positive logits without overflow",
        code: `import numpy as np
w, b = logistic_gradient_step([[1.0], [-1.0]], [0, 1], [1000.0], 0.0, 0.1, l2=0.0)
assert np.isfinite(w).all() and np.isfinite(b) and np.allclose(w, [999.9])`,
      },
      {
        name: "Additional: applies L2 penalty to weights only and never to bias",
        code: `import numpy as np
w, b = logistic_gradient_step([[0.0]], [0], [2.0], 0.0, 0.25, l2=4.0)
# z=0->p=0.5, err=0.5 -> dw=0 + 4*2=8 -> w=0; db=0.5 -> b=-0.125
assert np.allclose(w, [0.0]) and abs(b - (-0.125)) < 1e-12`,
      },
      {
        name: "Additional: works cleanly with zero L2 penalty",
        code: `import numpy as np
w, b = logistic_gradient_step([[2.0]], [1], [0.0], 0.0, 0.5, l2=0.0)
assert np.allclose(w, [0.5]) and abs(b - 0.25) < 1e-12`,
      },
      {
        name: "Additional: returns float64 ndarray and Python float",
        code: `import numpy as np
w, b = logistic_gradient_step([[1.0]], [1], [0.0], 0.0, 0.1, 0.0)
assert w.dtype == np.float64 and isinstance(b, float)`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); y = np.array([1]); w0 = np.array([0.5])
_, _ = logistic_gradient_step(X, y, w0, 0.0, 0.1, 0.5)
assert np.array_equal(w0, [0.5])`,
      },
    ],
    hints: ["dw = (X_arr.T @ err) / n + l2 * w_arr; db = float(np.mean(err)).", "Split positive and negative z inside sigmoid so exp never receives positive exponents."],
  },
  {
    id: 58,
    title: "Recompute K-Means Centroids",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: 'study',
    tags: ["clustering", "kmeans", "numpy"],
    prerequisites: [39],
    learningGoal: "Implement the update step after cluster assignments are known.",
    prompt: "The update step of K-Means moves each cluster centroid to the coordinate-wise mean of its assigned observations, while guarding against clusters that temporarily receive zero assigned points.\n\nImplement `update_centroids(X, assignments, centroids)` replacing each nonempty cluster row with the mean of its assigned points and keeping the prior centroid row whenever a cluster is empty. Do not mutate inputs.",
    constraints: ["X has shape (n, d); assignments has cluster IDs in [0, k); centroids has shape (k, d).", "If a cluster receives zero assigned points, preserve its previous centroid row.", "Return float array of shape (k, d). Do not mutate inputs."],
    signature: "update_centroids(X, assignments, centroids)",
    example: "Input:  X = [[0.0, 0.0], [2.0, 4.0]], assignments = [0, 0], centroids = [[9.0, 9.0], [5.0, 5.0]]\nOutput: array([[1.0, 2.0], [5.0, 5.0]])",
    runSnippet: "update_centroids([[0.0, 0.0], [2.0, 2.0]], [0, 0], [[9.0, 9.0], [5.0, 5.0]])",
    starterCode: `import numpy as np

def update_centroids(X, assignments, centroids):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def update_centroids(X, assignments, centroids):
    X_arr = np.asarray(X, dtype=float)
    a_arr = np.asarray(assignments, dtype=int)
    c_arr = np.asarray(centroids, dtype=float).copy()
    for cluster_id in range(c_arr.shape[0]):
        mask = a_arr == cluster_id
        if np.any(mask):
            c_arr[cluster_id] = np.mean(X_arr[mask], axis=0)
    return c_arr
`,
    explanation: "Copy prior centroids and for each cluster index 0..k-1 with at least one assigned row, overwrite it with the mean of X[assignments == cluster_id].",
    complexity: "Time O(n * d + k * d), Space O(k * d)",
    commonMistakes: ["Zeroing out or setting NaN on empty clusters instead of preserving their previous centroids.", "Mutating the input centroids array in place."],
    tests: [
      {
        name: "Recomputes means for nonempty clusters",
        code: `import numpy as np
res = update_centroids([[0.0], [2.0], [8.0]], [0, 0, 1], [[9.0], [9.0]])
assert res.shape == (2, 1) and np.allclose(res, [[1.0], [8.0]])`,
      },
      {
        name: "Keeps prior centroid for empty clusters",
        code: `import numpy as np
res = update_centroids([[1.0, 2.0], [3.0, 4.0]], [0, 0], [[9.0, 9.0], [7.0, -3.0]])
assert np.isfinite(res).all()
assert np.allclose(res, [[2.0, 3.0], [7.0, -3.0]])`,
      },
      {
        name: "Does not mutate X assignments or centroids",
        code: `import numpy as np
X = np.array([[0.0], [2.0]])
a = np.array([0, 0])
C = np.array([[5.0], [8.0]])
out = update_centroids(X, a, C)
out[1, 0] = -999.0
assert np.array_equal(X, [[0.0], [2.0]])
assert np.array_equal(a, [0, 0])
assert np.array_equal(C, [[5.0], [8.0]])`,
      },
      {
        name: "Handles zero rows in X by returning copy of prior centroids",
        code: `import numpy as np
C = np.array([[1.0, 2.0], [3.0, 4.0]])
out = update_centroids(np.empty((0, 2)), [], C)
assert np.allclose(out, C)
out[0, 0] = 999.0
assert C[0, 0] == 1.0`,
      },
      {
        name: "Handles interleaved non-contiguous cluster assignments",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [10.0, 20.0], [4.0, 6.0], [30.0, 40.0]])
res = update_centroids(X, [0, 1, 0, 1], [[99.0, 99.0], [99.0, 99.0]])
assert np.allclose(res, [[2.0, 3.0], [20.0, 30.0]])`,
      },
      {
        name: "Handles multiple empty clusters simultaneously",
        code: `import numpy as np
X = np.array([[4.0, 8.0]])
C = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
res = update_centroids(X, [2], C)
assert np.allclose(res, [[1.0, 1.0], [2.0, 2.0], [4.0, 8.0], [4.0, 4.0]])`,
      },
      {
        name: "Handles single cluster containing all observations",
        code: `import numpy as np
res = update_centroids([[-2.0, 4.0], [2.0, 6.0]], [0, 0], [[10.0, 10.0]])
assert res.shape == (1, 2) and np.allclose(res, [[0.0, 5.0]])`,
      },
      {
        name: "Returns floating-point centroids for integer inputs",
        code: `import numpy as np
res = update_centroids(np.array([[0], [1]]), np.array([0, 0]), np.array([[5]]))
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [[0.5]])`,
      },
      {
        name: "Handles high-dimensional negative feature averages",
        code: `import numpy as np
X = np.array([[-1.0, -2.0, -3.0], [-3.0, -4.0, -5.0]])
res = update_centroids(X, [1, 1], [[0.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
assert np.allclose(res[0], [0.0, 0.0, 0.0]) and np.allclose(res[1], [-2.0, -3.0, -4.0])`,
      },
      {
        name: "Updates 1000 points across 8 clusters cleanly",
        code: `import numpy as np
rng = np.random.default_rng(58)
X = rng.normal(size=(1000, 5))
a = np.arange(1000) % 8
C = np.zeros((8, 5))
res = update_centroids(X, a, C)
assert res.shape == (8, 5) and np.allclose(res[3], X[a == 3].mean(axis=0))`,
      },
      {
        name: "Additional: preserves empty cluster centroid unchanged",
        code: `import numpy as np
out = update_centroids([[0.0, 0.0], [2.0, 2.0]], [0, 0], [[5.0, 5.0], [99.0, -4.0]])
assert np.allclose(out, [[1.0, 1.0], [99.0, -4.0]])`,
      },
      {
        name: "Additional: handles single cluster collapsing all points to overall mean",
        code: `import numpy as np
out = update_centroids([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [0, 0, 0], [[0.0, 0.0]])
assert np.allclose(out, [[3.0, 4.0]])`,
      },
      {
        name: "Additional: handles higher feature dimension d=4",
        code: `import numpy as np
out = update_centroids([[1, 2, 3, 4], [3, 4, 5, 6]], [1, 1], np.zeros((2, 4)))
assert out.shape == (2, 4) and np.allclose(out[1], [2, 3, 4, 5])`,
      },
      {
        name: "Additional: handles zero points cleanly by returning copy of centroids",
        code: `import numpy as np
C = np.array([[1.0, 2.0], [3.0, 4.0]])
out = update_centroids(np.empty((0, 2)), np.empty(0, dtype=int), C)
assert np.allclose(out, C) and out is not C`,
      },
      {
        name: "Additional: does not mutate inputs",
        code: `import numpy as np
X = np.array([[2.0, 4.0]]); a = np.array([0]); C = np.array([[0.0, 0.0]])
_ = update_centroids(X, a, C)
assert np.array_equal(C, [[0.0, 0.0]])`,
      },
    ],
    hints: ["Copy centroids first: c_arr = np.asarray(centroids, dtype=float).copy().", "Only update c_arr[cid] when np.any(assignments == cid)."],
  },
  {
    id: 78,
    title: "Decision Tree Split by Gini Reduction",
    topic: "Machine learning",
    difficulty: "Hard",
    time: "35 min",
    language: "python",
    status: 'study',
    tags: ["decision-trees", "gini", "machine-learning"],
    prerequisites: [4, 61],
    learningGoal: "Select an optimal CART split threshold using weighted Gini impurity reduction.",
    prompt: "CART decision trees select split thresholds on continuous features that produce the greatest drop in weighted Gini impurity (`Gini(parent) - weighted_avg(Gini(left), Gini(right))`).\n\nImplement `best_gini_split(values, labels)` evaluating midpoints between adjacent distinct sorted feature values (`value <= threshold` goes left), returning `(threshold, gini_gain)` and breaking ties (within `1e-12`) toward the smallest threshold.",
    constraints: ["values and labels have equal length >= 2; values contains at least 2 distinct numbers.", "Candidate thresholds are midpoints between sorted distinct values; break ties by smallest threshold.", "Return (threshold, gini_gain) floats. Do not mutate inputs."],
    signature: "best_gini_split(values, labels)",
    example: "Input:  values = [1.0, 2.0, 3.0, 4.0], labels = [0, 0, 1, 1]\nOutput: (2.5, 0.5)",
    runSnippet: "best_gini_split([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1])",
    starterCode: `def best_gini_split(values, labels):
    raise NotImplementedError
`,
    referenceSolution: `def best_gini_split(values, labels):
    def gini(seq):
        n = len(seq)
        if n == 0:
            return 0.0
        counts = {}
        for x in seq:
            counts[x] = counts.get(x, 0) + 1
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    n = len(values)
    parent_g = gini(labels)
    distinct = sorted(set(values))
    candidates = [(distinct[i] + distinct[i + 1]) / 2.0 for i in range(len(distinct) - 1)]
    best_t = candidates[0]
    best_gain = -1.0
    for t in candidates:
        left = [lbl for v, lbl in zip(values, labels) if v <= t]
        right = [lbl for v, lbl in zip(values, labels) if v > t]
        gain = parent_g - (len(left) / n) * gini(left) - (len(right) / n) * gini(right)
        if gain > best_gain + 1e-12 or (abs(gain - best_gain) <= 1e-12 and t < best_t):
            best_gain = gain
            best_t = t
    return float(best_t), float(best_gain)
`,
    explanation: "Evaluate midpoints between consecutive sorted distinct values, computing weighted Gini impurity reduction parent_gini - (nL/n)*gini(L) - (nR/n)*gini(R).",
    complexity: "Time O(n^2) or O(n log n) with prefix counts, Space O(n)",
    commonMistakes: ["Testing raw feature values instead of midpoints between consecutive distinct sorted values.", "Using strict inequality (<) instead of <= when splitting left/right."],
    tests: [
      {
        name: "Finds pure midpoint split with maximum Gini reduction",
        code: `t, g = best_gini_split([0, 1, 2, 3], ["a", "a", "b", "b"])
assert abs(t - 1.5) < 1e-9 and abs(g - 0.5) < 1e-9`,
      },
      {
        name: "Breaks equal Gini gain ties toward smallest threshold",
        code: `t, g = best_gini_split([0, 1, 2], ["a", "b", "a"])
assert abs(t - 0.5) < 1e-9 and g > 0.0`,
      },
      {
        name: "Returns zero gain for pure label sets",
        code: `t, g = best_gini_split([10, 20, 30], ["x", "x", "x"])
assert abs(t - 15.0) < 1e-9 and abs(g) < 1e-12`,
      },
      {
        name: "Computes exact Gini reduction rather than entropy reduction",
        code: `# [0, 1, 2] with ["a", "b", "b"]: parent Gini = 1 - (1/9 + 4/9) = 4/9 -> pure split gain = 4/9
t, g = best_gini_split([0, 1, 2], ["a", "b", "b"])
assert abs(t - 0.5) < 1e-9 and abs(g - (4.0 / 9.0)) < 1e-9`,
      },
      {
        name: "Handles duplicate feature values with mixed labels",
        code: `t, g = best_gini_split([1.0, 1.0, 3.0], ["a", "b", "b"])
# Only candidate midpoint is 2.0: parent Gini = 4/9, left Gini = 0.5 -> gain = 4/9 - (2/3)*0.5 = 1/9
assert abs(t - 2.0) < 1e-9 and abs(g - (1.0 / 9.0)) < 1e-9`,
      },
      {
        name: "Handles unsorted feature values",
        code: `t, g = best_gini_split([30, 10, 40, 20], ["b", "a", "b", "a"])
assert abs(t - 25.0) < 1e-9 and abs(g - 0.5) < 1e-9`,
      },
      {
        name: "Supports multiclass labels accurately",
        code: `# [0, 1, 2] with ["r", "g", "b"]: parent Gini = 2/3, split at 0.5 -> left=0, right=2/3*0.5 -> gain = 1/3
t, g = best_gini_split([0, 1, 2], ["r", "g", "b"])
assert abs(t - 0.5) < 1e-9 and abs(g - (1.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Handles negative and fractional values",
        code: `t, g = best_gini_split([-4.0, -1.0, 2.0, 5.0], ["n", "n", "p", "p"])
assert abs(t - 0.5) < 1e-9 and abs(g - 0.5) < 1e-9`,
      },
      {
        name: "Breaks four-point symmetric tie toward smallest threshold",
        code: `t, _ = best_gini_split([0, 1, 2, 3], ["a", "b", "b", "a"])
assert abs(t - 0.5) < 1e-9`,
      },
      {
        name: "Does not mutate input values or labels",
        code: `vals = [3, 1, 2]
lbls = ["b", "a", "b"]
_ = best_gini_split(vals, lbls)
assert vals == [3, 1, 2] and lbls == ["b", "a", "b"]`,
      },
      {
        name: "Handles minimal two-sample split",
        code: `t, g = best_gini_split([5.0, 9.0], ["a", "b"])
assert abs(t - 7.0) < 1e-9 and abs(g - 0.5) < 1e-9`,
      },
      {
        name: "Additional: never splits inside identical feature values",
        code: `t, gain = best_gini_split([2.0, 2.0, 6.0], ["x", "y", "y"])
assert abs(t - 4.0) < 1e-12`,
      },
      {
        name: "Additional: pure binary split gives full Gini reduction 0.5",
        code: `t, gain = best_gini_split([10.0, 1.0, 10.0, 1.0], [1, 0, 1, 0])
assert abs(t - 5.5) < 1e-12 and abs(gain - 0.5) < 1e-12`,
      },
      {
        name: "Additional: pure label vector returns 0.0 gain and smallest threshold",
        code: `t, gain = best_gini_split([1.0, 3.0, 5.0], ["a", "a", "a"])
assert abs(t - 2.0) < 1e-12 and abs(gain) < 1e-12`,
      },
      {
        name: "Additional: handles negative feature coordinates properly",
        code: `t, gain = best_gini_split([-10.0, -4.0, 2.0], [0, 1, 1])
assert abs(t - (-7.0)) < 1e-12 and gain > 0.0`,
      },
      {
        name: "Additional: does not mutate input lists",
        code: `v = [3.0, 1.0]; y = [0, 1]
_ = best_gini_split(v, y)
assert v == [3.0, 1.0] and y == [0, 1]`,
      },
    ],
    hints: ["Sort unique values first and generate midpoints (distinct[i] + distinct[i+1]) / 2.0.", "Break gain ties strictly in favor of smaller threshold t."],
  },
  {
    id: 79,
    title: "Leave-One-Out 1-NN Classification Accuracy",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["knn", "cross-validation", "machine-learning"],
    prerequisites: [17, 27],
    learningGoal: "Prevent self-neighbor leakage when implementing leave-one-out cross-validation for 1-NN.",
    prompt: "Leave-One-Out Cross-Validation (LOOCV) tests how well a dataset generalizes locally by classifying every sample using its single nearest neighbor among all remaining rows `j != i`.\n\nImplement `knn_loocv_accuracy(X, y)` for `(n, d)` `X` (`n >= 2`) using Euclidean distance (breaking distance ties by smaller row index `j`) and returning overall accuracy in `[0.0, 1.0]` without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 2; y has length n.", "Exclude each row from its own neighbor search and break distance ties by smaller other row index.", "Return Python float accuracy in [0.0, 1.0]. Do not mutate inputs."],
    signature: "knn_loocv_accuracy(X, y)",
    example: "Input:  X = [[0.0], [0.2], [5.0], [5.3]], y = ['A', 'A', 'B', 'B']\nOutput: 1.0",
    runSnippet: "knn_loocv_accuracy([[0.0], [0.1], [5.0], [5.1]], [0, 0, 1, 1])",
    starterCode: `import numpy as np

def knn_loocv_accuracy(X, y):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def knn_loocv_accuracy(X, y):
    X_arr = np.asarray(X, dtype=float)
    n = X_arr.shape[0]
    diff = X_arr[:, None, :] - X_arr[None, :, :]
    dists = np.sum(diff ** 2, axis=2)
    np.fill_diagonal(dists, float("inf"))
    nn = np.argmin(dists, axis=1)
    correct = sum(1 for i in range(n) if y[int(nn[i])] == y[i])
    return float(correct / n)
`,
    explanation: "Compute the n x n squared distance matrix, fill the diagonal with +inf so self-distances are never chosen, take argmin along rows, and measure accuracy against y.",
    complexity: "Time O(n^2 * d), Space O(n^2)",
    commonMistakes: ["Forgetting to mask the self-distance diagonal (which yields 100% accuracy trivially)."],
    tests: [
      {
        name: "Excludes self when finding nearest neighbor",
        code: `# Alternating labels at 0, 1, 2, 3 -> each point's nearest neighbor has the opposite label!
assert knn_loocv_accuracy([[0.0], [1.0], [2.0], [3.0]], ["a", "b", "a", "b"]) == 0.0`,
      },
      {
        name: "Achieves perfect accuracy on well-separated clusters",
        code: `assert knn_loocv_accuracy([[0.0], [1.0], [10.0], [11.0]], ["a", "a", "b", "b"]) == 1.0`,
      },
      {
        name: "Does not mutate X or y",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
y = ["a", "a", "b"]
_ = knn_loocv_accuracy(X, y)
assert np.array_equal(X, [[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]]) and y == ["a", "a", "b"]`,
      },
      {
        name: "Breaks equal-distance ties by lowest non-self row index",
        code: `# Points at 0("x"), 2("y"), 4("x"):
# i=0 -> nn=1("y") wrong; i=1 -> ties 0("x") and 2("x"), picks 0("x") wrong; i=2 -> nn=1("y") wrong -> 0.0
assert knn_loocv_accuracy([[0.0], [2.0], [4.0]], ["x", "y", "x"]) == 0.0
# Now make i=0("x"), i=1("y"), i=2("y"): i=1 ties 0("x") and 2("y"), lowest index 0("x") loses -> acc=1/3 (row 2 matches row 1)
assert abs(knn_loocv_accuracy([[0.0], [2.0], [4.0]], ["x", "y", "y"]) - (1.0 / 3.0)) < 1e-9`,
      },
      {
        name: "Handles duplicate identical feature rows cleanly",
        code: `# Two identical points at [1, 1] with opposite labels predict each other -> 0.0
assert knn_loocv_accuracy([[1.0, 1.0], [1.0, 1.0]], ["a", "b"]) == 0.0
assert knn_loocv_accuracy([[1.0, 1.0], [1.0, 1.0]], ["a", "a"]) == 1.0`,
      },
      {
        name: "Handles multi-dimensional Euclidean distances",
        code: `X = [[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0]]
y = [0, 0, 1, 1]
assert knn_loocv_accuracy(X, y) == 1.0`,
      },
      {
        name: "Handles all identical labels returning one",
        code: `assert knn_loocv_accuracy([[1.0], [2.0], [3.0]], ["c", "c", "c"]) == 1.0`,
      },
      {
        name: "Handles negative coordinates",
        code: `assert knn_loocv_accuracy([[-10.0], [-9.0], [9.0], [10.0]], ["neg", "neg", "pos", "pos"]) == 1.0`,
      },
      {
        name: "Returns Python float",
        code: `res = knn_loocv_accuracy([[0.0], [1.0]], ["a", "a"])
assert isinstance(res, float) and res == 1.0`,
      },
      {
        name: "Evaluates 200 observations accurately",
        code: `import numpy as np
X = np.vstack([np.zeros((100, 2)), np.full((100, 2), 10.0)])
y = [0] * 100 + [1] * 100
assert knn_loocv_accuracy(X, y) == 1.0`,
      },
      {
        name: "Additional: alternating clusters return zero LOOCV accuracy",
        code: `assert knn_loocv_accuracy([[0.0], [1.0], [10.0], [11.0]], [0, 1, 0, 1]) == 0.0`,
      },
      {
        name: "Additional: excludes self and breaks distance ties toward smaller other row index",
        code: `assert knn_loocv_accuracy([[0.0], [0.0], [0.0]], ["b", "a", "b"]) == 1.0 / 3.0`,
      },
      {
        name: "Additional: handles 2-sample agreement and disagreement",
        code: `assert knn_loocv_accuracy([[0.0], [1.0]], [5, 5]) == 1.0
assert knn_loocv_accuracy([[0.0], [1.0]], [5, 6]) == 0.0`,
      },
      {
        name: "Additional: supports multi-dimensional feature points",
        code: `X = [[0, 0], [0.1, 0], [5, 5], [5.1, 5]]
assert knn_loocv_accuracy(X, ["a", "a", "b", "b"]) == 1.0`,
      },
      {
        name: "Additional: does not mutate input arrays",
        code: `import numpy as np
X = np.array([[0.0], [1.0]]); y = [0, 1]
_ = knn_loocv_accuracy(X, y)
assert np.array_equal(X, [[0.0], [1.0]]) and y == [0, 1]`,
      },
    ],
    hints: ["Set np.fill_diagonal(dists, float(\"inf\")) before np.argmin(dists, axis=1)."],
  },
  {
    id: 80,
    title: "Soft-Thresholding Operator for L1 Penalty",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: 'study',
    tags: ["optimization", "regularization", "l1"],
    prerequisites: [],
    learningGoal: "Implement the proximal shrinkage operator used in Lasso / sparse optimization.",
    prompt: "Soft-thresholding is the proximal operator behind L1-regularized optimization (such as Lasso and sparse coding), shrinking small coefficients cleanly to zero while translating larger magnitudes toward zero by `threshold`.\n\nImplement `soft_threshold(values, threshold)` (`threshold >= 0`) applying `sign(x) * max(|x| - threshold, 0.0)` elementwise while preserving shape as a float array without mutating `values`.",
    constraints: ["values is finite 1D numeric; threshold >= 0.", "Shrink magnitudes toward zero by threshold, clamping values inside [-threshold, threshold] to 0.0.", "Return float NumPy array. Do not mutate values."],
    signature: "soft_threshold(values, threshold)",
    example: "Input:  values = [-3.0, -0.5, 0.0, 2.5], threshold = 1.0\nOutput: array([-2.0, 0.0, 0.0, 1.5])",
    runSnippet: "soft_threshold([-3.0, -0.5, 0.0, 2.5], 1.0)",
    starterCode: `import numpy as np

def soft_threshold(values, threshold):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def soft_threshold(values, threshold):
    arr = np.asarray(values, dtype=float)
    return np.sign(arr) * np.maximum(np.abs(arr) - threshold, 0.0)
`,
    explanation: "Apply the proximal operator of the L1 norm: sign(x) * max(|x| - threshold, 0.0).",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Flipping signs when |x| < threshold by subtracting threshold directly without max(..., 0.0)."],
    tests: [
      {
        name: "Shrinks magnitudes toward zero and zeros small entries",
        code: `import numpy as np
res = soft_threshold([-3.0, -1.0, 0.0, 1.0, 4.0], 2.0)
assert np.allclose(res, [-1.0, 0.0, 0.0, 0.0, 2.0])`,
      },
      {
        name: "Leaves values unchanged when threshold is zero",
        code: `import numpy as np
assert np.allclose(soft_threshold([-2.5, 0.0, 3.5], 0.0), [-2.5, 0.0, 3.5])`,
      },
      {
        name: "Does not mutate input array",
        code: `import numpy as np
v = np.array([-3.0, 2.0, 5.0])
_ = soft_threshold(v, 1.5)
assert np.array_equal(v, [-3.0, 2.0, 5.0])`,
      },
      {
        name: "Zeros entries whose magnitude equals threshold",
        code: `import numpy as np
assert np.allclose(soft_threshold([-2.0, 2.0], 2.0), [0.0, 0.0])`,
      },
      {
        name: "Preserves multidimensional shapes and empty arrays",
        code: `import numpy as np
res = soft_threshold(np.array([[-3.0, 1.0], [4.0, -2.0]]), 1.5)
assert res.shape == (2, 2) and np.allclose(res, [[-1.5, 0.0], [2.5, -0.5]])
assert soft_threshold(np.empty((0, 3)), 1.0).shape == (0, 3)`,
      },
      {
        name: "Returns floating-point output for integer inputs",
        code: `import numpy as np
res = soft_threshold(np.array([-5, 5], dtype=np.int64), 2)
assert np.issubdtype(res.dtype, np.floating) and np.allclose(res, [-3.0, 3.0])`,
      },
      {
        name: "Zeros all entries when threshold exceeds maximum magnitude",
        code: `import numpy as np
assert np.allclose(soft_threshold([-4.0, 2.0, 4.9], 5.0), [0.0, 0.0, 0.0])`,
      },
      {
        name: "Satisfies odd symmetry S(-x) == -S(x)",
        code: `import numpy as np
x = np.array([0.5, 2.0, 3.7, 10.0])
assert np.allclose(soft_threshold(-x, 1.5), -soft_threshold(x, 1.5))`,
      },
      {
        name: "Handles zero-dimensional scalar array",
        code: `import numpy as np
res = soft_threshold(np.array(-4.0), 1.0)
assert res.shape == () and np.allclose(res, -3.0)`,
      },
      {
        name: "Applies cleanly to 1000 elements",
        code: `import numpy as np
x = np.linspace(-5.0, 5.0, 1000)
res = soft_threshold(x, 2.0)
assert res.shape == (1000,) and np.all((res == 0.0)[np.abs(x) <= 2.0])`,
      },
      {
        name: "Additional: clamps values inside [-threshold, threshold] to exact zero",
        code: `import numpy as np
out = soft_threshold([-2.5, -1.0, 0.0, 1.0, 2.5], 2.5)
assert np.array_equal(out, [0.0, 0.0, 0.0, 0.0, 0.0])`,
      },
      {
        name: "Additional: shrinks magnitudes strictly outside threshold evenly",
        code: `import numpy as np
assert np.allclose(soft_threshold([-5.0, 5.0], 1.5), [-3.5, 3.5])`,
      },
      {
        name: "Additional: zero threshold preserves values as float array",
        code: `import numpy as np
out = soft_threshold([-3, 0, 4], 0.0)
assert out.dtype == np.float64 and np.allclose(out, [-3.0, 0.0, 4.0])`,
      },
      {
        name: "Additional: handles empty array cleanly",
        code: `import numpy as np
assert soft_threshold([], 1.0).shape == (0,)`,
      },
      {
        name: "Additional: does not mutate input array",
        code: `import numpy as np
x = np.array([-4.0, 4.0])
_ = soft_threshold(x, 1.0)
assert np.array_equal(x, [-4.0, 4.0])`,
      },
    ],
    hints: ["Use np.sign(arr) * np.maximum(np.abs(arr) - threshold, 0.0)."],
  },
  {
    id: 82,
    title: "Smooth TF-IDF Document Matrix",
    topic: "Machine learning",
    difficulty: "Hard",
    time: "35 min",
    language: "python",
    status: 'study',
    tags: ["nlp", "tfidf", "text-features"],
    prerequisites: [28],
    learningGoal: "Convert tokenized text into smooth TF-IDF features with a fixed vocabulary.",
    prompt: "TF-IDF transforms tokenized documents into weighted term matrices that reward words appearing frequently inside a document (`tf`) while downweighting common words present across many documents (`idf`).\n\nImplement `compute_tfidf(documents, vocabulary)` returning an `(len(documents), len(vocabulary))` float matrix using normalized `tf(d, t) = count(t in d) / len(d)` (`0.0` for empty docs) and smoothed `idf(t) = ln((1 + N) / (1 + df(t))) + 1.0`, preserving `vocabulary` column order without mutating inputs.",
    constraints: ["documents is a sequence of token lists; vocabulary is a sequence of distinct terms.", "Use smoothed IDF = ln((1 + N) / (1 + df)) + 1 and per-doc normalized TF = count / len(doc).", "Empty documents stay all-zero rows. Do not mutate inputs."],
    signature: "compute_tfidf(documents, vocabulary)",
    example: "Input:  documents = [['ml', 'data', 'ml'], ['sql', 'data']], vocabulary = ['ml', 'data', 'sql']\nOutput: array([[0.936977, 0.333333, 0.0], [0.0, 0.5, 0.702733]])",
    runSnippet: "compute_tfidf([[\"ml\", \"data\", \"ml\"], [\"sql\", \"data\"]], [\"ml\", \"data\", \"sql\"])",
    starterCode: `import numpy as np

def compute_tfidf(documents, vocabulary):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def compute_tfidf(documents, vocabulary):
    n_docs = len(documents)
    n_vocab = len(vocabulary)
    if n_docs == 0:
        return np.empty((0, n_vocab), dtype=float)
    vocab_idx = {w: i for i, w in enumerate(vocabulary)}
    tf = np.zeros((n_docs, n_vocab), dtype=float)
    df = np.zeros(n_vocab, dtype=float)
    for d_i, doc in enumerate(documents):
        if len(doc) == 0:
            continue
        seen = set()
        for tok in doc:
            if tok in vocab_idx:
                j = vocab_idx[tok]
                tf[d_i, j] += 1.0
                seen.add(j)
        tf[d_i] /= float(len(doc))
        for j in seen:
            df[j] += 1.0
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    return tf * idf[None, :]
`,
    explanation: "Count term occurrences per document for tokens present in vocabulary, normalize non-empty rows by len(doc), track document frequency per vocab term, compute smooth IDF, and multiply tf * idf.",
    complexity: "Time O(total_tokens + |docs| * |vocab|), Space O(|docs| * |vocab|)",
    commonMistakes: ["Counting multiple occurrences of a term inside one document multiple times in df.", "Dividing by zero on empty documents."],
    tests: [
      {
        name: "Computes smooth TF-IDF values for example corpus",
        code: `import math
import numpy as np
res = compute_tfidf([["a", "b"], ["a"]], ["a", "b", "c"])
idf_a = 1.0
idf_b = math.log(3.0 / 2.0) + 1.0
assert res.shape == (2, 3)
assert np.allclose(res, [[0.5 * idf_a, 0.5 * idf_b, 0.0], [1.0 * idf_a, 0.0, 0.0]])`,
      },
      {
        name: "Counts document frequency once per document rather than total occurrences",
        code: `import math
import numpy as np
res = compute_tfidf([["x", "x", "x"], ["y"]], ["x", "y"])
idf_x = math.log(3.0 / 2.0) + 1.0
assert np.allclose(res[:, 0], [1.0 * idf_x, 0.0])`,
      },
      {
        name: "Does not mutate documents or vocabulary",
        code: `docs = [["b", "a"]]
vocab = ["b", "a"]
_ = compute_tfidf(docs, vocab)
assert docs == [["b", "a"]] and vocab == ["b", "a"]`,
      },
      {
        name: "Handles empty document inside corpus without division by zero",
        code: `import math
import numpy as np
res = compute_tfidf([[], ["a"]], ["a"])
idf_a = math.log(3.0 / 2.0) + 1.0
assert np.allclose(res, [[0.0], [1.0 * idf_a]])`,
      },
      {
        name: "Handles zero documents returning empty shape",
        code: `import numpy as np
res = compute_tfidf([], ["a", "b"])
assert res.shape == (0, 2)`,
      },
      {
        name: "Ignores out-of-vocabulary tokens while keeping document length for TF",
        code: `import math
import numpy as np
# Doc has 2 tokens ("a", "oov"), so tf("a") = 0.5 (not 1.0!)
res = compute_tfidf([["a", "oov"]], ["a"])
assert np.allclose(res, [[0.5 * 1.0]])`,
      },
      {
        name: "Preserves caller-specified unsorted vocabulary order",
        code: `import numpy as np
res = compute_tfidf([["zebra", "apple", "apple"]], ["zebra", "apple"])
assert np.allclose(res, [[1.0 / 3.0, 2.0 / 3.0]])`,
      },
      {
        name: "Returns zero matrix when no vocabulary terms appear",
        code: `import numpy as np
res = compute_tfidf([["foo"], ["bar"]], ["baz", "qux"])
assert np.allclose(res, np.zeros((2, 2)))`,
      },
      {
        name: "Handles empty vocabulary returning zero columns",
        code: `import numpy as np
res = compute_tfidf([["a"], ["b"]], [])
assert res.shape == (2, 0)`,
      },
      {
        name: "Handles repeated tokens and multiple documents accurately",
        code: `import math
import numpy as np
docs = [["cat", "dog"], ["cat", "cat"], ["bird"]]
vocab = ["cat", "dog", "bird"]
# df: cat=2, dog=1, bird=1; n_docs=3
idf = [math.log(4 / 3) + 1, math.log(4 / 2) + 1, math.log(4 / 2) + 1]
expected = [
    [0.5 * idf[0], 0.5 * idf[1], 0.0],
    [1.0 * idf[0], 0.0, 0.0],
    [0.0, 0.0, 1.0 * idf[2]],
]
assert np.allclose(compute_tfidf(docs, vocab), expected)`,
      },
      {
        name: "Returns floating-point NumPy array",
        code: `import numpy as np
res = compute_tfidf([["a"]], ["a"])
assert isinstance(res, np.ndarray) and np.issubdtype(res.dtype, np.floating)`,
      },
      {
        name: "Additional: handles empty corpus returning (0, V) shape",
        code: `import numpy as np
mat = compute_tfidf([], ["ml", "sql"])
assert mat.shape == (0, 2)`,
      },
      {
        name: "Additional: empty document keeps an all-zero row",
        code: `import numpy as np
mat = compute_tfidf([[], ["ml"]], ["ml", "sql"])
assert np.allclose(mat[0], [0.0, 0.0]) and mat[1, 0] > 0.0`,
      },
      {
        name: "Additional: normalizes term frequency by total doc length including out-of-vocab words",
        code: `import numpy as np
mat = compute_tfidf([["ml", "oov1", "oov2", "oov3"]], ["ml"])
# TF = 1/4, IDF = ln(2/2)+1 = 1 -> 0.25
assert np.allclose(mat, [[0.25]])`,
      },
      {
        name: "Additional: unseen vocabulary words yield zero column entries",
        code: `import numpy as np
mat = compute_tfidf([["a", "b"]], ["a", "missing"])
assert mat[0, 1] == 0.0`,
      },
      {
        name: "Additional: does not mutate documents or vocabulary",
        code: `docs = [["a", "b"]]; vocab = ["a", "b"]
_ = compute_tfidf(docs, vocab)
assert docs == [["a", "b"]] and vocab == ["a", "b"]`,
      },
    ],
    hints: ["Track a seen set per document so df[j] increments at most once per document.", "Handle len(doc) == 0 cleanly without dividing by zero."],
  },
  {
    id: 122,
    title: "SGD with Classical Momentum Step",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["optimization", "sgd", "momentum"],
    prerequisites: [5],
    learningGoal: "Smooth noisy gradient updates by accumulating an exponentially weighted velocity vector.",
    prompt: "Vanilla stochastic gradient descent can oscillate rapidly across steep ravines of a loss surface while progressing slowly along shallow valleys. Classical momentum smooths updates by maintaining a running velocity vector that preserves consistent gradient directions.\n\nImplement `sgd_momentum_step(params, grads, velocity, lr, momentum=0.9)` using the update `v_next = momentum * velocity + grads` and `params_next = params - lr * v_next`, returning `(params_next, v_next)` as NumPy float arrays without mutating inputs.",
    constraints: ["params, grads, and velocity are equal-shape finite numeric sequences/arrays.", "lr >= 0.0 and 0.0 <= momentum < 1.0.", "Return (params_next, v_next) as float64 ndarray copies without mutating inputs."],
    signature: "sgd_momentum_step(params, grads, velocity, lr, momentum=0.9)",
    example: "Input:  params=[1.0, -2.0], grads=[0.5, -1.0], velocity=[0.2, 0.4], lr=0.1, momentum=0.9\nOutput: (array([0.932, -1.936]), array([0.68, -0.64]))",
    runSnippet: "sgd_momentum_step([1.0, -2.0], [0.5, -1.0], [0.2, 0.4], 0.1, momentum=0.9)",
    starterCode: `import numpy as np

def sgd_momentum_step(params, grads, velocity, lr, momentum=0.9):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def sgd_momentum_step(params, grads, velocity, lr, momentum=0.9):
    p = np.asarray(params, dtype=float)
    g = np.asarray(grads, dtype=float)
    v = np.asarray(velocity, dtype=float)
    v_next = float(momentum) * v + g
    p_next = p - float(lr) * v_next
    return p_next, v_next
`,
    explanation: "Scale the prior velocity by momentum, add the current gradient to form v_next, and step params by -lr * v_next.",
    complexity: "Time O(d), Space O(d)",
    commonMistakes: ["Updating params with the old velocity instead of v_next.", "Mutating params or velocity arrays in place."],
    tests: [
      {
        name: "Computes exact momentum update on 1D vector",
        code: `import numpy as np
p, v = sgd_momentum_step([1.0, -2.0], [0.5, -1.0], [0.2, 0.4], 0.1, momentum=0.9)
assert np.allclose(v, [0.68, -0.64]) and np.allclose(p, [0.932, -1.936])`,
      },
      {
        name: "Reduces to vanilla SGD when momentum is zero",
        code: `import numpy as np
p, v = sgd_momentum_step([2.0, 3.0], [1.0, -2.0], [5.0, 5.0], 0.5, momentum=0.0)
assert np.allclose(v, [1.0, -2.0]) and np.allclose(p, [1.5, 4.0])`,
      },
      {
        name: "Coasts via velocity even when current gradient is zero",
        code: `import numpy as np
p, v = sgd_momentum_step([0.0], [0.0], [2.0], 0.25, momentum=0.5)
assert np.allclose(v, [1.0]) and np.allclose(p, [-0.25])`,
      },
      {
        name: "Works with 2D matrix parameters (e.g. neural layer weights)",
        code: `import numpy as np
p, v = sgd_momentum_step([[1.0, 2.0], [3.0, 4.0]], [[0.1, 0.2], [0.3, 0.4]], np.zeros((2, 2)), 1.0, momentum=0.9)
assert p.shape == (2, 2) and np.allclose(p, [[0.9, 1.8], [2.7, 3.6]])`,
      },
      {
        name: "Handles repeated sequential steps consistently",
        code: `import numpy as np
p = np.array([10.0]); v = np.array([0.0])
for _ in range(3):
    p, v = sgd_momentum_step(p, np.array([1.0]), v, 0.1, momentum=0.5)
assert np.allclose(v, [1.75]) and abs(p[0] - (10.0 - 0.1 * (1.0 + 1.5 + 1.75))) < 1e-12`,
      },
      {
        name: "No-op on params when learning rate is zero while still updating velocity",
        code: `import numpy as np
p, v = sgd_momentum_step([3.0], [2.0], [1.0], 0.0, momentum=0.8)
assert np.allclose(p, [3.0]) and np.allclose(v, [2.8])`,
      },
      {
        name: "Casts integer inputs to float64 arrays",
        code: `import numpy as np
p, v = sgd_momentum_step([1], [2], [0], 1, momentum=0.5)
assert p.dtype == np.float64 and v.dtype == np.float64`,
      },
      {
        name: "Returns pair of ndarrays",
        code: `import numpy as np
p, v = sgd_momentum_step([1.0], [1.0], [0.0], 0.1)
assert isinstance(p, np.ndarray) and isinstance(v, np.ndarray)`,
      },
      {
        name: "Handles high momentum values close to 1 cleanly",
        code: `import numpy as np
p, v = sgd_momentum_step([0.0], [0.1], [1.0], 0.1, momentum=0.99)
assert np.allclose(v, [1.09]) and np.allclose(p, [-0.109])`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
p0 = np.array([1.0]); g0 = np.array([2.0]); v0 = np.array([3.0])
_, _ = sgd_momentum_step(p0, g0, v0, 0.1, 0.9)
assert np.array_equal(p0, [1.0]) and np.array_equal(g0, [2.0]) and np.array_equal(v0, [3.0])`,
      },
      {
        name: "Additional: positive velocity opposite current gradient can reverse parameter step direction",
        code: `import numpy as np
p, v = sgd_momentum_step([0.0], [0.5], [-2.0], 0.1, momentum=0.9)
# v = -1.8 + 0.5 = -1.3 -> p = 0.13
assert np.allclose(v, [-1.3]) and np.allclose(p, [0.13])`,
      },
      {
        name: "Additional: 3D tensor parameter update preserves exact shape",
        code: `import numpy as np
p, v = sgd_momentum_step(np.ones((2, 2, 2)), np.full((2, 2, 2), 0.5), np.zeros((2, 2, 2)), 0.2, 0.9)
assert p.shape == (2, 2, 2) and np.allclose(p, 0.9)`,
      },
      {
        name: "Additional: zero velocity and zero gradient is exact identity",
        code: `import numpy as np
p, v = sgd_momentum_step([1.5, -2.5], [0.0, 0.0], [0.0, 0.0], 0.5, 0.9)
assert np.allclose(p, [1.5, -2.5]) and np.allclose(v, [0.0, 0.0])`,
      },
      {
        name: "Additional: steady-state velocity approaches g / (1 - momentum) under constant gradient",
        code: `import numpy as np
p = np.array([100.0]); v = np.array([0.0])
for _ in range(100):
    p, v = sgd_momentum_step(p, [1.0], v, 0.01, momentum=0.9)
assert abs(v[0] - 10.0) < 1e-3`,
      },
      {
        name: "Additional: empty parameter vector returns empty float64 arrays",
        code: `import numpy as np
p, v = sgd_momentum_step([], [], [], 0.1, 0.9)
assert p.shape == (0,) and v.shape == (0,)`,
      },
      {
        name: "Additional: large negative gradients increment parameters upward",
        code: `import numpy as np
p, v = sgd_momentum_step([0.0], [-4.0], [-1.0], 0.5, 0.5)
assert np.allclose(v, [-4.5]) and np.allclose(p, [2.25])`,
      },
      {
        name: "Additional: supports tuple inputs cleanly",
        code: `import numpy as np
p, v = sgd_momentum_step((1.0, 2.0), (0.5, -0.5), (0.0, 0.0), 2.0, 0.5)
assert np.allclose(p, [0.0, 3.0]) and np.allclose(v, [0.5, -0.5])`,
      },
      {
        name: "Additional: distinct coordinates update independently",
        code: `import numpy as np
p, v = sgd_momentum_step([10.0, -10.0], [1.0, 0.0], [0.0, 4.0], 0.5, 0.5)
assert np.allclose(v, [1.0, 2.0]) and np.allclose(p, [9.5, -11.0])`,
      },
      {
        name: "Additional: step linearity in learning rate",
        code: `import numpy as np
p1, v1 = sgd_momentum_step([0.0], [2.0], [1.0], 0.1, 0.8)
p2, v2 = sgd_momentum_step([0.0], [2.0], [1.0], 0.2, 0.8)
assert np.allclose(v1, v2) and np.allclose(p2, 2.0 * p1)`,
      },
      {
        name: "Additional: output arrays are disconnected from input buffers",
        code: `import numpy as np
p0 = np.array([1.0]); g0 = np.array([0.0]); v0 = np.array([0.0])
p1, v1 = sgd_momentum_step(p0, g0, v0, 0.1, 0.9)
p1[0] = 999.0; v1[0] = 888.0
assert p0[0] == 1.0 and v0[0] == 0.0`,
      },
    ],
    hints: ["Compute v_next = momentum * velocity + grads first, then params - lr * v_next."],
  },
  {
    id: 123,
    title: "Nesterov Accelerated Gradient (NAG) Step",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["optimization", "nesterov", "momentum"],
    prerequisites: [122],
    learningGoal: "Evaluate gradients at the momentum lookahead position to anticipate curvature changes.",
    prompt: "Nesterov Accelerated Gradient improves on classical momentum by peeking ahead along the current velocity before evaluating the gradient, yielding faster damping near sharp turns and minima.\n\nImplement `nesterov_step(params, grad_fn, velocity, lr, momentum=0.9)` that evaluates `g = grad_fn(params - lr * momentum * velocity)`, updates `v_next = momentum * velocity + g`, and returns `(params - lr * v_next, v_next)` without mutating inputs.",
    constraints: ["params and velocity are equal-shape finite numeric arrays/sequences.", "grad_fn accepts an ndarray of the same shape as params and returns the gradient array.", "Return (params_next, v_next) as float64 ndarrays without mutating inputs."],
    signature: "nesterov_step(params, grad_fn, velocity, lr, momentum=0.9)",
    example: "Input:  params=[4.0], grad_fn=lambda x: x, velocity=[1.0], lr=0.1, momentum=0.9\nOutput: (array([3.419]), array([4.81]))",
    runSnippet: "nesterov_step([4.0], lambda w: 2.0 * w, [1.0], 0.1, momentum=0.9)",
    starterCode: `import numpy as np

def nesterov_step(params, grad_fn, velocity, lr, momentum=0.9):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def nesterov_step(params, grad_fn, velocity, lr, momentum=0.9):
    p = np.asarray(params, dtype=float)
    v = np.asarray(velocity, dtype=float)
    mu = float(momentum)
    eta = float(lr)
    lookahead = p - eta * mu * v
    g = np.asarray(grad_fn(lookahead), dtype=float)
    v_next = mu * v + g
    p_next = p - eta * v_next
    return p_next, v_next
`,
    explanation: "Shift params to the lookahead point params - lr * momentum * velocity, evaluate grad_fn there, accumulate velocity, and step from params.",
    complexity: "Time O(d + cost(grad_fn)), Space O(d)",
    commonMistakes: ["Evaluating grad_fn at params instead of the lookahead point.", "Adding + lr * momentum * v instead of subtracting when velocity tracks positive gradient accumulation."],
    tests: [
      {
        name: "Evaluates gradient at exact lookahead point",
        code: `import numpy as np
seen = []
def gfn(x):
    seen.append(x.copy())
    return x
p, v = nesterov_step([4.0], gfn, [1.0], 0.1, momentum=0.9)
assert np.allclose(seen[0], [3.91]) and np.allclose(v, [4.81]) and np.allclose(p, [3.519])`,
      },
      {
        name: "Matches vanilla gradient step when initial velocity is zero",
        code: `import numpy as np
p, v = nesterov_step([2.0, -3.0], lambda w: 2.0 * w, [0.0, 0.0], 0.1, momentum=0.9)
assert np.allclose(v, [4.0, -6.0]) and np.allclose(p, [1.6, -2.4])`,
      },
      {
        name: "Matches SGD when momentum is zero even with nonzero velocity",
        code: `import numpy as np
p, v = nesterov_step([5.0], lambda w: w - 1.0, [10.0], 0.5, momentum=0.0)
assert np.allclose(v, [4.0]) and np.allclose(p, [3.0])`,
      },
      {
        name: "Reduces quadratic objective reliably over multiple iterations",
        code: `import numpy as np
p = np.array([10.0, -8.0]); v = np.zeros(2)
for _ in range(60):
    p, v = nesterov_step(p, lambda w: w, v, 0.05, momentum=0.8)
assert np.linalg.norm(p) < 0.05`,
      },
      {
        name: "Passes lookahead vector to nonlinear gradient function",
        code: `import numpy as np
p, v = nesterov_step([1.0], lambda w: w ** 2, [2.0], 0.25, momentum=0.5)
# lookahead = 1 - 0.25*0.5*2 = 0.75 -> grad = 0.5625; v = 1 + 0.5625 = 1.5625
assert np.allclose(v, [1.5625]) and np.allclose(p, [1.0 - 0.25 * 1.5625])`,
      },
      {
        name: "Supports matrix-shaped parameters",
        code: `import numpy as np
p, v = nesterov_step([[1.0, 0.0]], lambda w: w * 2.0, [[0.5, -0.5]], 0.1, momentum=0.5)
assert p.shape == (1, 2) and np.allclose(v, [[2.2, -0.2]])`,
      },
      {
        name: "Handles zero learning rate cleanly",
        code: `import numpy as np
p, v = nesterov_step([3.0], lambda w: w, [2.0], 0.0, momentum=0.9)
assert np.allclose(p, [3.0]) and np.allclose(v, [4.8])`,
      },
      {
        name: "Casts integer inputs cleanly to float64",
        code: `import numpy as np
p, v = nesterov_step([2], lambda w: w, [0], 1, momentum=0.5)
assert p.dtype == np.float64 and v.dtype == np.float64`,
      },
      {
        name: "Returns two numpy arrays",
        code: `import numpy as np
out = nesterov_step([1.0], lambda w: w, [0.0], 0.1)
assert len(out) == 2 and isinstance(out[0], np.ndarray) and isinstance(out[1], np.ndarray)`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
p0 = np.array([2.0]); v0 = np.array([1.0])
_, _ = nesterov_step(p0, lambda w: w, v0, 0.1, 0.9)
assert np.array_equal(p0, [2.0]) and np.array_equal(v0, [1.0])`,
      },
      {
        name: "Additional: lookahead shifts backward relative to positive gradient velocity",
        code: `import numpy as np
seen = []
_ = nesterov_step([2.0, -2.0], lambda x: (seen.append(x.copy()) or np.zeros_like(x)), [1.0, -1.0], 0.2, momentum=0.5)
assert np.allclose(seen[0], [1.9, -1.9])`,
      },
      {
        name: "Additional: brakes faster than classical momentum near minimum sign flip",
        code: `import numpy as np
# Lookahead overshoots zero into negative half-space where gradient pushes back
p_nag, v_nag = nesterov_step([0.05], lambda w: w, [1.0], 0.2, momentum=0.9)
# lookahead = 0.05 - 0.18 = -0.13 -> v_nag = 0.9 - 0.13 = 0.77 < classical (0.9 + 0.05 = 0.95)
assert v_nag[0] < 0.95`,
      },
      {
        name: "Additional: handles zero gradient everywhere without changing parameters when velocity=0",
        code: `import numpy as np
p, v = nesterov_step([3.0, 4.0], lambda w: np.zeros_like(w), [0.0, 0.0], 0.5, 0.9)
assert np.allclose(p, [3.0, 4.0]) and np.allclose(v, [0.0, 0.0])`,
      },
      {
        name: "Additional: works cleanly with tuple params and tuple velocity",
        code: `import numpy as np
p, v = nesterov_step((2.0, 0.0), lambda w: 2.0 * w, (0.0, 0.0), 0.1, 0.5)
assert np.allclose(p, [1.6, 0.0]) and np.allclose(v, [4.0, 0.0])`,
      },
      {
        name: "Additional: converges from multi-dimensional anisotropic quadratic",
        code: `import numpy as np
p = np.array([8.0, -6.0, 4.0]); v = np.zeros(3)
A = np.array([1.0, 2.0, 0.5])
for _ in range(50):
    p, v = nesterov_step(p, lambda w: A * w, v, 0.05, momentum=0.8)
assert np.linalg.norm(p) < 0.1`,
      },
      {
        name: "Additional: handles empty parameter array",
        code: `import numpy as np
p, v = nesterov_step([], lambda w: w, [], 0.1, 0.9)
assert p.shape == (0,) and v.shape == (0,)`,
      },
      {
        name: "Additional: supports list-returning grad_fn cleanly",
        code: `import numpy as np
p, v = nesterov_step([1.0, 2.0], lambda w: [1.0, -1.0], [0.0, 0.0], 0.5, 0.9)
assert np.allclose(p, [0.5, 2.5]) and np.allclose(v, [1.0, -1.0])`,
      },
      {
        name: "Additional: high momentum close to 1 remains stable on flat region",
        code: `import numpy as np
p, v = nesterov_step([0.0], lambda w: np.array([0.0]), [1.0], 0.1, momentum=0.99)
assert np.allclose(v, [0.99]) and np.allclose(p, [-0.099])`,
      },
      {
        name: "Additional: outputs do not alias inputs",
        code: `import numpy as np
p0 = np.array([1.0]); v0 = np.array([2.0])
p1, v1 = nesterov_step(p0, lambda w: w, v0, 0.1, 0.5)
p1[0] = -99.0; v1[0] = -88.0
assert p0[0] == 1.0 and v0[0] == 2.0`,
      },
      {
        name: "Additional: lookahead uses exact eta * mu product",
        code: `import numpy as np
seen = []
_ = nesterov_step([10.0], lambda x: (seen.append(x[0]) or np.array([0.0])), [5.0], 0.4, momentum=0.25)
assert abs(seen[0] - 9.5) < 1e-12`,
      },
    ],
    hints: ["Compute lookahead = params - lr * momentum * velocity before calling grad_fn(lookahead)."],
  },
  {
    id: 124,
    title: "RMSProp Adaptive Step",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["optimization", "rmsprop", "adaptive-lr"],
    prerequisites: [5, 76],
    learningGoal: "Normalize parameter updates using a decaying moving average of squared gradients.",
    prompt: "Different parameters often experience vastly different gradient magnitudes, making a single global step size unstable for large gradients and sluggish for sparse ones. RMSProp adapts each coordinate's step size using an exponential moving average of recent squared gradients.\n\nImplement `rmsprop_step(params, grads, sq_avg, lr, decay=0.9, eps=1e-8)` that updates `sq_next = decay * sq_avg + (1 - decay) * grads**2` and returns `(params - lr * grads / (sqrt(sq_next) + eps), sq_next)` without mutating inputs.",
    constraints: ["params, grads, and sq_avg are equal-shape finite arrays/sequences with sq_avg >= 0.", "0.0 <= decay < 1.0, lr >= 0.0, eps > 0.0.", "Return (params_next, sq_next) as float64 ndarrays without mutating inputs."],
    signature: "rmsprop_step(params, grads, sq_avg, lr, decay=0.9, eps=1e-8)",
    example: "Input:  params=[1.0, 1.0], grads=[2.0, 0.1], sq_avg=[0.0, 0.0], lr=0.1, decay=0.9, eps=1e-8\nOutput: (array([0.683772, 0.683772]), array([0.4, 0.001]))",
    runSnippet: "rmsprop_step([1.0, 1.0], [2.0, 0.1], [0.0, 0.0], 0.1, decay=0.9)",
    starterCode: `import numpy as np

def rmsprop_step(params, grads, sq_avg, lr, decay=0.9, eps=1e-8):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def rmsprop_step(params, grads, sq_avg, lr, decay=0.9, eps=1e-8):
    p = np.asarray(params, dtype=float)
    g = np.asarray(grads, dtype=float)
    v = np.asarray(sq_avg, dtype=float)
    rho = float(decay)
    v_next = rho * v + (1.0 - rho) * (g ** 2)
    p_next = p - float(lr) * g / (np.sqrt(v_next) + float(eps))
    return p_next, v_next
`,
    explanation: "Blend sq_avg with grads**2 using decay, then divide the gradient step by sqrt(sq_next) + eps.",
    complexity: "Time O(d), Space O(d)",
    commonMistakes: ["Placing eps inside sqrt instead of outside sqrt(sq_next) + eps.", "Using unweighted cumulative sum (AdaGrad) instead of decaying moving average."],
    tests: [
      {
        name: "Normalizes step sizes across heterogeneous gradient scales",
        code: `import numpy as np
p, v = rmsprop_step([1.0, 1.0], [2.0, 0.1], [0.0, 0.0], 0.1, decay=0.9, eps=1e-8)
assert np.allclose(v, [0.4, 0.001]) and np.allclose(p, [1.0 - 0.1 * 2.0 / (np.sqrt(0.4) + 1e-8), 1.0 - 0.1 * 0.1 / (np.sqrt(0.001) + 1e-8)])`,
      },
      {
        name: "Handles zero gradients stably via eps",
        code: `import numpy as np
p, v = rmsprop_step([2.5, -1.0], [0.0, 0.0], [0.0, 0.0], 0.1, decay=0.9, eps=1e-8)
assert np.allclose(p, [2.5, -1.0]) and np.allclose(v, [0.0, 0.0])`,
      },
      {
        name: "Retains decaying memory when gradient drops to zero",
        code: `import numpy as np
p, v = rmsprop_step([1.0], [0.0], [4.0], 0.1, decay=0.75, eps=1e-8)
assert np.allclose(p, [1.0]) and np.allclose(v, [3.0])`,
      },
      {
        name: "Sign-correct step direction for negative and positive gradients",
        code: `import numpy as np
p, _ = rmsprop_step([0.0, 0.0], [-5.0, 5.0], [0.0, 0.0], 0.1, decay=0.0, eps=0.0)
assert np.allclose(p, [0.1, -0.1])`,
      },
      {
        name: "Works with 2D weight tensors",
        code: `import numpy as np
p, v = rmsprop_step(np.ones((2, 2)), np.full((2, 2), 2.0), np.zeros((2, 2)), 0.1, decay=0.9)
assert p.shape == (2, 2) and v.shape == (2, 2)`,
      },
      {
        name: "Reduces a simple convex quadratic consistently",
        code: `import numpy as np
p = np.array([5.0]); v = np.array([0.0])
for _ in range(20):
    p, v = rmsprop_step(p, p, v, 0.2, decay=0.9)
assert abs(p[0]) < 1.5`,
      },
      {
        name: "Eps guards denominator when sq_next is tiny",
        code: `import numpy as np
p, v = rmsprop_step([0.0], [1e-12], [0.0], 1.0, decay=0.9, eps=1e-6)
assert abs(p[0]) < 1e-5 and np.isfinite(p[0])`,
      },
      {
        name: "Returns float64 arrays from integer inputs",
        code: `import numpy as np
p, v = rmsprop_step([1], [2], [0], 1, decay=0.5)
assert p.dtype == np.float64 and v.dtype == np.float64`,
      },
      {
        name: "Leaves params unchanged when lr is zero while updating sq_avg",
        code: `import numpy as np
p, v = rmsprop_step([3.0], [4.0], [1.0], 0.0, decay=0.5)
assert np.allclose(p, [3.0]) and np.allclose(v, [8.5])`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
p0 = np.array([1.0]); g0 = np.array([2.0]); v0 = np.array([3.0])
_, _ = rmsprop_step(p0, g0, v0, 0.1)
assert np.array_equal(p0, [1.0]) and np.array_equal(g0, [2.0]) and np.array_equal(v0, [3.0])`,
      },
      {
        name: "Additional: steady gradient with eps=0 gives unit-magnitude coordinate steps +-lr",
        code: `import numpy as np
p, v = rmsprop_step([0.0, 0.0], [10.0, -0.01], [100.0, 0.0001], 0.2, decay=0.9, eps=0.0)
assert np.allclose(p, [-0.2, 0.2])`,
      },
      {
        name: "Additional: large decay=0.99 changes sq_avg slowly",
        code: `import numpy as np
_, v = rmsprop_step([0.0], [10.0], [0.0], 0.1, decay=0.99, eps=1e-8)
assert np.allclose(v, [1.0])`,
      },
      {
        name: "Additional: zero decay uses pure current squared gradient (step ~ -lr*sign(g))",
        code: `import numpy as np
p, v = rmsprop_step([1.0, 1.0], [3.0, -3.0], [100.0, 100.0], 0.1, decay=0.0, eps=0.0)
assert np.allclose(v, [9.0, 9.0]) and np.allclose(p, [0.9, 1.1])`,
      },
      {
        name: "Additional: independent coordinate scaling handles huge dynamic range",
        code: `import numpy as np
p, _ = rmsprop_step([0.0, 0.0], [1e4, 1e-4], [0.0, 0.0], 0.1, decay=0.9, eps=1e-12)
assert abs(p[0] - p[1]) < 1e-5`,
      },
      {
        name: "Additional: empty vectors return empty float64 arrays",
        code: `import numpy as np
p, v = rmsprop_step([], [], [], 0.1)
assert p.shape == (0,) and v.shape == (0,)`,
      },
      {
        name: "Additional: negative params remain signed properly after update",
        code: `import numpy as np
p, v = rmsprop_step([-5.0], [2.0], [3.6], 0.2, decay=0.5, eps=0.0)
# v_next = 0.5*3.6 + 0.5*4 = 3.8 -> sqrt(3.8)
assert p[0] < -5.0 and np.isfinite(p[0])`,
      },
      {
        name: "Additional: repeated updates shrink parameter toward quadratic minimum",
        code: `import numpy as np
p = np.array([-6.0, 6.0]); v = np.zeros(2)
for _ in range(30):
    p, v = rmsprop_step(p, p, v, 0.25, decay=0.9)
assert np.linalg.norm(p) < 1.0`,
      },
      {
        name: "Additional: accepts tuple arguments cleanly",
        code: `import numpy as np
p, v = rmsprop_step((1.0, 2.0), (1.0, -1.0), (0.0, 0.0), 0.1, decay=0.5)
assert p.shape == (2,) and v.shape == (2,)`,
      },
      {
        name: "Additional: sq_avg remains strictly nonnegative across steps",
        code: `import numpy as np
_, v = rmsprop_step([0.0, 0.0], [-100.0, 100.0], [1e-12, 1e-12], 0.1)
assert np.all(v > 0.0)`,
      },
      {
        name: "Additional: output arrays do not share memory with inputs",
        code: `import numpy as np
p0 = np.array([1.0]); g0 = np.array([1.0]); v0 = np.array([1.0])
p1, v1 = rmsprop_step(p0, g0, v0, 0.1)
p1[0] = 0.0; v1[0] = 0.0
assert p0[0] == 1.0 and v0[0] == 1.0`,
      },
    ],
    hints: ["Compute sq_next = decay * sq_avg + (1 - decay) * (grads ** 2) first."],
  },
  {
    id: 125,
    title: "Linear Warmup and Linear Decay Schedule",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["optimization", "lr-schedule", "transformers"],
    prerequisites: [],
    learningGoal: "Implement a piecewise linear learning-rate warmup and cooldown schedule.",
    prompt: "Large models often diverge if initialized with a high learning rate before optimizer second-moment estimates stabilize. A linear warmup gradually raises the rate from `0` to `max_lr`, after which linear decay cools it down toward `min_lr`.\n\nImplement `linear_decay_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0)` returning the scheduled learning rate as a Python float: linearly ramping from `0.0` at `step=0` to `max_lr` at `step=warmup_steps`, linearly decaying from `max_lr` to `min_lr` by `step=total_steps`, and clamping to `min_lr` afterward.",
    constraints: ["0 <= warmup_steps < total_steps, step >= 0.", "0.0 <= min_lr <= max_lr.", "Return Python float."],
    signature: "linear_decay_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0)",
    example: "Input:  step=5, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4\nOutput: 0.0005",
    runSnippet: "[linear_decay_lr(s, 100, 10, 1e-3, 1e-4) for s in (0, 5, 10, 55, 100)]",
    starterCode: `def linear_decay_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0):
    raise NotImplementedError
`,
    referenceSolution: `def linear_decay_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0):
    if step < warmup_steps:
        return float(max_lr) * (float(step) / float(warmup_steps))
    if step >= total_steps:
        return float(min_lr)
    progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    return float(max_lr - progress * (max_lr - min_lr))
`,
    explanation: "Scale max_lr by step / warmup_steps during warmup, linearly interpolate from max_lr to min_lr between warmup_steps and total_steps, and clamp at min_lr beyond total_steps.",
    complexity: "Time O(1), Space O(1)",
    commonMistakes: ["Dividing by zero when warmup_steps is 0.", "Decaying to 0 instead of min_lr or letting LR go negative past total_steps."],
    tests: [
      {
        name: "Starts at zero when warmup_steps > 0 and reaches max_lr cleanly",
        code: `assert linear_decay_lr(0, 100, 10, 1e-3, 1e-4) == 0.0
assert abs(linear_decay_lr(5, 100, 10, 1e-3, 1e-4) - 5e-4) < 1e-12
assert abs(linear_decay_lr(10, 100, 10, 1e-3, 1e-4) - 1e-3) < 1e-12`,
      },
      {
        name: "Decays linearly to min_lr at total_steps",
        code: `assert abs(linear_decay_lr(55, 100, 10, 1e-3, 1e-4) - 5.5e-4) < 1e-12
assert abs(linear_decay_lr(100, 100, 10, 1e-3, 1e-4) - 1e-4) < 1e-12`,
      },
      {
        name: "Clamps to min_lr past total_steps",
        code: `assert abs(linear_decay_lr(150, 100, 10, 1e-3, 1e-4) - 1e-4) < 1e-12
assert linear_decay_lr(150, 100, 10, 1e-3) == 0.0`,
      },
      {
        name: "Handles zero warmup_steps without division by zero",
        code: `assert abs(linear_decay_lr(0, 10, 0, 0.2, 0.0) - 0.2) < 1e-12
assert abs(linear_decay_lr(5, 10, 0, 0.2, 0.0) - 0.1) < 1e-12`,
      },
      {
        name: "Supports min_lr == max_lr (constant after warmup)",
        code: `assert abs(linear_decay_lr(50, 100, 10, 0.05, 0.05) - 0.05) < 1e-12`,
      },
      {
        name: "Warmup length of 1 starts at 0 then hits max_lr at step 1",
        code: `assert linear_decay_lr(0, 5, 1, 0.4, 0.0) == 0.0
assert abs(linear_decay_lr(1, 5, 1, 0.4, 0.0) - 0.4) < 1e-12`,
      },
      {
        name: "Monotonically increases during warmup and decreases during decay",
        code: `lrs = [linear_decay_lr(s, 20, 5, 1.0, 0.1) for s in range(21)]
assert all(lrs[i] < lrs[i + 1] for i in range(5))
assert all(lrs[i] > lrs[i + 1] for i in range(5, 20))`,
      },
      {
        name: "Accepts total_steps = warmup_steps + 1",
        code: `assert abs(linear_decay_lr(3, 4, 3, 0.5, 0.1) - 0.5) < 1e-12
assert abs(linear_decay_lr(4, 4, 3, 0.5, 0.1) - 0.1) < 1e-12`,
      },
      {
        name: "Handles min_lr defaulted to zero",
        code: `assert abs(linear_decay_lr(15, 20, 10, 1.0) - 0.5) < 1e-12`,
      },
      {
        name: "Always returns Python float",
        code: `assert isinstance(linear_decay_lr(0, 10, 2, 1), float) and isinstance(linear_decay_lr(5, 10, 2, 1), float)`,
      },
      {
        name: "Additional: midpoint of warmup equals 0.5 * max_lr",
        code: `assert abs(linear_decay_lr(5, 50, 10, 0.002, 0.0) - 0.001) < 1e-12`,
      },
      {
        name: "Additional: three-quarters through decay interpolates accurately to min_lr",
        code: `assert abs(linear_decay_lr(80, 100, 20, 1.0, 0.2) - 0.4) < 1e-12`,
      },
      {
        name: "Additional: large step well past total_steps stays clamped at min_lr",
        code: `assert abs(linear_decay_lr(100000, 100, 10, 0.5, 0.05) - 0.05) < 1e-12`,
      },
      {
        name: "Additional: piecewise schedule is continuous at warmup_steps boundary",
        code: `assert abs(linear_decay_lr(10, 20, 10, 0.8, 0.1) - 0.8) < 1e-12`,
      },
      {
        name: "Additional: reaches min_lr at exact total_steps when warmup_steps is zero",
        code: `assert abs(linear_decay_lr(25, 25, 0, 1.0, 0.25) - 0.25) < 1e-12`,
      },
      {
        name: "Additional: never drops below min_lr across entire step sweep",
        code: `vals = [linear_decay_lr(s, 30, 5, 0.1, 0.02) for s in range(40)]
assert min(vals[5:]) >= 0.02 - 1e-12`,
      },
      {
        name: "Additional: handles zero max_lr and zero min_lr",
        code: `assert linear_decay_lr(5, 10, 2, 0.0, 0.0) == 0.0`,
      },
      {
        name: "Additional: scales proportionally when max_lr and min_lr scale together",
        code: `a = linear_decay_lr(7, 20, 4, 1.0, 0.2)
b = linear_decay_lr(7, 20, 4, 5.0, 1.0)
assert abs(b - 5.0 * a) < 1e-12`,
      },
      {
        name: "Additional: warmup length half of total_steps maintains symmetry when min_lr == 0",
        code: `assert abs(linear_decay_lr(5, 20, 10, 1.0, 0.0) - linear_decay_lr(15, 20, 10, 1.0, 0.0)) < 1e-12`,
      },
      {
        name: "Additional: returns float even for zero-warmup boundary integer inputs",
        code: `assert isinstance(linear_decay_lr(0, 5, 0, 2, 1), float)`,
      },
    ],
    hints: ["Branch on step < warmup_steps, step >= total_steps, and linear interpolation in between."],
  },
  {
    id: 126,
    title: "Gaussian RBF Kernel Matrix",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["kernels", "svm", "gaussian-process"],
    prerequisites: [11, 27],
    learningGoal: "Compute pairwise Radial Basis Function similarities smoothly in vectorized form.",
    prompt: "Kernel methods such as SVMs and Gaussian Processes implicitly lift samples into infinite-dimensional feature spaces using inner-product functions like the Gaussian Radial Basis Function (RBF) kernel.\n\nImplement `rbf_kernel(X, Y, gamma=1.0)` returning the `(n, m)` matrix where entry `(i, j)` equals `exp(-gamma * ||X[i] - Y[j]||_2^2)` without mutating inputs.",
    constraints: ["X has shape (n, d) and Y has shape (m, d) with n >= 1, m >= 1, d >= 1.", "gamma > 0 is finite.", "Return float64 ndarray of shape (n, m)."],
    signature: "rbf_kernel(X, Y, gamma=1.0)",
    example: "Input:  X = [[0.0, 0.0], [1.0, 0.0]], Y = [[0.0, 0.0]], gamma = 1.0\nOutput: array([[1.0], [0.367879]])",
    runSnippet: "rbf_kernel([[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0]], gamma=0.5)",
    starterCode: `import numpy as np

def rbf_kernel(X, Y, gamma=1.0):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def rbf_kernel(X, Y, gamma=1.0):
    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float)
    diff = X_arr[:, None, :] - Y_arr[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    return np.exp(-float(gamma) * sq_dist)
`,
    explanation: "Compute pairwise squared Euclidean distances via broadcasting or norm-expansion (clamped >= 0), multiply by -gamma, and apply np.exp.",
    complexity: "Time O(n m d), Space O(n m d) or O(n m) with norm expansion",
    commonMistakes: ["Taking the square root before squaring or omitting the square on distance.", "Allowing negative squared distance from floating-point cancellation in ||x||^2 + ||y||^2 - 2x.y causing kernel values > 1.0."],
    tests: [
      {
        name: "Matches known 2x1 and 2x2 Gaussian kernel entries",
        code: `import numpy as np
K = rbf_kernel([[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0]], gamma=1.0)
assert K.shape == (2, 1) and np.allclose(K, [[1.0], [np.exp(-1.0)]])`,
      },
      {
        name: "Self-kernel diagonal equals 1.0 and matrix is symmetric PSD",
        code: `import numpy as np
X = np.array([[0.0, 1.0], [2.0, -1.0], [-1.0, 3.0]])
K = rbf_kernel(X, X, gamma=0.5)
assert np.allclose(np.diag(K), 1.0) and np.allclose(K, K.T)`,
      },
      {
        name: "All values lie in (0, 1]",
        code: `import numpy as np
K = rbf_kernel([[10.0], [-10.0]], [[0.0], [10.0]], gamma=0.2)
assert np.all((K > 0.0) & (K <= 1.0 + 1e-12))`,
      },
      {
        name: "Eigenvalues of Gram matrix are nonnegative",
        code: `import numpy as np
X = np.array([[0.0, 0.0], [1.0, 2.0], [-2.0, 1.0], [0.5, -0.5]])
K = rbf_kernel(X, X, gamma=1.0)
eigs = np.linalg.eigvalsh(K)
assert np.all(eigs >= -1e-10)`,
      },
      {
        name: "Respects gamma bandwidth scaling",
        code: `import numpy as np
K_narrow = rbf_kernel([[0.0]], [[1.0]], gamma=2.0)
K_wide = rbf_kernel([[0.0]], [[1.0]], gamma=0.2)
assert K_narrow[0, 0] < K_wide[0, 0]`,
      },
      {
        name: "Handles large magnitude identical rows without exceeding 1.0",
        code: `import numpy as np
X = [[1e6, -1e6]]
K = rbf_kernel(X, X, gamma=1.0)
assert abs(K[0, 0] - 1.0) < 1e-12`,
      },
      {
        name: "Supports rectangular shapes n != m",
        code: `import numpy as np
K = rbf_kernel(np.zeros((3, 4)), np.ones((5, 4)), gamma=0.25)
assert K.shape == (3, 5) and np.allclose(K, np.exp(-1.0))`,
      },
      {
        name: "Supports 1D feature columns (d=1)",
        code: `import numpy as np
K = rbf_kernel([[0.0], [2.0]], [[1.0]], gamma=1.0)
assert np.allclose(K, [[np.exp(-1.0)], [np.exp(-1.0)]])`,
      },
      {
        name: "Returns float64 ndarray from list inputs",
        code: `import numpy as np
K = rbf_kernel([[1, 2]], [[1, 2]])
assert K.dtype == np.float64`,
      },
      {
        name: "Does not mutate inputs",
        code: `import numpy as np
X = np.array([[1.0, 2.0]]); Y = np.array([[3.0, 4.0]])
_ = rbf_kernel(X, Y)
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(Y, [[3.0, 4.0]])`,
      },
      {
        name: "Additional: translation invariance K(X + t, Y + t) == K(X, Y)",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [3.0, -1.0]]); Y = np.array([[0.0, 1.0], [-2.0, 4.0]])
t = np.array([100.0, -250.0])
assert np.allclose(rbf_kernel(X, Y, 0.5), rbf_kernel(X + t, Y + t, 0.5))`,
      },
      {
        name: "Additional: permutation equivariance across rows",
        code: `import numpy as np
X = np.array([[0.0], [1.0], [3.0]])
K = rbf_kernel(X, X, 1.0)
Kp = rbf_kernel(X[[2, 0, 1]], X[[2, 0, 1]], 1.0)
assert np.allclose(Kp, K[np.ix_([2, 0, 1], [2, 0, 1])])`,
      },
      {
        name: "Additional: huge separation underflows smoothly to 0.0 without NaN",
        code: `import numpy as np
K = rbf_kernel([[0.0]], [[1000.0]], gamma=1.0)
assert np.isfinite(K).all() and K[0, 0] == 0.0`,
      },
      {
        name: "Additional: gamma == 0 approaches all-ones similarity matrix",
        code: `import numpy as np
K = rbf_kernel([[1.0, 2.0], [9.0, -4.0]], [[0.0, 0.0]], gamma=0.0)
assert np.allclose(K, [[1.0], [1.0]])`,
      },
      {
        name: "Additional: orthogonal rotation invariance",
        code: `import numpy as np
X = np.array([[1.0, 0.0], [0.0, 2.0]])
R = np.array([[0.0, -1.0], [1.0, 0.0]])
assert np.allclose(rbf_kernel(X, X, 0.7), rbf_kernel(X @ R, X @ R, 0.7))`,
      },
      {
        name: "Additional: single point pair exact 1D calculation",
        code: `import numpy as np
assert abs(rbf_kernel([[2.0]], [[5.0]], gamma=0.25)[0, 0] - np.exp(-2.25)) < 1e-12`,
      },
      {
        name: "Additional: rbf_kernel(Y, X) equals rbf_kernel(X, Y).T",
        code: `import numpy as np
X = [[1.0, 2.0], [-1.0, 0.5]]; Y = [[0.0, 1.0], [3.0, 3.0], [-2.0, -1.0]]
assert np.allclose(rbf_kernel(Y, X, 0.3), rbf_kernel(X, Y, 0.3).T)`,
      },
      {
        name: "Additional: accepts high-dimensional features d=20 cleanly",
        code: `import numpy as np
K = rbf_kernel(np.zeros((2, 20)), np.ones((3, 20)), gamma=0.05)
assert K.shape == (2, 3) and np.allclose(K, np.exp(-1.0))`,
      },
      {
        name: "Additional: accepts negative coordinates without sign confusion",
        code: `import numpy as np
K = rbf_kernel([[-3.0, -4.0]], [[0.0, 0.0]], gamma=0.04)
assert abs(K[0, 0] - np.exp(-1.0)) < 1e-12`,
      },
      {
        name: "Additional: output buffer does not alias input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); Y = np.array([[2.0]])
K = rbf_kernel(X, Y)
K[0, 0] = -99.0
assert X[0, 0] == 1.0 and Y[0, 0] == 2.0`,
      },
    ],
    hints: ["Compute pairwise squared distances ||X[i] - Y[j]||^2 and exponentiate -gamma * sq_dist."],
  },
  {
    id: 127,
    title: "Linear SVM Hinge Loss Subgradient Step",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["svm", "hinge-loss", "optimization"],
    prerequisites: [5, 17],
    learningGoal: "Apply a subgradient update on soft-margin L2-regularized linear SVM hinge loss.",
    prompt: "Support Vector Machines maximize classification margin by only penalizing predictions whose signed margin falls strictly below `1.0`, while L2 weight regularization favors flatter decision boundaries.\n\nFor labels `y` in `{-1, +1}` and objective `(1/n) * sum(max(0, 1 - y_i * (X_i @ w + b))) + 0.5 * reg * ||w||^2`, implement `svm_hinge_step(X, y, weights, bias, lr, reg=0.0)` performing one subgradient descent step and returning `(weights_next, bias_next)` (as `ndarray` and Python `float`) without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 1; y has shape (n,) with values in {-1, +1}.", "Points satisfying 1 - y_i * score_i > 0 contribute hinge subgradient; margin >= 1 contributes 0 hinge gradient.", "Bias is unregularized; return (weights_next, float(bias_next))."],
    signature: "svm_hinge_step(X, y, weights, bias, lr, reg=0.0)",
    example: "Input:  X=[[2.0], [-2.0]], y=[1, -1], weights=[0.2], bias=0.0, lr=0.1, reg=1.0\nOutput: (array([0.38]), 0.0)",
    runSnippet: "svm_hinge_step([[2.0], [-2.0]], [1, -1], [0.2], 0.0, 0.1, reg=1.0)",
    starterCode: `import numpy as np

def svm_hinge_step(X, y, weights, bias, lr, reg=0.0):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def svm_hinge_step(X, y, weights, bias, lr, reg=0.0):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    b = float(bias)
    n = X_arr.shape[0]
    margins = y_arr * (X_arr @ w + b)
    active = margins < 1.0
    dw = float(reg) * w - (X_arr[active].T @ y_arr[active]) / n
    db = -float(np.sum(y_arr[active])) / n
    w_next = w - float(lr) * dw
    b_next = b - float(lr) * db
    return w_next, float(b_next)
`,
    explanation: "Identify samples with margin y_i*(x_i@w + b) < 1, subtract mean active y_i*x_i from reg*w for dw, use -sum(active y_i)/n for db, and update w and b.",
    complexity: "Time O(n d), Space O(n + d)",
    commonMistakes: ["Applying L2 regularization to the bias term.", "Dividing active hinge sum by sum(active) instead of total batch size n.", "Using {0, 1} labels math when y is {-1, +1}."],
    tests: [
      {
        name: "Active margin violations and weight decay update weights accurately",
        code: `import numpy as np
w, b = svm_hinge_step([[2.0], [-2.0]], [1, -1], [0.2], 0.0, 0.1, reg=1.0)
# margins=0.4 < 1 -> dw = 1*0.2 - (2+2)/2 = -1.8 -> w = 0.2 + 0.18 = 0.38; db = 0
assert np.allclose(w, [0.38]) and abs(b - 0.0) < 1e-12`,
      },
      {
        name: "Satisfied margins (margin >= 1) incur only regularization shrinkage",
        code: `import numpy as np
w, b = svm_hinge_step([[2.0], [-2.0]], [1, -1], [1.0], 0.0, 0.2, reg=0.5)
assert np.allclose(w, [0.9]) and abs(b - 0.0) < 1e-12`,
      },
      {
        name: "Treats exact margin == 1.0 as zero hinge subgradient",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [1], [1.0], 0.0, 0.5, reg=0.0)
assert np.allclose(w, [1.0]) and abs(b - 0.0) < 1e-12`,
      },
      {
        name: "Divides active hinge gradient by n not active count",
        code: `import numpy as np
w, b = svm_hinge_step([[10.0], [0.5]], [1, 1], [1.0], 0.0, 0.1, reg=0.0)
# sample 0 margin=10 >= 1, sample 1 margin=0.5 < 1 -> dw = -0.5/2 = -0.25, db = -1/2 = -0.5
assert np.allclose(w, [1.025]) and abs(b - 0.05) < 1e-12`,
      },
      {
        name: "Updates bias without L2 penalty on bias",
        code: `import numpy as np
w, b = svm_hinge_step([[0.0], [0.0]], [1, 1], [0.0], 2.0, 0.1, reg=10.0)
# both margin=2 >= 1 -> dw=0, db=0 -> b remains 2.0
assert np.allclose(w, [0.0]) and abs(b - 2.0) < 1e-12`,
      },
      {
        name: "Supports multi-dimensional feature vectors",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [-1.0, -1.0]])
y = np.array([1, -1])
w, b = svm_hinge_step(X, y, [0.0, 0.0], 0.0, 0.1, reg=0.0)
assert np.allclose(w, [0.1, 0.15]) and abs(b) < 1e-12`,
      },
      {
        name: "Works cleanly with reg=0 and misclassified sample (margin < 0)",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [-1], [2.0], 0.0, 0.1, reg=0.0)
assert np.allclose(w, [1.9]) and abs(b - (-0.1)) < 1e-12`,
      },
      {
        name: "Returns ndarray weights and Python float bias",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [1], [0.0], 0.0, 0.1)
assert isinstance(w, np.ndarray) and isinstance(b, float)`,
      },
      {
        name: "Multiple steps push linear boundary toward positive margin",
        code: `import numpy as np
X = np.array([[1.0], [-1.0]]); y = np.array([1, -1]); w = np.array([0.0]); b = 0.0
for _ in range(20):
    w, b = svm_hinge_step(X, y, w, b, 0.1, reg=0.01)
assert w[0] > 0.8`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); y = np.array([1]); w0 = np.array([0.5])
_, _ = svm_hinge_step(X, y, w0, 0.1, 0.1, 0.5)
assert np.array_equal(w0, [0.5])`,
      },
      {
        name: "Additional: positive weights shrink when all margins strictly exceed 1 and reg > 0",
        code: `import numpy as np
w, b = svm_hinge_step([[10.0], [-10.0]], [1, -1], [2.0], 0.5, lr=0.1, reg=2.0)
assert np.allclose(w, [1.6]) and abs(b - 0.5) < 1e-12`,
      },
      {
        name: "Additional: negative-label active violation shifts bias upward when y=-1",
        code: `import numpy as np
w, b = svm_hinge_step([[0.0]], [-1], [0.0], 0.0, lr=0.2, reg=0.0)
# margin = 0 < 1 -> db = -(-1)/1 = +1 -> b = -0.2
assert np.allclose(w, [0.0]) and abs(b - (-0.2)) < 1e-12`,
      },
      {
        name: "Additional: zero learning rate is an exact no-op",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [1], [0.2], 0.3, lr=0.0, reg=5.0)
assert np.allclose(w, [0.2]) and abs(b - 0.3) < 1e-12`,
      },
      {
        name: "Additional: handles partial active batch cleanly",
        code: `import numpy as np
X = [[5.0, 0.0], [0.2, 0.2], [-5.0, 0.0]]
y = [1, 1, -1]
w, b = svm_hinge_step(X, y, [1.0, 0.0], 0.0, lr=0.3, reg=0.0)
# only middle point margin=0.2 < 1 -> dw = -[0.2, 0.2]/3, db = -1/3
assert np.allclose(w, [1.02, 0.02]) and abs(b - 0.1) < 1e-12`,
      },
      {
        name: "Additional: sample scaling invariance in feature norms when reg=0 and matching lr",
        code: `import numpy as np
w1, b1 = svm_hinge_step([[1.0]], [1], [0.0], 0.0, 0.1, 0.0)
w2, b2 = svm_hinge_step([[1.0], [1.0]], [1, 1], [0.0], 0.0, 0.1, 0.0)
assert np.allclose(w1, w2) and abs(b1 - b2) < 1e-12`,
      },
      {
        name: "Additional: accepts float bias returned cleanly from int bias input",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [1], [0], 0, 1, 0)
assert w.dtype == np.float64 and isinstance(b, float)`,
      },
      {
        name: "Additional: severe misclassification yields identical gradient direction as weak violation",
        code: `import numpy as np
w_weak, _ = svm_hinge_step([[1.0]], [1], [0.9], 0.0, 0.1, 0.0)
w_bad, _ = svm_hinge_step([[1.0]], [1], [-10.0], 0.0, 0.1, 0.0)
assert abs((w_weak[0] - 0.9) - (w_bad[0] - (-10.0))) < 1e-12`,
      },
      {
        name: "Additional: handles multi-feature sparse orthogonal batch",
        code: `import numpy as np
w, b = svm_hinge_step(np.eye(3), [1, -1, 1], np.zeros(3), 0.0, 0.3, 0.0)
assert np.allclose(w, [0.1, -0.1, 0.1]) and abs(b - 0.1) < 1e-12`,
      },
      {
        name: "Additional: handles negative bias offset accurately",
        code: `import numpy as np
w, b = svm_hinge_step([[1.0]], [1], [1.0], -0.5, 0.2, 0.0)
# margin = 1*(1 - 0.5) = 0.5 < 1 -> db = -1 -> b = -0.3; dw = -1 -> w = 1.2
assert np.allclose(w, [1.2]) and abs(b - (-0.3)) < 1e-12`,
      },
      {
        name: "Additional: output weights do not share buffer with input weights",
        code: `import numpy as np
w0 = np.array([1.0])
w1, _ = svm_hinge_step([[1.0]], [1], w0, 0.0, 0.1)
w1[0] = 999.0
assert w0[0] == 1.0`,
      },
    ],
    hints: ["Active samples satisfy y_i * (X_i @ weights + bias) < 1.0; average their gradient contribution over all n samples."],
  },
  {
    id: 128,
    title: "Weighted Majority Ensemble Vote",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["ensemble", "classification", "voting"],
    prerequisites: [],
    learningGoal: "Combine hard class predictions from weighted models with deterministic tie-breaking.",
    prompt: "Model ensembles improve robustness by letting stronger learners carry greater voting weight when combining predictions from diverse architectures.\n\nImplement `weighted_vote_predict(predictions, weights)` given an `(m, n)` matrix of nonnegative integer class predictions from `m` models across `n` samples and length-`m` nonnegative weights, returning a 1D integer NumPy array of winning classes per sample (breaking exact ties toward the smallest class ID) without mutating inputs.",
    constraints: ["predictions has shape (m, n) with m >= 1, n >= 1 and nonnegative integer labels.", "weights has shape (m,) with nonnegative finite entries summing > 0.", "Break exact vote weight ties in favor of the smallest integer class label."],
    signature: "weighted_vote_predict(predictions, weights)",
    example: "Input:  predictions=[[0, 1], [1, 1], [0, 2]], weights=[0.2, 0.5, 0.4]\nOutput: array([0, 1])",
    runSnippet: "weighted_vote_predict([[0, 1], [1, 1], [0, 2]], [0.2, 0.5, 0.4])",
    starterCode: `import numpy as np

def weighted_vote_predict(predictions, weights):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def weighted_vote_predict(predictions, weights):
    preds = np.asarray(predictions, dtype=int)
    w = np.asarray(weights, dtype=float)
    classes = np.unique(preds)
    scores = np.vstack([(preds == c).T @ w for c in classes])
    best_idx = np.argmax(scores, axis=0)
    return classes[best_idx].astype(int)
`,
    explanation: "Extract sorted unique classes, accumulate per-class weight matrices via (preds == c).T @ w, and pick np.argmax along classes so ties automatically choose the smallest class ID.",
    complexity: "Time O(C m n), Space O(C n)",
    commonMistakes: ["Taking simple unweighted mode and ignoring weights.", "Assuming classes are contiguous 0..K-1 when arbitrary sparse labels like [1, 5] appear."],
    tests: [
      {
        name: "Aggregates weights across models per class and sample",
        code: `import numpy as np
res = weighted_vote_predict([[0, 1], [1, 1], [0, 2]], [0.2, 0.5, 0.4])
assert np.array_equal(res, [0, 1])`,
      },
      {
        name: "Breaks exact weight ties toward smallest class label",
        code: `import numpy as np
res = weighted_vote_predict([[2, 0], [0, 3]], [0.5, 0.5])
assert np.array_equal(res, [0, 0])`,
      },
      {
        name: "Handles sparse non-contiguous integer class IDs",
        code: `import numpy as np
res = weighted_vote_predict([[10, 5], [5, 10], [10, 10]], [0.2, 0.7, 0.1])
assert np.array_equal(res, [5, 10])`,
      },
      {
        name: "Ignores models with zero voting weight",
        code: `import numpy as np
res = weighted_vote_predict([[1, 1], [0, 2]], [0.0, 1.0])
assert np.array_equal(res, [0, 2])`,
      },
      {
        name: "Handles single model ensemble cleanly",
        code: `import numpy as np
res = weighted_vote_predict([[3, 1, 2]], [5.0])
assert np.array_equal(res, [3, 1, 2])`,
      },
      {
        name: "Handles single sample across many models",
        code: `import numpy as np
res = weighted_vote_predict([[0], [1], [1], [2]], [0.1, 0.3, 0.3, 0.5])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Handles floating-point weighted sums without precision issues on ties",
        code: `import numpy as np
res = weighted_vote_predict([[4], [1]], [2.5, 2.5])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Works with unnormalized positive weights",
        code: `import numpy as np
res = weighted_vote_predict([[0], [1]], [10.0, 25.0])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Returns 1D integer ndarray",
        code: `import numpy as np
res = weighted_vote_predict([[0, 1]], [1.0])
assert res.ndim == 1 and np.issubdtype(res.dtype, np.integer)`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
p0 = np.array([[0, 1], [1, 0]]); w0 = np.array([0.4, 0.6])
_ = weighted_vote_predict(p0, w0)
assert np.array_equal(p0, [[0, 1], [1, 0]]) and np.array_equal(w0, [0.4, 0.6])`,
      },
      {
        name: "Additional: high-weight single model outweighs multiple low-weight dissenters",
        code: `import numpy as np
res = weighted_vote_predict([[1], [1], [1], [7]], [0.1, 0.1, 0.1, 0.5])
assert np.array_equal(res, [7])`,
      },
      {
        name: "Additional: three-way exact tie chooses smallest label",
        code: `import numpy as np
res = weighted_vote_predict([[9], [2], [5]], [1.0, 1.0, 1.0])
assert np.array_equal(res, [2])`,
      },
      {
        name: "Additional: class 0 can win cleanly when carrying strictly greatest weight",
        code: `import numpy as np
res = weighted_vote_predict([[0], [3]], [0.7, 0.3])
assert np.array_equal(res, [0])`,
      },
      {
        name: "Additional: scaling all weights uniformly leaves predictions identical",
        code: `import numpy as np
p = [[1, 2, 0], [2, 2, 1], [0, 1, 1]]
assert np.array_equal(weighted_vote_predict(p, [0.2, 0.3, 0.5]), weighted_vote_predict(p, [20, 30, 50]))`,
      },
      {
        name: "Additional: handles consensus unanimously across all models",
        code: `import numpy as np
res = weighted_vote_predict([[4, 9], [4, 9], [4, 9]], [0.2, 0.5, 0.3])
assert np.array_equal(res, [4, 9])`,
      },
      {
        name: "Additional: handles many samples efficiently",
        code: `import numpy as np
preds = np.array([[0]*50 + [1]*50, [1]*100])
res = weighted_vote_predict(preds, [0.4, 0.6])
assert res.shape == (100,) and np.all(res == 1)`,
      },
      {
        name: "Additional: tiny weight differences are respected cleanly",
        code: `import numpy as np
res = weighted_vote_predict([[0], [1]], [0.5, 0.500001])
assert np.array_equal(res, [1])`,
      },
      {
        name: "Additional: supports multi-class non-sequential IDs like [100, 2, 50]",
        code: `import numpy as np
res = weighted_vote_predict([[100, 50], [2, 100], [100, 2]], [0.4, 0.4, 0.2])
assert np.array_equal(res, [100, 50])`,
      },
      {
        name: "Additional: ignores multiple zero-weight models safely",
        code: `import numpy as np
res = weighted_vote_predict([[8, 8], [9, 9], [3, 4]], [0.0, 0.0, 2.0])
assert np.array_equal(res, [3, 4])`,
      },
      {
        name: "Additional: mutating returned prediction array does not alter inputs",
        code: `import numpy as np
p0 = np.array([[0, 1]])
out = weighted_vote_predict(p0, [1.0])
out[0] = 99
assert p0[0, 0] == 0`,
      },
    ],
    hints: ["Iterate over sorted unique class IDs so argmax naturally breaks ties toward the smallest class ID."],
  },
  {
    id: 129,
    title: "GBDT Shrinkage and Residual Update",
    topic: "Machine learning",
    difficulty: "Easy",
    time: "15 min",
    language: "python",
    status: "study",
    tags: ["boosting", "gbdt", "regression"],
    prerequisites: [9],
    learningGoal: "Perform one additive gradient-boosted stage under squared error loss with shrinkage.",
    prompt: "Gradient Boosted Decision Trees build predictions stage-by-stage, where each new weak learner fits current pseudo-residuals and contributes only a shrunk fraction controlled by the learning rate to prevent overfitting.\n\nImplement `gbdt_residual_update(y_true, current_pred, tree_pred, learning_rate)` for squared-error boosting, returning `(next_pred, next_residuals, mse)` where `next_pred = current_pred + learning_rate * tree_pred`, `next_residuals = y_true - next_pred`, and `mse` is mean squared error as a Python float.",
    constraints: ["y_true, current_pred, and tree_pred are nonempty equal-length 1D finite sequences.", "learning_rate >= 0.0.", "Return (next_pred ndarray, next_residuals ndarray, float mse) without mutating inputs."],
    signature: "gbdt_residual_update(y_true, current_pred, tree_pred, learning_rate)",
    example: "Input:  y_true=[10.0, 20.0], current_pred=[8.0, 18.0], tree_pred=[2.0, 2.0], learning_rate=0.5\nOutput: (array([9.0, 19.0]), array([1.0, 1.0]), 1.0)",
    runSnippet: "gbdt_residual_update([10.0, 20.0], [8.0, 18.0], [2.0, 2.0], 0.5)",
    starterCode: `import numpy as np

def gbdt_residual_update(y_true, current_pred, tree_pred, learning_rate):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def gbdt_residual_update(y_true, current_pred, tree_pred, learning_rate):
    yt = np.asarray(y_true, dtype=float)
    cp = np.asarray(current_pred, dtype=float)
    tp = np.asarray(tree_pred, dtype=float)
    next_pred = cp + float(learning_rate) * tp
    next_residuals = yt - next_pred
    mse = float(np.mean(next_residuals ** 2))
    return next_pred, next_residuals, mse
`,
    explanation: "Scale tree_pred by learning_rate and add to current_pred, subtract from y_true for residuals, and average squared residuals for MSE.",
    complexity: "Time O(n), Space O(n)",
    commonMistakes: ["Computing residuals as next_pred - y_true instead of y_true - next_pred (the negative gradient of 0.5*(y - F)^2).", "Omitting learning_rate shrinkage on tree_pred."],
    tests: [
      {
        name: "Updates predictions, residuals, and MSE cleanly",
        code: `import numpy as np
p, r, m = gbdt_residual_update([10.0, 20.0], [8.0, 18.0], [2.0, 2.0], 0.5)
assert np.allclose(p, [9.0, 19.0]) and np.allclose(r, [1.0, 1.0]) and abs(m - 1.0) < 1e-12`,
      },
      {
        name: "Zeroes residuals cleanly when learning_rate == 1.0 and tree matches residuals",
        code: `import numpy as np
p, r, m = gbdt_residual_update([3.0, -1.0], [1.0, 1.0], [2.0, -2.0], 1.0)
assert np.allclose(p, [3.0, -1.0]) and np.allclose(r, [0.0, 0.0]) and m == 0.0`,
      },
      {
        name: "Preserves current_pred when learning_rate is zero",
        code: `import numpy as np
p, r, m = gbdt_residual_update([5.0], [2.0], [10.0], 0.0)
assert np.allclose(p, [2.0]) and np.allclose(r, [3.0]) and abs(m - 9.0) < 1e-12`,
      },
      {
        name: "Handles negative tree predictions reducing over-estimates",
        code: `import numpy as np
p, r, m = gbdt_residual_update([1.0, 2.0], [3.0, 4.0], [-2.0, -2.0], 0.5)
assert np.allclose(p, [2.0, 3.0]) and np.allclose(r, [-1.0, -1.0]) and abs(m - 1.0) < 1e-12`,
      },
      {
        name: "Multi-stage boosting monotonically reduces MSE for residual-aligned trees",
        code: `import numpy as np
y = np.array([4.0, 8.0]); pred = np.array([0.0, 0.0])
_, r1, m1 = gbdt_residual_update(y, pred, y - pred, 0.3)
_, r2, m2 = gbdt_residual_update(y, y - r1, r1, 0.3)
assert m2 < m1`,
      },
      {
        name: "Supports single-sample batch",
        code: `import numpy as np
p, r, m = gbdt_residual_update([10.0], [4.0], [6.0], 0.25)
assert np.allclose(p, [5.5]) and np.allclose(r, [4.5]) and abs(m - 20.25) < 1e-12`,
      },
      {
        name: "Handles integer inputs accurately as floats",
        code: `import numpy as np
p, r, m = gbdt_residual_update([4, 6], [2, 2], [2, 4], 0.5)
assert np.allclose(p, [3.0, 4.0]) and isinstance(m, float)`,
      },
      {
        name: "Returns pair of float64 arrays and Python float MSE",
        code: `import numpy as np
p, r, m = gbdt_residual_update([1.0], [0.0], [1.0], 0.5)
assert p.dtype == np.float64 and r.dtype == np.float64 and isinstance(m, float)`,
      },
      {
        name: "Supports zero residuals from exact initial predictions",
        code: `import numpy as np
p, r, m = gbdt_residual_update([2.0, 3.0], [2.0, 3.0], [0.0, 0.0], 0.1)
assert np.allclose(r, [0.0, 0.0]) and m == 0.0`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
y = np.array([5.0]); cp = np.array([1.0]); tp = np.array([4.0])
_, _, _ = gbdt_residual_update(y, cp, tp, 0.5)
assert np.array_equal(y, [5.0]) and np.array_equal(cp, [1.0]) and np.array_equal(tp, [4.0])`,
      },
      {
        name: "Additional: partial step toward exact residual shrinks MSE by factor (1 - lr)^2",
        code: `import numpy as np
y = np.array([10.0, 0.0, -4.0]); cp = np.array([2.0, 4.0, 0.0])
_, _, mse0 = gbdt_residual_update(y, cp, np.zeros(3), 0.0)
_, _, mse1 = gbdt_residual_update(y, cp, y - cp, 0.25)
assert abs(mse1 - 0.5625 * mse0) < 1e-12`,
      },
      {
        name: "Additional: learning rate > 1 can overshoot targets flipping residual sign",
        code: `import numpy as np
p, r, m = gbdt_residual_update([5.0], [1.0], [4.0], 1.5)
assert np.allclose(p, [7.0]) and np.allclose(r, [-2.0]) and abs(m - 4.0) < 1e-12`,
      },
      {
        name: "Additional: residuals equal exact negative next_pred minus y_true negation",
        code: `import numpy as np
p, r, _ = gbdt_residual_update([3.0, -2.0], [1.0, 1.0], [1.0, -2.0], 0.5)
assert np.allclose(r, np.array([3.0, -2.0]) - p)`,
      },
      {
        name: "Additional: handles negative targets cleanly",
        code: `import numpy as np
p, r, m = gbdt_residual_update([-10.0], [-4.0], [-6.0], 0.5)
assert np.allclose(p, [-7.0]) and np.allclose(r, [-3.0]) and abs(m - 9.0) < 1e-12`,
      },
      {
        name: "Additional: zero tree_pred leaves prediction and residuals unchanged",
        code: `import numpy as np
p, r, m = gbdt_residual_update([4.0, 8.0], [1.0, 2.0], [0.0, 0.0], 0.3)
assert np.allclose(p, [1.0, 2.0]) and np.allclose(r, [3.0, 6.0]) and abs(m - 22.5) < 1e-12`,
      },
      {
        name: "Additional: works cleanly on large vector batch",
        code: `import numpy as np
y = np.arange(100, dtype=float); cp = np.zeros(100); tp = np.ones(100)
p, r, m = gbdt_residual_update(y, cp, tp, 0.5)
assert p.shape == (100,) and r.shape == (100,) and abs(m - np.mean((y - 0.5) ** 2)) < 1e-12`,
      },
      {
        name: "Additional: invariant under uniform additive shift to y_true and current_pred",
        code: `import numpy as np
p1, r1, m1 = gbdt_residual_update([2.0, 4.0], [1.0, 1.0], [2.0, 2.0], 0.5)
p2, r2, m2 = gbdt_residual_update([102.0, 104.0], [101.0, 101.0], [2.0, 2.0], 0.5)
assert np.allclose(r1, r2) and abs(m1 - m2) < 1e-12`,
      },
      {
        name: "Additional: handles tuple inputs without error",
        code: `import numpy as np
p, r, m = gbdt_residual_update((3.0,), (1.0,), (4.0,), 0.5)
assert np.allclose(p, [3.0]) and np.allclose(r, [0.0]) and m == 0.0`,
      },
      {
        name: "Additional: MSE is always nonnegative even for huge errors",
        code: `_, _, m = gbdt_residual_update([1e5], [-1e5], [0.0], 0.1)
assert m >= 0.0`,
      },
      {
        name: "Additional: returned arrays are independent copies",
        code: `import numpy as np
cp = np.array([1.0]); y = np.array([2.0]); tp = np.array([1.0])
p, r, _ = gbdt_residual_update(y, cp, tp, 0.5)
p[0] = -99.0; r[0] = -99.0
assert cp[0] == 1.0 and y[0] == 2.0`,
      },
    ],
    hints: ["next_pred = current_pred + learning_rate * tree_pred, and next_residuals = y_true - next_pred."],
  },
  {
    id: 130,
    title: "Leakage-Free Variance Threshold Selector",
    topic: "Data preparation",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["feature-selection", "leakage", "preprocessing"],
    prerequisites: [4, 29],
    learningGoal: "Filter low-information features using training-set variances without test leakage.",
    prompt: "Constant or nearly constant columns waste compute and add noise to models, yet checking variance across the combined dataset leaks test distribution information into feature selection.\n\nImplement `select_by_variance(X_train, X_test, threshold=0.0)` that computes population column variances (`ddof=0`) on `X_train` only, keeps columns with variance strictly greater than `threshold`, and returns `(X_train_sel, X_test_sel, kept_indices)` without mutating inputs.",
    constraints: ["X_train has shape (n_train, d) and X_test has shape (n_test, d) with d >= 1, n_train >= 1, n_test >= 0.", "Filter using train population variance (ddof=0) strictly greater than threshold.", "Return float64 arrays for X_train_sel, X_test_sel and 1D int array kept_indices."],
    signature: "select_by_variance(X_train, X_test, threshold=0.0)",
    example: "Input:  X_train=[[1.0, 5.0], [1.0, 9.0]], X_test=[[1.0, 3.0]], threshold=0.0\nOutput: (array([[5.0], [9.0]]), array([[3.0]]), array([1]))",
    runSnippet: "select_by_variance([[1.0, 5.0], [1.0, 9.0]], [[2.0, 3.0], [4.0, 7.0]], threshold=0.0)",
    starterCode: `import numpy as np

def select_by_variance(X_train, X_test, threshold=0.0):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def select_by_variance(X_train, X_test, threshold=0.0):
    Xtr = np.asarray(X_train, dtype=float)
    Xte = np.asarray(X_test, dtype=float)
    vars_tr = np.var(Xtr, axis=0, ddof=0)
    kept = np.flatnonzero(vars_tr > float(threshold)).astype(int)
    return Xtr[:, kept].copy(), Xte[:, kept].copy(), kept
`,
    explanation: "Compute np.var(X_train, axis=0, ddof=0), find indices > threshold via np.flatnonzero, and index both splits.",
    complexity: "Time O((n_train + n_test) * d), Space O((n_train + n_test) * k)",
    commonMistakes: ["Computing variances on concatenated X_train and X_test (data leakage).", "Using >= instead of > threshold, leaving zero-variance constant columns when threshold=0.0.", "Using ddof=1, which produces NaN for single-row X_train."],
    tests: [
      {
        name: "Drops constant training columns even if X_test varies",
        code: `import numpy as np
tr, te, idx = select_by_variance([[1.0, 5.0], [1.0, 9.0]], [[0.0, 3.0], [10.0, 4.0]], threshold=0.0)
assert np.array_equal(idx, [1]) and np.allclose(tr, [[5.0], [9.0]]) and np.allclose(te, [[3.0], [4.0]])`,
      },
      {
        name: "Keeps test-constant columns when X_train variance exceeds threshold",
        code: `import numpy as np
tr, te, idx = select_by_variance([[0.0, 1.0], [2.0, 1.0]], [[5.0, 9.0], [5.0, 9.0]], threshold=0.5)
assert np.array_equal(idx, [0]) and np.allclose(te, [[5.0], [5.0]])`,
      },
      {
        name: "Handles empty kept set cleanly",
        code: `import numpy as np
tr, te, idx = select_by_variance([[1.0, 2.0], [1.0, 2.0]], [[3.0, 4.0]], threshold=0.0)
assert tr.shape == (2, 0) and te.shape == (1, 0) and len(idx) == 0`,
      },
      {
        name: "Applies strict greater-than comparison against threshold",
        code: `import numpy as np
# column variance of [0, 2] with ddof=0 is 1.0
tr, te, idx = select_by_variance([[0.0, 0.0], [2.0, 4.0]], [[1.0, 1.0]], threshold=1.0)
assert np.array_equal(idx, [1])`,
      },
      {
        name: "Handles single training row cleanly with ddof=0",
        code: `import numpy as np
tr, te, idx = select_by_variance([[1.0, 2.0]], [[3.0, 4.0]], threshold=0.0)
assert tr.shape == (1, 0) and te.shape == (1, 0)`,
      },
      {
        name: "Handles zero-row test split cleanly",
        code: `import numpy as np
tr, te, idx = select_by_variance([[0.0, 1.0], [2.0, 1.0]], np.empty((0, 2)), threshold=0.0)
assert tr.shape == (2, 1) and te.shape == (0, 1) and np.array_equal(idx, [0])`,
      },
      {
        name: "Preserves original column ordering in kept_indices",
        code: `import numpy as np
_, _, idx = select_by_variance([[0.0, 1.0, 0.0, 2.0], [2.0, 1.0, 4.0, 2.0]], [[0.0, 0.0, 0.0, 0.0]], threshold=0.5)
assert np.array_equal(idx, [0, 2])`,
      },
      {
        name: "Returns independent array copies",
        code: `import numpy as np
Xtr = np.array([[0.0, 1.0], [2.0, 3.0]]); Xte = np.array([[4.0, 5.0]])
tr, te, _ = select_by_variance(Xtr, Xte)
tr[0, 0] = 99.0
assert Xtr[0, 0] == 0.0`,
      },
      {
        name: "Casts integer inputs to float64 and returns integer kept_indices",
        code: `import numpy as np
tr, te, idx = select_by_variance([[0, 1], [2, 1]], [[1, 2]])
assert tr.dtype == np.float64 and te.dtype == np.float64 and np.issubdtype(idx.dtype, np.integer)`,
      },
      {
        name: "Handles negative threshold by keeping zero-variance columns too",
        code: `import numpy as np
tr, te, idx = select_by_variance([[1.0], [1.0]], [[2.0]], threshold=-0.1)
assert np.array_equal(idx, [0]) and tr.shape == (2, 1)`,
      },
      {
        name: "Additional: keeps all columns when all training variances exceed threshold",
        code: `import numpy as np
tr, te, idx = select_by_variance([[0.0, 1.0], [4.0, 5.0]], [[1.0, 2.0]], threshold=0.5)
assert np.array_equal(idx, [0, 1]) and tr.shape == (2, 2) and te.shape == (1, 2)`,
      },
      {
        name: "Additional: variance invariant under column mean shift",
        code: `import numpy as np
_, _, i1 = select_by_variance([[0.0, 5.0], [2.0, 5.0]], [[0.0, 0.0]], 0.5)
_, _, i2 = select_by_variance([[1000.0, -50.0], [1002.0, -50.0]], [[0.0, 0.0]], 0.5)
assert np.array_equal(i1, i2)`,
      },
      {
        name: "Additional: keeps column just above threshold and drops column just below",
        code: `import numpy as np
# col 0 var=1.0, col 1 var=0.25
tr, _, idx = select_by_variance([[0.0, 0.0], [2.0, 1.0]], [[0.0, 0.0]], threshold=0.5)
assert np.array_equal(idx, [0]) and np.allclose(tr, [[0.0], [2.0]])`,
      },
      {
        name: "Additional: scales quadratic sensitivity when threshold changes",
        code: `import numpy as np
_, _, a = select_by_variance([[0.0], [4.0]], [[1.0]], threshold=3.9)
_, _, b = select_by_variance([[0.0], [4.0]], [[1.0]], threshold=4.0)
assert np.array_equal(a, [0]) and len(b) == 0`,
      },
      {
        name: "Additional: does not leak extreme values inside X_test",
        code: `import numpy as np
_, _, idx = select_by_variance([[7.0, 1.0], [7.0, 3.0]], [[1e9, 1.0], [-1e9, 1.0]], threshold=0.0)
assert np.array_equal(idx, [1])`,
      },
      {
        name: "Additional: handles 1D column matrix d=1 cleanly",
        code: `import numpy as np
tr, te, idx = select_by_variance([[1.0], [3.0]], [[2.0]], threshold=0.0)
assert np.array_equal(idx, [0]) and np.allclose(te, [[2.0]])`,
      },
      {
        name: "Additional: preserves row order in both X_train and X_test",
        code: `import numpy as np
tr, te, _ = select_by_variance([[3.0, 1.0], [1.0, 1.0], [2.0, 1.0]], [[9.0, 0.0], [8.0, 0.0]])
assert np.allclose(tr, [[3.0], [1.0], [2.0]]) and np.allclose(te, [[9.0], [8.0]])`,
      },
      {
        name: "Additional: supports negative feature values accurately",
        code: `import numpy as np
tr, _, idx = select_by_variance([[-3.0], [-3.0], [-3.0]], [[0.0]], threshold=0.0)
assert len(idx) == 0 and tr.shape == (3, 0)`,
      },
      {
        name: "Additional: kept_indices is strictly ascending",
        code: `import numpy as np
Xtr = [[0, 1, 0, 1, 0], [0, 3, 2, 1, 5]]
_, _, idx = select_by_variance(Xtr, [[0]*5])
assert list(idx) == [1, 2, 4] and list(idx) == sorted(idx)`,
      },
      {
        name: "Additional: mutating returned X_test_sel does not mutate original X_test",
        code: `import numpy as np
Xte = np.array([[2.0, 3.0]])
_, te, _ = select_by_variance([[0.0, 1.0], [2.0, 3.0]], Xte)
te[0, 0] = -100.0
assert Xte[0, 0] == 2.0`,
      },
    ],
    hints: ["Compute np.var(X_train, axis=0, ddof=0) so threshold=0.0 drops constant columns without NaN on 1-row inputs."],
  },
  {
    id: 131,
    title: "Decision Threshold at Minimum Target Recall",
    topic: "Metrics",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["metrics", "threshold-tuning", "recall"],
    prerequisites: [15, 75],
    learningGoal: "Choose the highest decision threshold guaranteeing a required minimum recall.",
    prompt: "In medical screening or fraud triage, teams often enforce a minimum recall floor (e.g., catching at least 90% of positives) while keeping the probability threshold as high as possible to avoid overwhelming downstream review queues.\n\nUnder the positive prediction rule `y_score >= threshold`, implement `threshold_at_min_recall(y_true, y_score, min_recall)` returning the largest observed score threshold achieving recall `>= min_recall` as a Python float. Raise `ValueError` if `y_true` has no positive labels or `min_recall` is outside `(0, 1]`.",
    constraints: ["y_true has values in {0, 1}; y_score is equal-length finite floats.", "0.0 < min_recall <= 1.0 and sum(y_true) >= 1 (otherwise raise ValueError).", "Consider candidate thresholds from unique values of y_score under rule y_score >= t."],
    signature: "threshold_at_min_recall(y_true, y_score, min_recall)",
    example: "Input:  y_true=[1, 0, 1, 0, 1], y_score=[0.9, 0.8, 0.6, 0.4, 0.2], min_recall=0.6\nOutput: 0.6",
    runSnippet: "threshold_at_min_recall([1, 0, 1, 0, 1], [0.9, 0.8, 0.6, 0.4, 0.2], 0.65)",
    starterCode: `import numpy as np

def threshold_at_min_recall(y_true, y_score, min_recall):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def threshold_at_min_recall(y_true, y_score, min_recall):
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if yt.ndim != 1 or yt.shape != ys.shape or yt.size == 0:
        raise ValueError("Invalid y_true/y_score shapes")
    if not (0.0 < min_recall <= 1.0):
        raise ValueError("min_recall must be in (0, 1]")
    total_pos = int(np.sum(yt == 1))
    if total_pos == 0:
        raise ValueError("y_true must contain at least one positive sample")
    for t in np.unique(ys)[::-1]:
        recall = float(np.sum((ys >= t) & (yt == 1))) / total_pos
        if recall >= float(min_recall) - 1e-12:
            return float(t)
    return float(np.min(ys))
`,
    explanation: "Sort unique scores descending; the first score t where recall(ys >= t) meets min_recall is the largest valid threshold.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Sorting ascending and returning the lowest threshold instead of the highest valid threshold.", "Using strict inequality y_score > t instead of y_score >= t.", "Forgetting to validate empty positives or invalid min_recall."],
    tests: [
      {
        name: "Picks highest threshold reaching target recall",
        code: `assert abs(threshold_at_min_recall([1, 0, 1, 0, 1], [0.9, 0.8, 0.6, 0.4, 0.2], 0.6) - 0.6) < 1e-12`,
      },
      {
        name: "Full recall 1.0 lands on minimum positive score",
        code: `assert abs(threshold_at_min_recall([1, 0, 1, 0], [0.9, 0.95, 0.35, 0.1], 1.0) - 0.35) < 1e-12`,
      },
      {
        name: "Handles exact boundary recall equality cleanly",
        code: `assert abs(threshold_at_min_recall([1, 1, 1, 0], [0.9, 0.5, 0.1, 0.8], 2.0 / 3.0) - 0.5) < 1e-12`,
      },
      {
        name: "Handles tied scores across positives and negatives",
        code: `assert abs(threshold_at_min_recall([1, 0, 1], [0.5, 0.5, 0.5], 0.5) - 0.5) < 1e-12`,
      },
      {
        name: "Supports negative/unbounded logit scores",
        code: `assert abs(threshold_at_min_recall([1, 0, 1], [-1.5, -2.0, 2.0], 0.5) - 2.0) < 1e-12`,
      },
      {
        name: "Supports min_recall near zero by picking highest positive score",
        code: `assert abs(threshold_at_min_recall([0, 1, 1], [0.99, 0.7, 0.3], 0.01) - 0.7) < 1e-12`,
      },
      {
        name: "Raises ValueError when no positives exist",
        code: `try:
    threshold_at_min_recall([0, 0, 0], [0.9, 0.5, 0.1], 0.5)
    assert False
except ValueError:
    pass`,
      },
      {
        name: "Raises ValueError when min_recall is zero or > 1",
        code: `for bad in (0.0, -0.1, 1.01):
    try:
        threshold_at_min_recall([1, 0], [0.8, 0.2], bad)
        assert False
    except ValueError:
        pass`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(threshold_at_min_recall([1, 0], [1, 0], 1.0), float)`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
yt = np.array([1, 0, 1]); ys = np.array([0.8, 0.4, 0.2])
_ = threshold_at_min_recall(yt, ys, 0.5)
assert np.array_equal(yt, [1, 0, 1]) and np.array_equal(ys, [0.8, 0.4, 0.2])`,
      },
      {
        name: "Additional: works cleanly when all samples are positive",
        code: `assert abs(threshold_at_min_recall([1, 1, 1], [0.9, 0.5, 0.2], 0.65) - 0.5) < 1e-12`,
      },
      {
        name: "Additional: returns minimum positive score even if lower negative scores exist when min_recall=1.0",
        code: `assert abs(threshold_at_min_recall([0, 1, 0, 1], [0.1, 0.4, 0.05, 0.8], 1.0) - 0.4) < 1e-12`,
      },
      {
        name: "Additional: monotonic ordering invariant under score permutation",
        code: `t1 = threshold_at_min_recall([1, 0, 1, 0], [0.8, 0.2, 0.4, 0.6], 0.5)
t2 = threshold_at_min_recall([0, 1, 0, 1], [0.6, 0.4, 0.2, 0.8], 0.5)
assert abs(t1 - t2) < 1e-12`,
      },
      {
        name: "Additional: tighter min_recall yields equal or lower threshold",
        code: `yt = [1, 0, 1, 0, 1]; ys = [0.95, 0.7, 0.6, 0.5, 0.2]
t_low = threshold_at_min_recall(yt, ys, 0.34)
t_high = threshold_at_min_recall(yt, ys, 0.99)
assert t_low >= t_high`,
      },
      {
        name: "Additional: raises ValueError on empty arrays or mismatched shapes",
        code: `for a, b in [([], []), ([1, 0], [0.5])]:
    try:
        threshold_at_min_recall(a, b, 0.5)
        assert False
    except ValueError:
        pass`,
      },
      {
        name: "Additional: handles single positive sample accurately",
        code: `assert abs(threshold_at_min_recall([1], [0.73], 1.0) - 0.73) < 1e-12`,
      },
      {
        name: "Additional: returns exact observed score rather than midpoint",
        code: `scores = [0.91, 0.52, 0.13]
t = threshold_at_min_recall([1, 0, 1], scores, 1.0)
assert t in scores and abs(t - 0.13) < 1e-12`,
      },
      {
        name: "Additional: accepts numpy arrays cleanly",
        code: `import numpy as np
t = threshold_at_min_recall(np.array([1, 0, 1]), np.array([0.8, 0.9, 0.3]), 0.5)
assert abs(t - 0.8) < 1e-12`,
      },
      {
        name: "Additional: negative min_recall raises ValueError even with positives present",
        code: `try:
    threshold_at_min_recall([1, 0], [0.9, 0.1], -0.5)
    assert False
except ValueError:
    pass`,
      },
      {
        name: "Additional: recall at returned threshold always satisfies >= min_recall",
        code: `import numpy as np
yt = np.array([1, 0, 1, 1, 0, 1]); ys = np.array([0.9, 0.85, 0.7, 0.4, 0.3, 0.1])
t = threshold_at_min_recall(yt, ys, 0.75)
rec = np.sum((ys >= t) & (yt == 1)) / np.sum(yt == 1)
assert rec >= 0.75 - 1e-12`,
      },
    ],
    hints: ["Scan unique scores from highest to lowest and stop at the first threshold reaching min_recall."],
  },
  {
    id: 132,
    title: "Reciprocal Rank Fusion (RRF)",
    topic: "Metrics",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["retrieval", "ranking", "rag"],
    prerequisites: [73],
    learningGoal: "Fuse heterogeneous retrieval rankings without requiring calibrated raw similarity scores.",
    prompt: "Hybrid search pipelines often combine lexical retrievers like BM25 with dense vector search, whose raw scores live on incompatible scales. Reciprocal Rank Fusion sidesteps score calibration by summing rank-based inverse weights across all result lists.\n\nImplement `reciprocal_rank_fusion(rankings, k=60, top_n=None)` where each list in `rankings` holds document IDs in ranked order (1-based rank `1, 2, ...`) and each document receives score `sum(1.0 / (k + rank))` across lists containing it. Return `[(doc_id, score), ...]` sorted by descending score (breaking ties by ascending `doc_id`), optionally truncated to `top_n`.",
    constraints: ["rankings is a sequence of ranked lists without duplicates inside any single list.", "k >= 0; top_n is None or a positive integer.", "Scores are Python floats; do not mutate rankings."],
    signature: "reciprocal_rank_fusion(rankings, k=60, top_n=None)",
    example: "Input:  rankings=[['d1', 'd2'], ['d2', 'd3']], k=60, top_n=2\nOutput: [('d2', 0.03252247), ('d1', 0.01639344)]",
    runSnippet: "reciprocal_rank_fusion([['d1', 'd2'], ['d2', 'd3']], k=60, top_n=2)",
    starterCode: `def reciprocal_rank_fusion(rankings, k=60, top_n=None):
    raise NotImplementedError
`,
    referenceSolution: `def reciprocal_rank_fusion(rankings, k=60, top_n=None):
    scores = {}
    for lst in rankings:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n] if top_n is not None else ordered
`,
    explanation: "Accumulate 1 / (k + rank) using 1-based enumerate(lst, start=1), sort by (-score, doc_id), and optionally slice to [:top_n].",
    complexity: "Time O(R + D log D), Space O(D)",
    commonMistakes: ["Using 0-based rank instead of 1-based rank.", "Breaking ties nondeterministically instead of ascending doc_id."],
    tests: [
      {
        name: "Fuses multi-retriever rankings with 1-based ranks",
        code: `res = reciprocal_rank_fusion([["d1", "d2"], ["d2", "d3"]], k=60)
assert [d for d, _ in res] == ["d2", "d1", "d3"]
assert abs(res[0][1] - (1/62 + 1/61)) < 1e-12`,
      },
      {
        name: "Applies top_n truncation cleanly",
        code: `res = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b"]], k=0, top_n=2)
assert len(res) == 2 and res[0][0] == "c" and res[1][0] == "a"`,
      },
      {
        name: "Breaks exact ties by ascending doc_id",
        code: `res = reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60)
assert [d for d, _ in res] == ["a", "b"] and abs(res[0][1] - res[1][1]) < 1e-12`,
      },
      {
        name: "Works with integer document IDs",
        code: `res = reciprocal_rank_fusion([[3, 1], [1, 2]], k=10)
assert [d for d, _ in res] == [1, 3, 2]`,
      },
      {
        name: "Handles empty rankings lists gracefully",
        code: `assert reciprocal_rank_fusion([], k=60) == []
assert reciprocal_rank_fusion([[], []], k=60) == []`,
      },
      {
        name: "Handles top_n exceeding total unique documents",
        code: `res = reciprocal_rank_fusion([["x", "y"]], k=60, top_n=10)
assert len(res) == 2`,
      },
      {
        name: "Respects k=0 giving exact reciprocal ranks 1/rank",
        code: `res = reciprocal_rank_fusion([["d1", "d2"]], k=0)
assert abs(res[0][1] - 1.0) < 1e-12 and abs(res[1][1] - 0.5) < 1e-12`,
      },
      {
        name: "Prefers consistently appearing mid-rank items over single-list #1 when k is large",
        code: `res = reciprocal_rank_fusion([["solo", "shared"], ["other", "shared"]], k=60)
assert res[0][0] == "shared"`,
      },
      {
        name: "Returns Python float scores",
        code: `res = reciprocal_rank_fusion([["a"]], k=60)
assert isinstance(res[0][1], float)`,
      },
      {
        name: "Does not mutate input rankings lists",
        code: `r = [["b", "a"], ["c"]]
_ = reciprocal_rank_fusion(r, k=60, top_n=1)
assert r == [["b", "a"], ["c"]]`,
      },
      {
        name: "Additional: single list preserves original ranked order exactly",
        code: `res = reciprocal_rank_fusion([["z", "a", "m"]], k=60)
assert [d for d, _ in res] == ["z", "a", "m"]`,
      },
      {
        name: "Additional: adding duplicate identical rankings scales every RRF score by 2",
        code: `r1 = dict(reciprocal_rank_fusion([["a", "b"]], k=10))
r2 = dict(reciprocal_rank_fusion([["a", "b"], ["a", "b"]], k=10))
assert abs(r2["a"] - 2.0 * r1["a"]) < 1e-12 and abs(r2["b"] - 2.0 * r1["b"]) < 1e-12`,
      },
      {
        name: "Additional: larger k flattens rank differences relatively toward consensus frequency",
        code: `res = reciprocal_rank_fusion([["x", "shared"], ["y", "z", "shared"], ["w", "q", "shared"]], k=60)
assert res[0][0] == "shared"`,
      },
      {
        name: "Additional: ignores empty lists interleaved among populated lists",
        code: `a = reciprocal_rank_fusion([["d1", "d2"]], k=60)
b = reciprocal_rank_fusion([[], ["d1", "d2"], []], k=60)
assert a == b`,
      },
      {
        name: "Additional: disjoint lists merge in alternating tie-broken order",
        code: `res = reciprocal_rank_fusion([["b1", "b2"], ["a1", "a2"]], k=60)
assert [d for d, _ in res] == ["a1", "b1", "a2", "b2"]`,
      },
      {
        name: "Additional: scores strictly positive for all appearing documents",
        code: `res = reciprocal_rank_fusion([["doc1"], ["doc2", "doc3"]], k=60)
assert all(score > 0.0 for _, score in res)`,
      },
      {
        name: "Additional: order of ranking lists does not change output",
        code: `a = reciprocal_rank_fusion([["d1", "d2"], ["d2", "d3"]], k=20)
b = reciprocal_rank_fusion([["d2", "d3"], ["d1", "d2"]], k=20)
assert a == b`,
      },
      {
        name: "Additional: supports tuple doc IDs or string lists identically",
        code: `res = reciprocal_rank_fusion([("docB", "docA"), ("docA",)], k=5)
assert res[0][0] == "docA"`,
      },
      {
        name: "Additional: exact formula verification across 3 lists",
        code: `res = dict(reciprocal_rank_fusion([["a"], ["b", "a"], ["c", "b", "a"]], k=0))
assert abs(res["a"] - (1.0 + 0.5 + 1.0/3.0)) < 1e-12`,
      },
      {
        name: "Additional: mutating returned list does not affect inputs",
        code: `src = [["a", "b"]]
res = reciprocal_rank_fusion(src, k=60)
res.clear()
assert src == [["a", "b"]]`,
      },
    ],
    hints: ["Use enumerate(lst, start=1) and sort with key=lambda item: (-item[1], item[0])."],
  },
  {
    id: 133,
    title: "ElasticNet Subgradient Descent Step",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["elastic-net", "regularization", "optimization"],
    prerequisites: [5, 79],
    learningGoal: "Combine L1 sparsity and L2 shrinkage in a single regularized linear regression step.",
    prompt: "Lasso regression produces sparse models but behaves erratically among highly correlated features, whereas Ridge spreads weights evenly without dropping irrelevant inputs. ElasticNet blends both L1 and L2 penalties to achieve grouped sparsity.\n\nFor objective `J(w, b) = (1/(2n)) * ||Xw + b - y||^2 + l1_reg * ||w||_1 + 0.5 * l2_reg * ||w||_2^2` (with subgradient `sign(0) = 0` and unregularized bias), implement `elastic_net_step(X, y, weights, bias, lr, l1_reg=0.0, l2_reg=0.0)` returning `(weights_next, bias_next)` without mutating inputs.",
    constraints: ["X has shape (n, d) with n >= 1; y has shape (n,); weights has shape (d,).", "l1_reg >= 0.0, l2_reg >= 0.0, lr >= 0.0; subgradient of |w| at 0 equals 0.0.", "Return (weights_next ndarray, float bias_next) without mutating inputs."],
    signature: "elastic_net_step(X, y, weights, bias, lr, l1_reg=0.0, l2_reg=0.0)",
    example: "Input:  X=[[1.0, 2.0]], y=[1.0], weights=[1.0, -2.0], bias=0.0, lr=0.1, l1_reg=0.5, l2_reg=1.0\nOutput: (array([1.05, -1.35]), 0.4)",
    runSnippet: "elastic_net_step([[1.0, 2.0]], [1.0], [1.0, -2.0], 0.0, 0.1, l1_reg=0.5, l2_reg=1.0)",
    starterCode: `import numpy as np

def elastic_net_step(X, y, weights, bias, lr, l1_reg=0.0, l2_reg=0.0):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def elastic_net_step(X, y, weights, bias, lr, l1_reg=0.0, l2_reg=0.0):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    b = float(bias)
    n = X_arr.shape[0]
    err = X_arr @ w + b - y_arr
    dw = (X_arr.T @ err) / n + float(l1_reg) * np.sign(w) + float(l2_reg) * w
    db = float(np.mean(err))
    return w - float(lr) * dw, float(b - float(lr) * db)
`,
    explanation: "Compute residual error X@w + b - y, add L1 subgradient l1_reg * np.sign(w) and L2 gradient l2_reg * w to (X.T @ err)/n, and update weights and unregularized bias.",
    complexity: "Time O(n d), Space O(n + d)",
    commonMistakes: ["Applying L1 or L2 regularization to the bias scalar.", "Using factor 2/n instead of 1/n on the (1/2n) squared-error term.", "Forgetting np.sign(0) == 0 cleanly avoids moving exact-zero weights when data gradient is zero."],
    tests: [
      {
        name: "Matches combined data, L1, and L2 gradients on single sample",
        code: `import numpy as np
w, b = elastic_net_step([[1.0, 2.0]], [1.0], [1.0, -2.0], 0.0, 0.1, l1_reg=0.5, l2_reg=1.0)
# pred=-3, err=-4; dw0=-4+0.5+1=-2.5 -> 1.25; dw1=-8-0.5-2=-10.5 -> -0.95; db=-4 -> 0.4
assert np.allclose(w, [1.25, -0.95]) and abs(b - 0.4) < 1e-12`,
      },
      {
        name: "Reduces to pure L2 Ridge step when l1_reg == 0",
        code: `import numpy as np
w, b = elastic_net_step([[0.0]], [0.0], [2.0], 3.0, 0.25, l1_reg=0.0, l2_reg=2.0)
# err=3 -> dw=4 -> w=1.0; db=3 -> b=2.25
assert np.allclose(w, [1.0]) and abs(b - 2.25) < 1e-12`,
      },
      {
        name: "Leaves zero weight unchanged when data gradient is zero via sign(0)==0",
        code: `import numpy as np
w, b = elastic_net_step([[0.0, 1.0]], [0.0], [0.0, 0.0], 0.0, 0.1, l1_reg=5.0, l2_reg=5.0)
assert np.allclose(w, [0.0, 0.0]) and abs(b - 0.0) < 1e-12`,
      },
      {
        name: "Averages data gradient cleanly across multiple samples",
        code: `import numpy as np
X = np.array([[2.0], [4.0]]); y = np.array([2.0, 4.0])
w, b = elastic_net_step(X, y, [1.0], 0.0, 0.1, l1_reg=1.0, l2_reg=2.0)
# err=0 -> dw=1+2=3 -> w=0.7; db=0
assert np.allclose(w, [0.7]) and abs(b - 0.0) < 1e-12`,
      },
      {
        name: "Reduces to unregularized OLS gradient step when both penalties are zero",
        code: `import numpy as np
w, b = elastic_net_step([[1.0], [3.0]], [3.0, 5.0], [0.0], 0.0, 0.1, l1_reg=0.0, l2_reg=0.0)
# err=[-3,-5], X.T@err/2=(-3-15)/2=-9 -> w=0.9; db=-4 -> b=0.4
assert np.allclose(w, [0.9]) and abs(b - 0.4) < 1e-12`,
      },
      {
        name: "Does not regularize bias even with huge L1 and L2 penalties",
        code: `import numpy as np
w, b = elastic_net_step([[0.0]], [5.0], [0.0], 1.0, 0.1, l1_reg=100.0, l2_reg=100.0)
assert np.allclose(w, [0.0]) and abs(b - 1.4) < 1e-12`,
      },
      {
        name: "Handles zero learning rate cleanly",
        code: `import numpy as np
w, b = elastic_net_step([[1.0]], [2.0], [3.0], 4.0, 0.0, l1_reg=1.0, l2_reg=1.0)
assert np.allclose(w, [3.0]) and abs(b - 4.0) < 1e-12`,
      },
      {
        name: "Works cleanly on higher-dimensional batches",
        code: `import numpy as np
X = np.eye(3); y = np.array([1.0, 2.0, 3.0])
w, b = elastic_net_step(X, y, np.zeros(3), 0.0, 0.3, l1_reg=0.1, l2_reg=0.2)
assert w.shape == (3,) and np.allclose(w, [0.1, 0.2, 0.3])`,
      },
      {
        name: "Returns ndarray weights and Python float bias",
        code: `import numpy as np
w, b = elastic_net_step([[1.0]], [1.0], [0.0], 0.0, 0.1)
assert isinstance(w, np.ndarray) and isinstance(b, float)`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0]]); y = np.array([2.0]); w0 = np.array([3.0])
_, _ = elastic_net_step(X, y, w0, 0.0, 0.1, 0.5, 0.5)
assert np.array_equal(w0, [3.0])`,
      },
      {
        name: "Additional: pure L1 step shrinks weights linearly without L2 decay",
        code: `import numpy as np
w, b = elastic_net_step([[0.0, 0.0]], [0.0], [2.0, -2.0], 0.0, lr=0.1, l1_reg=3.0, l2_reg=0.0)
assert np.allclose(w, [1.7, -1.7]) and abs(b) < 1e-12`,
      },
      {
        name: "Additional: bias moves toward residual mean even when weights stay fixed at zero",
        code: `import numpy as np
w, b = elastic_net_step([[0.0], [0.0]], [4.0, 8.0], [0.0], 0.0, lr=0.5, l1_reg=1.0, l2_reg=1.0)
assert np.allclose(w, [0.0]) and abs(b - 3.0) < 1e-12`,
      },
      {
        name: "Additional: handles correlated collinear features stably under mixed L1+L2",
        code: `import numpy as np
X = np.array([[1.0, 1.0], [-1.0, -1.0]]); y = np.array([2.0, -2.0])
w = np.zeros(2); b = 0.0
for _ in range(25):
    w, b = elastic_net_step(X, y, w, b, lr=0.1, l1_reg=0.05, l2_reg=0.1)
assert abs(w[0] - w[1]) < 1e-12 and w[0] > 0.5`,
      },
      {
        name: "Additional: exact zero prediction error leaves pure regularization gradient",
        code: `import numpy as np
w, b = elastic_net_step([[1.0]], [2.0], [2.0], 0.0, lr=0.1, l1_reg=1.0, l2_reg=0.5)
# err=0; dw = 1.0 + 0.5*2 = 2.0 -> w = 1.8
assert np.allclose(w, [1.8]) and abs(b) < 1e-12`,
      },
      {
        name: "Additional: accepts negative y targets accurately",
        code: `import numpy as np
w, b = elastic_net_step([[1.0]], [-3.0], [0.0], 0.0, lr=0.2, l1_reg=0.0, l2_reg=0.0)
assert np.allclose(w, [-0.6]) and abs(b - (-0.6)) < 1e-12`,
      },
      {
        name: "Additional: integer inputs cast to float64 cleanly",
        code: `import numpy as np
w, b = elastic_net_step([[1]], [2], [1], 0, 1, 0, 0)
assert w.dtype == np.float64 and isinstance(b, float)`,
      },
      {
        name: "Additional: invariant under row reordering in batch",
        code: `import numpy as np
X = np.array([[1.0, 2.0], [-3.0, 0.5], [0.0, 4.0]]); y = np.array([1.0, -2.0, 3.0])
w1, b1 = elastic_net_step(X, y, [0.5, -0.5], 0.2, 0.1, 0.2, 0.3)
w2, b2 = elastic_net_step(X[::-1], y[::-1], [0.5, -0.5], 0.2, 0.1, 0.2, 0.3)
assert np.allclose(w1, w2) and abs(b1 - b2) < 1e-12`,
      },
      {
        name: "Additional: multiple steps stay finite and contract positive weights on zero target",
        code: `import numpy as np
w = np.array([5.0, -5.0]); b = 0.0
for _ in range(20):
    w, b = elastic_net_step(np.zeros((2, 2)), [0.0, 0.0], w, b, 0.05, 0.5, 0.5)
assert np.all(np.abs(w) < 3.0)`,
      },
      {
        name: "Additional: step shrinks parameters even on single zero-feature row with nonzero weight",
        code: `import numpy as np
w, _ = elastic_net_step([[0.0]], [0.0], [-1.0], 0.0, 0.1, 0.5, 1.0)
# dw = -0.5 - 1.0 = -1.5 -> w = -1 + 0.15 = -0.85
assert np.allclose(w, [-0.85])`,
      },
      {
        name: "Additional: output weight array does not alias input weights",
        code: `import numpy as np
w0 = np.array([1.0])
w1, _ = elastic_net_step([[1.0]], [1.0], w0, 0.0, 0.1)
w1[0] = -999.0
assert w0[0] == 1.0`,
      },
    ],
    hints: ["Use np.sign(w) for the L1 subgradient (0 at exact zero) and keep bias unregularized."],
  },
]
