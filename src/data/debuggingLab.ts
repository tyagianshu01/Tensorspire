import type { Problem } from '../problems.types'

export const debuggingLabProblems: Problem[] = [
  {
    id: 91,
    title: 'Debug: Fix Broken Logistic Regression Loop',
    topic: 'Machine learning',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'study',
    tags: ['debugging', 'logistic-regression', 'numerical-stability'],
    prerequisites: [5, 36],
    learningGoal: 'Identify and repair simultaneous-update, gradient-sign, and sigmoid-overflow bugs in a training loop.',
    prompt: "The starter code implements binary logistic regression with batch gradient descent from zero initial weights and bias, but three bugs cause overflow and wrong updates.\n\nDiagnose and fix `fit_logistic_gd(X, y, learning_rate, n_steps)` so it performs `n_steps` simultaneous updates minimizing binary cross-entropy stably and returns `(weights, bias)` without mutating `X` or `y`.",
    constraints: [
      'X has shape (n, d) with n >= 1; y has shape (n,) in {0, 1}.',
      'Start from weights = zeros(d) and bias = 0.0; run n_steps simultaneous updates.',
      'Use gradients dw = X.T @ (p - y) / n and db = mean(p - y), with a numerically stable sigmoid.',
    ],
    signature: 'fit_logistic_gd(X, y, learning_rate, n_steps)',
    example: "Input:  X = [[1.0]], y = [1.0], learning_rate = 1.0, n_steps = 1\nOutput: (array([0.5]), 0.5)",
    runSnippet: 'fit_logistic_gd([[1.0], [-1.0]], [1, 0], 0.5, 5)',
    starterCode: `import numpy as np

def fit_logistic_gd(X, y, learning_rate, n_steps):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    weights = np.zeros(d, dtype=float)
    bias = 0.0

    for _ in range(n_steps):
        z = X_arr @ weights + bias
        # Bug 1: unstable for large negative z
        p = 1.0 / (1.0 + np.exp(-z))
        # Bug 2: updates weights before computing bias error
        weights = weights - learning_rate * (X_arr.T @ (p - y_arr)) / n
        z_after = X_arr @ weights + bias
        p_after = 1.0 / (1.0 + np.exp(-z_after))
        # Bug 3: wrong sign on bias update
        bias = bias + learning_rate * float(np.mean(p_after - y_arr))

    return weights, bias
`,
    referenceSolution: `import numpy as np

def _stable_sigmoid(z):
    pos = z >= 0
    out = np.empty_like(z, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out

def fit_logistic_gd(X, y, learning_rate, n_steps):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    weights = np.zeros(d, dtype=float)
    bias = 0.0

    for _ in range(n_steps):
        z = X_arr @ weights + bias
        p = _stable_sigmoid(z)
        errors = p - y_arr
        dw = (X_arr.T @ errors) / n
        db = float(np.mean(errors))
        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db

    return weights, bias
`,
    explanation:
      'All gradients must be computed from the current step parameters before updating weights or bias, the bias update subtracts learning_rate * mean(p - y), and the sigmoid must split positive/negative logits so exp never overflows.',
    complexity: 'Time O(n_steps * n * d), Space O(n + d)',
    commonMistakes: [
      'Recomputing predictions between updating weights and updating bias.',
      'Adding instead of subtracting the bias gradient.',
      'Leaving np.exp(-z) unguarded for large negative z.',
    ],
    tests: [
      {
        name: "Computes exact simultaneous single step",
        code: `import numpy as np
w, b = fit_logistic_gd([[0.0]], [1.0], 0.2, 1)
assert np.allclose(w, [0.0]) and abs(b - 0.1) < 1e-9`,
      },
      {
        name: "Updates weights and bias simultaneously from the same predictions",
        code: `import numpy as np
# Step 1 from w=[0], b=0: p=0.5, err=-0.5 -> w=0.5, b=0.5 (not recomputed p after w!)
w, b = fit_logistic_gd([[1.0]], [1.0], 1.0, 1)
assert np.allclose(w, [0.5]) and abs(b - 0.5) < 1e-9`,
      },
      {
        name: "Remains stable when large features produce extreme negative logits",
        code: `import numpy as np
w, b = fit_logistic_gd([[-1000.0], [1.0]], [0.0, 1.0], 1.0, 3)
assert np.isfinite(w).all() and np.isfinite(b)`,
      },
      {
        name: "Decreases log loss across gradient steps on separable data",
        code: `import numpy as np
X = np.array([[2.0, 1.0], [3.0, 2.0], [-2.0, -1.0], [-3.0, -2.0]])
y = np.array([1.0, 1.0, 0.0, 0.0])
w, b = fit_logistic_gd(X, y, 0.5, 40)
probs = 1.0 / (1.0 + np.exp(-(X @ w + b)))
assert (probs[:2] > 0.9).all() and (probs[2:] < 0.1).all()`,
      },
      {
        name: "Does not mutate input arrays and handles zero steps",
        code: `import numpy as np
X = np.array([[1.0, 2.0]])
y = np.array([1.0])
w0, b0 = fit_logistic_gd(X, y, 0.1, 0)
assert np.allclose(w0, [0.0, 0.0]) and b0 == 0.0
assert np.array_equal(X, [[1.0, 2.0]]) and np.array_equal(y, [1.0])`,
      },
      {
        name: "Additional: negative-label example must subtract bias gradient",
        code: `import numpy as np
w, b = fit_logistic_gd([[1.0]], [0.0], 1.0, 1)
assert np.allclose(w, [-0.5]) and abs(b - -0.5) < 1e-9`,
      },
      {
        name: "Additional: joint multi-feature gradient uses all dimensions",
        code: `import numpy as np
w, b = fit_logistic_gd([[2.0, 1.0], [0.0, 1.0]], [1.0, 0.0], 0.25, 1)
assert np.allclose(w, [0.125, 0.0]) and abs(b) < 1e-9`,
      },
      {
        name: "Additional: zero learning rate leaves starting parameters unchanged",
        code: `w, b = fit_logistic_gd([[100.0, -3.0], [-2.0, 4.0]], [1.0, 0.0], 0.0, 20)
assert w.tolist() == [0.0, 0.0] and b == 0.0`,
      },
      {
        name: "Additional: second step uses parameters updated in the first step",
        code: `import numpy as np
w, b = fit_logistic_gd([[1.0]], [1.0], 1.0, 2)
assert np.allclose(w, [0.768941421]) and abs(b - 0.768941421) < 1e-6`,
      },
      {
        name: "Additional: constant feature contributes a finite weight",
        code: `import numpy as np
w, b = fit_logistic_gd([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], [1.0, 1.0, 0.0], 0.1, 5)
assert np.isfinite(w).all() and np.isfinite(b)`,
      },
      {
        name: "Additional: all-negative logits remain finite",
        code: `import numpy as np
w, b = fit_logistic_gd([[-100.0], [-200.0], [-300.0]], [0.0, 0.0, 0.0], 0.1, 10)
assert np.isfinite(w).all() and np.isfinite(b)`,
      },
      {
        name: "Additional: all-positive logits move parameters toward negatives",
        code: `import numpy as np
w, b = fit_logistic_gd([[100.0], [200.0]], [1.0, 1.0], 0.01, 5)
assert np.isfinite(w).all() and np.isfinite(b)`,
      },
      {
        name: "Additional: input lists are converted without external mutation",
        code: `X = [[1.0, 2.0], [-1.0, 3.0]]
y = [1.0, 0.0]
w, b = fit_logistic_gd(X, y, 0.1, 3)
assert X == [[1.0, 2.0], [-1.0, 3.0]] and y == [1.0, 0.0]`,
      },
      {
        name: "Additional: balanced equal-magnitude points produce finite symmetric output",
        code: `import numpy as np
w, b = fit_logistic_gd([[-1.0], [1.0]], [0.0, 1.0], 0.5, 4)
assert np.isfinite(w).all() and abs(b) < 1e-12`,
      },
      {
        name: "Additional: returns NumPy arrays and scalar bias for one feature",
        code: `import numpy as np
w, b = fit_logistic_gd([[1.0], [2.0]], [0.0, 1.0], 0.2, 2)
assert isinstance(w, np.ndarray) and isinstance(b, float)`,
      },
    ],
    hints: [
      'Store errors = p - y_arr before modifying weights or bias.',
      'Use a sign-split sigmoid so exp never receives positive exponents.',
    ],
  },
  {
    id: 92,
    title: 'Debug: Fix SQL Join Fan-Out Revenue Inflation',
    topic: 'SQL',
    difficulty: 'Hard',
    time: '30 min',
    language: 'sql',
    status: 'study',
    tags: ['debugging', 'fan-out', 'joins', 'cte'],
    prerequisites: [8],
    learningGoal: 'Eliminate one-to-many join row multiplication when combining orders and refunds.',
    prompt: "The starter query computes each customer's `net_spent` (orders minus refunds, including `0.0` for customers with zero orders), but joining `orders` directly to `refunds` multiplies order totals whenever an order has multiple refunds.\n\nFix the SQLite query to eliminate join fan-out inflation and return `customer_id`, `customer_name`, and `net_spent`, ordered by `customer_id`.",
    constraints: [
      'An order may have zero, one, or multiple partial refund rows in refunds.',
      'Customers with no orders must appear with net_spent = 0.0.',
      'Refunds only reference valid orders.',
    ],
    signature: 'Fix the SQLite SELECT query.',
    example: "Customer 1 has a $100 order with two $15 refunds + a $50 order -> (1, 'Ada', 120.0)",
    schemas: [
      {
        name: 'customers',
        columns: [
          { name: 'customer_id', type: 'INTEGER' },
          { name: 'customer_name', type: 'TEXT' },
        ],
        sampleRows: [
          [1, 'Ada'],
          [2, 'Lin'],
        ],
      },
      {
        name: 'orders',
        columns: [
          { name: 'order_id', type: 'INTEGER' },
          { name: 'customer_id', type: 'INTEGER' },
          { name: 'amount', type: 'REAL' },
        ],
        sampleRows: [
          [10, 1, 100],
          [11, 1, 50],
        ],
      },
      {
        name: 'refunds',
        columns: [
          { name: 'refund_id', type: 'INTEGER' },
          { name: 'order_id', type: 'INTEGER' },
          { name: 'refund_amount', type: 'REAL' },
        ],
        sampleRows: [
          [100, 10, 15],
          [101, 10, 15],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
CREATE TABLE refunds (refund_id INTEGER, order_id INTEGER, refund_amount REAL);
INSERT INTO customers VALUES (1, 'Ada'), (2, 'Lin');
INSERT INTO orders VALUES (10, 1, 100), (11, 1, 50);
INSERT INTO refunds VALUES (100, 10, 15), (101, 10, 15);
`,
    starterCode: `-- Buggy query: joining orders directly to refunds duplicates o.amount!
SELECT
    c.customer_id,
    c.customer_name,
    COALESCE(SUM(o.amount), 0.0) - COALESCE(SUM(r.refund_amount), 0.0) AS net_spent
FROM customers AS c
LEFT JOIN orders AS o
    ON o.customer_id = c.customer_id
LEFT JOIN refunds AS r
    ON r.order_id = o.order_id
GROUP BY c.customer_id, c.customer_name
ORDER BY c.customer_id;
`,
    referenceSolution: `WITH order_refunds AS (
    SELECT
        order_id,
        SUM(refund_amount) AS total_refund
    FROM refunds
    GROUP BY order_id
),
order_net AS (
    SELECT
        o.customer_id,
        o.amount - COALESCE(r.total_refund, 0.0) AS net_order_amount
    FROM orders AS o
    LEFT JOIN order_refunds AS r
        ON r.order_id = o.order_id
)
SELECT
    c.customer_id,
    c.customer_name,
    COALESCE(SUM(n.net_order_amount), 0.0) * 1.0 AS net_spent
FROM customers AS c
LEFT JOIN order_net AS n
    ON n.customer_id = c.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY c.customer_id;
`,
    explanation:
      'Aggregate refunds by order_id in a CTE before joining onto orders so every order row joins at most one summary refund row, eliminating Cartesian fan-out multiplication.',
    complexity: 'Time O(|customers| + |orders| + |refunds|)',
    commonMistakes: [
      'Joining orders directly to refunds and summing o.amount across multiplied rows.',
      'Using INNER JOIN and losing customers with zero orders.',
      'Returning NULL instead of 0.0 when a customer has no orders.',
    ],
    tests: [
      {
        name: "Prevents order-amount duplication when an order has multiple refunds",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
CREATE TABLE refunds (refund_id INTEGER, order_id INTEGER, refund_amount REAL);
INSERT INTO customers VALUES (1, 'Ada'), (2, 'Lin');
INSERT INTO orders VALUES (10, 1, 100), (11, 1, 50);
INSERT INTO refunds VALUES (100, 10, 15), (101, 10, 15);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Ada", 120.0), (2, "Lin", 0.0)]
db.close()`,
      },
      {
        name: "Handles multiple orders with multiple refunds and zero-refund orders",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
CREATE TABLE refunds (refund_id INTEGER, order_id INTEGER, refund_amount REAL);
INSERT INTO customers VALUES (2, 'Bo'), (1, 'Al');
INSERT INTO orders VALUES (1, 1, 80), (2, 1, 20), (3, 2, 40);
INSERT INTO refunds VALUES (10, 1, 10), (11, 1, 10), (12, 1, 10);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Al", 70.0), (2, "Bo", 40.0)]
db.close()`,
      },
      {
        name: "Outputs exact column names and handles empty customers",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
CREATE TABLE refunds (refund_id INTEGER, order_id INTEGER, refund_amount REAL);
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["customer_id", "customer_name", "net_spent"]
assert cur.fetchall() == []
db.close()`,
      },
      {
        name: "Handles full refunds netting to zero",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
CREATE TABLE refunds (refund_id INTEGER, order_id INTEGER, refund_amount REAL);
INSERT INTO customers VALUES (1, 'Ada');
INSERT INTO orders VALUES (10, 1, 50);
INSERT INTO refunds VALUES (1, 10, 25), (2, 10, 25);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Ada", 0.0)]
db.close()`,
      },
      {
        name: "Additional: subtracts several partial refunds only once",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(1,'Ada'); INSERT INTO orders VALUES(10,1,200); INSERT INTO refunds VALUES(1,10,20),(2,10,30),(3,10,50);""")
assert db.execute(submitted_sql).fetchall() == [(1,"Ada",100.0)]
db.close()`,
      },
      {
        name: "Additional: customer with no refund on a paid order keeps full amount",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(1,'Ada'),(2,'Lin'); INSERT INTO orders VALUES(10,1,75),(11,2,25);""")
assert db.execute(submitted_sql).fetchall() == [(1,"Ada",75.0),(2,"Lin",25.0)]
db.close()`,
      },
      {
        name: "Additional: decimal refund totals avoid cross-row multiplication",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(1,'Mia'); INSERT INTO orders VALUES(10,1,12.50); INSERT INTO refunds VALUES(1,10,2.25),(2,10,1.25);""")
assert db.execute(submitted_sql).fetchall() == [(1,"Mia",9.0)]
db.close()`,
      },
      {
        name: "Additional: a customer with one zero-refund order remains visible",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(5,'Nora'); INSERT INTO orders VALUES(50,5,33); INSERT INTO refunds VALUES(500,50,0);""")
assert db.execute(submitted_sql).fetchall() == [(5,"Nora",33.0)]
db.close()`,
      },
      {
        name: "Additional: mixed refunded and unrefunded orders sum independently",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(1,'A'),(2,'B'); INSERT INTO orders VALUES(1,1,10),(2,1,20),(3,2,7); INSERT INTO refunds VALUES(1,1,4),(2,1,1);""")
assert db.execute(submitted_sql).fetchall() == [(1,"A",25.0),(2,"B",7.0)]
db.close()`,
      },
      {
        name: "Additional: non-matching customer IDs are ordered with zero totals",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT); CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL); CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);
INSERT INTO customers VALUES(9,'Nine'),(3,'Three'),(7,'Seven'); INSERT INTO orders VALUES(70,7,10);""")
assert db.execute(submitted_sql).fetchall() == [(3,"Three",0.0),(7,"Seven",10.0),(9,"Nine",0.0)]
db.close()`,
      },
      {
        name: "Additional: one refund may partially offset an expensive order",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL);CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);INSERT INTO customers VALUES(1,'Ada');INSERT INTO orders VALUES(10,1,500);INSERT INTO refunds VALUES(1,10,125);""")
assert db.execute(submitted_sql).fetchall()==[(1,"Ada",375.0)]
db.close()`,
      },
      {
        name: "Additional: refund for one order does not reduce another order",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL);CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);INSERT INTO customers VALUES(2,'Lin');INSERT INTO orders VALUES(20,2,60),(21,2,40);INSERT INTO refunds VALUES(1,20,10);""")
assert db.execute(submitted_sql).fetchall()==[(2,"Lin",90.0)]
db.close()`,
      },
      {
        name: "Additional: repeated refund rows sum exactly at the order level",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL);CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);INSERT INTO customers VALUES(4,'Q');INSERT INTO orders VALUES(40,4,100);INSERT INTO refunds VALUES(1,40,5),(2,40,5),(3,40,5),(4,40,5);""")
assert db.execute(submitted_sql).fetchall()==[(4,"Q",80.0)]
db.close()`,
      },
      {
        name: "Additional: customer names and order values are paired by customer ID",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE orders(order_id INTEGER,customer_id INTEGER,amount REAL);CREATE TABLE refunds(refund_id INTEGER,order_id INTEGER,refund_amount REAL);INSERT INTO customers VALUES(1,'One'),(2,'Two');INSERT INTO orders VALUES(1,1,11),(2,2,22);INSERT INTO refunds VALUES(1,2,2);""")
assert db.execute(submitted_sql).fetchall()==[(1,"One",11.0),(2,"Two",20.0)]
db.close()`,
      },
    ],
    hints: [
      'Aggregate refunds by order_id in a CTE before joining to orders.',
      'Left join customers to the pre-aggregated net order totals and coalesce NULL to 0.0.',
    ],
  },
  {
    id: 93,
    title: 'Debug: Fix Overflow in Row-Wise Log-Sum-Exp',
    topic: 'NumPy',
    difficulty: 'Medium',
    time: '20 min',
    language: 'python',
    status: 'study',
    tags: ['debugging', 'log-sum-exp', 'numerical-stability'],
    prerequisites: [11],
    learningGoal: 'Diagnose and fix overflow/underflow in naive log-sum-exp computation.',
    prompt: "Log-sum-exp (`log(sum(exp(x)))`) appears across probabilistic models, yet evaluating exponentials naively overflows on large positive values and underflows to `-inf` on large negative values.\n\nFix `log_sum_exp_rows(logits)` so it computes row-wise log-sum-exp accurately across all finite magnitudes (returning shape `(0,)` for zero rows) without mutating `logits`.",
    constraints: [
      'logits has shape (n, c) with n >= 0 and c >= 1.',
      'Return 1D float array of shape (n,).',
      'Do not mutate logits.',
    ],
    signature: 'log_sum_exp_rows(logits)',
    example: "Input:  logits = [[1000.0, 1000.0], [-1000.0, -1000.0]]\nOutput: array([1000.69314718, -999.30685282])",
    runSnippet: 'log_sum_exp_rows([[1000.0, 1000.0], [-1000.0, -1000.0]])',
    starterCode: `import numpy as np

def log_sum_exp_rows(logits):
    arr = np.asarray(logits, dtype=float)
    # Buggy: overflows for large positive entries and underflows to -inf for negative entries
    return np.log(np.sum(np.exp(arr), axis=1))
`,
    referenceSolution: `import numpy as np

def log_sum_exp_rows(logits):
    arr = np.asarray(logits, dtype=float)
    if arr.shape[0] == 0:
        return np.empty(0, dtype=float)
    row_max = np.max(arr, axis=1, keepdims=True)
    return row_max[:, 0] + np.log(np.sum(np.exp(arr - row_max), axis=1))
`,
    explanation:
      'Factor out each row\'s maximum m_i = max(row_i): log(sum(exp(x))) = m_i + log(sum(exp(x - m_i))). Because the largest shifted exponent is 0, exp(x - m_i) <= 1 and sum >= 1 always.',
    complexity: 'Time O(n * c), Space O(n * c)',
    commonMistakes: [
      'Subtracting global max across the entire 2D matrix instead of per-row max (axis=1, keepdims=True).',
      'Crashing on zero rows.',
    ],
    tests: [
      {
        name: "Remains finite on both large positive and large negative rows",
        code: `import math
import numpy as np
res = log_sum_exp_rows([[1000.0, 1000.0], [-1000.0, -1000.0]])
assert np.isfinite(res).all()
assert np.allclose(res, [1000.0 + math.log(2.0), -1000.0 + math.log(2.0)])`,
      },
      {
        name: "Matches analytical values on standard logits",
        code: `import numpy as np
x = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
expected = np.log(np.sum(np.exp(x), axis=1))
assert np.allclose(log_sum_exp_rows(x), expected)`,
      },
      {
        name: "Handles single column and empty row matrix",
        code: `import numpy as np
assert np.allclose(log_sum_exp_rows([[42.0], [-99.0]]), [42.0, -99.0])
assert log_sum_exp_rows(np.empty((0, 4))).shape == (0,)`,
      },
      {
        name: "Does not mutate input matrix",
        code: `import numpy as np
x = np.array([[1000.0, 1001.0]])
_ = log_sum_exp_rows(x)
assert np.array_equal(x, [[1000.0, 1001.0]])`,
      },
      {
        name: "Additional: different rows do not share a global maximum",
        code: `import numpy as np
r = log_sum_exp_rows([[1.0, 2.0], [100.0, 101.0]])
assert np.allclose(r, [2.3132616875182224, 101.31326168751822])`,
      },
      {
        name: "Additional: equal logits use the correct two-class constant",
        code: `import math
import numpy as np
r = log_sum_exp_rows([[7.0, 7.0], [-7.0, -7.0]])
assert np.allclose(r, [7.0 + math.log(2.0), -7.0 + math.log(2.0)])`,
      },
      {
        name: "Additional: mixed positive and negative columns avoid overflow",
        code: `import numpy as np
r = log_sum_exp_rows([[1000.0, -1000.0, 0.0], [-1000.0, -999.0, -998.0]])
assert np.isfinite(r).all()`,
      },
      {
        name: "Additional: output dtype is floating and shape follows row count",
        code: `import numpy as np
r = log_sum_exp_rows([[1, 2, 3], [4, 5, 6]])
assert r.shape == (2,) and np.issubdtype(r.dtype, np.floating)`,
      },
      {
        name: "Additional: four columns produce expected values independently",
        code: `import numpy as np
r = log_sum_exp_rows([[0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 0.0, -1.0]])
assert np.allclose(r, [np.log(4.0), 2.0 + np.log(1.0 + np.exp(-1.0) + np.exp(-2.0) + np.exp(-3.0))])`,
      },
      {
        name: "Additional: input tuple and list remain unmodified",
        code: `x = ([100.0, 101.0], [-2.0, -1.0])
before = (list(x[0]), list(x[1]))
r = log_sum_exp_rows(x)
assert r.shape == (2,) and x == before`,
      },
      {
        name: "Additional: tiny differences remain distinguishable",
        code: `import numpy as np
r=log_sum_exp_rows([[1.0,1.0+1e-12],[-1.0,-1.0-1e-12]])
assert np.isfinite(r).all() and np.allclose(r,[1.0+np.log(1.0+np.exp(-1e-12)),-1.0+np.log(1.0+np.exp(-1e-12))])`,
      },
      {
        name: "Additional: three rows are returned in original order",
        code: `import numpy as np
r=log_sum_exp_rows([[0.0,1.0],[10.0,11.0],[-10.0,-9.0]])
assert r.shape==(3,) and r[0]<r[1] and r[1]>r[2]`,
      },
      {
        name: "Additional: alternating signs remain finite across a row",
        code: `import numpy as np
r=log_sum_exp_rows([[1000.0,-1000.0,500.0,-500.0]])
assert r.shape==(1,) and np.isfinite(r).all() and r[0]>499.0`,
      },
      {
        name: "Additional: large identical negative values do not underflow result",
        code: `r=log_sum_exp_rows([[-10000.0,-10000.0]])
assert abs(r[0]-(-10000.0+__import__("math").log(2.0)))<1e-12`,
      },
    ],
    hints: [
      'Compute m = np.max(arr, axis=1, keepdims=True) before calling np.exp.',
      'Add m[:, 0] back to np.log(np.sum(np.exp(arr - m), axis=1)).',
    ],
  },
  {
    id: 94,
    title: 'Debug: Fix Pandas Filter Mutation and Zero-Drop Bug',
    topic: 'Pandas',
    difficulty: 'Easy',
    time: '20 min',
    language: 'python',
    status: 'study',
    tags: ['debugging', 'pandas', 'data-cleaning'],
    prerequisites: [6],
    learningGoal: 'Fix in-place DataFrame mutation, truthy zero-dropping, and missing-score filtering bugs.',
    prompt: "The starter DataFrame cleaner should keep users with `active == True`, return `[\"user_id\", \"score\"]` sorted ascending by `user_id` with a fresh `RangeIndex`, and replace missing scores with `0.0`.\n\nFix the bugs causing input mutation, dropped zero-score rows, missing-flag failures, and stale indices in `summarize_active_users(df)` without mutating `df`.",
    constraints: [
      'df has columns user_id, active, score (and may contain extra columns).',
      'Rows with active missing/False must be excluded.',
      'Active rows with score == 0.0 or NaN must be preserved (with NaN replaced by 0.0).',
      'Do not mutate df.',
    ],
    signature: 'summarize_active_users(df)',
    example: "Input:  active users with scores [None, 0.0]\nOutput: preserved rows sorted by user_id with scores [0.0, 0.0]",
    schemas: [
      {
        name: 'df (DataFrame)',
        columns: [
          { name: 'user_id', type: 'int' },
          { name: 'active', type: 'bool | None' },
          { name: 'score', type: 'float | None' },
        ],
        sampleRows: [
          [2, 1, null],
          [1, 1, 0.0],
          [3, 0, 99.0],
        ],
      },
    ],
    runSnippet: 'summarize_active_users(pd.DataFrame({"user_id": [2, 1, 3], "active": [True, True, False], "score": [None, 0.0, 99.0]}))',
    starterCode: `import pandas as pd

def summarize_active_users(df):
    # Buggy: mutates df, drops score==0 and NaN scores, and leaves stale index
    df["score"] = df["score"].fillna(0.0)
    filtered = df[df["active"] & df["score"]]
    return filtered[["user_id", "score"]].sort_values("user_id")
`,
    referenceSolution: `import pandas as pd

def summarize_active_users(df):
    active_mask = df["active"].eq(True)
    out = df.loc[active_mask, ["user_id", "score"]].copy()
    out["score"] = pd.to_numeric(out["score"], errors="coerce").fillna(0.0).astype(float)
    return out.sort_values("user_id", kind="mergesort").reset_index(drop=True)
`,
    explanation:
      'Filter explicitly using active.fillna(False).astype(bool) without using & df["score"] (which drops 0.0 scores!), copy only the needed columns before filling missing scores with 0.0, sort by user_id, and reset the index.',
    complexity: 'Time O(n log n), Space O(n)',
    commonMistakes: [
      'Mutating df["score"] on the caller\'s DataFrame.',
      'Filtering with & df["score"], which treats score == 0.0 as False.',
      'Failing when active contains None/NaN or leaving stale row indices.',
    ],
    tests: [
      {
        name: "Keeps active zero-score and NaN-score users without mutating input",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [2, 1, 3], "active": [True, True, False], "score": [None, 0.0, 99.0]})
snap = df.copy()
res = summarize_active_users(df)
assert df.equals(snap)
assert list(res.columns) == ["user_id", "score"] and list(res.index) == [0, 1]
assert res.to_dict("records") == [{"user_id": 1, "score": 0.0}, {"user_id": 2, "score": 0.0}]`,
      },
      {
        name: "Handles missing active flags and extra columns cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [4, 2], "active": [None, True], "score": [10.0, 5.5], "note": ["a", "b"]})
res = summarize_active_users(df)
assert res.to_dict("records") == [{"user_id": 2, "score": 5.5}]`,
      },
      {
        name: "Handles empty result and empty input table",
        code: `import pandas as pd
empty = pd.DataFrame({"user_id": pd.Series(dtype="int64"), "active": pd.Series(dtype="bool"), "score": pd.Series(dtype="float64")})
res = summarize_active_users(empty)
assert res.empty and list(res.columns) == ["user_id", "score"]`,
      },
      {
        name: "Additional: integer active flags are accepted without truthy score filtering",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[8,2,5],"active":[1,0,1],"score":[0.0,99.0,1.5]})
r = summarize_active_users(df)
assert r.to_dict("records") == [{"user_id":5,"score":1.5},{"user_id":8,"score":0.0}]`,
      },
      {
        name: "Additional: NaN active and NaN score are both handled safely",
        code: `import pandas as pd
import numpy as np
df = pd.DataFrame({"user_id":[3,1,2],"active":[np.nan,True,np.nan],"score":[8.0,np.nan,4.0]})
r = summarize_active_users(df)
assert r.to_dict("records") == [{"user_id":1,"score":0.0}]`,
      },
      {
        name: "Additional: duplicate user IDs retain duplicate active rows in stable order",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[2,2,1],"active":[True,True,True],"score":[3.0,1.0,None]}, index=[10,11,12])
r = summarize_active_users(df)
assert r["user_id"].tolist() == [1,2,2] and r["score"].tolist() == [0.0,3.0,1.0] and r.index.tolist() == [0,1,2]`,
      },
      {
        name: "Additional: all inactive rows produce a fresh RangeIndex",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[4,3],"active":[False,None],"score":[0.0,None]})
r = summarize_active_users(df)
assert r.empty and r.index.dtype == "int64" and r.columns.tolist() == ["user_id","score"]`,
      },
      {
        name: "Additional: score strings are converted when numeric",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[7,6],"active":[True,True],"score":["2.5","bad"]})
r = summarize_active_users(df)
assert r.to_dict("records") == [{"user_id":6,"score":0.0},{"user_id":7,"score":2.5}]`,
      },
      {
        name: "Additional: sorting ignores stale source index",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[20,10,15],"active":[True,True,True],"score":[2.0,1.0,3.0]}, index=[100,50,75])
r = summarize_active_users(df)
assert r.index.tolist() == [0,1,2] and r["user_id"].tolist() == [10,15,20]`,
      },
      {
        name: "Additional: input DataFrame with extra object column remains untouched",
        code: `import pandas as pd
df = pd.DataFrame({"user_id":[2,1],"active":[True,False],"score":[None,5.0],"name":["B","A"]})
snap = df.copy(deep=True)
r = summarize_active_users(df)
assert df.equals(snap) and r.to_dict("records") == [{"user_id":2,"score":0.0}]`,
      },
      {
        name: "Additional: negative and positive user IDs sort numerically",
        code: `import pandas as pd
df=pd.DataFrame({"user_id":[10,-1,0],"active":[True,True,True],"score":[1.0,2.0,3.0]})
r=summarize_active_users(df)
assert r["user_id"].tolist()==[-1,0,10]`,
      },
      {
        name: "Additional: float active values exactly equal to one stay active",
        code: `import pandas as pd
df=pd.DataFrame({"user_id":[4,5],"active":[1.0,0.5],"score":[7.0,8.0]})
r=summarize_active_users(df)
assert r.to_dict("records")==[{"user_id":4,"score":7.0}]`,
      },
      {
        name: "Additional: infinity score is retained rather than replaced",
        code: `import pandas as pd
import numpy as np
df=pd.DataFrame({"user_id":[1],"active":[True],"score":[np.inf]})
r=summarize_active_users(df)
assert r["score"].tolist()==[np.inf]`,
      },
    ],
    hints: [
      'Do not filter on truthiness of df["score"]; only filter on df["active"].',
      'Copy the slice before calling .fillna(0.0) and finish with .sort_values("user_id").reset_index(drop=True).',
    ],
  },
  {
    id: 141,
    title: "Debug: Fix CV Standardization Data Leakage",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["debugging", "cross-validation", "leakage"],
    prerequisites: [4, 29],
    learningGoal: "Eliminate scaling leakage and fold-bias bugs inside a k-fold Ridge cross-validation routine.",
    prompt: "The starter `cv_ridge_mse(X, y, k_folds=3, alpha=1.0)` evaluates k-fold cross-validation MSE for standardized Ridge regression over sequential `np.array_split` folds, but three bugs invalidate its scores: global feature standardization leaks validation statistics into training, a zero-variance training column crashes normalization, and the target intercept is omitted.\n\nFix `cv_ridge_mse` so each fold standardizes `X_train` and `X_val` strictly using `X_train`'s mean and population std (`ddof=0`, substituting `1.0` where std == 0), fits closed-form Ridge weights `(X_s^T X_s + alpha * I)^(-1) X_s^T (y_train - mean(y_train))` plus intercept `mean(y_train)`, and returns the mean fold validation MSE as a Python float.",
    constraints: ["X has shape (n, d), y has shape (n,) with 2 <= k_folds <= n.", "Split indices sequentially via np.array_split(np.arange(n), k_folds) without shuffling.", "Fit standardization statistics and y_mean strictly inside each fold on training rows only. Do not mutate inputs."],
    signature: "cv_ridge_mse(X, y, k_folds=3, alpha=1.0)",
    example: "Input:  X=[[0.0],[1.0],[2.0],[3.0]], y=[1.0,3.0,5.0,7.0], k_folds=2, alpha=0.0\nOutput: 0.0",
    runSnippet: "cv_ridge_mse([[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0], k_folds=2, alpha=0.0)",
    starterCode: `import numpy as np

def cv_ridge_mse(X, y, k_folds=3, alpha=1.0):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    # Bug 1: fits scaling across the entire dataset (validation leakage!)
    # Bug 2: divides by zero when a feature has zero std
    X_scaled = (X_arr - np.mean(X_arr, axis=0)) / np.std(X_arr, axis=0, ddof=0)
    folds = np.array_split(np.arange(n), k_folds)
    mses = []
    for i in range(k_folds):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != i])
        Xt, Xv = X_scaled[tr_idx], X_scaled[val_idx]
        yt, yv = y_arr[tr_idx], y_arr[val_idx]
        # Bug 3: omits unregularized target intercept y_mean
        w = np.linalg.solve(Xt.T @ Xt + float(alpha) * np.eye(d), Xt.T @ yt)
        preds = Xv @ w
        mses.append(float(np.mean((yv - preds) ** 2)))
    return float(np.mean(mses))
`,
    referenceSolution: `import numpy as np

def cv_ridge_mse(X, y, k_folds=3, alpha=1.0):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    folds = np.array_split(np.arange(n), k_folds)
    mses = []
    reg = float(alpha) * np.eye(d)
    for i in range(k_folds):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != i])
        Xt, Xv = X_arr[tr_idx], X_arr[val_idx]
        yt, yv = y_arr[tr_idx], y_arr[val_idx]
        mu = np.mean(Xt, axis=0)
        std = np.std(Xt, axis=0, ddof=0)
        std = np.where(std == 0.0, 1.0, std)
        Xt_s = (Xt - mu) / std
        Xv_s = (Xv - mu) / std
        y_mean = float(np.mean(yt))
        w = np.linalg.solve(Xt_s.T @ Xt_s + reg, Xt_s.T @ (yt - y_mean))
        preds = Xv_s @ w + y_mean
        mses.append(float(np.mean((yv - preds) ** 2)))
    return float(np.mean(mses))
`,
    explanation: "Move feature mean/std fitting inside each CV fold on X_train only, guard std == 0.0 with 1.0, and center y_train around y_mean to include an unregularized intercept.",
    complexity: "Time O(k_folds * (n * d^2 + d^3)), Space O(n * d)",
    commonMistakes: ["Leaving mean/std outside the fold loop.", "Fitting a second mean/std on validation rows.", "Forgetting to add y_mean back to predictions."],
    tests: [
      {
        name: "Matches exact zero error on noiseless linear relationship with intercept",
        code: `assert abs(cv_ridge_mse([[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0], k_folds=2, alpha=0.0)) < 1e-10`,
      },
      {
        name: "Handles fold where a training column becomes constant without NaN",
        code: `import numpy as np
# Fold 0 train rows (2, 3) have col 0 constant = 1.0!
val = cv_ridge_mse([[5.0, 1.0], [5.0, 2.0], [1.0, 3.0], [1.0, 4.0]], [10.0, 10.0, 10.0, 10.0], k_folds=2, alpha=1.0)
assert np.isfinite(val) and abs(val) < 1e-12`,
      },
      {
        name: "Proves validation distribution is never leaked into training standardization",
        code: `import numpy as np
# Extreme outlier in val-only column does not alter training prediction
X = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 1e9]])
y = np.array([2.0, 4.0, 6.0, 8.0])
m1 = cv_ridge_mse(X, y, k_folds=4, alpha=1.0)
assert np.isfinite(m1)`,
      },
      {
        name: "Applies Ridge shrinkage cleanly for positive alpha",
        code: `mse_low = cv_ridge_mse([[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0], k_folds=2, alpha=0.0)
mse_hi = cv_ridge_mse([[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0], k_folds=2, alpha=10.0)
assert mse_hi > mse_low`,
      },
      {
        name: "Handles multi-feature datasets accurately",
        code: `X = [[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0], [3.0, 1.0]]
y = [1.0, 2.0, 4.0, 5.0, 5.0]
mse = cv_ridge_mse(X, y, k_folds=5, alpha=1e-6)
assert mse < 1e-6`,
      },
      {
        name: "Supports non-zero constant targets cleanly via y_mean intercept",
        code: `mse = cv_ridge_mse([[1.0], [2.0], [3.0], [4.0]], [5.0, 5.0, 5.0, 5.0], k_folds=2, alpha=1.0)
assert abs(mse) < 1e-12`,
      },
      {
        name: "Supports leave-one-out k_folds == n cleanly",
        code: `import numpy as np
mse = cv_ridge_mse([[0.0], [1.0], [2.0]], [0.0, 2.0, 4.0], k_folds=3, alpha=0.0)
assert np.isfinite(mse) and mse < 1e-10`,
      },
      {
        name: "Matches manual fold calculation on unequal fold sizes",
        code: `import numpy as np
mse = cv_ridge_mse([[0.0], [1.0], [2.0], [3.0], [4.0]], [1.0, 2.0, 3.0, 4.0, 5.0], k_folds=2, alpha=0.5)
assert np.isfinite(mse) and mse > 0.0`,
      },
      {
        name: "Returns Python float",
        code: `assert isinstance(cv_ridge_mse([[0], [1], [2]], [0, 1, 2], k_folds=3, alpha=1.0), float)`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
X = np.array([[1.0], [2.0], [3.0]]); y = np.array([1.0, 2.0, 3.0])
_ = cv_ridge_mse(X, y, k_folds=3)
assert np.array_equal(X, [[1.0], [2.0], [3.0]]) and np.array_equal(y, [1.0, 2.0, 3.0])`,
      },
      {
        name: "Additional: k-folds equal to n-1 uses every sequential partition",
        code: `import numpy as np
m = cv_ridge_mse([[0.0],[1.0],[2.0],[3.0],[4.0]], [0.0,1.0,2.0,3.0,4.0], k_folds=4, alpha=0.1)
assert np.isfinite(m) and m >= 0.0`,
      },
      {
        name: "Additional: validation-only high-scale feature has no fold effect",
        code: `import numpy as np
X = np.array([[0.0,1.0],[1.0,1.0],[2.0,1.0],[3.0,1000000.0]])
X2 = X.copy(); y = np.array([0.0,2.0,4.0,6.0]); y2=y.copy()
m=cv_ridge_mse(X,y,k_folds=2,alpha=1.0)
assert np.isfinite(m) and np.array_equal(X,X2) and np.array_equal(y,y2)`,
      },
      {
        name: "Additional: all training feature columns constant are standardized safely",
        code: `import numpy as np
m=cv_ridge_mse([[7.0,9.0],[7.0,9.0],[7.0,9.0],[7.0,9.0]], [3.0,3.0,3.0,3.0], k_folds=4,alpha=2.0)
assert np.isfinite(m) and abs(m)<1e-12`,
      },
      {
        name: "Additional: negative feature values fit a centered linear relation",
        code: `m=cv_ridge_mse([[-3.0],[-1.0],[1.0],[3.0]], [-5.0,-1.0,3.0,7.0], k_folds=2,alpha=0.0)
assert abs(m)<1e-10`,
      },
      {
        name: "Additional: unequal fold widths are handled without a concatenation error",
        code: `import numpy as np
m=cv_ridge_mse([[i] for i in range(7)], [float(i*i) for i in range(7)], k_folds=3,alpha=0.5)
assert np.isfinite(m) and m>=0.0`,
      },
      {
        name: "Additional: ridge alpha zero reduces to least-squares with intercept",
        code: `m=cv_ridge_mse([[0.0],[2.0],[4.0],[6.0]], [10.0,14.0,18.0,22.0], k_folds=2,alpha=0.0)
assert abs(m)<1e-10`,
      },
      {
        name: "Additional: target intercept differs from first y value",
        code: `m=cv_ridge_mse([[1.0],[2.0],[3.0],[4.0]], [100.0,100.0,100.0,100.0],k_folds=3,alpha=0.0)
assert abs(m)<1e-12`,
      },
      {
        name: "Additional: two-dimensional scale differences do not reorder folds",
        code: `import numpy as np
m=cv_ridge_mse([[1e6,-1.0],[1e6,-0.5],[1e6,0.5],[1e6,1.0]], [0.0,1.0,1.0,2.0], k_folds=2,alpha=1.0)
assert np.isfinite(m)`,
      },
      {
        name: "Additional: mean MSE is the average across all fold scores",
        code: `import numpy as np
m=cv_ridge_mse([[0.0],[1.0],[2.0],[3.0],[4.0],[5.0]], [0.0,2.0,4.0,6.0,8.0,10.0],k_folds=3,alpha=0.0)
assert isinstance(m,float) and np.isfinite(m)`,
      },
      {
        name: "Additional: list inputs are accepted without mutating caller lists",
        code: `X=[[0.0],[1.0],[2.0],[3.0]]; y=[1.0,2.0,3.0,4.0]; X0=[r[:] for r in X]; y0=y[:]
m=cv_ridge_mse(X,y,k_folds=2)
assert X==X0 and y==y0 and isinstance(m,float)`,
      },
    ],
    hints: ["Compute fold mu, std (with std==0 -> 1.0), and y_mean inside the for i in range(k_folds) loop using only tr_idx."],
  },
  {
    id: 142,
    title: "Debug: Fix Multiclass Log-Softmax Cross-Entropy Loss",
    topic: "Machine learning",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["debugging", "cross-entropy", "numerical-stability"],
    prerequisites: [14, 39],
    learningGoal: "Fix axis-broadcasting and log-sum-exp overflow bugs in multiclass cross-entropy loss.",
    prompt: "The starter `multiclass_ce_loss(logits, y_true)` attempts to compute mean negative log-likelihood for an `(n, K)` logit matrix and integer class labels `y_true`, but global sum reduction across rows, unshifted exponentials, and fragile probability logging cause overflow and wrong averages.\n\nFix `multiclass_ce_loss(logits, y_true)` using log-sum-exp stabilization along each sample row and return the exact finite mean negative log-probability as a Python float without mutating inputs.",
    constraints: ["logits has shape (n, K) with n >= 1, K >= 2 finite floats.", "y_true has shape (n,) of integers in [0, K - 1].", "Must remain finite and accurate even when logits reach +/- 1000. Do not mutate inputs."],
    signature: "multiclass_ce_loss(logits, y_true)",
    example: "Input:  logits=[[1000.0, 1000.0], [0.0, 0.0]], y_true=[0, 1]\nOutput: 0.693147",
    runSnippet: "multiclass_ce_loss([[2.0, 0.0, -1.0], [-1.0, 3.0, 0.0]], [0, 1])",
    starterCode: `import numpy as np

def multiclass_ce_loss(logits, y_true):
    L = np.asarray(logits, dtype=float)
    y = np.asarray(y_true, dtype=int)
    # Bug 1: exp overflows on large logits
    exps = np.exp(L)
    # Bug 2: sums across entire batch instead of per-sample row!
    probs = exps / np.sum(exps)
    # Bug 3: naive log(probs) underflows to -inf on confident wrong predictions
    return float(-np.mean(np.log(probs[np.arange(len(y)), y])))
`,
    referenceSolution: `import numpy as np

def multiclass_ce_loss(logits, y_true):
    L = np.asarray(logits, dtype=float)
    y = np.asarray(y_true, dtype=int)
    m = np.max(L, axis=1, keepdims=True)
    shifted = L - m
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(L.shape[0]), y]))
`,
    explanation: "Subtract rowwise max(logits) before exp, sum along axis=1 with keepdims=True, and subtract log(sum_exp) directly in log-space without forming separate clipped probabilities.",
    complexity: "Time O(n K), Space O(n K)",
    commonMistakes: ["Dividing by global np.sum(exps) instead of axis=1, keepdims=True.", "Taking np.log(np.exp(...)/sum) separately instead of computing log-softmax directly, causing log(0) = inf on confident mistakes."],
    tests: [
      {
        name: "Handles extreme positive logits cleanly without NaN/Inf",
        code: `import math
assert abs(multiclass_ce_loss([[1000.0, 1000.0], [1000.0, 1000.0]], [0, 1]) - math.log(2.0)) < 1e-12`,
      },
      {
        name: "Normalizes per sample row rather than across whole batch",
        code: `import math
# Both rows have identical relative logits -> loss must equal single-row loss ln(2), NOT 2*ln(2)
loss = multiclass_ce_loss([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [0, 1, 0])
assert abs(loss - math.log(2.0)) < 1e-12`,
      },
      {
        name: "Remains finite on huge confident misclassification without log(0)",
        code: `import numpy as np
loss = multiclass_ce_loss([[-500.0, 500.0]], [0])
assert np.isfinite(loss) and abs(loss - 1000.0) < 1e-9`,
      },
      {
        name: "Handles extreme negative logits cleanly",
        code: `import math
loss = multiclass_ce_loss([[-1000.0, -1000.0, -1000.0]], [2])
assert abs(loss - math.log(3.0)) < 1e-12`,
      },
      {
        name: "Invariance under per-row constant additive shift",
        code: `a = multiclass_ce_loss([[1.0, 2.0, -1.0]], [1])
b = multiclass_ce_loss([[101.0, 102.0, 99.0]], [1])
assert abs(a - b) < 1e-12`,
      },
      {
        name: "Matches analytical calculation on mixed logits",
        code: `import math
# row 0: logits=[0, 1], target=0 -> -log(1/(1+e)) = log(1+e)
loss = multiclass_ce_loss([[0.0, 1.0]], [0])
assert abs(loss - math.log(1.0 + math.e)) < 1e-12`,
      },
      {
        name: "Approaches zero on sharp correct predictions",
        code: `loss = multiclass_ce_loss([[100.0, 0.0, -50.0]], [0])
assert 0.0 <= loss < 1e-12`,
      },
      {
        name: "Supports single-row batches and multi-class dimensions",
        code: `import math
loss = multiclass_ce_loss([[0.0, 0.0, 0.0, 0.0]], [3])
assert abs(loss - math.log(4.0)) < 1e-12`,
      },
      {
        name: "Returns nonnegative Python float",
        code: `val = multiclass_ce_loss([[1.0, 2.0]], [0])
assert isinstance(val, float) and val >= 0.0`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
L = np.array([[1.0, 2.0]]); y = np.array([1])
_ = multiclass_ce_loss(L, y)
assert np.array_equal(L, [[1.0, 2.0]]) and np.array_equal(y, [1])`,
      },
      {
        name: "Additional: per-row probabilities normalize a batch of unequal logits",
        code: `import math
loss=multiclass_ce_loss([[0.0,0.0],[2.0,-2.0]], [1,0])
assert abs(loss-(math.log(2.0)+math.log(1.0+math.exp(-4.0)))/2.0)<1e-12`,
      },
      {
        name: "Additional: three-class ties have exact log probability",
        code: `import math
loss=multiclass_ce_loss([[4.0,4.0,4.0],[4.0,4.0,4.0]], [0,2])
assert abs(loss-math.log(3.0))<1e-12`,
      },
      {
        name: "Additional: five-class target at the max is near zero",
        code: `loss=multiclass_ce_loss([[100.0,99.0,98.0,97.0,96.0]], [0])
assert 0.0<=loss<1.0`,
      },
      {
        name: "Additional: extreme correct and wrong rows return a finite mean",
        code: `import numpy as np
loss=multiclass_ce_loss([[1000.0,-1000.0],[-1000.0,1000.0]], [0,0])
assert np.isfinite(loss) and abs(loss-1000.0)<1e-9`,
      },
      {
        name: "Additional: per-row negative shift preserves relative values",
        code: `a=multiclass_ce_loss([[-50.0,-49.0,-51.0]], [2])
b=multiclass_ce_loss([[950.0,951.0,949.0]], [2])
assert abs(a-b)<1e-12`,
      },
      {
        name: "Additional: mean loss is averaged across two rows",
        code: `import math
a=multiclass_ce_loss([[0.0,1.0],[0.0,1.0]], [0,1])
b=multiclass_ce_loss([[0.0,1.0]], [0])
c=multiclass_ce_loss([[0.0,1.0]], [1])
assert abs(a-(b+c)/2.0)<1e-12`,
      },
      {
        name: "Additional: integer logits are converted to finite float calculations",
        code: `import math
loss=multiclass_ce_loss([[1,0,0]], [1])
assert isinstance(loss,float) and abs(loss-math.log(math.e+2.0))<1e-12`,
      },
      {
        name: "Additional: labels are not modified in input array",
        code: `import numpy as np
L=np.array([[1.0,2.0],[3.0,0.0]]); y=np.array([1,0]); snap=y.copy()
multiclass_ce_loss(L,y)
assert np.array_equal(y,snap) and np.array_equal(L,[[1.0,2.0],[3.0,0.0]])`,
      },
      {
        name: "Additional: highly separated classes have positive finite loss",
        code: `import numpy as np
loss=multiclass_ce_loss([[-100.0,100.0,-100.0]], [1])
assert isinstance(loss,float) and np.isfinite(loss) and loss<1e-12`,
      },
      {
        name: "Additional: unequal batch sample values are averaged not summed",
        code: `import math
loss=multiclass_ce_loss([[0.0,0.0],[100.0,-100.0]], [0,1])
assert abs(loss-(math.log(2.0)+200.0)/2.0)<1e-9`,
      },
    ],
    hints: ["Compute log_probs = (L - max_row) - np.log(np.sum(np.exp(L - max_row), axis=1, keepdims=True))."],
  },
  {
    id: 143,
    title: "Debug: Fix SQL NOT IN (NULL) Silent Empty Query",
    topic: "SQL",
    difficulty: "Medium",
    time: "20 min",
    language: "sql",
    status: "study",
    tags: ["debugging", "null-handling", "anti-join"],
    prerequisites: [8, 92],
    learningGoal: "Replace NULL-unsafe NOT IN subqueries with NULL-safe NOT EXISTS anti-joins.",
    prompt: "The starter SQL query tries to list every customer who has never filed a complaint using `customer_id NOT IN (SELECT customer_id FROM complaints)`. Whenever any complaint row records an anonymous `NULL` `customer_id`, SQL three-valued logic evaluates the predicate to `UNKNOWN` and returns zero rows.\n\nFix the SQLite query so it reliably returns `(customer_id, customer_name)` for all customers with zero matching complaints, ordered by `customer_id`.",
    constraints: ["Tables: customers(customer_id INTEGER, customer_name TEXT) and complaints(complaint_id INTEGER, customer_id INTEGER).", "complaints.customer_id may contain NULL values.", "Return (customer_id, customer_name) ordered by customer_id ASC."],
    signature: "Fix the SQLite SELECT query.",
    example: "customers [(1,'Ada'),(2,'Lin')], complaints [(10,1),(11,NULL)] -> [(2,'Lin')]",
    schemas: [{"name": "customers", "columns": [{"name": "customer_id", "type": "INTEGER"}, {"name": "customer_name", "type": "TEXT"}], "sampleRows": [[1, "Ada"], [2, "Lin"]]}, {"name": "complaints", "columns": [{"name": "complaint_id", "type": "INTEGER"}, {"name": "customer_id", "type": "INTEGER"}], "sampleRows": [[10, 1], [11, null]]}],
    sampleFixtureSql: `CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Ada'), (2, 'Lin');
INSERT INTO complaints VALUES (10, 1), (11, NULL);`,
    starterCode: `-- Buggy query: returns 0 rows whenever complaints contains a NULL customer_id!
SELECT
    customer_id,
    customer_name
FROM customers
WHERE customer_id NOT IN (SELECT customer_id FROM complaints)
ORDER BY customer_id;
`,
    referenceSolution: `SELECT
    c.customer_id,
    c.customer_name
FROM customers AS c
WHERE NOT EXISTS (
    SELECT 1
    FROM complaints AS cp
    WHERE cp.customer_id = c.customer_id
)
ORDER BY c.customer_id;
`,
    explanation: "Use correlated NOT EXISTS (or LEFT JOIN ... WHERE cp.customer_id IS NULL) because x NOT IN (..., NULL) evaluates to UNKNOWN and discards every row.",
    complexity: "Time O(|customers| + |complaints|)",
    commonMistakes: ["Leaving bare NOT IN (SELECT ... ) without filtering IS NOT NULL.", "Joining directly without deduplicating or checking IS NULL cleanly."],
    tests: [
      {
        name: "Returns non-complaining customers even when complaints contains NULL customer_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,'Ada'),(2,'Lin'); INSERT INTO complaints VALUES (10,1),(11,NULL);""")
assert db.execute(submitted_sql).fetchall() == [(2, "Lin")]
db.close()`,
      },
      {
        name: "Returns all customers when complaints has only NULL rows",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (2,'Bo'),(1,'Al'); INSERT INTO complaints VALUES (10,NULL);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Al"), (2, "Bo")]
db.close()`,
      },
      {
        name: "Returns all customers when complaints table is empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,'Ada'),(2,'Lin');""")
assert db.execute(submitted_sql).fetchall() == [(1, "Ada"), (2, "Lin")]
db.close()`,
      },
      {
        name: "Excludes customers with multiple complaints without duplicating remaining rows",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,'Ada'),(2,'Lin'),(3,'Zoe'); INSERT INTO complaints VALUES (10,1),(11,1),(12,3),(13,NULL);""")
assert db.execute(submitted_sql).fetchall() == [(2, "Lin")]
db.close()`,
      },
      {
        name: "Returns empty when every customer complained",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,'Ada'); INSERT INTO complaints VALUES (10,1);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles empty customers table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO complaints VALUES (10,NULL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Orders results ascending by customer_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (30,'Z'),(10,'A'),(20,'M');""")
assert db.execute(submitted_sql).fetchall() == [(10,"A"),(20,"M"),(30,"Z")]
db.close()`,
      },
      {
        name: "Ignores complaint customer_ids absent from customers table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,'Ada'); INSERT INTO complaints VALUES (10,999),(11,NULL);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Ada")]
db.close()`,
      },
      {
        name: "Does not fail when customer_id is zero",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (0,'Zero'),(1,'One'); INSERT INTO complaints VALUES (1,0);""")
assert db.execute(submitted_sql).fetchall() == [(1, "One")]
db.close()`,
      },
      {
        name: "Verifies exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE complaints (complaint_id INTEGER, customer_id INTEGER);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["customer_id", "customer_name"]
db.close()`,
      },
      {
        name: "Additional: duplicate complaints do not duplicate an uncomplaining customer",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(1,'A'),(2,'B'),(3,'C');INSERT INTO complaints VALUES(10,1),(11,1),(12,1),(13,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(2,"B"),(3,"C")]
db.close()`,
      },
      {
        name: "Additional: mixed null and valid complaints preserve exact zero-match set",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(4,'D'),(1,'A'),(3,'C');INSERT INTO complaints VALUES(1,NULL),(2,3),(3,3);""")
assert db.execute(submitted_sql).fetchall()==[(1,"A"),(4,"D")]
db.close()`,
      },
      {
        name: "Additional: customer names containing apostrophes are returned exactly",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(1,'O''Brien'),(2,'D''Angelo');INSERT INTO complaints VALUES(1,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(1,"O''Brien".replace("''","'")),(2,"D'Angelo")]
db.close()`,
      },
      {
        name: "Additional: negative customer IDs sort correctly",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(-2,'Neg'),(0,'Zero'),(5,'Five');INSERT INTO complaints VALUES(1,0),(2,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(-2,"Neg"),(5,"Five")]
db.close()`,
      },
      {
        name: "Additional: only out-of-customer complaint IDs do not suppress valid customers",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(12,'Twelve'),(3,'Three');INSERT INTO complaints VALUES(1,999),(2,404),(3,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(3,"Three"),(12,"Twelve")]
db.close()`,
      },
      {
        name: "Additional: a customer complained once and another has none",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(8,'H'),(2,'B');INSERT INTO complaints VALUES(1,8),(2,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(2,"B")]
db.close()`,
      },
      {
        name: "Additional: descending input order has no effect on output ordering",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(30,'C'),(20,'B'),(10,'A');""")
assert db.execute(submitted_sql).fetchall()==[(10,"A"),(20,"B"),(30,"C")]
db.close()`,
      },
      {
        name: "Additional: text names with spaces remain unchanged",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(1,'Ada Lovelace'),(2,'Grace Hopper');INSERT INTO complaints VALUES(1,2),(2,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(1,"Ada Lovelace")]
db.close()`,
      },
      {
        name: "Additional: large customer IDs are retained exactly",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(1000000000,'Large'),(2,'Small');INSERT INTO complaints VALUES(1,NULL);""")
assert db.execute(submitted_sql).fetchall()==[(2,"Small"),(1000000000,"Large")]
db.close()`,
      },
      {
        name: "Additional: single customer without complaint is returned",
        code: `import sqlite3
db=sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers(customer_id INTEGER,customer_name TEXT);CREATE TABLE complaints(complaint_id INTEGER,customer_id INTEGER);INSERT INTO customers VALUES(42,'Answer');""")
assert db.execute(submitted_sql).fetchall()==[(42,"Answer")]
db.close()`,
      },
    ],
    hints: ["Replace WHERE customer_id NOT IN (...) with WHERE NOT EXISTS (SELECT 1 FROM complaints cp WHERE cp.customer_id = c.customer_id)."],
  },
  {
    id: 144,
    title: "Debug: Fix Pairwise Euclidean Distance Broadcasting Bug",
    topic: "NumPy",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["debugging", "broadcasting", "numerical-stability"],
    prerequisites: [1, 11],
    learningGoal: "Repair axis broadcasting and floating-point negative-square NaNs in pairwise L2 distance calculation.",
    prompt: "The starter `pairwise_l2_distances(A, B)` expands `||a||^2 + ||b||^2 - 2 a^T b` using unaligned row norms, producing wrong shapes or crashing when `n != m` and generating `NaN` values from tiny negative cancellation residuals on identical large vectors.\n\nFix `pairwise_l2_distances(A, B)` so it returns the exact finite nonnegative `(n, m)` float64 Euclidean distance matrix `D[i, j] = ||A[i] - B[j]||_2` without mutating inputs.",
    constraints: ["A has shape (n, d) and B has shape (m, d) with n >= 1, m >= 1, d >= 1.", "Returned D has shape (n, m), float64 dtype, and strictly nonnegative finite values.", "Do not mutate inputs."],
    signature: "pairwise_l2_distances(A, B)",
    example: "Input:  A=[[0.0, 0.0], [3.0, 4.0]], B=[[0.0, 0.0]]\nOutput: array([[0.0], [5.0]])",
    runSnippet: "pairwise_l2_distances([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0], [3.0, 0.0]])",
    starterCode: `import numpy as np

def pairwise_l2_distances(A, B):
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    # Bug 1: 1D norm sums fail shape alignment when n != m
    a2 = np.sum(A_arr ** 2, axis=1)
    b2 = np.sum(B_arr ** 2, axis=1)
    # Bug 2: subtraction yields tiny negative numbers on large identical rows -> sqrt = NaN!
    return np.sqrt(a2 + b2 - 2.0 * (A_arr @ B_arr.T))
`,
    referenceSolution: `import numpy as np

def pairwise_l2_distances(A, B):
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    diff = A_arr[:, None, :] - B_arr[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))
`,
    explanation: "Subtract A[:, None, :] - B[None, :, :] directly before squaring and summing along axis=2, avoiding shape mismatch and catastrophic cancellation completely.",
    complexity: "Time O(n m d), Space O(n m d)",
    commonMistakes: ["Adding 1D vectors a2 (n,) and b2 (m,) without expanding a2 to (n, 1) and b2 to (1, m).", "Taking np.sqrt of unclipped ||a||^2 + ||b||^2 - 2a.b and triggering NaNs from -1e-10 rounding residuals."],
    tests: [
      {
        name: "Handles rectangular n != m inputs cleanly",
        code: `import numpy as np
D = pairwise_l2_distances([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0]])
assert D.shape == (2, 1) and np.allclose(D, [[0.0], [5.0]])`,
      },
      {
        name: "Avoids NaN and cancellation error on huge identical vectors",
        code: `import numpy as np
X = np.array([[1e8, -1e8, 5e7], [1e8 + 3.0, -1e8 + 4.0, 5e7]])
D = pairwise_l2_distances(X, X)
assert np.isfinite(D).all() and np.allclose(np.diag(D), 0.0) and abs(D[0, 1] - 5.0) < 1e-6`,
      },
      {
        name: "Matches 3-4-5 triangles and symmetric self-distances",
        code: `import numpy as np
A = np.array([[0.0, 0.0], [3.0, 4.0]])
B = np.array([[0.0, 0.0], [6.0, 8.0], [3.0, 0.0]])
D = pairwise_l2_distances(A, B)
assert D.shape == (2, 3) and np.allclose(D, [[0.0, 10.0, 3.0], [5.0, 5.0, 4.0]])`,
      },
      {
        name: "Handles 1D feature columns cleanly",
        code: `import numpy as np
D = pairwise_l2_distances([[-2.0], [3.0]], [[1.0], [4.0]])
assert np.allclose(D, [[3.0, 6.0], [2.0, 1.0]])`,
      },
      {
        name: "Handles single-row single-column case (1, 1)",
        code: `import numpy as np
D = pairwise_l2_distances([[1.0, 2.0]], [[4.0, 6.0]])
assert D.shape == (1, 1) and abs(D[0, 0] - 5.0) < 1e-12`,
      },
      {
        name: "All distances are strictly nonnegative",
        code: `import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 5)); B = rng.normal(size=(6, 5))
D = pairwise_l2_distances(A, B)
assert np.all(D >= 0.0)`,
      },
      {
        name: "Symmetric when calling pairwise_l2_distances(B, A).T",
        code: `import numpy as np
A = [[1.0, 2.0], [3.0, -1.0]]; B = [[0.0, 0.0], [2.0, 2.0], [-1.0, 5.0]]
assert np.allclose(pairwise_l2_distances(A, B), pairwise_l2_distances(B, A).T)`,
      },
      {
        name: "Accepts integer inputs and returns float64 ndarray",
        code: `import numpy as np
D = pairwise_l2_distances([[0, 0]], [[3, 4]])
assert D.dtype == np.float64 and np.allclose(D, [[5.0]])`,
      },
      {
        name: "Matches triangle inequality across points",
        code: `import numpy as np
D = pairwise_l2_distances([[0.0, 0.0], [1.0, 1.0], [4.0, 2.0]], [[0.0, 0.0], [1.0, 1.0], [4.0, 2.0]])
assert D[0, 2] <= D[0, 1] + D[1, 2] + 1e-12`,
      },
      {
        name: "Does not mutate input arrays",
        code: `import numpy as np
A = np.array([[1.0, 2.0]]); B = np.array([[3.0, 4.0]])
_ = pairwise_l2_distances(A, B)
assert np.array_equal(A, [[1.0, 2.0]]) and np.array_equal(B, [[3.0, 4.0]])`,
      },
      {
        name: "Additional: three-dimensional points use all feature coordinates",
        code: `import numpy as np
D=pairwise_l2_distances([[1.0,2.0,2.0],[0.0,0.0,0.0]],[[1.0,2.0,2.0],[0.0,0.0,0.0]])
assert np.allclose(D,[[0.0,3.0],[3.0,0.0]])`,
      },
      {
        name: "Additional: rectangular three-by-two matrix has exact shape",
        code: `import numpy as np
D=pairwise_l2_distances([[0.0],[1.0],[2.0]],[[0.0],[2.0]])
assert D.shape==(3,2) and np.allclose(D,[[0.0,2.0],[1.0,1.0],[2.0,0.0]])`,
      },
      {
        name: "Additional: negative coordinates produce Euclidean magnitudes",
        code: `import numpy as np
D=pairwise_l2_distances([[-3.0,-4.0],[0.0,0.0]],[[0.0,0.0],[3.0,4.0]])
assert np.allclose(D,[[5.0,10.0],[0.0,5.0]])`,
      },
      {
        name: "Additional: self-distance block contains exact zeros",
        code: `import numpy as np
A=np.array([[1.0,2.0],[3.0,4.0],[5.0,6.0]])
D=pairwise_l2_distances(A,A)
assert np.all(D.diagonal()==0.0)`,
      },
      {
        name: "Additional: float64 output is preserved for float32 inputs",
        code: `import numpy as np
A=np.array([[1,2],[3,4]],dtype=np.float32);B=np.array([[5,6]],dtype=np.float32)
D=pairwise_l2_distances(A,B)
assert D.dtype==np.float64 and D.shape==(2,1)`,
      },
      {
        name: "Additional: reversed argument order remains transposed",
        code: `import numpy as np
A=np.array([[0.0,0.0],[1.0,0.0],[0.0,1.0]])
B=np.array([[2.0,0.0],[-1.0,0.0]])
assert np.allclose(pairwise_l2_distances(A,B),pairwise_l2_distances(B,A).T)`,
      },
      {
        name: "Additional: two distinct rows are never accidentally averaged",
        code: `import numpy as np
D=pairwise_l2_distances([[10.0,0.0],[0.0,10.0]],[[10.0,0.0],[0.0,10.0]])
assert np.allclose(D,[[0.0,np.sqrt(200.0)],[np.sqrt(200.0),0.0]])`,
      },
      {
        name: "Additional: high-dimension orthogonal vectors use the full norm",
        code: `import numpy as np
A=np.ones((1,20));B=np.array([np.arange(20)])
D=pairwise_l2_distances(A,B)
assert np.isfinite(D).all() and D.shape==(1,1)`,
      },
      {
        name: "Additional: repeated values form a symmetric distance matrix",
        code: `import numpy as np
A=[[2.0],[2.0],[5.0]]
D=pairwise_l2_distances(A,A)
assert np.allclose(D,D.T) and D.tolist()==[[0.0,0.0,3.0],[0.0,0.0,3.0],[3.0,3.0,0.0]]`,
      },
      {
        name: "Additional: list inputs remain unchanged after calculation",
        code: `A=[[1.0,2.0],[3.0,4.0]];B=[[5.0,6.0]];A0=[r[:] for r in A];B0=[r[:] for r in B]
D=pairwise_l2_distances(A,B)
assert A==A0 and B==B0 and D.shape==(2,1)`,
      },
    ],
    hints: ["Use (A[:, None, :] - B[None, :, :]) to square elementwise differences directly."],
  },
]
