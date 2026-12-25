import type { Problem } from '../problems.types'

export const pandasSqlProblems: Problem[] = [
  {
    id: 3,
    title: 'Group and Aggregate a DataFrame',
    topic: 'Pandas',
    difficulty: 'Easy',
    time: '20 min',
    language: 'python',
    status: 'preview',
    tags: ['groupby', 'aggregation', 'sorting'],
    prerequisites: [],
    learningGoal: 'Aggregate grouped totals cleanly into a sorted DataFrame with expected column names.',
    prompt: "Summarizing transaction logs by product category is a core tabular aggregation step in analytics pipelines.\n\nWrite `revenue_by_category(orders)` for a DataFrame with `category` and `amount` columns, returning a new DataFrame with columns `[\"category\", \"revenue\"]` sorted ascending by `category` and a clean `RangeIndex`. Handle empty inputs cleanly without mutating `orders`.",
    constraints: [
      'orders contains category and amount columns and may contain extra columns.',
      'Categories with zero total revenue must be retained.',
      'Empty input returns an empty DataFrame with ["category", "revenue"] columns.',
    ],
    signature: 'revenue_by_category(orders)',
    example: "Input:  orders = DataFrame({'category': ['toys', 'books', 'books'], 'amount': [5, 12, 8]})\nOutput: DataFrame({'category': ['books', 'toys'], 'revenue': [20, 5]})",
    schemas: [
      {
        name: 'orders (DataFrame)',
        columns: [
          { name: 'category', type: 'str' },
          { name: 'amount', type: 'int | float' },
        ],
        sampleRows: [
          ['toys', 5],
          ['books', 12],
          ['books', 8],
        ],
      },
    ],
    runSnippet: 'revenue_by_category(pd.DataFrame({"category": ["toys", "books", "books"], "amount": [5, 12, 8]}))',
    starterCode: `import pandas as pd

def revenue_by_category(orders):
    # Return a DataFrame with category and revenue columns.
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def revenue_by_category(orders):
    if orders.empty:
        return pd.DataFrame({
            "category": pd.Series(dtype=orders["category"].dtype),
            "revenue": pd.Series(dtype="float64"),
        })
    grouped = (
        orders.groupby("category", as_index=False, sort=True)["amount"]
        .sum()
        .rename(columns={"amount": "revenue"})
        .sort_values("category", kind="mergesort")
        .reset_index(drop=True)
    )
    return grouped[["category", "revenue"]]
`,
    explanation:
      'Group by category with as_index=False, select only the amount column so extra columns are dropped, rename amount to revenue, and sort explicitly by category.',
    complexity: 'Time O(n + G log G), Space O(G)',
    commonMistakes: [
      'Forgetting as_index=False or reset_index(), leaving category as the index.',
      'Keeping extra numeric columns like order_id when summing the whole DataFrame.',
      'Relying on insertion order instead of sorting by category.',
    ],
    tests: [
      {
        name: "Aggregates categories and returns sorted rows",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["toys", "books", "books"], "amount": [5, 12, 8]})
result = revenue_by_category(orders)
assert list(result.columns) == ["category", "revenue"]
assert result.to_dict("records") == [
    {"category": "books", "revenue": 20},
    {"category": "toys", "revenue": 5},
]`,
      },
      {
        name: "Returns the expected columns for an empty table",
        code: `import pandas as pd
empty_orders = pd.DataFrame({"category": [], "amount": []})
empty_result = revenue_by_category(empty_orders)
assert list(empty_result.columns) == ["category", "revenue"]
assert empty_result.empty`,
      },
      {
        name: "Uses a clean RangeIndex instead of category as index",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["toys", "books", "books"], "amount": [5, 12, 8]})
result = revenue_by_category(orders)
assert list(result.index) == [0, 1]
assert "category" in result.columns`,
      },
      {
        name: "Handles a single row and single category",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["music"], "amount": [15.5]})
result = revenue_by_category(orders)
assert result.to_dict("records") == [{"category": "music", "revenue": 15.5}]`,
      },
      {
        name: "Sums floating-point amounts accurately",
        code: `import numpy as np
import pandas as pd
orders = pd.DataFrame({"category": ["b", "a", "a"], "amount": [3.5, 1.25, 2.75]})
result = revenue_by_category(orders)
assert list(result["category"]) == ["a", "b"]
assert np.allclose(result["revenue"], [4.0, 3.5])`,
      },
      {
        name: "Handles zero and negative amounts such as refunds",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["books", "books", "games"], "amount": [10, -10, 0]})
result = revenue_by_category(orders)
assert result.to_dict("records") == [
    {"category": "books", "revenue": 0},
    {"category": "games", "revenue": 0},
]`,
      },
      {
        name: "Drops unrelated numeric and string columns",
        code: `import pandas as pd
orders = pd.DataFrame({
    "order_id": [1, 2, 3],
    "category": ["b", "a", "b"],
    "customer": ["x", "y", "z"],
    "amount": [10, 5, 15],
})
result = revenue_by_category(orders)
assert list(result.columns) == ["category", "revenue"]
assert result.to_dict("records") == [
    {"category": "a", "revenue": 5},
    {"category": "b", "revenue": 25},
]`,
      },
      {
        name: "Ignores non-default row indices on input",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["c", "a", "c"], "amount": [1, 2, 3]}, index=[100, 200, 300])
result = revenue_by_category(orders)
assert list(result.index) == [0, 1]
assert result.to_dict("records") == [
    {"category": "a", "revenue": 2},
    {"category": "c", "revenue": 4},
]`,
      },
      {
        name: "Treats missing amount values as zero in sums",
        code: `import numpy as np
import pandas as pd
orders = pd.DataFrame({"category": ["a", "a", "b"], "amount": [10.0, np.nan, np.nan]})
result = revenue_by_category(orders)
assert result.to_dict("records") == [
    {"category": "a", "revenue": 10.0},
    {"category": "b", "revenue": 0.0},
]`,
      },
      {
        name: "Sorts categories lexicographically regardless of input order",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["zeta", "alpha", "mid", "alpha"], "amount": [1, 2, 3, 4]})
result = revenue_by_category(orders)
assert list(result["category"]) == ["alpha", "mid", "zeta"]
assert list(result["revenue"]) == [6, 3, 1]`,
      },
      {
        name: "Does not mutate the input DataFrame",
        code: `import pandas as pd
orders = pd.DataFrame({"category": ["b", "a"], "amount": [2, 3]})
snapshot = orders.copy()
_ = revenue_by_category(orders)
assert orders.equals(snapshot)`,
      },
      {
        name: "Aggregates a 1000-row table across 50 categories",
        code: `import pandas as pd
orders = pd.DataFrame({
    "category": [f"cat_{i % 50:02d}" for i in range(1000)],
    "amount": [float(i % 10 + 1) for i in range(1000)],
})
result = revenue_by_category(orders)
assert len(result) == 50
assert list(result.columns) == ["category", "revenue"]
assert result["category"].is_monotonic_increasing`,
      },
      {
        name: "Additional: retains categories whose total amount sums to exact zero",
        code: `import pandas as pd
df = pd.DataFrame({"category": ["refunded", "books"], "amount": [0.0, 12.0]})
res = revenue_by_category(df)
assert res.to_dict("records") == [{"category": "books", "revenue": 12.0}, {"category": "refunded", "revenue": 0.0}]`,
      },
      {
        name: "Additional: ignores extra numeric and string columns cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"category": ["a", "a"], "amount": [3, 7], "order_id": [101, 102], "qty": [1, 5]})
res = revenue_by_category(df)
assert list(res.columns) == ["category", "revenue"] and res["revenue"].tolist() == [10]`,
      },
      {
        name: "Additional: handles single-category single-row input",
        code: `import pandas as pd
res = revenue_by_category(pd.DataFrame({"category": ["music"], "amount": [4.5]}))
assert res.to_dict("records") == [{"category": "music", "revenue": 4.5}]`,
      },
      {
        name: "Additional: sums negative adjustments cleanly alongside positive orders",
        code: `import pandas as pd
df = pd.DataFrame({"category": ["tech", "tech"], "amount": [100.0, -25.0]})
assert revenue_by_category(df)["revenue"].tolist() == [75.0]`,
      },
      {
        name: "Additional: does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"category": ["z", "a"], "amount": [1, 2]})
orig = df.copy()
_ = revenue_by_category(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
    ],
    hints: [
      'Group by category, sum only the amount column, and rename it to revenue.',
      'Use as_index=False and sort_values("category").reset_index(drop=True).',
    ],
  },
  {
    id: 6,
    title: 'Find Missing Values by Column',
    topic: 'Pandas',
    difficulty: 'Easy',
    time: '15 min',
    language: 'python',
    status: 'preview',
    tags: ['missing-data', 'data-quality', 'pandas'],
    prerequisites: [],
    learningGoal: 'Audit missing values across mixed Pandas dtypes without dropping complete columns.',
    prompt: "Auditing missing values across every column of a dataset helps surface schema regressions before training or imputation.\n\nImplement `missing_counts(frame)` returning a dictionary mapping every column in `frame` (preserving column order, including zero-count columns and empty frames) to its count of missing entries (`None`, `NaN`, `pd.NA`, `pd.NaT`) as Python `int`s without mutating `frame`.",
    constraints: [
      'Falsy values such as 0, False, "", and "NaN" strings are not missing.',
      'Return standard Python int values.',
      'Do not mutate frame.',
    ],
    signature: 'missing_counts(frame)',
    example: "Input:  frame with columns ['name', 'score', 'team'] (1, 2, and 0 missing)\nOutput: {'name': 1, 'score': 2, 'team': 0}",
    schemas: [
      {
        name: 'frame (DataFrame)',
        columns: [
          { name: 'name', type: 'object' },
          { name: 'score', type: 'float64' },
          { name: 'team', type: 'object' },
        ],
        sampleRows: [
          ['Ada', null, 'A'],
          [null, null, 'B'],
        ],
      },
    ],
    runSnippet: 'missing_counts(pd.DataFrame({"name": ["Ada", None], "score": [None, None], "team": ["A", "B"]}))',
    starterCode: `import pandas as pd

def missing_counts(frame):
    # Return {column_name: missing_count}.
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def missing_counts(frame):
    return {col: int(count) for col, count in frame.isna().sum().items()}
`,
    explanation:
      'Calling frame.isna().sum() counts None, np.nan, pd.NA, and pd.NaT per column while keeping zero-count columns and zero-row tables intact. Converting counts with int(...) ensures JSON-friendly Python integers.',
    complexity: 'Time O(n * d), Space O(d)',
    commonMistakes: [
      'Short-circuiting if frame.empty: return {}, which drops columns on 0-row DataFrames.',
      'Checking == None or falsy values like "" and 0.',
      'Returning NumPy int64 values instead of Python ints.',
    ],
    tests: [
      {
        name: "Counts missing values and keeps zero-count columns",
        code: `import pandas as pd
frame = pd.DataFrame({"name": ["Ada", None], "score": [None, None], "team": ["A", "B"]})
assert missing_counts(frame) == {"name": 1, "score": 2, "team": 0}`,
      },
      {
        name: "Returns an empty mapping for a DataFrame with no columns",
        code: `import pandas as pd
assert missing_counts(pd.DataFrame()) == {}`,
      },
      {
        name: "Preserves columns with zero counts on a zero-row DataFrame",
        code: `import pandas as pd
frame = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
assert missing_counts(frame) == {"a": 0, "b": 0}`,
      },
      {
        name: "Counts np.nan None pd.NA and pd.NaT across dtypes",
        code: `import numpy as np
import pandas as pd
frame = pd.DataFrame({
    "f": [1.0, np.nan, 3.0],
    "o": ["x", None, ""],
    "i": pd.Series([1, pd.NA, 0], dtype="Int64"),
    "dt": pd.to_datetime(["2025-01-01", pd.NaT, "2025-01-02"]),
})
assert missing_counts(frame) == {"f": 1, "o": 1, "i": 1, "dt": 1}`,
      },
      {
        name: "Does not treat falsy values or string literals as missing",
        code: `import pandas as pd
frame = pd.DataFrame({
    "nums": [0, 0.0],
    "bools": [False, True],
    "strings": ["", "NaN"],
    "none_str": ["None", "null"],
})
assert missing_counts(frame) == {"nums": 0, "bools": 0, "strings": 0, "none_str": 0}`,
      },
      {
        name: "Handles columns where every value is missing",
        code: `import numpy as np
import pandas as pd
frame = pd.DataFrame({"c1": [None, np.nan], "c2": [pd.NA, pd.NA], "c3": [np.nan, None]})
assert missing_counts(frame) == {"c1": 2, "c2": 2, "c3": 2}`,
      },
      {
        name: "Returns standard Python ints as dictionary values",
        code: `import numpy as np
import pandas as pd
frame = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
res = missing_counts(frame)
assert all(type(v) is int for v in res.values())`,
      },
      {
        name: "Preserves column order",
        code: `import pandas as pd
frame = pd.DataFrame({"z": [None], "a": [1], "m": [None]})
res = missing_counts(frame)
assert list(res.keys()) == ["z", "a", "m"]`,
      },
      {
        name: "Supports integer column names",
        code: `import pandas as pd
frame = pd.DataFrame([[1, None], [None, 2]], columns=[0, 1])
assert missing_counts(frame) == {0: 1, 1: 1}`,
      },
      {
        name: "Handles non-default row indices",
        code: `import pandas as pd
frame = pd.DataFrame({"x": [None, 1, None]}, index=["r1", "r2", "r3"])
assert missing_counts(frame) == {"x": 2}`,
      },
      {
        name: "Does not mutate the input DataFrame",
        code: `import pandas as pd
frame = pd.DataFrame({"a": [1, None], "b": ["x", "y"]})
snapshot = frame.copy()
_ = missing_counts(frame)
assert frame.equals(snapshot)`,
      },
      {
        name: "Additional: ignores falsy values 0, False, empty string, and \"NaN\" string",
        code: `import pandas as pd
df = pd.DataFrame({"a": [0, False, "", "NaN"], "b": [None, 1, None, 2]})
assert missing_counts(df) == {"a": 0, "b": 2}`,
      },
      {
        name: "Additional: handles empty DataFrame with zero rows returning 0 per column",
        code: `import pandas as pd
df = pd.DataFrame({"x": pd.Series(dtype="float64"), "y": pd.Series(dtype="object")})
assert missing_counts(df) == {"x": 0, "y": 0}`,
      },
      {
        name: "Additional: counts float NaN and pandas NaT uniformly",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"num": [1.0, np.nan], "dt": [pd.Timestamp("2025-01-01"), pd.NaT]})
assert missing_counts(df) == {"num": 1, "dt": 1}`,
      },
      {
        name: "Additional: returns native Python int values rather than numpy int64",
        code: `import pandas as pd
res = missing_counts(pd.DataFrame({"c": [None, 1]}))
assert type(res["c"]) is int`,
      },
      {
        name: "Additional: does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"a": [None, 1], "b": [2, None]})
orig = df.copy()
_ = missing_counts(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
    ],
    hints: [
      'Use frame.isna().sum() to count missing entries column-by-column.',
      'Convert values to int(...) so every count is a plain Python int.',
    ],
  },
  {
    id: 8,
    title: 'Join Customers to Orders',
    topic: 'SQL',
    difficulty: 'Medium',
    time: '25 min',
    language: 'sql',
    status: 'preview',
    tags: ['left-join', 'count', 'aggregation'],
    prerequisites: [],
    learningGoal: 'Preserve zero-activity entities with LEFT JOIN and avoid COUNT(*) off-by-one bugs.',
    prompt: "Reporting customer activity requires keeping inactive customers who have yet to place any orders rather than dropping them in an inner join.\n\nWrite a SQLite `SELECT` query joining `customers` and `orders` to return every customer's `customer_id`, `customer_name`, and `order_count` (with `0` for customers having no orders), ordered ascending by `customer_id`.",
    constraints: [
      'customers has unique customer_id values.',
      'Preserve customers who have 0 matching orders.',
      'Keep distinct customers separate even if they share the same customer_name.',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "customers = [(1, 'Ada'), (2, 'Lin')], orders = [(10, 1, 25), (11, 1, 40)]\nOutput: [(1, 'Ada', 2), (2, 'Lin', 0)]",
    schemas: [
      {
        name: 'customers',
        columns: [
          { name: 'customer_id', type: 'INTEGER' },
          { name: 'customer_name', type: 'TEXT' },
        ],
        sampleRows: [
          [1, 'Mina'],
          [2, 'Ravi'],
          [3, 'Sol'],
        ],
      },
      {
        name: 'orders',
        columns: [
          { name: 'order_id', type: 'INTEGER' },
          { name: 'customer_id', type: 'INTEGER' },
        ],
        sampleRows: [
          [10, 1],
          [11, 1],
          [12, 3],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina'), (2, 'Ravi'), (3, 'Sol');
INSERT INTO orders VALUES (10, 1), (11, 1), (12, 3);
`,
    starterCode: `SELECT
    c.customer_id,
    c.customer_name,
    0 AS order_count
FROM customers AS c
-- Join orders and count non-null order rows
ORDER BY c.customer_id;
`,
    referenceSolution: `SELECT
    c.customer_id,
    c.customer_name,
    COUNT(o.order_id) AS order_count
FROM customers AS c
LEFT JOIN orders AS o
    ON o.customer_id = c.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY c.customer_id;
`,
    explanation:
      'Use LEFT JOIN so customers without orders remain in the result, and COUNT(o.order_id) (not COUNT(*)) so NULL-padded unmatched rows count as 0.',
    complexity: 'Time O(|customers| + |orders|)',
    commonMistakes: [
      'Using INNER JOIN, which drops customers with 0 orders.',
      'Using COUNT(*), which counts NULL-padded left-join rows as 1.',
      'Grouping only by customer_name instead of (customer_id, customer_name).',
    ],
    tests: [
      {
        name: "Keeps customers who have no orders",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina'), (2, 'Ravi'), (3, 'Sol');
INSERT INTO orders VALUES (10, 1), (11, 1), (12, 3);
""")
rows = db.execute(submitted_sql).fetchall()
assert rows == [(1, "Mina", 2), (2, "Ravi", 0), (3, "Sol", 1)]
db.close()`,
      },
      {
        name: "Returns zero counts for an empty orders table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina');
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Mina", 0)]
db.close()`,
      },
      {
        name: "Returns empty result when customers table is empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO orders VALUES (10, 1), (11, 2);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Sorts rows ascending by customer_id regardless of insertion order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (30, 'Zoe'), (10, 'Ava'), (20, 'Leo');
INSERT INTO orders VALUES (1, 30), (2, 10), (3, 10);
""")
assert db.execute(submitted_sql).fetchall() == [(10, "Ava", 2), (20, "Leo", 0), (30, "Zoe", 1)]
db.close()`,
      },
      {
        name: "Keeps customers with identical names separate by customer_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Alex'), (2, 'Alex');
INSERT INTO orders VALUES (10, 1), (11, 1), (12, 2);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Alex", 2), (2, "Alex", 1)]
db.close()`,
      },
      {
        name: "Ignores orphan orders and NULL foreign keys",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina'), (2, 'Ravi');
INSERT INTO orders VALUES (10, 1), (11, 999), (12, NULL);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Mina", 1), (2, "Ravi", 0)]
db.close()`,
      },
      {
        name: "Preserves customers whose customer_name is NULL",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina'), (2, NULL);
INSERT INTO orders VALUES (10, 1);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Mina", 1), (2, None, 0)]
db.close()`,
      },
      {
        name: "Outputs exact column names in the required order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina');
""")
cur = db.execute(submitted_sql)
cols = [desc[0] for desc in cur.description]
assert cols == ["customer_id", "customer_name", "order_count"]
db.close()`,
      },
      {
        name: "Counts only non-null order_id rows when order_id could be NULL",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'Mina'), (2, 'Ravi');
INSERT INTO orders VALUES (10, 1), (NULL, 2);
""")
assert db.execute(submitted_sql).fetchall() == [(1, "Mina", 1), (2, "Ravi", 0)]
db.close()`,
      },
      {
        name: "Handles larger order counts per customer",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (customer_id INTEGER, customer_name TEXT);
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1, 'A'), (2, 'B'), (3, 'C');
""")
db.executemany("INSERT INTO orders VALUES (?, ?)", [(i, 1) for i in range(1, 51)])
assert db.execute(submitted_sql).fetchall() == [(1, "A", 50), (2, "B", 0), (3, "C", 0)]
db.close()`,
      },
      {
        name: "Additional: keeps separate customers sharing an identical customer_name",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,"Alex"),(2,"Alex"); INSERT INTO orders VALUES (10,1),(11,1);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Alex", 2), (2, "Alex", 0)]
db.close()`,
      },
      {
        name: "Additional: excludes orphan orders whose customer_id is not in customers",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (1,"Ada"); INSERT INTO orders VALUES (10,999);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Ada", 0)]
db.close()`,
      },
      {
        name: "Additional: handles empty customers table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: orders rows ascending by customer_id even when inserted unsorted",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);
INSERT INTO customers VALUES (20,"B"),(5,"A"),(12,"C"); INSERT INTO orders VALUES (1,12);""")
assert db.execute(submitted_sql).fetchall() == [(5,"A",0),(12,"C",1),(20,"B",0)]
db.close()`,
      },
      {
        name: "Additional: verifies exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE customers (customer_id INTEGER, customer_name TEXT); CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["customer_id", "customer_name", "order_count"]
db.close()`,
      },
    ],
    hints: [
      'An inner join removes customers without matching orders; use LEFT JOIN.',
      'Count o.order_id (a nullable order column), not every row with COUNT(*).',
    ],
  },
  {
    id: 21,
    title: 'Select the Latest Event per Account',
    topic: 'SQL',
    difficulty: 'Medium',
    time: '30 min',
    language: 'sql',
    status: 'study',
    tags: ['window-functions', 'row-number', 'deduplication'],
    prerequisites: [8],
    learningGoal: 'Use ROW_NUMBER() OVER (PARTITION BY ...) to select a single deterministic latest row per entity.',
    prompt: "Deduplicating event logs down to each account's latest snapshot requires deterministic tie-breaking whenever multiple events arrive at the same timestamp.\n\nWrite a SQLite `SELECT` query over `events(account_id, event_id, occurred_at, event_type)` returning one row per account: the greatest `occurred_at`, breaking timestamp ties by greatest `event_id`. Output `account_id`, `event_id`, `occurred_at`, and `event_type`, ordered ascending by `account_id`.",
    constraints: [
      'event_id is unique; occurred_at uses sortable ISO-8601 text.',
      'Output columns must be exactly account_id, event_id, occurred_at, event_type.',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "Account 7 has (event_id=20, '2026-02-01') and (event_id=21, '2026-02-01')\nOutput: picks event_id = 21",
    schemas: [
      {
        name: 'events',
        columns: [
          { name: 'account_id', type: 'INTEGER' },
          { name: 'event_id', type: 'INTEGER' },
          { name: 'occurred_at', type: 'TEXT' },
          { name: 'event_type', type: 'TEXT' },
        ],
        sampleRows: [
          [7, 20, '2026-02-01', 'login'],
          [7, 21, '2026-02-01', 'upgrade'],
          [2, 10, '2026-01-15', 'signup'],
          [2, 11, '2026-01-20', 'purchase'],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (7, 20, '2026-02-01', 'login'),
    (7, 21, '2026-02-01', 'upgrade'),
    (2, 10, '2026-01-15', 'signup'),
    (2, 11, '2026-01-20', 'purchase');
`,
    starterCode: `WITH ranked AS (
    SELECT
        account_id,
        event_id,
        occurred_at,
        event_type
    FROM events
)
SELECT account_id, event_id, occurred_at, event_type
FROM ranked
ORDER BY account_id;
`,
    referenceSolution: `WITH ranked AS (
    SELECT
        account_id,
        event_id,
        occurred_at,
        event_type,
        ROW_NUMBER() OVER (
            PARTITION BY account_id
            ORDER BY occurred_at DESC, event_id DESC
        ) AS rn
    FROM events
)
SELECT account_id, event_id, occurred_at, event_type
FROM ranked
WHERE rn = 1
ORDER BY account_id;
`,
    explanation:
      'Partition by account_id and order by occurred_at DESC, event_id DESC inside ROW_NUMBER(), then filter WHERE rn = 1 and project only the four required columns.',
    complexity: 'Time O(n log n)',
    commonMistakes: [
      'Using GROUP BY account_id with MAX(occurred_at), which picks arbitrary columns or fails tie-breaking on event_id.',
      'Leaking the rn helper column with SELECT *.',
      'Omitting outer ORDER BY account_id.',
    ],
    tests: [
      {
        name: "Selects latest timestamp and breaks ties by greatest event_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (7, 20, '2026-02-01', 'login'),
    (7, 21, '2026-02-01', 'upgrade'),
    (2, 10, '2026-01-15', 'signup'),
    (2, 11, '2026-01-20', 'purchase');
""")
rows = db.execute(submitted_sql).fetchall()
assert rows == [
    (2, 11, "2026-01-20", "purchase"),
    (7, 21, "2026-02-01", "upgrade"),
]
db.close()`,
      },
      {
        name: "Returns empty result for empty events table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Orders output by account_id regardless of insertion order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (30, 1, '2026-03-01', 'a'),
    (10, 2, '2026-01-01', 'b'),
    (20, 3, '2026-02-01', 'c');
""")
assert db.execute(submitted_sql).fetchall() == [
    (10, 2, "2026-01-01", "b"),
    (20, 3, "2026-02-01", "c"),
    (30, 1, "2026-03-01", "a"),
]
db.close()`,
      },
      {
        name: "Chooses later timestamp even when an earlier event has a larger event_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (1, 999, '2026-01-01T09:00:00Z', 'old_high_id'),
    (1, 5, '2026-01-02T09:00:00Z', 'new_low_id');
""")
assert db.execute(submitted_sql).fetchall() == [(1, 5, "2026-01-02T09:00:00Z", "new_low_id")]
db.close()`,
      },
      {
        name: "Breaks three-way timestamp tie using highest event_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (5, 100, '2026-05-05T12:00:00', 'first'),
    (5, 300, '2026-05-05T12:00:00', 'third'),
    (5, 200, '2026-05-05T12:00:00', 'second');
""")
assert db.execute(submitted_sql).fetchall() == [(5, 300, "2026-05-05T12:00:00", "third")]
db.close()`,
      },
      {
        name: "Outputs exact column names without helper rank column",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES (1, 1, '2026-01-01', 'login');
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["account_id", "event_id", "occurred_at", "event_type"]
db.close()`,
      },
      {
        name: "Keeps event_type when NULL on the winning row",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (1, 1, '2026-01-01', 'login'),
    (1, 2, '2026-01-02', NULL);
""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, "2026-01-02", None)]
db.close()`,
      },
      {
        name: "Does not pick global maximum timestamp across different accounts",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (1, 1, '2026-01-01', 'a'),
    (2, 2, '2026-12-31', 'b');
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, "2026-01-01", "a"),
    (2, 2, "2026-12-31", "b"),
]
db.close()`,
      },
      {
        name: "Ignores ties on older timestamps when a newer timestamp exists",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (1, 50, '2026-01-01', 'old1'),
    (1, 60, '2026-01-01', 'old2'),
    (1, 10, '2026-02-01', 'latest');
""")
assert db.execute(submitted_sql).fetchall() == [(1, 10, "2026-02-01", "latest")]
db.close()`,
      },
      {
        name: "Handles multiple accounts sharing identical latest timestamps",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES
    (2, 10, '2026-06-01', 'x'),
    (1, 11, '2026-06-01', 'y'),
    (2, 12, '2026-06-01', 'z');
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 11, "2026-06-01", "y"),
    (2, 12, "2026-06-01", "z"),
]
db.close()`,
      },
      {
        name: "Additional: breaks identical occurred_at ties by largest event_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES (1,10,"2025-01-01T10:00:00","view"),(1,25,"2025-01-01T10:00:00","buy");""")
assert db.execute(submitted_sql).fetchall() == [(1, 25, "2025-01-01T10:00:00", "buy")]
db.close()`,
      },
      {
        name: "Additional: handles single-event account alongside multi-event account",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES (2,1,"2025-01-02T08:00:00","signup"),(1,2,"2025-01-01T08:00:00","click"),(1,3,"2025-01-03T08:00:00","logout");""")
assert db.execute(submitted_sql).fetchall() == [(1,3,"2025-01-03T08:00:00","logout"),(2,1,"2025-01-02T08:00:00","signup")]
db.close()`,
      },
      {
        name: "Additional: handles empty events table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: keeps lower event_id when its timestamp is strictly newer",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);
INSERT INTO events VALUES (1,99,"2025-01-01T10:00:00","old"),(1,2,"2025-02-01T10:00:00","new");""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, "2025-02-01T10:00:00", "new")]
db.close()`,
      },
      {
        name: "Additional: checks exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (account_id INTEGER, event_id INTEGER, occurred_at TEXT, event_type TEXT);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["account_id", "event_id", "occurred_at", "event_type"]
db.close()`,
      },
    ],
    hints: [
      'Use ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY occurred_at DESC, event_id DESC).',
      'Remember to add an outer ORDER BY account_id.',
    ],
  },
  {
    id: 22,
    title: 'Rank the Top Products Within Each Store',
    topic: 'SQL',
    difficulty: 'Hard',
    time: '35 min',
    language: 'sql',
    status: 'study',
    tags: ['rank', 'window-functions', 'aggregation'],
    prerequisites: [21],
    learningGoal: 'Aggregate to product grain before applying RANK() competition ranking with ties.',
    prompt: "Top-N store rankings evaluate product performance within each store separately while handling ties fairly.\n\nWrite a SQLite `SELECT` query over `sales(store_id, product_id, amount)` to sum revenue per store and product, apply competition ranking (`RANK`) by descending revenue within each store, and keep all rows with `revenue_rank <= 2` (including rank-2 ties). Output `store_id`, `product_id`, `revenue`, `revenue_rank`, ordered by `store_id, revenue_rank, product_id`.",
    constraints: [
      'Multiple sales rows for the same (store_id, product_id) must be summed first.',
      'Use RANK() (so two products tied at rank 1 push the next product to rank 3).',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "Store 1 revenues A=12, B=9, C=9, D=4 -> ranks 1, 2, 2, 4\nOutput for store 1: A (rank 1), B (rank 2), C (rank 2)",
    schemas: [
      {
        name: 'sales',
        columns: [
          { name: 'store_id', type: 'INTEGER' },
          { name: 'product_id', type: 'TEXT' },
          { name: 'amount', type: 'REAL' },
        ],
        sampleRows: [
          [1, 'A', 12],
          [1, 'B', 9],
          [1, 'C', 9],
          [1, 'D', 4],
          [2, 'X', 5],
          [2, 'X', 5],
          [2, 'Y', 8],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'A', 12), (1, 'B', 9), (1, 'C', 9), (1, 'D', 4),
    (2, 'X', 5), (2, 'X', 5), (2, 'Y', 8), (2, 'Z', 1);
`,
    starterCode: `WITH totals AS (
    SELECT store_id, product_id, SUM(amount) AS revenue
    FROM sales
    GROUP BY store_id, product_id
)
SELECT store_id, product_id, revenue, 1 AS revenue_rank
FROM totals
ORDER BY store_id, revenue_rank, product_id;
`,
    referenceSolution: `WITH totals AS (
    SELECT store_id, product_id, SUM(amount) AS revenue
    FROM sales
    GROUP BY store_id, product_id
),
ranked AS (
    SELECT
        store_id,
        product_id,
        revenue,
        RANK() OVER (
            PARTITION BY store_id
            ORDER BY revenue DESC
        ) AS revenue_rank
    FROM totals
)
SELECT store_id, product_id, revenue, revenue_rank
FROM ranked
WHERE revenue_rank <= 2
ORDER BY store_id, revenue_rank, product_id;
`,
    explanation:
      'First compute total revenue per (store_id, product_id) in a CTE, then compute RANK() OVER (PARTITION BY store_id ORDER BY revenue DESC) and keep revenue_rank <= 2.',
    complexity: 'Time O(n log n)',
    commonMistakes: [
      'Using DENSE_RANK() instead of RANK(), which keeps a third product when two tie for rank 1.',
      'Using ROW_NUMBER(), which drops ties at rank 2.',
      'Ranking individual sale rows before aggregating.',
    ],
    tests: [
      {
        name: "Includes ties at rank two using competition ranking",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'A', 12), (1, 'B', 9), (1, 'C', 9), (1, 'D', 4);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "A", 12.0, 1),
    (1, "B", 9.0, 2),
    (1, "C", 9.0, 2),
]
db.close()`,
      },
      {
        name: "Aggregates multiple sales per product across multiple stores",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (2, 'X', 5), (2, 'X', 5), (2, 'Y', 8), (2, 'Z', 1),
    (1, 'M', 3), (1, 'N', 7);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "N", 7.0, 1),
    (1, "M", 3.0, 2),
    (2, "X", 10.0, 1),
    (2, "Y", 8.0, 2),
]
db.close()`,
      },
      {
        name: "Excludes rank three when two products tie for rank one",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'B', 10), (1, 'A', 10), (1, 'C', 5);
""")
# RANK gives A=1, B=1, C=3 (NOT 2 as DENSE_RANK would!)
assert db.execute(submitted_sql).fetchall() == [
    (1, "A", 10.0, 1),
    (1, "B", 10.0, 1),
]
db.close()`,
      },
      {
        name: "Sums split transactions before ranking rather than ranking single rows",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'BIG_SINGLE', 10),
    (1, 'SMALL_MANY', 4), (1, 'SMALL_MANY', 4), (1, 'SMALL_MANY', 4),
    (1, 'THIRD', 9);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "SMALL_MANY", 12.0, 1),
    (1, "BIG_SINGLE", 10.0, 2),
]
db.close()`,
      },
      {
        name: "Returns empty result when sales table is empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles stores with only one product",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES (10, 'SOLO', 15);
""")
assert db.execute(submitted_sql).fetchall() == [(10, "SOLO", 15.0, 1)]
db.close()`,
      },
      {
        name: "Orders tied products ascending by product_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'Z', 10), (1, 'A', 10), (1, 'M', 10);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "A", 10.0, 1),
    (1, "M", 10.0, 1),
    (1, "Z", 10.0, 1),
]
db.close()`,
      },
      {
        name: "Outputs exact required column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES (1, 'A', 10);
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["store_id", "product_id", "revenue", "revenue_rank"]
db.close()`,
      },
      {
        name: "Handles all products tied at rank two",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'TOP', 20), (1, 'P3', 5), (1, 'P1', 5), (1, 'P2', 5);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "TOP", 20.0, 1),
    (1, "P1", 5.0, 2),
    (1, "P2", 5.0, 2),
    (1, "P3", 5.0, 2),
]
db.close()`,
      },
      {
        name: "Handles fractional and zero-sum revenues",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (store_id INTEGER, product_id TEXT, amount REAL);
INSERT INTO sales VALUES
    (1, 'A', 2.5), (1, 'A', 1.25),
    (1, 'B', 1.0), (1, 'B', -1.0),
    (1, 'C', -2.0);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, "A", 3.75, 1),
    (1, "B", 0.0, 2),
]
db.close()`,
      },
      {
        name: "Additional: aggregates multiple sales rows per product before ranking",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (store_id INTEGER, product_id INTEGER, amount REAL);
INSERT INTO sales VALUES (1,10,30),(1,10,40),(1,20,60);""")
assert db.execute(submitted_sql).fetchall() == [(1, 10, 70.0, 1), (1, 20, 60.0, 2)]
db.close()`,
      },
      {
        name: "Additional: RANK() skips rank 2 when two products tie at rank 1",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (store_id INTEGER, product_id INTEGER, amount REAL);
INSERT INTO sales VALUES (1,2,100),(1,1,100),(1,3,50);""")
assert db.execute(submitted_sql).fetchall() == [(1,1,100.0,1),(1,2,100.0,1)]
db.close()`,
      },
      {
        name: "Additional: partitions ranking cleanly per store_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (store_id INTEGER, product_id INTEGER, amount REAL);
INSERT INTO sales VALUES (2,1,500),(1,1,10),(1,2,20);""")
assert db.execute(submitted_sql).fetchall() == [(1,2,20.0,1),(1,1,10.0,2),(2,1,500.0,1)]
db.close()`,
      },
      {
        name: "Additional: handles empty sales table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (store_id INTEGER, product_id INTEGER, amount REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: checks exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (store_id INTEGER, product_id INTEGER, amount REAL);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["store_id", "product_id", "revenue", "revenue_rank"]
db.close()`,
      },
    ],
    hints: [
      'Aggregate revenue per (store_id, product_id) in a CTE first.',
      'Use RANK() rather than DENSE_RANK() or ROW_NUMBER().',
    ],
  },
  {
    id: 23,
    title: 'Three-Row Moving Average of Daily Orders',
    topic: 'SQL',
    difficulty: 'Medium',
    time: '30 min',
    language: 'sql',
    status: 'study',
    tags: ['moving-average', 'window-frames', 'time-series'],
    prerequisites: [21],
    learningGoal: 'Aggregate to a daily grain before applying a ROWS BETWEEN 2 PRECEDING AND CURRENT ROW window frame.',
    prompt: "Moving averages smooth daily order fluctuations, but must operate on daily totals rather than individual order rows.\n\nWrite a SQLite `SELECT` query over `orders(order_id, order_date)` counting daily orders for each observed date and computing `moving_average` across that date and up to the previous two observed dates (without inventing missing dates). Output `order_date`, `daily_orders`, `moving_average`, ordered by `order_date`.",
    constraints: [
      'Use observed dates only (do not synthesize gap dates).',
      'moving_average must be a floating-point average, not truncated integer division.',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "Observed daily counts: 2, 4, 3\nOutput moving_average: 2.0, 3.0, 3.0",
    schemas: [
      {
        name: 'orders',
        columns: [
          { name: 'order_id', type: 'INTEGER' },
          { name: 'order_date', type: 'TEXT' },
        ],
        sampleRows: [
          [1, '2026-01-01'],
          [2, '2026-01-01'],
          [3, '2026-01-02'],
          [4, '2026-01-02'],
          [5, '2026-01-02'],
          [6, '2026-01-02'],
          [7, '2026-01-03'],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'), (2, '2026-01-01'),
    (3, '2026-01-02'), (4, '2026-01-02'), (5, '2026-01-02'), (6, '2026-01-02'),
    (7, '2026-01-03'), (8, '2026-01-03'), (9, '2026-01-03');
`,
    starterCode: `WITH daily AS (
    SELECT order_date, COUNT(*) AS daily_orders
    FROM orders
    GROUP BY order_date
)
SELECT
    order_date,
    daily_orders,
    daily_orders * 1.0 AS moving_average
FROM daily
ORDER BY order_date;
`,
    referenceSolution: `WITH daily AS (
    SELECT
        order_date,
        COUNT(*) AS daily_orders
    FROM orders
    GROUP BY order_date
)
SELECT
    order_date,
    daily_orders,
    AVG(daily_orders) OVER (
        ORDER BY order_date
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS moving_average
FROM daily
ORDER BY order_date;
`,
    explanation:
      'Compute daily order counts in a CTE, then use AVG(daily_orders) OVER (ORDER BY order_date ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), which averages available rows at the start and returns floating-point values.',
    complexity: 'Time O(n log n)',
    commonMistakes: [
      'Dividing by 3 on the first two dates instead of averaging available rows.',
      'Synthesizing calendar dates with zero orders instead of using observed dates.',
      'Applying window frame before aggregating orders by date.',
    ],
    tests: [
      {
        name: "Computes daily counts and 3-row moving average",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'), (2, '2026-01-01'),
    (3, '2026-01-02'), (4, '2026-01-02'), (5, '2026-01-02'), (6, '2026-01-02'),
    (7, '2026-01-03'), (8, '2026-01-03'), (9, '2026-01-03');
""")
assert db.execute(submitted_sql).fetchall() == [
    ("2026-01-01", 2, 2.0),
    ("2026-01-02", 4, 3.0),
    ("2026-01-03", 3, 3.0),
]
db.close()`,
      },
      {
        name: "Returns empty result for empty orders table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE orders (order_id INTEGER, order_date TEXT);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Preserves fractional floating-point moving averages",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'), (2, '2026-01-01'),
    (3, '2026-01-02'), (4, '2026-01-02'), (5, '2026-01-02'),
    (6, '2026-01-03'), (7, '2026-01-03');
""")
rows = db.execute(submitted_sql).fetchall()
assert rows[0] == ("2026-01-01", 2, 2.0)
assert rows[1] == ("2026-01-02", 3, 2.5)
assert abs(rows[2][2] - (7.0 / 3.0)) < 1e-9
db.close()`,
      },
      {
        name: "Uses observed dates only without generating gap dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'),
    (2, '2026-01-10'), (3, '2026-01-10'),
    (4, '2026-01-25'), (5, '2026-01-25'), (6, '2026-01-25');
""")
assert db.execute(submitted_sql).fetchall() == [
    ("2026-01-01", 1, 1.0),
    ("2026-01-10", 2, 1.5),
    ("2026-01-25", 3, 2.0),
]
db.close()`,
      },
      {
        name: "Drops dates older than the previous two observed dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'), (2, '2026-01-01'), (3, '2026-01-01'), (4, '2026-01-01'), (5, '2026-01-01'), (6, '2026-01-01'),
    (7, '2026-01-02'),
    (8, '2026-01-03'),
    (9, '2026-01-04');
""")
rows = db.execute(submitted_sql).fetchall()
assert rows[3] == ("2026-01-04", 1, 1.0)
db.close()`,
      },
      {
        name: "Sorts dates ascending regardless of insertion order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (3, '2026-01-03'),
    (1, '2026-01-01'), (2, '2026-01-01'), (4, '2026-01-01'),
    (5, '2026-01-02');
""")
assert db.execute(submitted_sql).fetchall() == [
    ("2026-01-01", 3, 3.0),
    ("2026-01-02", 1, 2.0),
    ("2026-01-03", 1, 5.0 / 3.0),
]
db.close()`,
      },
      {
        name: "Handles single observed date",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1, '2026-04-01'), (2, '2026-04-01');
""")
assert db.execute(submitted_sql).fetchall() == [("2026-04-01", 2, 2.0)]
db.close()`,
      },
      {
        name: "Outputs exact required column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1, '2026-01-01');
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["order_date", "daily_orders", "moving_average"]
db.close()`,
      },
      {
        name: "Handles two observed dates using available rows only",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
    (1, '2026-01-01'),
    (2, '2026-01-02'), (3, '2026-01-02'), (4, '2026-01-02');
""")
assert db.execute(submitted_sql).fetchall() == [
    ("2026-01-01", 1, 1.0),
    ("2026-01-02", 3, 2.0),
]
db.close()`,
      },
      {
        name: "Computes exact rolling window across seven days",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE orders (order_id INTEGER, order_date TEXT);")
counts = [1, 2, 3, 6, 3, 0, 9]
oid = 1
for day, c in enumerate(counts, start=1):
    for _ in range(c):
        db.execute("INSERT INTO orders VALUES (?, ?)", (oid, f"2026-01-0{day}"))
        oid += 1
rows = db.execute(submitted_sql).fetchall()
# Day 6 had 0 orders so it is omitted! Observed counts: [1, 2, 3, 6, 3, 9]
assert [r[0] for r in rows] == ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-07"]
assert rows[-1] == ("2026-01-07", 9, 6.0)
db.close()`,
      },
      {
        name: "Additional: uses observed active dates only without synthesizing gap dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,"2025-01-01"),(2,"2025-01-10"),(3,"2025-01-10"),(4,"2025-01-20");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1.0), ("2025-01-10", 2, 1.5), ("2025-01-20", 1, 4.0 / 3.0)]
db.close()`,
      },
      {
        name: "Additional: sliding window drops observations older than 3 active dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,"2025-01-01"),(2,"2025-01-01"),(3,"2025-01-01"),(4,"2025-01-02"),(5,"2025-01-03"),(6,"2025-01-04");""")
# daily: 3, 1, 1, 1 -> moving avg on day 4 = (1+1+1)/3 = 1.0
assert db.execute(submitted_sql).fetchall()[-1] == ("2025-01-04", 1, 1.0)
db.close()`,
      },
      {
        name: "Additional: produces exact float averages even on integer counts",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,"2025-01-01"),(2,"2025-01-02"),(3,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1.0), ("2025-01-02", 2, 1.5)]
db.close()`,
      },
      {
        name: "Additional: handles empty orders table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, order_date TEXT);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: verifies exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, order_date TEXT);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["order_date", "daily_orders", "moving_average"]
db.close()`,
      },
    ],
    hints: [
      'Aggregate orders by order_date in a CTE before computing AVG(...) OVER (...).',
      'Use ROWS BETWEEN 2 PRECEDING AND CURRENT ROW rather than RANGE.',
    ],
  },
  {
    id: 24,
    title: 'Merge a User Lookup Without Reordering Events',
    topic: 'Pandas',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'study',
    tags: ['merge', 'left-join', 'order-preservation'],
    prerequisites: [3],
    learningGoal: 'Perform a many-to-one lookup merge while strictly preserving original event sequence and columns.',
    prompt: "Enriching an event log from a dimension table often breaks downstream assertions if joins reorder rows or drop unmatched events.\n\nWrite `add_user_segment(events, users)` to return all rows of `events` in their exact original order and index with `segment` appended as the last column (missing for unmatched `user_id`s), without mutating either input.",
    constraints: [
      'Preserve the exact row order of events.',
      'Ignore any extra columns in users.',
      'Do not mutate events or users.',
    ],
    signature: 'add_user_segment(events, users)',
    example: "Input:  events=[{event_id: 30, user_id: 2}, {event_id: 10, user_id: 9}], users=[{user_id: 2, segment: 'pro'}]\nOutput: preserves order [30, 10] with segment = ['pro', NaN]",
    schemas: [
      {
        name: 'events (DataFrame)',
        columns: [
          { name: 'event_id', type: 'int' },
          { name: 'user_id', type: 'int' },
        ],
        sampleRows: [
          [10, 2],
          [20, 9],
          [30, 1],
        ],
      },
      {
        name: 'users (DataFrame)',
        columns: [
          { name: 'user_id', type: 'int' },
          { name: 'segment', type: 'str' },
        ],
        sampleRows: [
          [1, 'pro'],
          [2, 'free'],
        ],
      },
    ],
    runSnippet: `add_user_segment(
    pd.DataFrame({"event_id": [10, 20, 30], "user_id": [2, 9, 1]}),
    pd.DataFrame({"user_id": [1, 2], "segment": ["pro", "free"]}),
)`,
    starterCode: `import pandas as pd

def add_user_segment(events, users):
    # Return merged DataFrame preserving events order.
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def add_user_segment(events, users):
    out = events.merge(users[["user_id", "segment"]], on="user_id", how="left", sort=False)
    return out[list(events.columns) + ["segment"]]
`,
    explanation:
      'Perform a left merge selecting only ["user_id", "segment"] from users with sort=False so row order stays intact and unmatched users receive NaN.',
    complexity: 'Time O(|events| + |users|), Space O(|events|)',
    commonMistakes: [
      'Using how="inner" (drops events for unknown users).',
      'Passing sort=True, which reorders events by user_id.',
      'Leaking extra columns from users.',
    ],
    tests: [
      {
        name: "Preserves event order and fills missing segment for unmatched users",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [10, 20, 30], "user_id": [2, 9, 1]})
users = pd.DataFrame({"user_id": [1, 2], "segment": ["pro", "free"]})
res = add_user_segment(events, users)
assert list(res.columns) == ["event_id", "user_id", "segment"]
assert list(res["event_id"]) == [10, 20, 30]
assert res.loc[0, "segment"] == "free" and pd.isna(res.loc[1, "segment"]) and res.loc[2, "segment"] == "pro"`,
      },
      {
        name: "Does not mutate either input DataFrame",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [1]})
users = pd.DataFrame({"user_id": [1], "segment": ["pro"]})
e_snap = events.copy()
u_snap = users.copy()
_ = add_user_segment(events, users)
assert events.equals(e_snap) and users.equals(u_snap)`,
      },
      {
        name: "Preserves original sequence with repeated interleaved user IDs",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [5, 4, 3, 2, 1], "user_id": [30, 10, 30, 20, 10]})
users = pd.DataFrame({"user_id": [10, 20, 30], "segment": ["s10", "s20", "s30"]})
res = add_user_segment(events, users)
assert list(res["event_id"]) == [5, 4, 3, 2, 1]
assert list(res["segment"]) == ["s30", "s10", "s30", "s20", "s10"]`,
      },
      {
        name: "Retains all original event columns before segment",
        code: `import pandas as pd
events = pd.DataFrame({
    "event_id": [1, 2],
    "user_id": [2, 1],
    "page": ["/home", "/pricing"],
    "ts": [100, 200],
})
users = pd.DataFrame({"user_id": [1, 2], "segment": ["a", "b"]})
res = add_user_segment(events, users)
assert list(res.columns) == ["event_id", "user_id", "page", "ts", "segment"]
assert list(res["page"]) == ["/home", "/pricing"]`,
      },
      {
        name: "Ignores extra columns in users table",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [1]})
users = pd.DataFrame({"user_id": [1], "segment": ["vip"], "country": ["IN"]})
res = add_user_segment(events, users)
assert list(res.columns) == ["event_id", "user_id", "segment"]`,
      },
      {
        name: "Handles empty events DataFrame",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": pd.Series(dtype="int64"), "user_id": pd.Series(dtype="int64")})
users = pd.DataFrame({"user_id": [1], "segment": ["pro"]})
res = add_user_segment(events, users)
assert res.empty and list(res.columns) == ["event_id", "user_id", "segment"]`,
      },
      {
        name: "Handles empty users DataFrame by assigning missing segments",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1, 2], "user_id": [1, 2]})
users = pd.DataFrame({"user_id": pd.Series(dtype="int64"), "segment": pd.Series(dtype="object")})
res = add_user_segment(events, users)
assert len(res) == 2 and res["segment"].isna().all()`,
      },
      {
        name: "Handles non-default event indices cleanly",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1, 2], "user_id": [2, 1]}, index=[99, 42])
users = pd.DataFrame({"user_id": [1, 2], "segment": ["first", "second"]})
res = add_user_segment(events, users)
assert list(res["event_id"]) == [1, 2]
assert list(res["segment"]) == ["second", "first"]`,
      },
      {
        name: "Supports string user IDs and missing user segment values",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1, 2], "user_id": ["u2", "u1"]})
users = pd.DataFrame({"user_id": ["u1", "u2"], "segment": [None, "beta"]})
res = add_user_segment(events, users)
assert res.iloc[0]["segment"] == "beta" and pd.isna(res.iloc[1]["segment"])`,
      },
      {
        name: "Preserves order on 2000 events",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": list(range(2000)), "user_id": [((i * 37) % 100) for i in range(2000)]})
users = pd.DataFrame({"user_id": list(range(80)), "segment": [f"seg_{i % 4}" for i in range(80)]})
res = add_user_segment(events, users)
assert list(res["event_id"]) == list(range(2000))
assert len(res) == 2000`,
      },
      {
        name: "Additional: preserves exact interleaved order of events",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [10, 20, 30], "user_id": [2, 1, 2]})
users = pd.DataFrame({"user_id": [1, 2], "segment": ["pro", "free"]})
res = add_user_segment(events, users)
assert res["event_id"].tolist() == [10, 20, 30] and res["segment"].tolist() == ["free", "pro", "free"]`,
      },
      {
        name: "Additional: ignores extra columns present in users table",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [1]})
users = pd.DataFrame({"user_id": [1], "segment": ["vip"], "email": ["a@b.c"]})
res = add_user_segment(events, users)
assert list(res.columns) == ["event_id", "user_id", "segment"]`,
      },
      {
        name: "Additional: emits NaN for unmatched user_ids via left merge",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [99]})
users = pd.DataFrame({"user_id": [1], "segment": ["pro"]})
res = add_user_segment(events, users)
assert pd.isna(res.loc[0, "segment"])`,
      },
      {
        name: "Additional: preserves extra columns on events table",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [1], "channel": ["web"]})
users = pd.DataFrame({"user_id": [1], "segment": ["ent"]})
res = add_user_segment(events, users)
assert list(res.columns) == ["event_id", "user_id", "channel", "segment"]`,
      },
      {
        name: "Additional: does not mutate events or users DataFrames",
        code: `import pandas as pd
events = pd.DataFrame({"event_id": [1], "user_id": [1]})
users = pd.DataFrame({"user_id": [1], "segment": ["pro"]})
e0, u0 = events.copy(), users.copy()
_ = add_user_segment(events, users)
pd.testing.assert_frame_equal(events, e0) and pd.testing.assert_frame_equal(users, u0)`,
      },
    ],
    hints: [
      'Select only ["user_id", "segment"] from users before merging.',
      'Use how="left" and sort=False.',
    ],
  },
  {
    id: 25,
    title: 'Fill Missing Calendar Dates in Daily Revenue',
    topic: 'Pandas',
    difficulty: 'Medium',
    time: '30 min',
    language: 'python',
    status: 'study',
    tags: ['time-series', 'reindex', 'calendar'],
    prerequisites: [3],
    learningGoal: 'Normalize timestamps to calendar dates and reindex over a continuous date range.',
    prompt: "Daily revenue charts and time-series models require a continuous date axis where zero-sale days appear explicitly instead of creating gaps.\n\nImplement `daily_revenue(sales)` summing `amount` by calendar date across `sold_at`, filling every date between the earliest and latest sale with `0`. Return columns `[\"date\", \"revenue\"]` sorted ascending by `date` (empty DataFrame with those columns for empty input) without mutating `sales`.",
    constraints: [
      'Multiple timestamps on the same day sum into that single date.',
      'Missing gap dates must have revenue 0 (not NaN).',
      'Do not mutate sales.',
    ],
    signature: 'daily_revenue(sales)',
    example: "Input:  sales of 5 on 2026-01-01 and 2 on 2026-01-03\nOutput: [('2026-01-01', 5), ('2026-01-02', 0), ('2026-01-03', 2)]",
    schemas: [
      {
        name: 'sales (DataFrame)',
        columns: [
          { name: 'sold_at', type: 'datetime64[ns]' },
          { name: 'amount', type: 'float' },
        ],
        sampleRows: [
          ['2026-01-01 09:00', 2.0],
          ['2026-01-01 18:30', 3.0],
          ['2026-01-03 12:00', 2.0],
        ],
      },
    ],
    runSnippet: `daily_revenue(pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-01-01 09:00", "2026-01-01 18:30", "2026-01-03 12:00"]),
    "amount": [2.0, 3.0, 2.0],
}))`,
    starterCode: `import pandas as pd

def daily_revenue(sales):
    # Return DataFrame with columns ["date", "revenue"].
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def daily_revenue(sales):
    if sales.empty:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "revenue": pd.Series(dtype="float64"),
        })
    df = sales.copy()
    df["date"] = pd.to_datetime(df["sold_at"]).dt.floor("D")
    grouped = df.groupby("date")["amount"].sum()
    full_range = pd.date_range(grouped.index.min(), grouped.index.max(), freq="D")
    out = grouped.reindex(full_range, fill_value=0.0).reset_index()
    out.columns = ["date", "revenue"]
    return out
`,
    explanation:
      'Floor timestamps to midnight with .dt.floor("D"), sum amount per date, build a full daily DatetimeIndex with pd.date_range(min, max, freq="D"), and reindex with fill_value=0.0.',
    complexity: 'Time O(n log n + D), Space O(D)',
    commonMistakes: [
      'Grouping by raw sold_at timestamps instead of normalized calendar dates.',
      'Leaving gap dates missing or filled with NaN instead of 0.',
      'Crashing when sales is empty.',
    ],
    tests: [
      {
        name: "Sums same-day sales and fills missing calendar dates with zero",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-01-01 09:00", "2026-01-01 18:30", "2026-01-03 12:00"]),
    "amount": [2.0, 3.0, 2.0],
})
res = daily_revenue(sales)
assert list(res.columns) == ["date", "revenue"]
assert pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d").tolist() == ["2026-01-01", "2026-01-02", "2026-01-03"]
assert np.allclose(res["revenue"], [5.0, 0.0, 2.0])`,
      },
      {
        name: "Returns empty DataFrame with expected columns for empty input",
        code: `import pandas as pd
empty_sales = pd.DataFrame({"sold_at": pd.Series(dtype="datetime64[ns]"), "amount": pd.Series(dtype="float64")})
res = daily_revenue(empty_sales)
assert res.empty and list(res.columns) == ["date", "revenue"]`,
      },
      {
        name: "Handles unsorted input timestamps across month boundaries",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-02-02 10:00", "2026-01-30 23:59"]),
    "amount": [7.0, 3.0],
})
res = daily_revenue(sales)
assert pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d").tolist() == [
    "2026-01-30", "2026-01-31", "2026-02-01", "2026-02-02"
]
assert np.allclose(res["revenue"], [3.0, 0.0, 0.0, 7.0])`,
      },
      {
        name: "Handles single day with one or multiple transactions",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-05-10 00:00:00", "2026-05-10 23:59:59"]),
    "amount": [4.5, 5.5],
})
res = daily_revenue(sales)
assert len(res) == 1 and np.allclose(res["revenue"], [10.0])`,
      },
      {
        name: "Handles leap day correctly",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2024-02-28 12:00", "2024-03-01 12:00"]),
    "amount": [1.0, 2.0],
})
res = daily_revenue(sales)
assert pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d").tolist() == [
    "2024-02-28", "2024-02-29", "2024-03-01"
]
assert np.allclose(res["revenue"], [1.0, 0.0, 2.0])`,
      },
      {
        name: "Handles refunds netting to zero on an observed date",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-03-01 08:00", "2026-03-01 09:00", "2026-03-02 10:00"]),
    "amount": [10.0, -10.0, 5.0],
})
res = daily_revenue(sales)
assert np.allclose(res["revenue"], [0.0, 5.0])`,
      },
      {
        name: "Ignores extra columns and non-default row indices",
        code: `import numpy as np
import pandas as pd
sales = pd.DataFrame({
    "order_id": [101, 102],
    "sold_at": pd.to_datetime(["2026-01-05 10:00", "2026-01-07 10:00"]),
    "amount": [4.0, 6.0],
}, index=[50, 60])
res = daily_revenue(sales)
assert list(res.columns) == ["date", "revenue"]
assert np.allclose(res["revenue"], [4.0, 0.0, 6.0])`,
      },
      {
        name: "Does not produce NaN on gap days",
        code: `import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-01-01", "2026-01-05"]),
    "amount": [1.0, 1.0],
})
res = daily_revenue(sales)
assert not res["revenue"].isna().any()
assert len(res) == 5`,
      },
      {
        name: "Uses a clean RangeIndex on output",
        code: `import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-01-01", "2026-01-03"]),
    "amount": [1.0, 2.0],
})
res = daily_revenue(sales)
assert list(res.index) == [0, 1, 2]`,
      },
      {
        name: "Does not mutate input DataFrame",
        code: `import pandas as pd
sales = pd.DataFrame({
    "sold_at": pd.to_datetime(["2026-01-02 12:00", "2026-01-01 12:00"]),
    "amount": [3.0, 1.0],
})
snap = sales.copy()
_ = daily_revenue(sales)
assert sales.equals(snap)`,
      },
      {
        name: "Additional: aggregates multiple intra-day timestamps and fills missing dates with 0",
        code: `import pandas as pd
sales = pd.DataFrame({"sold_at": ["2025-01-01 09:00", "2025-01-01 18:30", "2025-01-03 12:00"], "amount": [10.0, 15.0, 40.0]})
res = daily_revenue(sales)
assert res["revenue"].tolist() == [25.0, 0.0, 40.0]`,
      },
      {
        name: "Additional: handles single-day dataset cleanly without synthesizing outer dates",
        code: `import pandas as pd
res = daily_revenue(pd.DataFrame({"sold_at": ["2025-05-05 10:00"], "amount": [99.0]}))
assert len(res) == 1 and res.loc[0, "revenue"] == 99.0`,
      },
      {
        name: "Additional: handles empty sales DataFrame returning empty datetime + float columns",
        code: `import pandas as pd
res = daily_revenue(pd.DataFrame({"sold_at": pd.Series(dtype=str), "amount": pd.Series(dtype="float64")}))
assert res.empty and list(res.columns) == ["date", "revenue"]`,
      },
      {
        name: "Additional: ignores unsorted input rows producing chronological output",
        code: `import pandas as pd
sales = pd.DataFrame({"sold_at": ["2025-02-03", "2025-02-01"], "amount": [30.0, 10.0]})
res = daily_revenue(sales)
assert res["revenue"].tolist() == [10.0, 0.0, 30.0]`,
      },
      {
        name: "Additional: does not mutate sales input DataFrame",
        code: `import pandas as pd
sales = pd.DataFrame({"sold_at": ["2025-01-01", "2025-01-02"], "amount": [1.0, 2.0]})
orig = sales.copy()
_ = daily_revenue(sales)
pd.testing.assert_frame_equal(sales, orig)`,
      },
    ],
    hints: [
      'Normalize sold_at to midnight with .dt.floor("D") or .dt.normalize().',
      'Use pd.date_range(min_date, max_date, freq="D") and Series.reindex(..., fill_value=0).',
    ],
  },
  {
    id: 86,
    title: 'Filter Active High-Value Customers',
    topic: 'SQL',
    difficulty: 'Easy',
    time: '20 min',
    language: 'sql',
    status: 'study',
    tags: ['having', 'where', 'aggregation'],
    prerequisites: [8],
    learningGoal: 'Distinguish row-level filtering in WHERE from aggregate filtering in HAVING.',
    prompt: "Identifying repeat high-value buyers requires filtering to valid completed purchases before evaluating per-customer volume and spend thresholds.\n\nWrite a SQLite `SELECT` query over `orders(order_id, customer_id, status, amount)` returning `customer_id` and `total_spent` for customers with at least 2 `'completed'` orders totaling `>= 100.0`, ordered by `total_spent DESC, customer_id ASC`.",
    constraints: [
      "Ignore orders whose status is not 'completed' (including NULL).",
      'Both thresholds (>= 2 orders, >= 100 spent) are inclusive.',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "Customer 1 has completed orders of 60 and 40 -> (1, 100.0)",
    schemas: [
      {
        name: 'orders',
        columns: [
          { name: 'order_id', type: 'INTEGER' },
          { name: 'customer_id', type: 'INTEGER' },
          { name: 'status', type: 'TEXT' },
          { name: 'amount', type: 'REAL' },
        ],
        sampleRows: [
          [1, 1, 'completed', 60],
          [2, 1, 'completed', 40],
          [3, 2, 'completed', 150],
          [4, 3, 'completed', 80],
          [5, 3, 'cancelled', 100],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES
    (1, 1, 'completed', 60), (2, 1, 'completed', 40),
    (3, 2, 'completed', 150),
    (4, 3, 'completed', 80), (5, 3, 'cancelled', 100);
`,
    starterCode: `SELECT
    customer_id,
    SUM(amount) AS total_spent
FROM orders
GROUP BY customer_id
ORDER BY total_spent DESC, customer_id ASC;
`,
    referenceSolution: `SELECT
    customer_id,
    SUM(amount) AS total_spent
FROM orders
WHERE status = 'completed'
GROUP BY customer_id
HAVING COUNT(*) >= 2 AND SUM(amount) >= 100
ORDER BY total_spent DESC, customer_id ASC;
`,
    explanation:
      'Filter rows by status = \'completed\' in WHERE before grouping, then enforce the count and total-spend conditions on the aggregated groups in HAVING.',
    complexity: 'Time O(n log n)',
    commonMistakes: [
      'Filtering amount >= 100 in WHERE instead of SUM(amount) >= 100 in HAVING.',
      'Counting non-completed orders before filtering status.',
      'Using strict > instead of >=.',
    ],
    tests: [
      {
        name: "Filters completed orders and applies HAVING thresholds",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES
    (1, 1, 'completed', 60), (2, 1, 'completed', 40),
    (3, 2, 'completed', 150),
    (4, 3, 'completed', 80), (5, 3, 'cancelled', 100);
""")
assert db.execute(submitted_sql).fetchall() == [(1, 100.0)]
db.close()`,
      },
      {
        name: "Returns empty result when no customer qualifies",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'pending', 500), (2, 1, 'completed', 99);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Orders tied total_spent ascending by customer_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES
    (1, 5, 'completed', 50), (2, 5, 'completed', 50),
    (3, 2, 'completed', 60), (4, 2, 'completed', 40),
    (5, 8, 'completed', 100), (6, 8, 'completed', 100);
""")
assert db.execute(submitted_sql).fetchall() == [(8, 200.0), (2, 100.0), (5, 100.0)]
db.close()`,
      },
      {
        name: "Includes single-row orders under 100 that sum to at least 100",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 7, 'completed', 30), (2, 7, 'completed', 35), (3, 7, 'completed', 35);
""")
assert db.execute(submitted_sql).fetchall() == [(7, 100.0)]
db.close()`,
      },
      {
        name: "Excludes customer with one completed order and one pending order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'completed', 120), (2, 1, 'pending', 80);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Excludes customer with two completed orders totaling 99.99",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'completed', 50.0), (2, 1, 'completed', 49.99);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Outputs exact column names customer_id and total_spent",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'completed', 50), (2, 1, 'completed', 50);
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["customer_id", "total_spent"]
db.close()`,
      },
      {
        name: "Handles empty orders table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Ignores NULL status rows",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'completed', 80), (2, 1, NULL, 80);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles negative refund lines among completed orders",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1, 1, 'completed', 120), (2, 1, 'completed', -30), (3, 2, 'completed', 120), (4, 2, 'completed', 10);
""")
assert db.execute(submitted_sql).fetchall() == [(2, 130.0)]
db.close()`,
      },
      {
        name: "Additional: excludes NULL and cancelled order statuses",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1,1,NULL,200),(2,1,"cancelled",200),(3,1,"completed",50),(4,1,"completed",60);""")
assert db.execute(submitted_sql).fetchall() == [(1, 110.0)]
db.close()`,
      },
      {
        name: "Additional: inclusive thresholds accept exact 2 orders totaling 100",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1,7,"completed",50),(2,7,"completed",50),(3,8,"completed",150);""")
assert db.execute(submitted_sql).fetchall() == [(7, 100.0)]
db.close()`,
      },
      {
        name: "Additional: sorts descending by total_spent then ascending by customer_id on ties",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);
INSERT INTO orders VALUES (1,20,"completed",60),(2,20,"completed",40),(3,10,"completed",50),(4,10,"completed",50),(5,30,"completed",80),(6,30,"completed",70);""")
assert db.execute(submitted_sql).fetchall() == [(30, 150.0), (10, 100.0), (20, 100.0)]
db.close()`,
      },
      {
        name: "Additional: handles empty orders table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: verifies exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status TEXT, amount REAL);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["customer_id", "total_spent"]
db.close()`,
      },
    ],
    hints: [
      'Filter status = \'completed\' in WHERE before GROUP BY.',
      'Apply COUNT(*) >= 2 AND SUM(amount) >= 100 in HAVING.',
    ],
  },
  {
    id: 87,
    title: 'Channel Conversion Rate',
    topic: 'SQL',
    difficulty: 'Easy',
    time: '25 min',
    language: 'sql',
    status: 'study',
    tags: ['coalesce', 'count-distinct', 'conversion'],
    prerequisites: [8],
    learningGoal: 'Normalize NULL categories with COALESCE and prevent join fan-out inflation with COUNT(DISTINCT).',
    prompt: "Marketing attribution funnels compare buyer conversion across acquisition channels without double-counting repeat purchasers or losing unattributed signups.\n\nWrite a SQLite `SELECT` query over `users(user_id, channel)` and `purchases(purchase_id, user_id, amount)` replacing `NULL` channels with `'unknown'`, returning `channel`, distinct `total_users`, distinct `buyers`, and `conversion_rate`, ordered ascending by `channel`.",
    constraints: [
      'A user may have multiple purchases (and users table may contain duplicate user_id rows).',
      'conversion_rate must use floating-point division.',
    ],
    signature: 'Write one SQLite SELECT query.',
    example: "Two 'organic' users where 1 made 3 purchases -> ('organic', 2, 1, 0.5)",
    schemas: [
      {
        name: 'users',
        columns: [
          { name: 'user_id', type: 'INTEGER' },
          { name: 'channel', type: 'TEXT' },
        ],
        sampleRows: [
          [1, 'organic'],
          [2, 'organic'],
          [3, null],
        ],
      },
      {
        name: 'purchases',
        columns: [
          { name: 'purchase_id', type: 'INTEGER' },
          { name: 'user_id', type: 'INTEGER' },
          { name: 'amount', type: 'REAL' },
        ],
        sampleRows: [
          [10, 1, 20],
          [11, 1, 30],
          [12, 1, 40],
        ],
      },
    ],
    sampleFixtureSql: `
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'organic'), (2, 'organic'), (3, NULL);
INSERT INTO purchases VALUES (10, 1, 20), (11, 1, 30), (12, 1, 40);
`,
    starterCode: `SELECT
    u.channel AS channel,
    COUNT(u.user_id) AS total_users,
    COUNT(p.user_id) AS buyers,
    0.0 AS conversion_rate
FROM users AS u
LEFT JOIN purchases AS p
    ON p.user_id = u.user_id
GROUP BY u.channel
ORDER BY channel ASC;
`,
    referenceSolution: `SELECT
    COALESCE(u.channel, 'unknown') AS channel,
    COUNT(DISTINCT u.user_id) AS total_users,
    COUNT(DISTINCT p.user_id) AS buyers,
    1.0 * COUNT(DISTINCT p.user_id) / COUNT(DISTINCT u.user_id) AS conversion_rate
FROM users AS u
LEFT JOIN purchases AS p
    ON p.user_id = u.user_id
GROUP BY COALESCE(u.channel, 'unknown')
ORDER BY channel ASC;
`,
    explanation:
      'COALESCE normalizes NULL channels into \'unknown\' so NULL and explicit \'unknown\' rows merge cleanly, while COUNT(DISTINCT ...) eliminates row-multiplication from multiple purchases per user.',
    complexity: 'Time O((|users| + |purchases|) log |users|)',
    commonMistakes: [
      'Using COUNT(u.user_id) without DISTINCT, inflating total_users when a user has multiple purchases.',
      'Integer division buyers / total_users returning 0.',
      'Using INNER JOIN and losing zero-purchase channels.',
    ],
    tests: [
      {
        name: "Uses COALESCE and COUNT DISTINCT to prevent fan-out inflation",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'organic'), (2, 'organic'), (3, NULL);
INSERT INTO purchases VALUES (10, 1, 20), (11, 1, 30), (12, 1, 40);
""")
assert db.execute(submitted_sql).fetchall() == [
    ("organic", 2, 1, 0.5),
    ("unknown", 1, 0, 0.0),
]
db.close()`,
      },
      {
        name: "Returns empty result when users table is empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO purchases VALUES (1, 99, 50);
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Combines NULL channels with explicit unknown channel rows",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, NULL), (2, 'unknown');
INSERT INTO purchases VALUES (10, 1, 50);
""")
assert db.execute(submitted_sql).fetchall() == [("unknown", 2, 1, 0.5)]
db.close()`,
      },
      {
        name: "Handles zero purchases across all channels",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'ads'), (2, 'email');
""")
assert db.execute(submitted_sql).fetchall() == [
    ("ads", 1, 0, 0.0),
    ("email", 1, 0, 0.0),
]
db.close()`,
      },
      {
        name: "Handles 100 percent conversion cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'ref'), (2, 'ref');
INSERT INTO purchases VALUES (10, 1, 10), (11, 2, 10), (12, 2, 20);
""")
assert db.execute(submitted_sql).fetchall() == [("ref", 2, 2, 1.0)]
db.close()`,
      },
      {
        name: "Ignores orphan purchases for nonexistent users",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'ads');
INSERT INTO purchases VALUES (10, 999, 50);
""")
assert db.execute(submitted_sql).fetchall() == [("ads", 1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Outputs exact column names in order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'ads');
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["channel", "total_users", "buyers", "conversion_rate"]
db.close()`,
      },
      {
        name: "Orders channels alphabetically",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'social'), (2, 'direct'), (3, 'ads');
""")
rows = db.execute(submitted_sql).fetchall()
assert [r[0] for r in rows] == ["ads", "direct", "social"]
db.close()`,
      },
      {
        name: "Produces non-integer fractional conversion rate",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'a'), (2, 'a'), (3, 'a');
INSERT INTO purchases VALUES (10, 2, 5);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[0][3] - (1.0 / 3.0)) < 1e-9
db.close()`,
      },
      {
        name: "Handles duplicate user rows in users table without double counting",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (user_id INTEGER, channel TEXT);
CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1, 'ads'), (1, 'ads'), (2, 'ads');
INSERT INTO purchases VALUES (10, 1, 10);
""")
assert db.execute(submitted_sql).fetchall() == [("ads", 2, 1, 0.5)]
db.close()`,
      },
      {
        name: "Additional: deduplicates repeat user_ids in users and repeat purchases per buyer",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE users (user_id INTEGER, channel TEXT); CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1,"ads"),(1,"ads"),(2,"ads"); INSERT INTO purchases VALUES (10,1,20),(11,1,30);""")
assert db.execute(submitted_sql).fetchall() == [("ads", 2, 1, 0.5)]
db.close()`,
      },
      {
        name: "Additional: coalesces NULL channel into unknown and orders ascending by channel",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE users (user_id INTEGER, channel TEXT); CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1,NULL),(2,"organic"); INSERT INTO purchases VALUES (10,1,5);""")
assert db.execute(submitted_sql).fetchall() == [("organic", 1, 0, 0.0), ("unknown", 1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: ignores orphan purchases whose user_id is missing from users",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE users (user_id INTEGER, channel TEXT); CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);
INSERT INTO users VALUES (1,"seo"); INSERT INTO purchases VALUES (10,999,100);""")
assert db.execute(submitted_sql).fetchall() == [("seo", 1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Additional: handles empty users table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE users (user_id INTEGER, channel TEXT); CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: checks exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE users (user_id INTEGER, channel TEXT); CREATE TABLE purchases (purchase_id INTEGER, user_id INTEGER, amount REAL);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["channel", "total_users", "buyers", "conversion_rate"]
db.close()`,
      },
    ],
    hints: [
      'Wrap channel with COALESCE(u.channel, \'unknown\') in both SELECT and GROUP BY.',
      'Multiply by 1.0 before dividing so SQLite computes floating-point conversion_rate.',
    ],
  },
  {
    id: 26,
    title: "Pivot Experiment Metrics to Columns",
    topic: "Pandas",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["pandas", "pivot", "reshaping"],
    prerequisites: [3],
    learningGoal: "Reshape tidy observations while controlling output column order and missing combinations.",
    prompt: "Experiment trackers store metrics in narrow key-value rows, while comparison reports expect one wide row per run with fixed metric columns.\n\nWrite `metrics_wide(results, metric_order)` pivoting unique `(run_id, metric)` records into one row per `run_id` sorted ascending, with columns `[\"run_id\", *metric_order]` (`NaN` for missing entries). Handle empty `results` cleanly without mutating inputs.",
    constraints: ["Each (run_id, metric) pair is unique; all metrics appear in metric_order.", "Output columns must be [\"run_id\", *metric_order] sorted ascending by run_id with RangeIndex.", "Missing run-metric entries remain NaN. Do not mutate results."],
    signature: "metrics_wide(results, metric_order)",
    example: "Input:  run 'b' has (accuracy=0.8, loss=0.4), run 'a' has (accuracy=0.9), metric_order=['loss', 'accuracy']\nOutput: columns ['run_id', 'loss', 'accuracy'], row 'a' has loss=NaN",
    schemas: [{"name": "results (DataFrame)", "columns": [{"name": "run_id", "type": "str"}, {"name": "metric", "type": "str"}, {"name": "value", "type": "float"}], "sampleRows": [["b", "accuracy", 0.8], ["a", "accuracy", 0.9], ["b", "loss", 0.4]]}],
    runSnippet: "metrics_wide(pd.DataFrame({\"run_id\": [\"b\", \"a\", \"b\"], \"metric\": [\"accuracy\", \"accuracy\", \"loss\"], \"value\": [0.8, 0.9, 0.4]}), [\"loss\", \"accuracy\"])",
    starterCode: `import pandas as pd

def metrics_wide(results, metric_order):
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def metrics_wide(results, metric_order):
    cols = ["run_id", *metric_order]
    if results.empty:
        return pd.DataFrame(columns=cols)
    pivoted = results.pivot(index="run_id", columns="metric", values="value")
    pivoted = pivoted.reindex(columns=list(metric_order))
    pivoted = pivoted.sort_index().reset_index()
    pivoted.columns.name = None
    return pivoted[cols]
`,
    explanation: "Handle empty DataFrame upfront, pivot on index=\"run_id\", columns=\"metric\", values=\"value\", reindex columns to metric_order so absent metrics stay NaN, sort index, and reset index.",
    complexity: "Time O(n log n), Space O(|runs| * |metrics|)",
    commonMistakes: ["Dropping columns in metric_order that have zero observations.", "Leaving columns.name = \"metric\" or run_id as the DataFrame index."],
    tests: [
      {
        name: "Pivots metrics in exact metric_order with NaN for missing entries",
        code: `import numpy as np
import pandas as pd
results = pd.DataFrame({
    "run_id": ["b", "a", "b"],
    "metric": ["accuracy", "accuracy", "loss"],
    "value": [0.8, 0.9, 0.4],
})
out = metrics_wide(results, ["loss", "accuracy"])
assert list(out.columns) == ["run_id", "loss", "accuracy"]
assert list(out["run_id"]) == ["a", "b"]
assert pd.isna(out.loc[0, "loss"]) and np.isclose(out.loc[0, "accuracy"], 0.9)
assert np.isclose(out.loc[1, "loss"], 0.4) and np.isclose(out.loc[1, "accuracy"], 0.8)`,
      },
      {
        name: "Does not mutate results or metric_order",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["r1"], "metric": ["acc"], "value": [0.5]})
order = ["loss", "acc"]
snap = results.copy()
_ = metrics_wide(results, order)
assert results.equals(snap) and order == ["loss", "acc"]`,
      },
      {
        name: "Includes columns for metrics in metric_order absent from results",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["r1"], "metric": ["acc"], "value": [0.95]})
out = metrics_wide(results, ["f1", "acc", "auc"])
assert list(out.columns) == ["run_id", "f1", "acc", "auc"]
assert pd.isna(out.loc[0, "f1"]) and pd.isna(out.loc[0, "auc"])`,
      },
      {
        name: "Preserves zero values without confusing them with missing",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["r1"], "metric": ["loss"], "value": [0.0]})
out = metrics_wide(results, ["loss", "acc"])
assert out.loc[0, "loss"] == 0.0 and pd.isna(out.loc[0, "acc"])`,
      },
      {
        name: "Sorts rows ascending by run_id",
        code: `import pandas as pd
results = pd.DataFrame({
    "run_id": ["run_10", "run_02", "run_01"],
    "metric": ["m", "m", "m"],
    "value": [1.0, 2.0, 3.0],
})
out = metrics_wide(results, ["m"])
assert list(out["run_id"]) == ["run_01", "run_02", "run_10"]`,
      },
      {
        name: "Handles empty results DataFrame",
        code: `import pandas as pd
empty = pd.DataFrame({
    "run_id": pd.Series(dtype="object"),
    "metric": pd.Series(dtype="object"),
    "value": pd.Series(dtype="float64"),
})
out = metrics_wide(empty, ["loss", "acc"])
assert out.empty and list(out.columns) == ["run_id", "loss", "acc"]`,
      },
      {
        name: "Uses a clean RangeIndex and unnamed columns axis",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["b", "a"], "metric": ["x", "x"], "value": [1.0, 2.0]})
out = metrics_wide(results, ["x"])
assert list(out.index) == [0, 1]
assert out.columns.name is None`,
      },
      {
        name: "Supports integer run IDs",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": [3, 1, 2], "metric": ["z", "a", "z"], "value": [0.3, 0.1, 0.2]})
out = metrics_wide(results, ["z", "a"])
assert list(out["run_id"]) == [1, 2, 3]
assert list(out.columns) == ["run_id", "z", "a"]`,
      },
      {
        name: "Handles complete non-overlapping metrics across runs",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["r1", "r2"], "metric": ["m1", "m2"], "value": [1.0, 2.0]})
out = metrics_wide(results, ["m2", "m1"])
assert pd.isna(out.loc[0, "m2"]) and out.loc[0, "m1"] == 1.0
assert out.loc[1, "m2"] == 2.0 and pd.isna(out.loc[1, "m1"])`,
      },
      {
        name: "Ignores non-default row index on input",
        code: `import pandas as pd
results = pd.DataFrame({"run_id": ["r1"], "metric": ["a"], "value": [0.7]}, index=[42])
out = metrics_wide(results, ["a"])
assert list(out.index) == [0] and out.loc[0, "a"] == 0.7`,
      },
      {
        name: "Additional: preserves explicit non-alphabetical metric_order",
        code: `import pandas as pd
df = pd.DataFrame({"run_id": [1, 1], "metric": ["auc", "f1"], "value": [0.9, 0.8]})
res = metrics_wide(df, ["f1", "auc"])
assert list(res.columns) == ["run_id", "f1", "auc"] and res.loc[0, "f1"] == 0.8`,
      },
      {
        name: "Additional: fills missing metric cells with NaN cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"run_id": [2, 1], "metric": ["acc", "loss"], "value": [0.95, 0.1]})
res = metrics_wide(df, ["acc", "loss"])
assert res["run_id"].tolist() == [1, 2] and pd.isna(res.loc[0, "acc"]) and pd.isna(res.loc[1, "loss"])`,
      },
      {
        name: "Additional: handles empty input returning clean column schema",
        code: `import pandas as pd
df = pd.DataFrame({"run_id": pd.Series(dtype="int64"), "metric": pd.Series(dtype=str), "value": pd.Series(dtype="float64")})
res = metrics_wide(df, ["loss", "acc"])
assert res.empty and list(res.columns) == ["run_id", "loss", "acc"]`,
      },
      {
        name: "Additional: omits extra trailing axis name on columns",
        code: `import pandas as pd
df = pd.DataFrame({"run_id": [1], "metric": ["m"], "value": [1.0]})
assert metrics_wide(df, ["m"]).columns.name is None`,
      },
      {
        name: "Additional: does not mutate input DataFrame or metric_order list",
        code: `import pandas as pd
df = pd.DataFrame({"run_id": [1], "metric": ["a"], "value": [0.5]})
order = ["a", "b"]; orig = df.copy()
_ = metrics_wide(df, order)
pd.testing.assert_frame_equal(df, orig) and order == ["a", "b"]`,
      },
    ],
    hints: ["Use results.pivot(index=\"run_id\", columns=\"metric\", values=\"value\").", "Call .reindex(columns=list(metric_order)) and clear pivoted.columns.name = None."],
  },
  {
    id: 50,
    title: "Add Chronological Cumulative Revenue per Customer",
    topic: "Pandas",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["pandas", "cumsum", "time-series"],
    prerequisites: [24],
    learningGoal: "Compute a within-entity cumulative feature in deterministic event order.",
    prompt: "Computing cumulative customer spend at the time of each transaction requires chronological sorting per customer even when table rows arrive out of order.\n\nWrite `add_customer_cumulative_revenue(transactions)` appending `customer_cumulative` ordered by `(timestamp, transaction_id)` per customer, while returning all rows in their exact original order and index without mutating `transactions`.",
    constraints: ["transactions has columns customer_id, transaction_id, timestamp, amount.", "Preserve original row order and index; compute per-customer cumsum sorted by (timestamp, transaction_id).", "Do not mutate transactions."],
    signature: "add_customer_cumulative_revenue(transactions)",
    example: "Customer 1: tx 5 (Jan 1) = 2.0, tx 20 (Jan 2) = 5.0\nOutput keeps row order [tx 20, tx 5] with customer_cumulative = [7.0, 2.0]",
    schemas: [{"name": "transactions (DataFrame)", "columns": [{"name": "customer_id", "type": "int"}, {"name": "transaction_id", "type": "int"}, {"name": "timestamp", "type": "datetime"}, {"name": "amount", "type": "float"}], "sampleRows": [[1, 20, "2026-01-02", 5.0], [2, 10, "2026-01-01", 10.0], [1, 5, "2026-01-01", 2.0]]}],
    runSnippet: "add_customer_cumulative_revenue(pd.DataFrame({\"customer_id\": [1, 2, 1], \"transaction_id\": [20, 10, 5], \"timestamp\": pd.to_datetime([\"2026-01-02\", \"2026-01-01\", \"2026-01-01\"]), \"amount\": [5.0, 10.0, 2.0]}))",
    starterCode: `import numpy as np
import pandas as pd

def add_customer_cumulative_revenue(transactions):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np
import pandas as pd

def add_customer_cumulative_revenue(transactions):
    out = transactions.copy()
    if out.empty:
        out["customer_cumulative"] = pd.Series(dtype="float64")
        return out
    orig_pos = np.arange(len(out))
    out["_orig_pos"] = orig_pos
    sorted_df = out.sort_values(["customer_id", "timestamp", "transaction_id"], kind="mergesort")
    sorted_df["customer_cumulative"] = sorted_df.groupby("customer_id", sort=False)["amount"].cumsum()
    restored = sorted_df.sort_values("_orig_pos", kind="mergesort").drop(columns=["_orig_pos"])
    restored.index = transactions.index
    return restored
`,
    explanation: "Record original row positions, sort stably by (customer_id, timestamp, transaction_id), compute groupby(\"customer_id\")[\"amount\"].cumsum(), then restore original row order and index.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Returning rows in sorted chronological order instead of restoring original row order.", "Not breaking timestamp ties by transaction_id."],
    tests: [
      {
        name: "Computes per-customer cumulative revenue and restores original row order",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 2, 1],
    "transaction_id": [20, 10, 5],
    "timestamp": pd.to_datetime(["2026-01-02", "2026-01-01", "2026-01-01"]),
    "amount": [5.0, 10.0, 2.0],
})
res = add_customer_cumulative_revenue(tx)
assert list(res.columns) == ["customer_id", "transaction_id", "timestamp", "amount", "customer_cumulative"]
assert list(res["transaction_id"]) == [20, 10, 5]
assert np.allclose(res["customer_cumulative"], [7.0, 10.0, 2.0])`,
      },
      {
        name: "Does not mutate the input DataFrame",
        code: `import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 1],
    "transaction_id": [2, 1],
    "timestamp": pd.to_datetime(["2026-01-02", "2026-01-01"]),
    "amount": [3.0, 4.0],
})
snap = tx.copy()
_ = add_customer_cumulative_revenue(tx)
assert tx.equals(snap)`,
      },
      {
        name: "Breaks equal timestamp ties using ascending transaction_id",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 1, 1],
    "transaction_id": [30, 10, 20],
    "timestamp": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-01"]),
    "amount": [100.0, 1.0, 10.0],
})
res = add_customer_cumulative_revenue(tx)
# Chronological order by transaction_id: 10(1) -> 20(11) -> 30(111)
# Original row order: 30, 10, 20
assert list(res["transaction_id"]) == [30, 10, 20]
assert np.allclose(res["customer_cumulative"], [111.0, 1.0, 11.0])`,
      },
      {
        name: "Isolates cumulative sums across multiple interleaved customers",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": ["b", "a", "b", "a"],
    "transaction_id": [4, 3, 2, 1],
    "timestamp": pd.to_datetime(["2026-01-04", "2026-01-03", "2026-01-02", "2026-01-01"]),
    "amount": [20, 30, 5, 10],
})
res = add_customer_cumulative_revenue(tx)
assert np.allclose(res["customer_cumulative"], [25, 40, 5, 10])`,
      },
      {
        name: "Handles empty transactions DataFrame",
        code: `import pandas as pd
empty = pd.DataFrame({
    "customer_id": pd.Series(dtype="int64"),
    "transaction_id": pd.Series(dtype="int64"),
    "timestamp": pd.Series(dtype="datetime64[ns]"),
    "amount": pd.Series(dtype="float64"),
})
res = add_customer_cumulative_revenue(empty)
assert res.empty
assert list(res.columns) == ["customer_id", "transaction_id", "timestamp", "amount", "customer_cumulative"]`,
      },
      {
        name: "Handles negative refund amounts accurately",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 1, 1],
    "transaction_id": [1, 2, 3],
    "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    "amount": [10.0, -10.0, 4.5],
})
res = add_customer_cumulative_revenue(tx)
assert np.allclose(res["customer_cumulative"], [10.0, 0.0, 4.5])`,
      },
      {
        name: "Preserves non-default input DataFrame index",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 1],
    "transaction_id": [2, 1],
    "timestamp": pd.to_datetime(["2026-02-01", "2026-01-01"]),
    "amount": [5.0, 2.0],
}, index=["row_a", "row_b"])
res = add_customer_cumulative_revenue(tx)
assert list(res.index) == ["row_a", "row_b"]
assert np.allclose(res["customer_cumulative"], [7.0, 2.0])`,
      },
      {
        name: "Handles single transaction per customer",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [10, 20, 30],
    "transaction_id": [3, 1, 2],
    "timestamp": pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"]),
    "amount": [7.5, 2.5, 9.0],
})
res = add_customer_cumulative_revenue(tx)
assert np.allclose(res["customer_cumulative"], [7.5, 2.5, 9.0])`,
      },
      {
        name: "Handles string transaction IDs in tie-break",
        code: `import numpy as np
import pandas as pd
tx = pd.DataFrame({
    "customer_id": [1, 1],
    "transaction_id": ["tx_b", "tx_a"],
    "timestamp": pd.to_datetime(["2026-01-01 12:00", "2026-01-01 12:00"]),
    "amount": [8.0, 2.0],
})
res = add_customer_cumulative_revenue(tx)
assert np.allclose(res["customer_cumulative"], [10.0, 2.0])`,
      },
      {
        name: "Preserves original order on 2000 out-of-order transactions",
        code: `import pandas as pd
tx = pd.DataFrame({
    "customer_id": [i % 25 for i in range(2000)],
    "transaction_id": [2000 - i for i in range(2000)],
    "timestamp": pd.to_datetime(["2026-01-01"] * 2000) + pd.to_timedelta([i % 17 for i in range(2000)], unit="D"),
    "amount": [1.0] * 2000,
})
res = add_customer_cumulative_revenue(tx)
assert list(res["transaction_id"]) == list(tx["transaction_id"])
assert len(res) == 2000`,
      },
      {
        name: "Additional: breaks equal timestamps using ascending transaction_id while restoring row order",
        code: `import pandas as pd
df = pd.DataFrame({"customer_id": [1, 1], "transaction_id": [20, 10], "timestamp": [5, 5], "amount": [100.0, 25.0]}, index=[7, 3])
res = add_customer_cumulative_revenue(df)
assert list(res.index) == [7, 3] and res["customer_cumulative"].tolist() == [125.0, 25.0]`,
      },
      {
        name: "Additional: isolates cumulative sums per customer across interleaved rows",
        code: `import pandas as pd
df = pd.DataFrame({"customer_id": ["a", "b", "a"], "transaction_id": [1, 2, 3], "timestamp": [1, 1, 2], "amount": [10.0, 50.0, 20.0]})
assert add_customer_cumulative_revenue(df)["customer_cumulative"].tolist() == [10.0, 50.0, 30.0]`,
      },
      {
        name: "Additional: handles empty DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"customer_id": pd.Series(dtype=int), "transaction_id": pd.Series(dtype=int), "timestamp": pd.Series(dtype=int), "amount": pd.Series(dtype=float)})
res = add_customer_cumulative_revenue(df)
assert res.empty and "customer_cumulative" in res.columns`,
      },
      {
        name: "Additional: preserves all original columns in output",
        code: `import pandas as pd
df = pd.DataFrame({"customer_id": [1], "transaction_id": [1], "timestamp": [1], "amount": [5.0], "note": ["ok"]})
assert list(add_customer_cumulative_revenue(df).columns) == ["customer_id", "transaction_id", "timestamp", "amount", "note", "customer_cumulative"]`,
      },
      {
        name: "Additional: does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"customer_id": [1, 1], "transaction_id": [2, 1], "timestamp": [2, 1], "amount": [3.0, 4.0]})
orig = df.copy()
_ = add_customer_cumulative_revenue(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
    ],
    hints: ["Save _orig_pos = np.arange(len(out)) before sorting.", "Sort back by _orig_pos and restore restored.index = transactions.index."],
  },
  {
    id: 51,
    title: "Calculate Month-Over-Month Revenue Change (SQL)",
    topic: "SQL",
    difficulty: "Medium",
    time: "30 min",
    language: "sql",
    status: 'study',
    tags: ["sql", "window-functions", "lag", "time-series"],
    prerequisites: [23],
    learningGoal: "Aggregate to a monthly grain before applying `LAG`.",
    prompt: "Month-over-month revenue growth tracks momentum across observed billing periods.\n\nWrite a SQLite `SELECT` query aggregating `sales(sold_at, amount)` by observed `YYYY-MM` `month` (without fabricating empty months), returning `month`, `revenue`, `previous_revenue`, and `pct_change = (revenue - previous_revenue) / previous_revenue` (`NULL` on the first month or when `previous_revenue = 0`), ordered by `month`.",
    constraints: ["sales has columns sold_at (ISO date YYYY-MM-DD) and amount.", "Only emit months present in sales; return NULL pct_change for first month or when previous_revenue == 0.", "Columns: month, revenue, previous_revenue, pct_change ordered by month."],
    signature: "Write a SQLite SELECT query.",
    example: "Monthly totals: 2026-01 -> 100.0, 2026-02 -> 120.0\nOutput row 2: ('2026-02', 120.0, 100.0, 0.2)",
    schemas: [{"name": "sales", "columns": [{"name": "sold_at", "type": "TEXT"}, {"name": "amount", "type": "REAL"}], "sampleRows": [["2026-01-05", 40.0], ["2026-01-20", 60.0], ["2026-02-10", 120.0]]}],
    sampleFixtureSql: `CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ('2026-01-05', 40), ('2026-01-20', 60), ('2026-02-10', 120);`,
    starterCode: `-- Write a SQLite SELECT query.
SELECT
    month,
    revenue,
    previous_revenue,
    pct_change
FROM sales;
`,
    referenceSolution: `WITH monthly AS (
    SELECT
        strftime('%Y-%m', sold_at) AS month,
        SUM(amount) * 1.0 AS revenue
    FROM sales
    GROUP BY strftime('%Y-%m', sold_at)
),
with_prev AS (
    SELECT
        month,
        revenue,
        LAG(revenue) OVER (ORDER BY month) AS previous_revenue
    FROM monthly
)
SELECT
    month,
    revenue,
    previous_revenue,
    CASE
        WHEN previous_revenue IS NULL OR previous_revenue = 0 THEN NULL
        ELSE (revenue - previous_revenue) / previous_revenue
    END AS pct_change
FROM with_prev
ORDER BY month;
`,
    explanation: "First aggregate sales by strftime(\"%Y-%m\", sold_at), then apply LAG(revenue) OVER (ORDER BY month) and guard division by zero or NULL using CASE.",
    complexity: "Time O(n log n)",
    commonMistakes: ["Running LAG before aggregating monthly totals.", "Dividing by previous_revenue = 0 instead of returning NULL."],
    tests: [
      {
        name: "Computes monthly revenue and percentage change over observed months",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES
    ('2026-01-05', 40), ('2026-01-20', 60),
    ('2026-02-10', 120);
""")
rows = db.execute(submitted_sql).fetchall()
assert len(rows) == 2
assert rows[0][0] == "2026-01" and abs(rows[0][1] - 100.0) < 1e-9 and rows[0][2] is None and rows[0][3] is None
assert rows[1][0] == "2026-02" and abs(rows[1][1] - 120.0) < 1e-9 and abs(rows[1][2] - 100.0) < 1e-9 and abs(rows[1][3] - 0.2) < 1e-9
db.close()`,
      },
      {
        name: "Returns empty result for empty sales table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE sales (sold_at TEXT, amount REAL);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Avoids integer division truncation on integer amount columns",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount INTEGER);
INSERT INTO sales VALUES ('2026-01-01', 100), ('2026-02-01', 120);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[1][3] - 0.2) < 1e-9
db.close()`,
      },
      {
        name: "Returns NULL percentage change when previous observed month has zero revenue",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES
    ('2026-01-01', 10), ('2026-01-02', -10),
    ('2026-02-01', 50);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[0][1]) < 1e-9
assert rows[1][0] == "2026-02" and abs(rows[1][2]) < 1e-9 and rows[1][3] is None
db.close()`,
      },
      {
        name: "Uses previous observed month across gap months without inserting absent months",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES
    ('2026-01-15', 100),
    ('2026-04-10', 150);
""")
rows = db.execute(submitted_sql).fetchall()
assert len(rows) == 2
assert rows[1][0] == "2026-04" and abs(rows[1][2] - 100.0) < 1e-9 and abs(rows[1][3] - 0.5) < 1e-9
db.close()`,
      },
      {
        name: "Handles revenue decreases with negative percentage change",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ('2026-01-01', 200), ('2026-02-01', 150);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[1][3] - (-0.25)) < 1e-9
db.close()`,
      },
      {
        name: "Orders months chronologically across year boundaries regardless of insertion order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES
    ('2026-01-10', 150),
    ('2025-12-20', 100),
    ('2025-11-05', 50);
""")
rows = db.execute(submitted_sql).fetchall()
assert [r[0] for r in rows] == ["2025-11", "2025-12", "2026-01"]
assert abs(rows[1][3] - 1.0) < 1e-9 and abs(rows[2][3] - 0.5) < 1e-9
db.close()`,
      },
      {
        name: "Handles single observed month",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ('2026-06-01', 25), ('2026-06-15', 75);
""")
rows = db.execute(submitted_sql).fetchall()
assert len(rows) == 1
assert rows[0][0] == "2026-06" and abs(rows[0][1] - 100.0) < 1e-9 and rows[0][2] is None and rows[0][3] is None
db.close()`,
      },
      {
        name: "Handles zero current revenue over positive previous revenue",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ('2026-01-01', 100), ('2026-02-01', 0);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[1][3] - (-1.0)) < 1e-9
db.close()`,
      },
      {
        name: "Aggregates many daily transactions per month accurately",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE sales (sold_at TEXT, amount REAL);")
db.executemany("INSERT INTO sales VALUES (?, ?)", [(f"2026-01-{d:02d}", 10.0) for d in range(1, 11)])
db.executemany("INSERT INTO sales VALUES (?, ?)", [(f"2026-02-{d:02d}", 15.0) for d in range(1, 11)])
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[0][1] - 100.0) < 1e-9 and abs(rows[1][1] - 150.0) < 1e-9 and abs(rows[1][3] - 0.5) < 1e-9
db.close()`,
      },
      {
        name: "Additional: returns NULL pct_change when previous month revenue is 0",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ("2025-01-10", 0), ("2025-02-05", 100);""")
assert db.execute(submitted_sql).fetchall() == [("2025-01", 0.0, None, None), ("2025-02", 100.0, 0.0, None)]
db.close()`,
      },
      {
        name: "Additional: aggregates multiple orders inside each calendar month cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ("2025-01-01", 40), ("2025-01-20", 60), ("2025-02-15", 50);""")
assert db.execute(submitted_sql).fetchall() == [("2025-01", 100.0, None, None), ("2025-02", 50.0, 100.0, -0.5)]
db.close()`,
      },
      {
        name: "Additional: does not synthesize missing gap months",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (sold_at TEXT, amount REAL);
INSERT INTO sales VALUES ("2025-01-05", 10), ("2025-04-05", 25);""")
assert db.execute(submitted_sql).fetchall() == [("2025-01", 10.0, None, None), ("2025-04", 25.0, 10.0, 1.5)]
db.close()`,
      },
      {
        name: "Additional: handles empty sales table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (sold_at TEXT, amount REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: verifies exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (sold_at TEXT, amount REAL);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["month", "revenue", "previous_revenue", "pct_change"]
db.close()`,
      },
    ],
    hints: ["Use a CTE with strftime(\"%Y-%m\", sold_at) AS month and SUM(amount) * 1.0 AS revenue.", "Wrap pct_change in CASE WHEN previous_revenue IS NULL OR previous_revenue = 0 THEN NULL ELSE ... END."],
  },
  {
    id: 52,
    title: "Group Events into Inactivity-Based Sessions (SQL)",
    topic: "SQL",
    difficulty: "Hard",
    time: "40 min",
    language: "sql",
    status: 'study',
    tags: ["sql", "window-functions", "sessionization"],
    prerequisites: [21, 51],
    learningGoal: "Use `LAG` and a cumulative window sum to derive sessions from event streams.",
    prompt: "Sessionization turns raw user clickstreams into activity sessions split whenever inactivity exceeds a timeout threshold.\n\nWrite a SQLite `SELECT` query over `events(user_id, event_id, event_time)` starting a new session strictly when the gap from the user's prior event exceeds `1800` seconds (a gap of `1800` remains in the same session). Return `user_id`, 1-based `session_number`, `session_start`, `session_end`, and `event_count`, ordered by `user_id, session_number`.",
    constraints: ["events has columns user_id, event_id, event_time (integer epoch seconds).", "Start a new session strictly when gap > 1800 seconds (gap == 1800 stays in same session).", "Output user_id, session_number (1-based), session_start, session_end, event_count ordered by user_id, session_number."],
    signature: "Write a SQLite SELECT query.",
    example: "User 1 events at t = 0, 1800, 3601\nOutput: session 1 -> (0, 1800, count=2), session 2 -> (3601, 3601, count=1)",
    schemas: [{"name": "events", "columns": [{"name": "user_id", "type": "INTEGER"}, {"name": "event_id", "type": "INTEGER"}, {"name": "event_time", "type": "INTEGER"}], "sampleRows": [[1, 10, 0], [1, 11, 1800], [1, 12, 3601]]}],
    sampleFixtureSql: `CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1, 10, 0), (1, 11, 1800), (1, 12, 3601);`,
    starterCode: `-- Write a SQLite SELECT query.
SELECT
    user_id,
    1 AS session_number,
    MIN(event_time) AS session_start,
    MAX(event_time) AS session_end,
    COUNT(*) AS event_count
FROM events
GROUP BY user_id;
`,
    referenceSolution: `WITH ordered AS (
    SELECT
        user_id,
        event_id,
        event_time,
        LAG(event_time) OVER (
            PARTITION BY user_id
            ORDER BY event_time, event_id
        ) AS prev_time
    FROM events
),
flagged AS (
    SELECT
        user_id,
        event_id,
        event_time,
        CASE
            WHEN prev_time IS NULL OR (event_time - prev_time) > 1800 THEN 1
            ELSE 0
        END AS is_new
    FROM ordered
),
sessionized AS (
    SELECT
        user_id,
        event_time,
        SUM(is_new) OVER (
            PARTITION BY user_id
            ORDER BY event_time, event_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS session_number
    FROM flagged
)
SELECT
    user_id,
    session_number,
    MIN(event_time) AS start_time,
    MAX(event_time) AS end_time,
    COUNT(*) AS event_count
FROM sessionized
GROUP BY user_id, session_number
ORDER BY user_id, session_number;
`,
    explanation: "Partition by user_id ordered by event_time, event_id; flag new_session = 1 whenever prev_time IS NULL or event_time - prev_time > 1800; take a running SUM(new_session) to form session_number; then GROUP BY (user_id, session_number).",
    complexity: "Time O(n log n)",
    commonMistakes: ["Starting a new session at >= 1800 instead of > 1800.", "Forgetting event_id as a deterministic tie-breaker in ORDER BY."],
    tests: [
      {
        name: "Keeps 1800-second gap in same session and splits on 1801-second gap",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES
    (1, 10, 0),
    (1, 11, 1800),
    (1, 12, 3601);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 0, 1800, 2),
    (1, 2, 3601, 3601, 1),
]
db.close()`,
      },
      {
        name: "Returns empty result for empty events table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Partitions sessions independently per user",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES
    (2, 1, 100), (1, 2, 100), (2, 3, 2000), (1, 4, 1500), (1, 5, 5000);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 100, 1500, 2),
    (1, 2, 5000, 5000, 1),
    (2, 1, 100, 100, 1),
    (2, 2, 2000, 2000, 1),
]
db.close()`,
      },
      {
        name: "Orders events chronologically even when inserted out of order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES
    (1, 1, 5000),
    (1, 2, 1000),
    (1, 3, 2000);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 1000, 2000, 2),
    (1, 2, 5000, 5000, 1),
]
db.close()`,
      },
      {
        name: "Handles simultaneous events with zero-second gaps",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES
    (1, 3, 1000), (1, 1, 1000), (1, 2, 1000), (1, 4, 3000);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 1000, 1000, 3),
    (1, 2, 3000, 3000, 1),
]
db.close()`,
      },
      {
        name: "Handles single event per user",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (9, 100, 1700000000);
""")
assert db.execute(submitted_sql).fetchall() == [(9, 1, 1700000000, 1700000000, 1)]
db.close()`,
      },
      {
        name: "Chains multiple 1800-second steps into one long session",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1, 1, 0), (1, 2, 1800), (1, 3, 3600), (1, 4, 5400);
""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 0, 5400, 4)]
db.close()`,
      },
      {
        name: "Numbers three or more sessions per user sequentially starting at one",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1, 1, 0), (1, 2, 2000), (1, 3, 4000), (1, 4, 4100), (1, 5, 7000);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 0, 0, 1),
    (1, 2, 2000, 2000, 1),
    (1, 3, 4000, 4100, 2),
    (1, 4, 7000, 7000, 1),
]
db.close()`,
      },
      {
        name: "Handles large Unix epoch timestamps",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1, 1, 1766590000), (1, 2, 1766591800), (1, 3, 1766593601);
""")
assert db.execute(submitted_sql).fetchall() == [
    (1, 1, 1766590000, 1766591800, 2),
    (1, 2, 1766593601, 1766593601, 1),
]
db.close()`,
      },
      {
        name: "Handles interleaved user_ids inserted out of user order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (30, 1, 10), (10, 2, 20), (20, 3, 30);
""")
rows = db.execute(submitted_sql).fetchall()
assert [r[0] for r in rows] == [10, 20, 30]
db.close()`,
      },
      {
        name: "Additional: exact 1800s gap remains in same session while 1801s splits",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1,1,1000),(1,2,2800),(1,3,4601);""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1000, 2800, 2), (1, 2, 4601, 4601, 1)]
db.close()`,
      },
      {
        name: "Additional: resets session_number cleanly at 1 for each distinct user_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (2,1,5000),(1,2,100),(1,3,10000);""")
assert db.execute(submitted_sql).fetchall() == [(1,1,100,100,1),(1,2,10000,10000,1),(2,1,5000,5000,1)]
db.close()`,
      },
      {
        name: "Additional: handles unsorted input rows and ties in event_time",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);
INSERT INTO events VALUES (1,5,200),(1,3,200),(1,1,100);""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 100, 200, 3)]
db.close()`,
      },
      {
        name: "Additional: handles empty events table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: checks exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_id INTEGER, event_time INTEGER);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["user_id", "session_number", "start_time", "end_time", "event_count"]
db.close()`,
      },
    ],
    hints: ["Compute prev_time with LAG(event_time) OVER (PARTITION BY user_id ORDER BY event_time, event_id).", "Use SUM(is_new_session) OVER (PARTITION BY user_id ORDER BY event_time, event_id) to label 1-based sessions."],
  },
  {
    id: 83,
    title: "Impute Missing Values by Group Median",
    topic: "Pandas",
    difficulty: "Medium",
    time: "30 min",
    language: "python",
    status: 'study',
    tags: ["pandas", "imputation", "groupby"],
    prerequisites: [6],
    learningGoal: "Fill missing numeric values using within-group medians with a clean fallback.",
    prompt: "Group-wise median imputation fills missing numeric measurements using typical values from the same cohort rather than mixing heterogeneous groups.\n\nImplement `impute_group_median(df)` filling missing entries in `value` with each `group`'s median, falling back to the global median when a group has no valid values (or `0.0` if all entries are missing), without mutating `df`.",
    constraints: ["df has columns group and value.", "Fill missing value entries with their group median, falling back to global median if a group is all-NaN (or 0.0 if all values everywhere are NaN).", "Do not mutate df."],
    signature: "impute_group_median(frame)",
    example: "Input:  group 'a'=[1.0, None, 3.0], group 'b'=[10.0, 20.0], group 'c'=[None]\nOutput: values [1.0, 2.0, 3.0, 10.0, 20.0, 6.5]",
    schemas: [{"name": "df (DataFrame)", "columns": [{"name": "group", "type": "str"}, {"name": "value", "type": "float | None"}], "sampleRows": [["a", 1.0], ["a", null], ["a", 3.0], ["b", 10.0], ["b", 20.0], ["c", null]]}],
    runSnippet: "impute_group_median(pd.DataFrame({\"group\": [\"a\", \"a\", \"a\", \"c\"], \"value\": [1.0, None, 3.0, None]}))",
    starterCode: `import pandas as pd

def impute_group_median(frame):
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def impute_group_median(frame):
    out = frame.copy()
    if out.empty:
        return out
    group_med = out.groupby("group")["value"].transform("median")
    global_med = out["value"].median()
    fill_fallback = 0.0 if pd.isna(global_med) else float(global_med)
    out["value"] = out["value"].fillna(group_med).fillna(fill_fallback)
    return out
`,
    explanation: "Copy df, compute aligned per-row group medians via groupby(\"group\")[\"value\"].transform(\"median\"), and chain .fillna(group_med).fillna(global_fallback).",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Failing when an entire group has only NaN values.", "Mutating the caller DataFrame."],
    tests: [
      {
        name: "Fills missing entries with each group median and falls back to global median",
        code: `import numpy as np
import pandas as pd
df = pd.DataFrame({
    "group": ["a", "a", "a", "b", "b", "c"],
    "value": [1.0, None, 3.0, 10.0, 20.0, None],
})
res = impute_group_median(df)
# Group a median=2.0, b median=15.0, global median=(1,3,10,20)->6.5
assert np.allclose(res["value"], [1.0, 2.0, 3.0, 10.0, 20.0, 6.5])`,
      },
      {
        name: "Does not mutate the input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"group": ["a", "a"], "value": [1.0, None]})
snap = df.copy()
_ = impute_group_median(df)
assert df.equals(snap)`,
      },
      {
        name: "Fills with zero when every value in the table is missing",
        code: `import numpy as np
import pandas as pd
df = pd.DataFrame({"group": ["a", "b"], "value": [None, np.nan]})
res = impute_group_median(df)
assert np.allclose(res["value"], [0.0, 0.0])`,
      },
      {
        name: "Preserves interleaved row order and non-default index",
        code: `import numpy as np
import pandas as pd
df = pd.DataFrame(
    {"group": ["b", "a", "b", "a"], "value": [None, 10.0, 20.0, None]},
    index=["r1", "r2", "r3", "r4"],
)
res = impute_group_median(df)
assert list(res.index) == ["r1", "r2", "r3", "r4"]
assert np.allclose(res["value"], [20.0, 10.0, 20.0, 10.0])`,
      },
      {
        name: "Preserves extra columns unchanged",
        code: `import pandas as pd
df = pd.DataFrame({"id": [101, 102], "group": ["g", "g"], "value": [4.0, None], "tag": ["x", "y"]})
res = impute_group_median(df)
assert list(res.columns) == ["id", "group", "value", "tag"]
assert list(res["tag"]) == ["x", "y"] and res.loc[1, "value"] == 4.0`,
      },
      {
        name: "Handles empty DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"group": pd.Series(dtype="object"), "value": pd.Series(dtype="float64")})
res = impute_group_median(df)
assert res.empty and list(res.columns) == ["group", "value"]`,
      },
      {
        name: "Uses median rather than mean on skewed group values",
        code: `import pandas as pd
df = pd.DataFrame({"group": ["a", "a", "a", "a"], "value": [1.0, 2.0, 100.0, None]})
res = impute_group_median(df)
assert res.loc[3, "value"] == 2.0`,
      },
      {
        name: "Handles groups with even number of observed values",
        code: `import pandas as pd
df = pd.DataFrame({"group": ["a", "a", "a"], "value": [2.0, 6.0, None]})
res = impute_group_median(df)
assert res.loc[2, "value"] == 4.0`,
      },
      {
        name: "Leaves DataFrames with no missing values unchanged",
        code: `import pandas as pd
df = pd.DataFrame({"group": ["a", "b"], "value": [1.5, 2.5]})
assert impute_group_median(df).equals(df)`,
      },
      {
        name: "Handles negative values and zero values properly",
        code: `import numpy as np
import pandas as pd
df = pd.DataFrame({"group": ["a", "a", "a", "b"], "value": [-10.0, 0.0, 10.0, None]})
res = impute_group_median(df)
assert np.allclose(res["value"], [-10.0, 0.0, 10.0, 0.0])`,
      },
      {
        name: "Additional: all-NaN group falls back to global median across valid values",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"group": ["a", "a", "b"], "value": [np.nan, np.nan, 7.5]})
res = impute_group_median(df)
assert res["value"].tolist() == [7.5, 7.5, 7.5]`,
      },
      {
        name: "Additional: all-NaN column everywhere falls back to 0.0",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"group": ["x", "y"], "value": [np.nan, np.nan]})
res = impute_group_median(df)
assert res["value"].tolist() == [0.0, 0.0]`,
      },
      {
        name: "Additional: leaves observed values and original DataFrame index untouched",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"group": ["g", "g"], "value": [10.0, np.nan]}, index=["r1", "r2"])
res = impute_group_median(df)
assert list(res.index) == ["r1", "r2"] and res.loc["r2", "value"] == 10.0`,
      },
      {
        name: "Additional: handles empty DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"group": pd.Series(dtype=str), "value": pd.Series(dtype="float64")})
assert impute_group_median(df).empty`,
      },
      {
        name: "Additional: does not mutate input DataFrame",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"group": ["a", "a"], "value": [1.0, np.nan]})
orig = df.copy()
_ = impute_group_median(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
    ],
    hints: ["group_med = out.groupby(\"group\")[\"value\"].transform(\"median\").", "Chain .fillna(group_med).fillna(fill_fallback)."],
  },
  {
    id: 84,
    title: "Clip Outliers by Percentile Bounds",
    topic: "Pandas",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["pandas", "outliers", "winsorization"],
    prerequisites: [],
    learningGoal: "Winsorize extreme numeric values using quantile bounds while preserving missing entries.",
    prompt: "Percentile clipping (winsorization) bounds extreme outliers to quantile thresholds without discarding valid observations.\n\nWrite `clip_outliers(series, lower_q, upper_q)` (`0 <= lower_q <= upper_q <= 1`) returning a new Series clipped into `[quantile(lower_q), quantile(upper_q)]`, preserving index, `NaN`s, and empty Series without mutating `series`.",
    constraints: ["0 <= lower_q <= upper_q <= 1.", "Preserve Series index and NaN positions; empty input returns empty copy.", "Do not mutate series."],
    signature: "clip_outliers(series, lower_q, upper_q)",
    example: "Input:  s = pd.Series([0.0, 10.0, 20.0, 100.0]), lower_q = 0.25, upper_q = 0.75\nOutput: pd.Series([7.5, 10.0, 20.0, 40.0])",
    schemas: [{"name": "series (Series)", "columns": [{"name": "value", "type": "float"}], "sampleRows": [[0.0], [10.0], [20.0], [100.0]]}],
    runSnippet: "clip_outliers(pd.Series([0.0, 10.0, 20.0, 100.0]), 0.25, 0.75)",
    starterCode: `import pandas as pd

def clip_outliers(series, lower_q, upper_q):
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def clip_outliers(series, lower_q, upper_q):
    if series.empty:
        return series.copy()
    lo = series.quantile(lower_q)
    hi = series.quantile(upper_q)
    return series.clip(lower=lo, upper=hi)
`,
    explanation: "Compute lo = series.quantile(lower_q) and hi = series.quantile(upper_q), then return series.clip(lower=lo, upper=hi).",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Dropping rows outside [lo, hi] instead of winsorizing (clipping) them to the boundary."],
    tests: [
      {
        name: "Clips values to linear quantile bounds",
        code: `import numpy as np
import pandas as pd
s = pd.Series([0.0, 10.0, 20.0, 100.0])
res = clip_outliers(s, 0.25, 0.75)
assert np.allclose(res, [7.5, 10.0, 20.0, 40.0])`,
      },
      {
        name: "Does not mutate input Series",
        code: `import pandas as pd
s = pd.Series([1.0, 50.0, 100.0])
snap = s.copy()
_ = clip_outliers(s, 0.1, 0.9)
assert s.equals(snap)`,
      },
      {
        name: "Preserves NaN values and custom index",
        code: `import numpy as np
import pandas as pd
s = pd.Series([0.0, None, 10.0, 100.0], index=["a", "b", "c", "d"])
res = clip_outliers(s, 0.25, 0.75)
assert list(res.index) == ["a", "b", "c", "d"]
assert pd.isna(res["b"])
assert np.allclose(res.dropna(), [5.0, 10.0, 55.0])`,
      },
      {
        name: "Handles empty Series cleanly",
        code: `import pandas as pd
s = pd.Series(dtype="float64", name="metric")
res = clip_outliers(s, 0.05, 0.95)
assert res.empty`,
      },
      {
        name: "Leaves values unchanged when lower_q is zero and upper_q is one",
        code: `import pandas as pd
s = pd.Series([-5.0, 0.0, 12.0])
assert clip_outliers(s, 0.0, 1.0).equals(s)`,
      },
      {
        name: "Collapses to median when lower_q equals upper_q at 0.5",
        code: `import numpy as np
import pandas as pd
s = pd.Series([1.0, 5.0, 99.0])
assert np.allclose(clip_outliers(s, 0.5, 0.5), [5.0, 5.0, 5.0])`,
      },
      {
        name: "Handles single-element Series",
        code: `import numpy as np
import pandas as pd
res = clip_outliers(pd.Series([42.0]), 0.1, 0.9)
assert np.allclose(res, [42.0])`,
      },
      {
        name: "Handles all-NaN Series without crashing",
        code: `import numpy as np
import pandas as pd
s = pd.Series([np.nan, np.nan])
res = clip_outliers(s, 0.1, 0.9)
assert res.isna().all() and len(res) == 2`,
      },
      {
        name: "Handles negative values cleanly",
        code: `import numpy as np
import pandas as pd
s = pd.Series([-100.0, -20.0, -10.0, 0.0])
res = clip_outliers(s, 0.25, 0.75)
assert np.allclose(res, [-40.0, -20.0, -10.0, -7.5])`,
      },
      {
        name: "Clips 1000 values within quantile range",
        code: `import numpy as np
import pandas as pd
rng = np.random.default_rng(84)
s = pd.Series(rng.normal(size=1000))
res = clip_outliers(s, 0.05, 0.95)
assert res.min() >= s.quantile(0.05) - 1e-12
assert res.max() <= s.quantile(0.95) + 1e-12`,
      },
      {
        name: "Additional: preserves NaN positions and custom index labels",
        code: `import numpy as np, pandas as pd
s = pd.Series([0.0, 10.0, np.nan, 100.0], index=["a", "b", "c", "d"])
out = clip_outliers(s, 0.0, 0.5)
assert list(out.index) == ["a", "b", "c", "d"] and pd.isna(out["c"])`,
      },
      {
        name: "Additional: empty series returns empty copy",
        code: `import pandas as pd
s = pd.Series([], dtype="float64")
out = clip_outliers(s, 0.1, 0.9)
assert out.empty and out is not s`,
      },
      {
        name: "Additional: lower_q == 0 and upper_q == 1 preserves values unchanged",
        code: `import pandas as pd
s = pd.Series([-10.0, 0.0, 50.0])
pd.testing.assert_series_equal(clip_outliers(s, 0.0, 1.0), s)`,
      },
      {
        name: "Additional: single quantile point collapses entire non-NaN series cleanly",
        code: `import pandas as pd
s = pd.Series([1.0, 5.0, 9.0])
out = clip_outliers(s, 0.5, 0.5)
assert out.tolist() == [5.0, 5.0, 5.0]`,
      },
      {
        name: "Additional: does not mutate input Series",
        code: `import pandas as pd
s = pd.Series([1.0, 100.0])
orig = s.copy()
_ = clip_outliers(s, 0.0, 0.5)
pd.testing.assert_series_equal(s, orig)`,
      },
    ],
    hints: ["Handle series.empty upfront with series.copy().", "Use series.clip(lower=series.quantile(lower_q), upper=series.quantile(upper_q))."],
  },
  {
    id: 85,
    title: "Deduplicate Keeping Latest Record per ID",
    topic: "Pandas",
    difficulty: "Easy",
    time: "20 min",
    language: "python",
    status: 'study',
    tags: ["pandas", "deduplication", "sorting"],
    prerequisites: [24],
    learningGoal: "Keep the most recent state per entity deterministically with stable tie-breaking.",
    prompt: "Deduplicating change-data-capture feeds keeps only the latest record per entity ID while resolving timestamp ties deterministically.\n\nWrite `deduplicate_latest(records)` keeping one row per `id` with greatest `updated_at` (breaking ties by later row appearance in `records`), sorted ascending by `id` with a clean `RangeIndex`. Handle empty frames without mutating `records`.",
    constraints: ["records has columns id, updated_at, value.", "Break updated_at ties in favor of the row appearing later in records.", "Sort output ascending by id with clean RangeIndex. Do not mutate records."],
    signature: "deduplicate_latest(records)",
    example: "Input:  (id=2, '2026-01-05', 'new'), (id=1, '2026-01-01', 'a'), (id=2, '2026-01-02', 'old')\nOutput: [(id=1, '2026-01-01', 'a'), (id=2, '2026-01-05', 'new')]",
    schemas: [{"name": "records (DataFrame)", "columns": [{"name": "id", "type": "int"}, {"name": "updated_at", "type": "str"}, {"name": "value", "type": "str"}], "sampleRows": [[2, "2026-01-05", "new_2"], [1, "2026-01-01", "only_1"], [2, "2026-01-02", "old_2"]]}],
    runSnippet: "deduplicate_latest(pd.DataFrame({\"id\": [2, 1, 2], \"updated_at\": [\"2026-01-05\", \"2026-01-01\", \"2026-01-02\"], \"value\": [\"new\", \"only\", \"old\"]}))",
    starterCode: `import numpy as np
import pandas as pd

def deduplicate_latest(records):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np
import pandas as pd

def deduplicate_latest(records):
    if records.empty:
        return records.copy().reset_index(drop=True)
    df = records.copy()
    df["_orig_order"] = np.arange(len(df))
    df = df.sort_values(["id", "updated_at", "_orig_order"], kind="mergesort")
    dedup = df.drop_duplicates(subset=["id"], keep="last")
    return dedup.drop(columns=["_orig_order"]).reset_index(drop=True)
`,
    explanation: "Track original row order _orig_order, sort by (id, updated_at, _orig_order), drop duplicates on id keeping \"last\", and reset index.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Keeping \"first\" instead of \"last\" on tied updated_at.", "Sorting descending and forgetting final ascending id order."],
    tests: [
      {
        name: "Keeps greatest updated_at per id even when rows are out of order",
        code: `import pandas as pd
df = pd.DataFrame({
    "id": [2, 1, 2],
    "updated_at": ["2026-01-05", "2026-01-01", "2026-01-02"],
    "value": ["new_2", "only_1", "old_2"],
})
res = deduplicate_latest(df)
assert list(res.columns) == ["id", "updated_at", "value"]
assert res.to_dict("records") == [
    {"id": 1, "updated_at": "2026-01-01", "value": "only_1"},
    {"id": 2, "updated_at": "2026-01-05", "value": "new_2"},
]`,
      },
      {
        name: "Does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"id": [2, 1], "updated_at": ["2026-01-02", "2026-01-01"], "value": ["b", "a"]})
snap = df.copy()
_ = deduplicate_latest(df)
assert df.equals(snap)`,
      },
      {
        name: "Breaks equal updated_at ties by keeping later original row",
        code: `import pandas as pd
df = pd.DataFrame({
    "id": [1, 1, 1],
    "updated_at": ["2026-02-01", "2026-02-01", "2026-01-01"],
    "value": ["first_tie", "second_tie", "older"],
})
res = deduplicate_latest(df)
assert res.to_dict("records") == [{"id": 1, "updated_at": "2026-02-01", "value": "second_tie"}]`,
      },
      {
        name: "Handles empty DataFrame preserving columns",
        code: `import pandas as pd
empty = pd.DataFrame({"id": [], "updated_at": [], "value": []})
res = deduplicate_latest(empty)
assert res.empty and list(res.columns) == ["id", "updated_at", "value"]`,
      },
      {
        name: "Resets row index to clean RangeIndex",
        code: `import pandas as pd
df = pd.DataFrame({"id": [10, 5], "updated_at": ["2026-01-01", "2026-01-02"], "value": ["x", "y"]}, index=[99, 42])
res = deduplicate_latest(df)
assert list(res.index) == [0, 1] and list(res["id"]) == [5, 10]`,
      },
      {
        name: "Handles datetime timestamps accurately",
        code: `import pandas as pd
df = pd.DataFrame({
    "id": [1, 1],
    "updated_at": pd.to_datetime(["2026-03-01 14:00", "2026-03-01 09:00"]),
    "value": ["afternoon", "morning"],
})
res = deduplicate_latest(df)
assert res.loc[0, "value"] == "afternoon"`,
      },
      {
        name: "Handles missing values in value column without dropping row",
        code: `import pandas as pd
df = pd.DataFrame({"id": [1, 1], "updated_at": ["2026-01-01", "2026-01-02"], "value": ["old", None]})
res = deduplicate_latest(df)
assert len(res) == 1 and pd.isna(res.loc[0, "value"])`,
      },
      {
        name: "Handles already unique IDs sorted cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"id": [3, 1, 2], "updated_at": ["2026-01-01"] * 3, "value": ["c", "a", "b"]})
res = deduplicate_latest(df)
assert list(res["id"]) == [1, 2, 3] and list(res["value"]) == ["a", "b", "c"]`,
      },
      {
        name: "Preserves string IDs sorted lexicographically",
        code: `import pandas as pd
df = pd.DataFrame({"id": ["u2", "u1", "u2"], "updated_at": ["2026-01-01", "2026-01-01", "2026-01-05"], "value": [1, 2, 3]})
res = deduplicate_latest(df)
assert list(res["id"]) == ["u1", "u2"] and list(res["value"]) == [2, 3]`,
      },
      {
        name: "Deduplicates 1000 records across 100 IDs",
        code: `import pandas as pd
df = pd.DataFrame({
    "id": [i % 100 for i in range(1000)],
    "updated_at": [f"2026-01-{(i // 100) + 1:02d}" for i in range(1000)],
    "value": list(range(1000)),
})
res = deduplicate_latest(df)
assert len(res) == 100 and list(res["id"]) == list(range(100))
assert list(res["value"][:3]) == [900, 901, 902]`,
      },
      {
        name: "Additional: breaks updated_at ties in favor of later row in input order",
        code: `import pandas as pd
df = pd.DataFrame({"id": [1, 1], "updated_at": ["2025-01-01", "2025-01-01"], "value": ["first", "second"]})
res = deduplicate_latest(df)
assert res.to_dict("records") == [{"id": 1, "updated_at": "2025-01-01", "value": "second"}]`,
      },
      {
        name: "Additional: sorts final rows ascending by id with clean RangeIndex",
        code: `import pandas as pd
df = pd.DataFrame({"id": [20, 5, 10], "updated_at": ["1", "2", "3"], "value": ["b", "a", "c"]}, index=[9, 8, 7])
res = deduplicate_latest(df)
assert res["id"].tolist() == [5, 10, 20] and list(res.index) == [0, 1, 2]`,
      },
      {
        name: "Additional: handles empty records DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"id": pd.Series(dtype=int), "updated_at": pd.Series(dtype=str), "value": pd.Series(dtype=float)})
res = deduplicate_latest(df)
assert res.empty and list(res.columns) == ["id", "updated_at", "value"]`,
      },
      {
        name: "Additional: keeps newer timestamp even when an older timestamp appears later in file",
        code: `import pandas as pd
df = pd.DataFrame({"id": [1, 1], "updated_at": ["2025-02-01", "2025-01-01"], "value": ["newer", "older"]})
assert deduplicate_latest(df)["value"].tolist() == ["newer"]`,
      },
      {
        name: "Additional: does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"id": [2, 1], "updated_at": ["2", "1"], "value": ["x", "y"]})
orig = df.copy()
_ = deduplicate_latest(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
    ],
    hints: ["Add _orig_order = np.arange(len(df)) before sort_values.", "Drop duplicates with subset=[\"id\"], keep=\"last\"."],
  },
  {
    id: 88,
    title: "Find Users with Consecutive Login Days (SQL)",
    topic: "SQL",
    difficulty: "Medium",
    time: "30 min",
    language: "sql",
    status: 'study',
    tags: ["sql", "self-join", "dates"],
    prerequisites: [8],
    learningGoal: "Use self-joins with calendar date arithmetic while handling duplicate same-day logins.",
    prompt: "Consecutive-day login detection identifies returning users active on back-to-back calendar dates, including across month and year boundaries.\n\nWrite a SQLite `SELECT` query returning distinct `user_id` values from `logins(user_id, login_date)` for users who logged in on at least two consecutive calendar days (`day` and `day + 1`), ordered ascending by `user_id`.",
    constraints: ["logins has user_id and login_date (YYYY-MM-DD); users may log in multiple times per day.", "Return distinct user_id ordered ascending."],
    signature: "Write a SQLite SELECT query.",
    example: "Logins on '2026-01-31' and '2026-02-01' -> qualifies across month boundary",
    schemas: [{"name": "logins", "columns": [{"name": "user_id", "type": "INTEGER"}, {"name": "login_date", "type": "TEXT"}], "sampleRows": [[2, "2026-01-31"], [2, "2026-02-01"], [1, "2026-01-01"], [1, "2026-01-03"]]}],
    sampleFixtureSql: `CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (2, '2026-01-31'), (2, '2026-02-01'), (1, '2026-01-01'), (1, '2026-01-03');`,
    starterCode: `-- Write a SQLite SELECT query.
SELECT
    DISTINCT user_id
FROM logins
ORDER BY user_id ASC;
`,
    referenceSolution: `WITH distinct_logins AS (
    SELECT DISTINCT user_id, login_date
    FROM logins
)
SELECT DISTINCT a.user_id
FROM distinct_logins AS a
JOIN distinct_logins AS b
    ON b.user_id = a.user_id
   AND b.login_date = date(a.login_date, '+1 day')
ORDER BY a.user_id ASC;
`,
    explanation: "Deduplicate (user_id, login_date) first, then self-join on matching user_id and b.login_date = date(a.login_date, \"+1 day\").",
    complexity: "Time O(n log n)",
    commonMistakes: ["Using numeric string/date arithmetic instead of SQLite date(col, \"+1 day\") across month boundaries.", "Returning duplicate user_ids when a user has a 3-day streak."],
    tests: [
      {
        name: "Finds consecutive calendar days across month boundaries",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES
    (2, '2026-01-31'), (2, '2026-02-01'),
    (1, '2026-01-01'), (1, '2026-01-03');
""")
assert db.execute(submitted_sql).fetchall() == [(2,)]
db.close()`,
      },
      {
        name: "Does not count multiple logins on the same date as consecutive",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1, '2026-05-01'), (1, '2026-05-01'), (1, '2026-05-05');
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Deduplicates user_id for multi-day streaks",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES
    (5, '2026-03-01'), (5, '2026-03-02'), (5, '2026-03-03'), (5, '2026-03-04');
""")
assert db.execute(submitted_sql).fetchall() == [(5,)]
db.close()`,
      },
      {
        name: "Handles year boundary from Dec 31 to Jan 1",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (10, '2025-12-31'), (10, '2026-01-01');
""")
assert db.execute(submitted_sql).fetchall() == [(10,)]
db.close()`,
      },
      {
        name: "Handles leap day transition Feb 28 to Feb 29 to Mar 1",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES
    (1, '2024-02-28'), (1, '2024-02-29'),
    (2, '2025-02-28'), (2, '2025-03-01');
""")
assert db.execute(submitted_sql).fetchall() == [(1,), (2,)]
db.close()`,
      },
      {
        name: "Does not match consecutive dates across different users",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1, '2026-06-01'), (2, '2026-06-02');
""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Orders qualifying users ascending regardless of insertion order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES
    (30, '2026-01-02'), (30, '2026-01-01'),
    (10, '2026-04-10'), (10, '2026-04-11');
""")
assert db.execute(submitted_sql).fetchall() == [(10,), (30,)]
db.close()`,
      },
      {
        name: "Handles empty logins table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE logins (user_id INTEGER, login_date TEXT);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Outputs single column named user_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1, '2026-01-01'), (1, '2026-01-02');
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["user_id"]
db.close()`,
      },
      {
        name: "Ignores single-login users alongside streak users",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1, '2026-01-01'), (2, '2026-01-05'), (2, '2026-01-06'), (3, '2026-01-06');
""")
assert db.execute(submitted_sql).fetchall() == [(2,)]
db.close()`,
      },
      {
        name: "Additional: collapses multiple logins on the same date before consecutive check",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1,"2025-01-01"),(1,"2025-01-01"),(2,"2025-01-01"),(2,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall() == [(2,)]
db.close()`,
      },
      {
        name: "Additional: handles month and leap-year day boundaries cleanly via date(...)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1,"2024-02-28"),(1,"2024-02-29"),(2,"2025-02-28"),(2,"2025-03-01");""")
assert db.execute(submitted_sql).fetchall() == [(1,), (2,)]
db.close()`,
      },
      {
        name: "Additional: returns user once even with 4+ day streak and multiple gaps",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (5,"2025-01-01"),(5,"2025-01-02"),(5,"2025-01-03"),(5,"2025-01-10"),(5,"2025-01-11");""")
assert db.execute(submitted_sql).fetchall() == [(5,)]
db.close()`,
      },
      {
        name: "Additional: handles empty logins table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE logins (user_id INTEGER, login_date TEXT);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: checks exact column name user_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE logins (user_id INTEGER, login_date TEXT);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["user_id"]
db.close()`,
      },
    ],
    hints: ["Deduplicate (user_id, login_date) in a CTE first.", "Match consecutive dates using date(a.login_date, \"+1 day\")."],
  },
  {
    id: 89,
    title: "Category Revenue Share of Total (SQL)",
    topic: "SQL",
    difficulty: "Medium",
    time: "25 min",
    language: "sql",
    status: 'study',
    tags: ["sql", "window-functions", "aggregation"],
    prerequisites: [22],
    learningGoal: "Combine group aggregation with an unpartitioned window `SUM(...) OVER ()` to compute shares of total.",
    prompt: "Category mix analysis compares each product line's contribution against overall company revenue.\n\nWrite a SQLite `SELECT` query over `sales(category, amount)` returning each category's `revenue` and floating-point `revenue_share = revenue / total_revenue` (`NULL` when total revenue is zero), ordered by `revenue DESC, category ASC`.",
    constraints: ["sales has category and amount.", "Use floating-point division; return NULL revenue_share when total revenue across categories is 0.", "Output category, revenue, revenue_share ordered by revenue DESC, category ASC."],
    signature: "Write a SQLite SELECT query.",
    example: "Categories summing to 75 and 25 -> [('books', 75.0, 0.75), ('toys', 25.0, 0.25)]",
    schemas: [{"name": "sales", "columns": [{"name": "category", "type": "TEXT"}, {"name": "amount", "type": "INTEGER"}], "sampleRows": [["books", 50], ["books", 25], ["toys", 25]]}],
    sampleFixtureSql: `CREATE TABLE sales (category TEXT, amount INTEGER);
INSERT INTO sales VALUES ('books', 50), ('books', 25), ('toys', 25);`,
    starterCode: `-- Write a SQLite SELECT query.
SELECT
    category,
    SUM(amount) * 1.0 AS revenue,
    0.0 AS revenue_share
FROM sales
GROUP BY category
ORDER BY revenue DESC, category ASC;
`,
    referenceSolution: `WITH cat_rev AS (
    SELECT
        category,
        SUM(amount) * 1.0 AS revenue
    FROM sales
    GROUP BY category
),
with_total AS (
    SELECT
        category,
        revenue,
        SUM(revenue) OVER () AS total_revenue
    FROM cat_rev
)
SELECT
    category,
    revenue,
    CASE
        WHEN total_revenue = 0 THEN NULL
        ELSE revenue / total_revenue
    END AS revenue_share
FROM with_total
ORDER BY revenue DESC, category ASC;
`,
    explanation: "Aggregate category revenue in a CTE (multiplying by 1.0 for float division), compute grand total via SUM(revenue) OVER (), and divide safely with CASE WHEN total_revenue = 0 THEN NULL.",
    complexity: "Time O(n log n)",
    commonMistakes: ["Integer division in SQLite when amount is INTEGER.", "Zero-division when positive and negative sales cancel to 0 total."],
    tests: [
      {
        name: "Computes revenue and share of total ordered by revenue descending",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount INTEGER);
INSERT INTO sales VALUES ('books', 50), ('books', 25), ('toys', 25);
""")
rows = db.execute(submitted_sql).fetchall()
assert rows[0][0] == "books" and abs(rows[0][1] - 75.0) < 1e-9 and abs(rows[0][2] - 0.75) < 1e-9
assert rows[1][0] == "toys" and abs(rows[1][1] - 25.0) < 1e-9 and abs(rows[1][2] - 0.25) < 1e-9
db.close()`,
      },
      {
        name: "Returns NULL revenue_share when total revenue is zero",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('a', 10), ('b', -10);
""")
rows = db.execute(submitted_sql).fetchall()
assert rows == [("a", 10.0, None), ("b", -10.0, None)]
db.close()`,
      },
      {
        name: "Orders tied category revenues alphabetically ascending",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('z', 50), ('a', 50);
""")
rows = db.execute(submitted_sql).fetchall()
assert rows == [("a", 50.0, 0.5), ("z", 50.0, 0.5)]
db.close()`,
      },
      {
        name: "Handles single category with share one",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('solo', 12), ('solo', 8);
""")
assert db.execute(submitted_sql).fetchall() == [("solo", 20.0, 1.0)]
db.close()`,
      },
      {
        name: "Handles empty sales table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE sales (category TEXT, amount REAL);")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Outputs exact column names category revenue revenue_share",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('a', 10);
""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["category", "revenue", "revenue_share"]
db.close()`,
      },
      {
        name: "Shares across all categories sum to one",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('a', 10), ('b', 30), ('c', 60);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(sum(r[2] for r in rows) - 1.0) < 1e-9
db.close()`,
      },
      {
        name: "Handles zero-revenue category alongside positive categories",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('a', 100), ('b', 10), ('b', -10);
""")
assert db.execute(submitted_sql).fetchall() == [("a", 100.0, 1.0), ("b", 0.0, 0.0)]
db.close()`,
      },
      {
        name: "Handles fractional amounts cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('a', 1.5), ('b', 4.5);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[0][2] - 0.75) < 1e-9 and abs(rows[1][2] - 0.25) < 1e-9
db.close()`,
      },
      {
        name: "Handles negative category revenue when total is positive",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ('main', 120), ('refunds', -20);
""")
rows = db.execute(submitted_sql).fetchall()
assert abs(rows[0][2] - 1.2) < 1e-9 and abs(rows[1][2] - (-0.2)) < 1e-9
db.close()`,
      },
      {
        name: "Additional: returns NULL revenue_share when total revenue equals 0",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ("a", 50), ("b", -50);""")
assert db.execute(submitted_sql).fetchall() == [("a", 50.0, None), ("b", -50.0, None)]
db.close()`,
      },
      {
        name: "Additional: sorts descending by revenue then ascending by category on ties",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ("b", 25), ("a", 25), ("c", 50);""")
assert db.execute(submitted_sql).fetchall() == [("c", 50.0, 0.5), ("a", 25.0, 0.25), ("b", 25.0, 0.25)]
db.close()`,
      },
      {
        name: "Additional: handles single category returning share 1.0",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (category TEXT, amount REAL);
INSERT INTO sales VALUES ("books", 12), ("books", 8);""")
assert db.execute(submitted_sql).fetchall() == [("books", 20.0, 1.0)]
db.close()`,
      },
      {
        name: "Additional: handles empty sales table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (category TEXT, amount REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: checks exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE sales (category TEXT, amount REAL);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["category", "revenue", "revenue_share"]
db.close()`,
      },
    ],
    hints: ["Multiply SUM(amount) * 1.0 so SQLite uses REAL arithmetic.", "Use SUM(revenue) OVER () to get grand total across all aggregated category rows."],
  },
  {
    id: 134,
    title: "Per-User Rolling Average Feature",
    topic: "Pandas",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["pandas", "rolling-window", "time-series"],
    prerequisites: [3, 21],
    learningGoal: "Compute strictly chronological per-entity rolling features without cross-user boundary bleed.",
    prompt: "Behavior-based fraud and churn models summarize a user's recent transaction intensity using sliding windows over time. Computing a global rolling window directly over a stacked table bleeds one user's history into the start of the next user.\n\nImplement `rolling_user_avg(events, window=3)` for a DataFrame containing `user_id`, `ts`, and `amount`. Sort chronologically within each `user_id`, compute each row's rolling mean of `amount` using at most the `window` most recent transactions (`min_periods=1`) in column `rolling_avg`, and return a new DataFrame with columns `[\"user_id\", \"ts\", \"amount\", \"rolling_avg\"]` sorted by `[\"user_id\", \"ts\"]` with a clean `RangeIndex`.",
    constraints: ["events has columns user_id, ts, amount (may contain extra columns and unsorted rows).", "window >= 1 is an integer; min_periods=1.", "Empty input returns an empty DataFrame with [\"user_id\", \"ts\", \"amount\", \"rolling_avg\"]. Do not mutate events."],
    signature: "rolling_user_avg(events, window=3)",
    example: "Input:  DataFrame({'user_id': [1, 1, 2], 'ts': [2, 1, 1], 'amount': [20.0, 10.0, 5.0]}), window=2\nOutput: DataFrame({'user_id': [1, 1, 2], 'ts': [1, 2, 1], 'amount': [10.0, 20.0, 5.0], 'rolling_avg': [10.0, 15.0, 5.0]})",
    schemas: [{"name": "events (DataFrame)", "columns": [{"name": "user_id", "type": "int | str"}, {"name": "ts", "type": "int"}, {"name": "amount", "type": "float"}], "sampleRows": [[1, 2, 20.0], [1, 1, 10.0], [2, 1, 5.0]]}],
    runSnippet: "rolling_user_avg(pd.DataFrame({\"user_id\": [1, 1, 1, 2], \"ts\": [3, 1, 2, 1], \"amount\": [30.0, 10.0, 20.0, 5.0]}), window=2)",
    starterCode: `import pandas as pd

def rolling_user_avg(events, window=3):
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def rolling_user_avg(events, window=3):
    cols = ["user_id", "ts", "amount", "rolling_avg"]
    if events.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c in ("amount", "rolling_avg") else events[c].dtype) for c in cols})
    out = events[["user_id", "ts", "amount"]].sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)
    out["rolling_avg"] = (
        out.groupby("user_id", sort=False)["amount"]
        .rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    return out[cols]
`,
    explanation: "Sort chronologically by (user_id, ts), group by user_id, apply .rolling(window, min_periods=1).mean(), and drop the outer group index level.",
    complexity: "Time O(n log n), Space O(n)",
    commonMistakes: ["Applying .rolling() across the full DataFrame without grouping by user_id.", "Computing rolling averages before sorting timestamps chronologically.", "Leaving a MultiIndex on rolling_avg causing alignment NaNs when assigning back."],
    tests: [
      {
        name: "Sorts rows chronologically and resets window cleanly at user boundaries",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1, 2, 1], "ts": [3, 1, 1, 2], "amount": [30.0, 10.0, 99.0, 20.0]})
res = rolling_user_avg(df, window=2)
assert list(res.columns) == ["user_id", "ts", "amount", "rolling_avg"]
assert res["ts"].tolist() == [1, 2, 3, 1]
assert [round(x, 6) for x in res["rolling_avg"]] == [10.0, 15.0, 25.0, 99.0]`,
      },
      {
        name: "Drops older observations beyond rolling window length",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": ["a", "a", "a", "a"], "ts": [1, 2, 3, 4], "amount": [10.0, 20.0, 30.0, 100.0]})
res = rolling_user_avg(df, window=2)
assert res["rolling_avg"].tolist() == [10.0, 15.0, 25.0, 65.0]`,
      },
      {
        name: "Handles empty DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": pd.Series(dtype="int64"), "ts": pd.Series(dtype="int64"), "amount": pd.Series(dtype="float64")})
res = rolling_user_avg(df, window=3)
assert res.empty and list(res.columns) == ["user_id", "ts", "amount", "rolling_avg"]`,
      },
      {
        name: "Drops extra input columns and uses clean RangeIndex",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [2, 1], "ts": [1, 1], "amount": [4.0, 8.0], "currency": ["USD", "EUR"]}, index=[10, 20])
res = rolling_user_avg(df, window=2)
assert list(res.columns) == ["user_id", "ts", "amount", "rolling_avg"]
assert list(res.index) == [0, 1]`,
      },
      {
        name: "Handles window=1 returning raw amount",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1], "ts": [1, 2], "amount": [3.0, 9.0]})
res = rolling_user_avg(df, window=1)
assert res["rolling_avg"].tolist() == [3.0, 9.0]`,
      },
      {
        name: "Handles window larger than any user history",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1, 1], "ts": [1, 2, 3], "amount": [2.0, 4.0, 6.0]})
res = rolling_user_avg(df, window=10)
assert res["rolling_avg"].tolist() == [2.0, 3.0, 4.0]`,
      },
      {
        name: "Handles single-row events DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [5], "ts": [10], "amount": [7.5]})
res = rolling_user_avg(df, window=3)
assert res["rolling_avg"].tolist() == [7.5]`,
      },
      {
        name: "Preserves tie order stably when timestamps repeat",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1], "ts": [5, 5], "amount": [2.0, 6.0]})
res = rolling_user_avg(df, window=2)
assert res["amount"].tolist() == [2.0, 6.0] and res["rolling_avg"].tolist() == [2.0, 4.0]`,
      },
      {
        name: "Works with non-numeric string user IDs",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": ["u2", "u1", "u1"], "ts": [1, 2, 1], "amount": [5.0, 6.0, 2.0]})
res = rolling_user_avg(df, window=2)
assert res["user_id"].tolist() == ["u1", "u1", "u2"] and res["rolling_avg"].tolist() == [2.0, 4.0, 5.0]`,
      },
      {
        name: "Does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [2, 1], "ts": [1, 2], "amount": [5.0, 10.0]})
orig = df.copy()
_ = rolling_user_avg(df, window=2)
pd.testing.assert_frame_equal(df, orig)`,
      },
      {
        name: "Additional: handles negative refund amounts in rolling mean cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1, 1], "ts": [1, 2, 3], "amount": [20.0, -10.0, 5.0]})
res = rolling_user_avg(df, window=2)
assert res["rolling_avg"].tolist() == [20.0, 5.0, -2.5]`,
      },
      {
        name: "Additional: preserves output columns in exact order",
        code: `import pandas as pd
df = pd.DataFrame({"amount": [1.0], "ts": [2], "user_id": [3], "unused": ["x"]})
res = rolling_user_avg(df, window=3)
assert list(res.columns) == ["user_id", "ts", "amount", "rolling_avg"]`,
      },
      {
        name: "Additional: isolates non-contiguous interleaved user records",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [2, 1, 2, 1], "ts": [2, 2, 1, 1], "amount": [40.0, 30.0, 20.0, 10.0]})
res = rolling_user_avg(df, window=2)
assert res["user_id"].tolist() == [1, 1, 2, 2] and res["rolling_avg"].tolist() == [10.0, 20.0, 20.0, 30.0]`,
      },
      {
        name: "Additional: zero amounts produce exact 0.0 rolling mean",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1], "ts": [1, 2], "amount": [0.0, 0.0]})
assert rolling_user_avg(df, window=2)["rolling_avg"].tolist() == [0.0, 0.0]`,
      },
      {
        name: "Additional: handles float timestamps cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1], "ts": [1.5, 0.5], "amount": [10.0, 2.0]})
res = rolling_user_avg(df, window=2)
assert res["ts"].tolist() == [0.5, 1.5] and res["rolling_avg"].tolist() == [2.0, 6.0]`,
      },
      {
        name: "Additional: handles large window over sparse histories cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1, 1, 2, 2], "ts": [1, 2, 1, 2], "amount": [2.0, 8.0, 10.0, 30.0]})
res = rolling_user_avg(df, window=100)
assert res["rolling_avg"].tolist() == [2.0, 5.0, 10.0, 20.0]`,
      },
      {
        name: "Additional: resets clean RangeIndex even when input index is shuffled",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [2, 1], "ts": [1, 1], "amount": [5.0, 9.0]}, index=["x", "y"])
assert list(rolling_user_avg(df, window=2).index) == [0, 1]`,
      },
      {
        name: "Additional: matches manual 3-step window exact float values",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": [1]*4, "ts": [1, 2, 3, 4], "amount": [1.0, 2.0, 3.0, 9.0]})
res = rolling_user_avg(df, window=3)
assert [round(v, 9) for v in res["rolling_avg"]] == [1.0, 1.5, 2.0, round(14.0/3.0, 9)]`,
      },
      {
        name: "Additional: supports integer amount column returning float rolling_avg",
        code: `import pandas as pd
res = rolling_user_avg(pd.DataFrame({"user_id": [1, 1], "ts": [1, 2], "amount": [1, 2]}), window=2)
assert res["rolling_avg"].tolist() == [1.0, 1.5]`,
      },
      {
        name: "Additional: returns empty float64 rolling_avg dtype on empty DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"user_id": pd.Series(dtype=int), "ts": pd.Series(dtype=int), "amount": pd.Series(dtype=float)})
res = rolling_user_avg(df, window=3)
assert res.empty and len(res.columns) == 4`,
      },
    ],
    hints: ["Sort by [\"user_id\", \"ts\"] first, then apply groupby(\"user_id\")[\"amount\"].rolling(window, min_periods=1).mean()."],
  },
  {
    id: 135,
    title: "Leakage-Free Smoothed Target Encoding",
    topic: "Pandas",
    difficulty: "Medium",
    time: "25 min",
    language: "python",
    status: "study",
    tags: ["pandas", "feature-engineering", "target-encoding"],
    prerequisites: [4, 24],
    learningGoal: "Shrink rare category target averages toward the global training prior without test leakage.",
    prompt: "Raw target encoding replaces high-cardinality categories (like ZIP codes or merchant IDs) with their empirical target mean, which severely overfits categories appearing only once or twice. Bayesian/m-estimate smoothing blends each category mean toward the global training average.\n\nImplement `smoothed_target_encode(train_df, test_df, col, target, smoothing=10.0)` using statistics from `train_df` alone. Compute category encodings `(count * cat_mean + smoothing * global_mean) / (count + smoothing)` and map unseen or null categories in `test_df` to `global_mean`, returning `(train_encoded, test_encoded)` as 1D float64 NumPy arrays.",
    constraints: ["train_df contains non-empty finite target column and categorical column col.", "smoothing >= 0.0; unseen or NaN categories map to global_mean = mean(train_df[target]).", "Return (train_encoded, test_encoded) as 1D float64 ndarrays without mutating inputs."],
    signature: "smoothed_target_encode(train_df, test_df, col, target, smoothing=10.0)",
    example: "Input:  train_df with col=['a','a','b'], target=[1,1,0], test_df with col=['a','c'], smoothing=2.0\nOutput: (array([0.833333, 0.833333, 0.444444]), array([0.833333, 0.666667]))",
    runSnippet: "smoothed_target_encode(pd.DataFrame({\"c\": [\"a\", \"a\", \"b\"], \"y\": [1, 1, 0]}), pd.DataFrame({\"c\": [\"a\", \"unseen\"]}), \"c\", \"y\", smoothing=2.0)",
    starterCode: `import numpy as np
import pandas as pd

def smoothed_target_encode(train_df, test_df, col, target, smoothing=10.0):
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np
import pandas as pd

def smoothed_target_encode(train_df, test_df, col, target, smoothing=10.0):
    global_mean = float(train_df[target].mean())
    stats = train_df.groupby(col, dropna=True)[target].agg(["count", "mean"])
    m = float(smoothing)
    mapping = ((stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)).to_dict()
    tr_enc = train_df[col].map(mapping).fillna(global_mean).to_numpy(dtype=float)
    te_enc = test_df[col].map(mapping).fillna(global_mean).to_numpy(dtype=float)
    return tr_enc, te_enc
`,
    explanation: "Fit global_mean and per-category (count, mean) solely on train_df, apply m-estimate shrinkage, map both splits, and fill unseen/NaN values with global_mean.",
    complexity: "Time O(n_train + n_test), Space O(C + n_train + n_test)",
    commonMistakes: ["Computing category stats or global mean across concatenated train + test.", "Leaving unseen test categories as NaN instead of global_mean."],
    tests: [
      {
        name: "Computes exact smoothed encodings and maps unseen categories to global mean",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "a", "b"], "y": [1.0, 1.0, 0.0]})
te = pd.DataFrame({"c": ["a", "unseen"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=2.0)
g = 2.0 / 3.0
assert np.allclose(t_enc, [(2*1.0 + 2*g)/4, (2*1.0 + 2*g)/4, (1*0.0 + 2*g)/3])
assert np.allclose(v_enc, [(2*1.0 + 2*g)/4, g])`,
      },
      {
        name: "Reduces to raw category means when smoothing == 0.0",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["x", "x", "y"], "y": [0.0, 1.0, 1.0]})
te = pd.DataFrame({"c": ["x", "y"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=0.0)
assert np.allclose(t_enc, [0.5, 0.5, 1.0]) and np.allclose(v_enc, [0.5, 1.0])`,
      },
      {
        name: "Handles NaN values cleanly by backing off to global mean",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", None, "b"], "y": [1.0, 0.0, 1.0]})
te = pd.DataFrame({"c": [None, "a"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=1.0)
g = 2.0 / 3.0
assert np.isfinite(t_enc).all() and abs(t_enc[1] - g) < 1e-12 and abs(v_enc[0] - g) < 1e-12`,
      },
      {
        name: "Does not leak test distribution when test contains seen categories",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "b"], "y": [1.0, 0.0]})
te1 = pd.DataFrame({"c": ["a"]}); te2 = pd.DataFrame({"c": ["a", "b", "c"], "y": [0.0, 1.0, 1.0]})
_, v1 = smoothed_target_encode(tr, te1, "c", "y", smoothing=5.0)
_, v2 = smoothed_target_encode(tr, te2, "c", "y", smoothing=5.0)
assert abs(v1[0] - v2[0]) < 1e-12`,
      },
      {
        name: "Works when test_df does not even carry target column",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"k": [10, 20], "t": [2.0, 6.0]}); te = pd.DataFrame({"k": [10, 30]})
t_enc, v_enc = smoothed_target_encode(tr, te, "k", "t", smoothing=1.0)
assert np.allclose(t_enc, [3.0, 5.0]) and np.allclose(v_enc, [3.0, 4.0])`,
      },
      {
        name: "Handles empty test_df cleanly",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a"], "y": [1.0]}); te = pd.DataFrame({"c": pd.Series(dtype=str)})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=2.0)
assert np.allclose(t_enc, [1.0]) and v_enc.shape == (0,)`,
      },
      {
        name: "Handles continuous regression targets beyond binary 0/1",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"city": ["A", "B", "B"], "price": [100.0, 200.0, 300.0]})
te = pd.DataFrame({"city": ["A", "C"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "city", "price", smoothing=1.0)
assert np.allclose(v_enc, [150.0, 200.0])`,
      },
      {
        name: "Large smoothing shrinks all categories strongly toward global mean",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "b"], "y": [0.0, 10.0]}); te = pd.DataFrame({"c": ["a", "b"]})
_, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=1e6)
assert np.allclose(v_enc, [5.0, 5.0], atol=1e-4)`,
      },
      {
        name: "Returns 1D float64 ndarrays",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a"], "y": [1]}); te = pd.DataFrame({"c": ["a"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y")
assert t_enc.dtype == np.float64 and v_enc.dtype == np.float64`,
      },
      {
        name: "Does not mutate train_df or test_df",
        code: `import pandas as pd
tr = pd.DataFrame({"c": ["a", "b"], "y": [1, 0]}); te = pd.DataFrame({"c": ["a"]})
tr_orig, te_orig = tr.copy(), te.copy()
_ = smoothed_target_encode(tr, te, "c", "y")
pd.testing.assert_frame_equal(tr, tr_orig) and pd.testing.assert_frame_equal(te, te_orig)`,
      },
      {
        name: "Additional: preserves exact row order of unsorted duplicate categories",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["b", "a", "b"], "y": [0.0, 1.0, 0.0]})
te = pd.DataFrame({"c": ["z", "a", "b"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=1.0)
g = 1.0 / 3.0
assert abs(t_enc[0] - t_enc[2]) < 1e-12 and abs(v_enc[0] - g) < 1e-12`,
      },
      {
        name: "Additional: handles single-row train_df safely",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a"], "y": [0.75]}); te = pd.DataFrame({"c": ["a", "b"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=5.0)
assert np.allclose(t_enc, [0.75]) and np.allclose(v_enc, [0.75, 0.75])`,
      },
      {
        name: "Additional: handles integer categorical codes cleanly",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"zip": [100, 100, 200], "y": [1, 1, 0]})
te = pd.DataFrame({"zip": [200, 999]})
t_enc, v_enc = smoothed_target_encode(tr, te, "zip", "y", smoothing=1.0)
assert v_enc.shape == (2,) and v_enc[0] < v_enc[1]`,
      },
      {
        name: "Additional: matches unsmoothed empirical mean on seen categories when smoothing=0",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "a", "b", "b"], "y": [0.0, 1.0, 0.0, 0.0]})
te = pd.DataFrame({"c": ["a", "b", "c"]})
_, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=0.0)
assert np.allclose(v_enc, [0.5, 0.0, 0.25])`,
      },
      {
        name: "Additional: all-NaN category column in train maps everything to global mean",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": [None, None], "y": [1.0, 3.0]}); te = pd.DataFrame({"c": [None, "x"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=2.0)
assert np.allclose(t_enc, [2.0, 2.0]) and np.allclose(v_enc, [2.0, 2.0])`,
      },
      {
        name: "Additional: rare category sits strictly closer to global_mean than frequent category with same empirical mean",
        code: `import pandas as pd
tr = pd.DataFrame({"c": ["freq"]*10 + ["rare"] + ["neg"]*5, "y": [1.0]*10 + [1.0] + [0.0]*5})
te = pd.DataFrame({"c": ["freq", "rare"]})
_, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=5.0)
assert v_enc[0] > v_enc[1] > (11.0 / 16.0)`,
      },
      {
        name: "Additional: supports custom non-range DataFrame indexes without misalignment",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "b"], "y": [1.0, 0.0]}, index=[50, 10])
te = pd.DataFrame({"c": ["b", "a"]}, index=["r2", "r1"])
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=0.0)
assert np.allclose(t_enc, [1.0, 0.0]) and np.allclose(v_enc, [0.0, 1.0])`,
      },
      {
        name: "Additional: handles negative continuous targets cleanly",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a", "b"], "y": [-10.0, -2.0]}); te = pd.DataFrame({"c": ["a", "unseen"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y", smoothing=1.0)
assert np.allclose(v_enc, [-8.0, -6.0])`,
      },
      {
        name: "Additional: output arrays do not share storage or mutate under caller edits",
        code: `import numpy as np, pandas as pd
tr = pd.DataFrame({"c": ["a"], "y": [1.0]}); te = pd.DataFrame({"c": ["a"]})
t1, v1 = smoothed_target_encode(tr, te, "c", "y")
t1[0] = -99.0
assert tr.loc[0, "y"] == 1.0`,
      },
      {
        name: "Additional: returns 1D arrays matching len(train_df) and len(test_df)",
        code: `import pandas as pd
tr = pd.DataFrame({"c": ["a", "b", "c"], "y": [1, 0, 1]}); te = pd.DataFrame({"c": ["a", "x", "y", "z"]})
t_enc, v_enc = smoothed_target_encode(tr, te, "c", "y")
assert t_enc.shape == (3,) and v_enc.shape == (4,)`,
      },
    ],
    hints: ["Group only train_df to fit (count, mean) and global_mean, then map train_df and test_df with fillna(global_mean)."],
  },
  {
    id: 136,
    title: "Multi-Label Tag Indicator Encoding",
    topic: "Pandas",
    difficulty: "Medium",
    time: "20 min",
    language: "python",
    status: "study",
    tags: ["pandas", "multi-label", "one-hot"],
    prerequisites: [3, 22],
    learningGoal: "Expand list-valued tag columns into deterministic binary multi-hot indicator DataFrames.",
    prompt: "Datasets storing categories, skills, or genres as lists inside a single column cannot be fed directly into tabular estimators. Converting them into multi-hot indicator columns unlocks linear and tree models cleanly.\n\nImplement `explode_tag_indicators(df, col=\"tags\", prefix=\"tag_\")` where each cell in `df[col]` holds a sequence or set of string tags. Return a new DataFrame with sorted unique columns `prefix + tag`, binary integer entries (`0` or `1`), and matching row index without mutating `df`.",
    constraints: ["df[col] entries are iterables of string tags (may be empty or repeat tags within a row).", "Columns must be sorted lexicographically by tag name and contain dtype int values in {0, 1}.", "If no tags exist across any row or df is empty, return a 0-column DataFrame preserving df.index."],
    signature: "explode_tag_indicators(df, col=\"tags\", prefix=\"tag_\")",
    example: "Input:  DataFrame({'tags': [['ml', 'sql'], ['ml'], []]}), col='tags', prefix='tag_'\nOutput: DataFrame({'tag_ml': [1, 1, 0], 'tag_sql': [1, 0, 0]})",
    runSnippet: "explode_tag_indicators(pd.DataFrame({\"tags\": [[\"ml\", \"sql\"], [\"ml\"], []]}))",
    starterCode: `import pandas as pd

def explode_tag_indicators(df, col="tags", prefix="tag_"):
    raise NotImplementedError
`,
    referenceSolution: `import pandas as pd

def explode_tag_indicators(df, col="tags", prefix="tag_"):
    rows = [set(tags) for tags in df[col]]
    vocab = sorted({t for s in rows for t in s})
    data = {f"{prefix}{t}": [1 if t in s else 0 for s in rows] for t in vocab}
    return pd.DataFrame(data, index=df.index, dtype=int)
`,
    explanation: "Convert each row collection to a set, collect sorted unique tags across all rows, and build sorted binary indicator columns preserving df.index.",
    complexity: "Time O(n * T + V log V), Space O(n * V)",
    commonMistakes: ["Producing counts > 1 instead of binary 0/1 indicators when a row repeats a tag.", "Dropping rows with empty tag lists [] via bare explode() + get_dummies() without reindexing back to df.index."],
    tests: [
      {
        name: "Builds sorted binary indicator columns preserving empty-tag rows",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["ml", "sql"], ["ml"], []]})
res = explode_tag_indicators(df)
assert list(res.columns) == ["tag_ml", "tag_sql"]
assert res.to_dict("records") == [{"tag_ml": 1, "tag_sql": 1}, {"tag_ml": 1, "tag_sql": 0}, {"tag_ml": 0, "tag_sql": 0}]`,
      },
      {
        name: "Caps duplicate tags inside a single row at 1",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["py", "py", "sql"]]})
res = explode_tag_indicators(df)
assert res.to_dict("records") == [{"tag_py": 1, "tag_sql": 1}]`,
      },
      {
        name: "Respects custom column name and prefix",
        code: `import pandas as pd
df = pd.DataFrame({"skills": [["b", "a"], ["b"]]})
res = explode_tag_indicators(df, col="skills", prefix="has_")
assert list(res.columns) == ["has_a", "has_b"]`,
      },
      {
        name: "Preserves custom non-range index",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["x"], []]}, index=[101, 202])
res = explode_tag_indicators(df)
assert list(res.index) == [101, 202] and res.loc[202, "tag_x"] == 0`,
      },
      {
        name: "Returns zero-column DataFrame when all tag lists are empty",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [[], []]}, index=["r1", "r2"])
res = explode_tag_indicators(df)
assert res.shape == (2, 0) and list(res.index) == ["r1", "r2"]`,
      },
      {
        name: "Handles empty DataFrame cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"tags": pd.Series(dtype=object)})
res = explode_tag_indicators(df)
assert res.shape == (0, 0)`,
      },
      {
        name: "Accepts sets and tuples inside cells",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [{"b", "a"}, ("c",)]})
res = explode_tag_indicators(df)
assert list(res.columns) == ["tag_a", "tag_b", "tag_c"]`,
      },
      {
        name: "Works with empty prefix string",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["red", "blue"]]})
res = explode_tag_indicators(df, prefix="")
assert list(res.columns) == ["blue", "red"]`,
      },
      {
        name: "Returns integer dtype columns",
        code: `import numpy as np, pandas as pd
df = pd.DataFrame({"tags": [["a"]]})
res = explode_tag_indicators(df)
assert np.issubdtype(res["tag_a"].dtype, np.integer)`,
      },
      {
        name: "Does not mutate input DataFrame",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["a", "b"]]})
orig = df.copy()
_ = explode_tag_indicators(df)
pd.testing.assert_frame_equal(df, orig)`,
      },
      {
        name: "Additional: handles unsorted tag strings inside rows sorting columns lexicographically",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["zeta", "alpha", "mid"]]})
res = explode_tag_indicators(df)
assert list(res.columns) == ["tag_alpha", "tag_mid", "tag_zeta"] and res.iloc[0].tolist() == [1, 1, 1]`,
      },
      {
        name: "Additional: ignores extra non-tag columns in df cleanly",
        code: `import pandas as pd
df = pd.DataFrame({"id": [1, 2], "tags": [["a"], ["b"]], "score": [0.5, 0.9]})
res = explode_tag_indicators(df)
assert list(res.columns) == ["tag_a", "tag_b"] and res.shape == (2, 2)`,
      },
      {
        name: "Additional: all values stay strictly 0 or 1 even with 3x duplicates",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["x", "x", "x"], ["x"]]})
res = explode_tag_indicators(df)
assert res["tag_x"].tolist() == [1, 1]`,
      },
      {
        name: "Additional: works cleanly when every row contains all tags",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["a", "b"], ["b", "a"]]})
res = explode_tag_indicators(df)
assert (res.to_numpy() == 1).all()`,
      },
      {
        name: "Additional: supports single-row multi-tag expansion",
        code: `import pandas as pd
res = explode_tag_indicators(pd.DataFrame({"tags": [["py", "sql", "np"]]}), prefix="t_")
assert list(res.columns) == ["t_np", "t_py", "t_sql"]`,
      },
      {
        name: "Additional: empty DataFrame retains custom empty index",
        code: `import pandas as pd
idx = pd.Index([], name="item_id")
df = pd.DataFrame({"tags": pd.Series(dtype=object)}, index=idx)
res = explode_tag_indicators(df)
assert res.shape == (0, 0) and res.index.name == "item_id"`,
      },
      {
        name: "Additional: preserves duplicate index labels if present on input",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["a"], ["b"]]}, index=[5, 5])
res = explode_tag_indicators(df)
assert list(res.index) == [5, 5] and res.shape == (2, 2)`,
      },
      {
        name: "Additional: column sum matches document frequency per tag",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["a", "b"], ["a"], ["a", "c"], []]})
res = explode_tag_indicators(df)
assert res["tag_a"].sum() == 3 and res["tag_b"].sum() == 1 and res["tag_c"].sum() == 1`,
      },
      {
        name: "Additional: does not leak row tags into subsequent rows",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["only0"], ["only1"]]})
res = explode_tag_indicators(df)
assert res.iloc[0].to_dict() == {"tag_only0": 1, "tag_only1": 0}`,
      },
      {
        name: "Additional: handles special characters like hyphens inside tag names",
        code: `import pandas as pd
df = pd.DataFrame({"tags": [["deep-learning", "nlp-core"]]})
res = explode_tag_indicators(df)
assert list(res.columns) == ["tag_deep-learning", "tag_nlp-core"]`,
      },
    ],
    hints: ["Collect sorted unique tags across all rows, then assign binary columns on df.index so [] rows keep all zeros."],
  },
  {
    id: 137,
    title: "SQL: Cumulative Unique Buyers by Date",
    topic: "SQL",
    difficulty: "Hard",
    time: "30 min",
    language: "sql",
    status: "study",
    tags: ["sql", "window-functions", "growth-metrics"],
    prerequisites: [8, 86],
    learningGoal: "Track cumulative unique active buyers per day without double-counting repeat purchasers.",
    prompt: "Product analytics dashboards distinguish raw daily order volume from cumulative unique customer acquisition, where repeat purchases on later days must not inflate the unique-buyer count.\n\nWrite a SQLite query returning every distinct `order_date` in `orders` (`YYYY-MM-DD`), the count of `new_buyers` making their very first order on that date, and `cumulative_unique_buyers` up through that date, ordered ascending by `order_date`.",
    constraints: ["Table orders(order_id INTEGER, user_id INTEGER, order_date TEXT) uses sortable YYYY-MM-DD strings.", "Every distinct order_date present in orders must appear once, even when new_buyers = 0.", "Output columns: order_date, new_buyers, cumulative_unique_buyers ordered by order_date."],
    signature: "Write a SQLite SELECT query.",
    example: "orders: (1,10,'2025-01-01'), (2,10,'2025-01-02'), (3,20,'2025-01-02') -> ('2025-01-01',1,1), ('2025-01-02',1,2)",
    schemas: [{"name": "orders", "columns": [{"name": "order_id", "type": "INTEGER"}, {"name": "user_id", "type": "INTEGER"}, {"name": "order_date", "type": "TEXT"}], "sampleRows": [[1, 10, "2025-01-01"], [2, 10, "2025-01-02"], [3, 20, "2025-01-02"]]}],
    sampleFixtureSql: `CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES
  (1, 10, '2025-01-01'),
  (2, 10, '2025-01-02'),
  (3, 20, '2025-01-02');`,
    starterCode: `-- Write a SQLite query returning order_date, new_buyers, cumulative_unique_buyers.
SELECT 1;
`,
    referenceSolution: `WITH first_orders AS (
    SELECT
        user_id,
        MIN(order_date) AS first_date
    FROM orders
    GROUP BY user_id
),
distinct_dates AS (
    SELECT DISTINCT order_date
    FROM orders
),
daily_new AS (
    SELECT
        d.order_date,
        COUNT(f.user_id) AS new_buyers
    FROM distinct_dates AS d
    LEFT JOIN first_orders AS f
        ON f.first_date = d.order_date
    GROUP BY d.order_date
)
SELECT
    order_date,
    new_buyers,
    SUM(new_buyers) OVER (ORDER BY order_date) AS cumulative_unique_buyers
FROM daily_new
ORDER BY order_date;
`,
    explanation: "Find each user’s earliest order_date, left-join onto distinct active order_dates to preserve days with 0 new buyers, and apply a running SUM window over order_date.",
    complexity: "Time O(n log n)",
    commonMistakes: ["Summing daily COUNT(DISTINCT user_id), which double-counts returning users across days.", "Omitting days that only had repeat purchases by grouping first_orders directly without LEFT JOIN."],
    tests: [
      {
        name: "Counts each buyer only on their first purchase date",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,10,'2025-01-01'),(2,10,'2025-01-02'),(3,20,'2025-01-02');""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1), ("2025-01-02", 1, 2)]
db.close()`,
      },
      {
        name: "Preserves dates where only repeat customers ordered (new_buyers = 0)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,'2025-02-01'),(2,1,'2025-02-02'),(3,2,'2025-02-03');""")
assert db.execute(submitted_sql).fetchall() == [("2025-02-01", 1, 1), ("2025-02-02", 0, 1), ("2025-02-03", 1, 2)]
db.close()`,
      },
      {
        name: "Handles same user placing multiple orders on their first day",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,'2025-01-01'),(2,1,'2025-01-01'),(3,1,'2025-01-05');""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1), ("2025-01-05", 0, 1)]
db.close()`,
      },
      {
        name: "Handles unsorted insertion order across dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,2,'2025-03-10'),(2,1,'2025-03-01'),(3,2,'2025-03-05');""")
assert db.execute(submitted_sql).fetchall() == [("2025-03-01", 1, 1), ("2025-03-05", 1, 2), ("2025-03-10", 0, 2)]
db.close()`,
      },
      {
        name: "Handles empty orders table returning empty result set",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles single-order dataset",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1, 99, '2025-04-01');""")
assert db.execute(submitted_sql).fetchall() == [("2025-04-01", 1, 1)]
db.close()`,
      },
      {
        name: "Handles multiple brand new buyers on the same date",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,'2025-05-01'),(2,2,'2025-05-01'),(3,3,'2025-05-01');""")
assert db.execute(submitted_sql).fetchall() == [("2025-05-01", 3, 3)]
db.close()`,
      },
      {
        name: "Verifies exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,'2025-01-01');""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["order_date", "new_buyers", "cumulative_unique_buyers"]
db.close()`,
      },
      {
        name: "Does not carry over double-counting across 4 active dates",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,'2025-01-01'),(2,2,'2025-01-02'),(3,1,'2025-01-03'),(4,2,'2025-01-03'),(5,3,'2025-01-04');""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01",1,1),("2025-01-02",1,2),("2025-01-03",0,2),("2025-01-04",1,3)]
db.close()`,
      },
      {
        name: "Handles all orders by one returning buyer across many days",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,7,'2025-06-01'),(2,7,'2025-06-02'),(3,7,'2025-06-03');""")
assert db.execute(submitted_sql).fetchall() == [("2025-06-01",1,1),("2025-06-02",0,1),("2025-06-03",0,1)]
db.close()`,
      },
      {
        name: "Additional: handles user ordering across month and year transitions cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2024-12-31"),(2,1,"2025-01-01"),(3,2,"2025-01-01");""")
assert db.execute(submitted_sql).fetchall() == [("2024-12-31", 1, 1), ("2025-01-01", 1, 2)]
db.close()`,
      },
      {
        name: "Additional: cumulative count equals total distinct users on final row",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,10,"2025-01-01"),(2,20,"2025-01-02"),(3,10,"2025-01-03"),(4,30,"2025-01-04"),(5,20,"2025-01-05");""")
rows = db.execute(submitted_sql).fetchall()
assert rows[-1] == ("2025-01-05", 0, 3)
db.close()`,
      },
      {
        name: "Additional: handles negative or zero user_ids cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,0,"2025-01-01"),(2,0,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1), ("2025-01-02", 0, 1)]
db.close()`,
      },
      {
        name: "Additional: cumulative unique buyers is strictly non-decreasing across days",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,1,"2025-01-02"),(3,2,"2025-01-03"),(4,2,"2025-01-04");""")
cums = [r[2] for r in db.execute(submitted_sql).fetchall()]
assert all(cums[i] <= cums[i+1] for i in range(len(cums)-1))
db.close()`,
      },
      {
        name: "Additional: works cleanly when only repeat buyers appear after day 1",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,2,"2025-01-01"),(3,1,"2025-01-02"),(4,2,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 2, 2), ("2025-01-02", 0, 2)]
db.close()`,
      },
      {
        name: "Additional: excludes gap dates absent from orders table",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,2,"2025-01-15");""")
assert len(db.execute(submitted_sql).fetchall()) == 2
db.close()`,
      },
      {
        name: "Additional: handles multiple orders on same day by mixed new and returning users",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,1,"2025-01-02"),(3,2,"2025-01-02"),(4,2,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1), ("2025-01-02", 1, 2)]
db.close()`,
      },
      {
        name: "Additional: returns integer new_buyers == 0 rather than NULL on repeat-only day",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,1,"2025-01-02");""")
assert db.execute(submitted_sql).fetchall()[1][1] == 0
db.close()`,
      },
      {
        name: "Additional: handles out-of-order order_id vs chronological order_date",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (100,1,"2025-01-01"),(1,1,"2025-01-05");""")
assert db.execute(submitted_sql).fetchall() == [("2025-01-01", 1, 1), ("2025-01-05", 0, 1)]
db.close()`,
      },
      {
        name: "Additional: sum of new_buyers equals final cumulative_unique_buyers",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE orders (order_id INTEGER, user_id INTEGER, order_date TEXT);
INSERT INTO orders VALUES (1,1,"2025-01-01"),(2,2,"2025-01-01"),(3,3,"2025-01-02"),(4,1,"2025-01-03");""")
rows = db.execute(submitted_sql).fetchall()
assert sum(r[1] for r in rows) == rows[-1][2] == 3
db.close()`,
      },
    ],
    hints: ["Compute MIN(order_date) per user_id in a CTE, LEFT JOIN onto SELECT DISTINCT order_date, then use SUM(new_buyers) OVER (ORDER BY order_date)."],
  },
  {
    id: 138,
    title: "SQL: Second-Highest Salary per Department",
    topic: "SQL",
    difficulty: "Medium",
    time: "25 min",
    language: "sql",
    status: "study",
    tags: ["sql", "dense-rank", "window-functions"],
    prerequisites: [86, 88],
    learningGoal: "Extract per-group Nth distinct ranked values cleanly with NULL fallbacks.",
    prompt: "Compensation benchmarks require finding the second-highest distinct salary within each department rather than reporting a duplicate top salary when multiple staff tie for first.\n\nWrite a SQLite query returning `(dept_id, dept_name, second_highest_salary)` for every department in `departments` ordered by `dept_id`, yielding `NULL` whenever a department has fewer than two distinct salaries.",
    constraints: ["Tables: departments(dept_id INTEGER, dept_name TEXT) and employees(emp_id INTEGER, dept_id INTEGER, salary REAL).", "Rank distinct salary values per department so tied top salaries share rank 1.", "Departments with < 2 distinct salaries (including 0 employees) return NULL for second_highest_salary."],
    signature: "Write a SQLite SELECT query.",
    example: "Dept 1 salaries [120, 120, 100] -> (1, 'Eng', 100.0); Dept 2 salaries [90] -> (2, 'Ops', None)",
    schemas: [{"name": "departments", "columns": [{"name": "dept_id", "type": "INTEGER"}, {"name": "dept_name", "type": "TEXT"}], "sampleRows": [[1, "Eng"], [2, "Ops"]]}, {"name": "employees", "columns": [{"name": "emp_id", "type": "INTEGER"}, {"name": "dept_id", "type": "INTEGER"}, {"name": "salary", "type": "REAL"}], "sampleRows": [[10, 1, 120.0], [11, 1, 120.0], [12, 1, 100.0], [13, 2, 90.0]]}],
    sampleFixtureSql: `CREATE TABLE departments (dept_id INTEGER, dept_name TEXT);
CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1, 'Eng'), (2, 'Ops');
INSERT INTO employees VALUES (10, 1, 120), (11, 1, 120), (12, 1, 100), (13, 2, 90);`,
    starterCode: `-- Return dept_id, dept_name, second_highest_salary ordered by dept_id.
SELECT 1;
`,
    referenceSolution: `WITH ranked AS (
    SELECT
        dept_id,
        salary,
        DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS dr
    FROM employees
),
second_sal AS (
    SELECT
        dept_id,
        MAX(CASE WHEN dr = 2 THEN salary END) AS second_highest_salary
    FROM ranked
    GROUP BY dept_id
)
SELECT
    d.dept_id,
    d.dept_name,
    s.second_highest_salary
FROM departments AS d
LEFT JOIN second_sal AS s
    ON s.dept_id = d.dept_id
ORDER BY d.dept_id;
`,
    explanation: "Partition employees by dept_id with DENSE_RANK() ORDER BY salary DESC, pick rank 2, and LEFT JOIN onto departments so missing/small groups yield NULL.",
    complexity: "Time O(|employees| log |employees| + |departments|)",
    commonMistakes: ["Using ROW_NUMBER() instead of DENSE_RANK(), returning the tied highest salary on rank 2.", "Filtering WHERE dr = 2 directly and dropping departments with < 2 distinct salaries."],
    tests: [
      {
        name: "Uses DENSE_RANK across tied top salaries and NULL for single-salary dept",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'Eng'),(2,'Ops');
INSERT INTO employees VALUES (10,1,120),(11,1,120),(12,1,100),(13,2,90);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Eng", 100.0), (2, "Ops", None)]
db.close()`,
      },
      {
        name: "Returns NULL for departments with zero employees",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'Empty'),(2,'Data'); INSERT INTO employees VALUES (1,2,80),(2,2,100);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Empty", None), (2, "Data", 80.0)]
db.close()`,
      },
      {
        name: "Returns NULL when all employees in a dept earn identical salary",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'Sales'); INSERT INTO employees VALUES (1,1,75),(2,1,75),(3,1,75);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Sales", None)]
db.close()`,
      },
      {
        name: "Produces exactly one row even when multiple staff tie for second-highest salary",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'ML'); INSERT INTO employees VALUES (1,1,150),(2,1,110),(3,1,110),(4,1,80);""")
assert db.execute(submitted_sql).fetchall() == [(1, "ML", 110.0)]
db.close()`,
      },
      {
        name: "Orders output ascending by dept_id",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (3,'C'),(1,'A'),(2,'B'); INSERT INTO employees VALUES (1,3,50),(2,3,40);""")
assert db.execute(submitted_sql).fetchall() == [(1,"A",None),(2,"B",None),(3,"C",40.0)]
db.close()`,
      },
      {
        name: "Handles empty departments table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles decimal salary values cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'R&D'); INSERT INTO employees VALUES (1,1,99.5),(2,1,99.25);""")
assert db.execute(submitted_sql).fetchall() == [(1, "R&D", 99.25)]
db.close()`,
      },
      {
        name: "Ignores orphan employees whose dept_id is not in departments",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'Core'); INSERT INTO employees VALUES (1,99,200),(2,99,150);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Core", None)]
db.close()`,
      },
      {
        name: "Selects true second-highest among 5 distinct salaries",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'AI'); INSERT INTO employees VALUES (1,1,50),(2,1,200),(3,1,120),(4,1,180),(5,1,90);""")
assert db.execute(submitted_sql).fetchall() == [(1, "AI", 180.0)]
db.close()`,
      },
      {
        name: "Checks exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,'Core');""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["dept_id", "dept_name", "second_highest_salary"]
db.close()`,
      },
      {
        name: "Additional: handles negative or zero salary values cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Lab"); INSERT INTO employees VALUES (1,1,50.0),(2,1,0.0);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Lab", 0.0)]
db.close()`,
      },
      {
        name: "Additional: handles multiple departments with mixed ties and empty groups",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"A"),(2,"B"),(3,"C"); INSERT INTO employees VALUES (1,1,100),(2,1,80),(3,3,90),(4,3,90);""")
assert db.execute(submitted_sql).fetchall() == [(1,"A",80.0),(2,"B",None),(3,"C",None)]
db.close()`,
      },
      {
        name: "Additional: ignores third-highest distinct salary cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Eng"); INSERT INTO employees VALUES (1,1,300),(2,1,200),(3,1,100);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Eng", 200.0)]
db.close()`,
      },
      {
        name: "Additional: does not leak salaries across departments",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"D1"),(2,"D2"); INSERT INTO employees VALUES (1,1,500),(2,2,100);""")
assert db.execute(submitted_sql).fetchall() == [(1,"D1",None),(2,"D2",None)]
db.close()`,
      },
      {
        name: "Additional: works cleanly when top 3 earners share rank 1 and 4th is rank 2",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"AI"); INSERT INTO employees VALUES (1,1,150),(2,1,150),(3,1,150),(4,1,125);""")
assert db.execute(submitted_sql).fetchall() == [(1, "AI", 125.0)]
db.close()`,
      },
      {
        name: "Additional: handles NULL salaries gracefully without promoting NULL as rank",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Ops"); INSERT INTO employees VALUES (1,1,100),(2,1,80),(3,1,NULL);""")
# In SQLite ORDER BY salary DESC puts NULLs last, so rank 2 is 80.0
assert db.execute(submitted_sql).fetchall() == [(1, "Ops", 80.0)]
db.close()`,
      },
      {
        name: "Additional: single employee in department returns NULL",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Solo"); INSERT INTO employees VALUES (1,1,95);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Solo", None)]
db.close()`,
      },
      {
        name: "Additional: preserves identical department names with distinct dept_ids",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Team"),(2,"Team"); INSERT INTO employees VALUES (1,1,10),(2,1,20);""")
assert db.execute(submitted_sql).fetchall() == [(1,"Team",10.0),(2,"Team",None)]
db.close()`,
      },
      {
        name: "Additional: handles very close decimal differences accurately",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (1,"Fin"); INSERT INTO employees VALUES (1,1,100.01),(2,1,100.00);""")
assert db.execute(submitted_sql).fetchall() == [(1, "Fin", 100.0)]
db.close()`,
      },
      {
        name: "Additional: works cleanly when employees table is completely empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE departments (dept_id INTEGER, dept_name TEXT); CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, salary REAL);
INSERT INTO departments VALUES (2,"B"),(1,"A");""")
assert db.execute(submitted_sql).fetchall() == [(1,"A",None),(2,"B",None)]
db.close()`,
      },
    ],
    hints: ["DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) assigns rank 2 to the second distinct salary, and LEFT JOIN preserves departments without one."],
  },
  {
    id: 139,
    title: "SQL: Chronological Signup-to-Purchase Conversion",
    topic: "SQL",
    difficulty: "Medium",
    time: "25 min",
    language: "sql",
    status: "study",
    tags: ["sql", "funnel", "analytics"],
    prerequisites: [8, 84],
    learningGoal: "Measure ordered conversion funnels enforcing strict chronological precedence between milestones.",
    prompt: "Naive funnel queries check whether a user triggered both `'signup'` and `'purchase'` events, mistakenly crediting users whose purchase occurred before their signup timestamp or who purchased without signing up.\n\nWrite a SQLite query returning a single row `(total_signups, converted_users, conversion_rate)` from `events(user_id, event_type, event_ts)`, where `total_signups` counts distinct users with `'signup'`, `converted_users` counts distinct signed-up users who recorded at least one `'purchase'` strictly after (`>`) their earliest `'signup'` timestamp, and `conversion_rate` is `0.0` when `total_signups = 0`.",
    constraints: ["events(user_id INTEGER, event_type TEXT, event_ts TEXT) uses sortable ISO timestamps.", "Always return exactly 1 row: (total_signups, converted_users, conversion_rate as float).", "A purchase counts only if purchase.event_ts > MIN(signup.event_ts) for that user."],
    signature: "Write a SQLite SELECT query.",
    example: "User 1 signs up T1 then purchases T2; User 2 purchases T1 then signs up T2 -> (2, 1, 0.5)",
    schemas: [{"name": "events", "columns": [{"name": "user_id", "type": "INTEGER"}, {"name": "event_type", "type": "TEXT"}, {"name": "event_ts", "type": "TEXT"}], "sampleRows": [[1, "signup", "2025-01-01 10:00:00"], [1, "purchase", "2025-01-01 11:00:00"], [2, "purchase", "2025-01-01 09:00:00"], [2, "signup", "2025-01-01 10:00:00"]]}],
    sampleFixtureSql: `CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES
  (1, 'signup', '2025-01-01 10:00:00'),
  (1, 'purchase', '2025-01-01 11:00:00'),
  (2, 'purchase', '2025-01-01 09:00:00'),
  (2, 'signup', '2025-01-01 10:00:00');`,
    starterCode: `-- Return one row: total_signups, converted_users, conversion_rate.
SELECT 0 AS total_signups, 0 AS converted_users, 0.0 AS conversion_rate;
`,
    referenceSolution: `WITH first_signup AS (
    SELECT
        user_id,
        MIN(event_ts) AS signup_ts
    FROM events
    WHERE event_type = 'signup'
    GROUP BY user_id
),
converted AS (
    SELECT DISTINCT s.user_id
    FROM first_signup AS s
    JOIN events AS e
        ON e.user_id = s.user_id
       AND e.event_type = 'purchase'
       AND e.event_ts > s.signup_ts
)
SELECT
    (SELECT COUNT(*) FROM first_signup) AS total_signups,
    (SELECT COUNT(*) FROM converted) AS converted_users,
    CASE
        WHEN (SELECT COUNT(*) FROM first_signup) = 0 THEN 0.0
        ELSE (SELECT COUNT(*) FROM converted) * 1.0 / (SELECT COUNT(*) FROM first_signup)
    END AS conversion_rate;
`,
    explanation: "Find each signed-up user’s earliest signup_ts, join to any purchase with event_ts > signup_ts, and guard division by zero when no signups exist.",
    complexity: "Time O(n log n)",
    commonMistakes: ["Ignoring timestamp order and counting users whose purchase preceded signup.", "Dividing integers in SQLite without multiplying by 1.0 (producing 0 instead of 0.5).", "Returning empty or NULL instead of (0, 0, 0.0) when there are zero signups."],
    tests: [
      {
        name: "Excludes out-of-order purchase before signup",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 10:00'),(1,'purchase','2025-01-01 11:00'),(2,'purchase','2025-01-01 09:00'),(2,'signup','2025-01-01 10:00');""")
assert db.execute(submitted_sql).fetchall() == [(2, 1, 0.5)]
db.close()`,
      },
      {
        name: "Ignores guest purchases from users without signup event",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 10:00'),(2,'purchase','2025-01-01 12:00');""")
assert db.execute(submitted_sql).fetchall() == [(1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Counts user once even with multiple purchases and multiple signups",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 10:00'),(1,'signup','2025-01-01 15:00'),(1,'purchase','2025-01-01 12:00'),(1,'purchase','2025-01-01 16:00');""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Returns (0, 0, 0.0) when table is empty",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);""")
assert db.execute(submitted_sql).fetchall() == [(0, 0, 0.0)]
db.close()`,
      },
      {
        name: "Returns (0, 0, 0.0) when only view/purchase events exist",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'view','2025-01-01 08:00'),(1,'purchase','2025-01-01 09:00');""")
assert db.execute(submitted_sql).fetchall() == [(0, 0, 0.0)]
db.close()`,
      },
      {
        name: "Requires strictly greater timestamp (equal timestamp does not convert)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 10:00'),(1,'purchase','2025-01-01 10:00');""")
assert db.execute(submitted_sql).fetchall() == [(1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Ignores intermediate page view events cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 01:00'),(1,'view','2025-01-01 02:00'),(1,'purchase','2025-01-01 03:00');""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Computes non-integer fractional conversion rate accurately",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','1'),(1,'purchase','2'),(2,'signup','1'),(3,'signup','1');""")
row = db.execute(submitted_sql).fetchone()
assert row[0] == 3 and row[1] == 1 and abs(row[2] - 1.0 / 3.0) < 1e-9
db.close()`,
      },
      {
        name: "Verifies exact column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["total_signups", "converted_users", "conversion_rate"]
db.close()`,
      },
      {
        name: "Uses MIN signup timestamp so second signup does not mask valid earlier signup conversion",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,'signup','2025-01-01 08:00'),(1,'purchase','2025-01-01 09:00'),(1,'signup','2025-01-02 10:00');""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: converts user when one early purchase preceded signup and another succeeded after signup",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"purchase","2025-01-01 08:00"),(1,"signup","2025-01-01 10:00"),(1,"purchase","2025-01-01 12:00");""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: multiple converted and unconverted signups give exact ratio",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"signup","1"),(1,"purchase","2"),(2,"signup","1"),(2,"purchase","2"),(3,"signup","1"),(4,"signup","1");""")
assert db.execute(submitted_sql).fetchall() == [(4, 2, 0.5)]
db.close()`,
      },
      {
        name: "Additional: handles single signup without any purchase returning (1, 0, 0.0)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (10,"signup","2025-05-01 00:00");""")
assert db.execute(submitted_sql).fetchall() == [(1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Additional: ignores arbitrary custom event types cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"click","1"),(1,"signup","2"),(1,"checkout","3");""")
assert db.execute(submitted_sql).fetchall() == [(1, 0, 0.0)]
db.close()`,
      },
      {
        name: "Additional: purchase by non-signup user alongside valid signup user",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"signup","2"),(2,"purchase","9"),(3,"signup","1"),(3,"purchase","5");""")
assert db.execute(submitted_sql).fetchall() == [(2, 1, 0.5)]
db.close()`,
      },
      {
        name: "Additional: handles unsorted input insertion order cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"purchase","2025-01-02"),(1,"signup","2025-01-01");""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: returns float conversion_rate even when rate == 1.0 or 0.0",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"signup","1"),(1,"purchase","2");""")
res = db.execute(submitted_sql).fetchone()
assert isinstance(res[2], float) and res[2] == 1.0
db.close()`,
      },
      {
        name: "Additional: handles duplicate identical signup rows at same timestamp",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"signup","1"),(1,"signup","1"),(1,"purchase","2");""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: conversion across year boundary sorts lexicographically on ISO strings",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"signup","2024-12-31 23:59:59"),(1,"purchase","2025-01-01 00:00:01");""")
assert db.execute(submitted_sql).fetchall() == [(1, 1, 1.0)]
db.close()`,
      },
      {
        name: "Additional: always returns exactly 1 row regardless of table contents",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE events (user_id INTEGER, event_type TEXT, event_ts TEXT);
INSERT INTO events VALUES (1,"view","1");""")
assert len(db.execute(submitted_sql).fetchall()) == 1
db.close()`,
      },
    ],
    hints: ["Compute MIN(event_ts) for event_type = \"signup\" per user, then check EXISTS / JOIN to a purchase with e.event_ts > signup_ts."],
  },
  {
    id: 140,
    title: "SQL: Frequently Co-Purchased Product Pairs",
    topic: "SQL",
    difficulty: "Medium",
    time: "25 min",
    language: "sql",
    status: "study",
    tags: ["sql", "self-join", "recommendations"],
    prerequisites: [8, 88],
    learningGoal: "Build deduplicated basket co-occurrence statistics via constrained self-joins.",
    prompt: "Market-basket recommenders identify items frequently bought together within the same checkout basket, forming candidate edges for association-rule and collaborative-filtering pipelines.\n\nWrite a SQLite query over `order_items(order_id INTEGER, product_id INTEGER)` returning distinct ordered pairs `(product_a, product_b, co_purchase_count)` with `product_a < product_b`, counting how many distinct orders contain both products (deduplicating repeated quantities of the same product inside an order), sorted by `co_purchase_count DESC, product_a ASC, product_b ASC`.",
    constraints: ["An order may contain repeated rows with the same (order_id, product_id).", "Emit each unordered pair once with product_a < product_b (never self-pairs).", "Sort output by co_purchase_count DESC, product_a ASC, product_b ASC."],
    signature: "Write a SQLite SELECT query.",
    example: "Order 1: [1, 2, 2], Order 2: [1, 2, 3] -> (1, 2, 2), (1, 3, 1), (2, 3, 1)",
    schemas: [{"name": "order_items", "columns": [{"name": "order_id", "type": "INTEGER"}, {"name": "product_id", "type": "INTEGER"}], "sampleRows": [[1, 1], [1, 2], [1, 2], [2, 1], [2, 2], [2, 3]]}],
    sampleFixtureSql: `CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1, 1), (1, 2), (1, 2), (2, 1), (2, 2), (2, 3);`,
    starterCode: `-- Return product_a, product_b, co_purchase_count ordered by co_purchase_count DESC, product_a, product_b.
SELECT 1;
`,
    referenceSolution: `WITH distinct_items AS (
    SELECT DISTINCT order_id, product_id
    FROM order_items
)
SELECT
    a.product_id AS product_a,
    b.product_id AS product_b,
    COUNT(*) AS co_purchase_count
FROM distinct_items AS a
JOIN distinct_items AS b
    ON a.order_id = b.order_id
   AND a.product_id < b.product_id
GROUP BY a.product_id, b.product_id
ORDER BY co_purchase_count DESC, product_a ASC, product_b ASC;
`,
    explanation: "First deduplicate (order_id, product_id), then self-join on matching order_id with a.product_id < b.product_id and group/sort by pair frequency.",
    complexity: "Time O(sum k_i^2 + P log P)",
    commonMistakes: ["Omitting distinct-item deduplication, causing duplicate lines in one basket to multiply counts.", "Using a.product_id != b.product_id, emitting both (1, 2) and (2, 1)."],
    tests: [
      {
        name: "Deduplicates repeated product rows in the same basket and enforces a < b",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,2),(1,2),(2,1),(2,2),(2,3);""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, 2), (1, 3, 1), (2, 3, 1)]
db.close()`,
      },
      {
        name: "Applies deterministic tie-breaking by product_a ASC, product_b ASC",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,3),(1,1),(1,2);""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, 1), (1, 3, 1), (2, 3, 1)]
db.close()`,
      },
      {
        name: "Returns empty when orders have at most one distinct item",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,5),(1,5),(2,6);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Handles empty order_items table cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Ranks higher-frequency co-occurrences first",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,2),(2,1),(2,3),(3,2),(3,3),(4,2),(4,3);""")
assert db.execute(submitted_sql).fetchall() == [(2, 3, 2), (1, 2, 1), (1, 3, 1)]
db.close()`,
      },
      {
        name: "Never pairs items across different orders",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,10),(2,20);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Produces six pairs from a 4-item basket",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,2),(1,3),(1,4);""")
assert len(db.execute(submitted_sql).fetchall()) == 6
db.close()`,
      },
      {
        name: "Handles multi-digit product IDs numerically with < ordering",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1, 100), (1, 20);""")
assert db.execute(submitted_sql).fetchall() == [(20, 100, 1)]
db.close()`,
      },
      {
        name: "Checks exact output column names",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);""")
cur = db.execute(submitted_sql)
assert [d[0] for d in cur.description] == ["product_a", "product_b", "co_purchase_count"]
db.close()`,
      },
      {
        name: "Ignores triple duplicate quantities of both products inside same order",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,1),(1,2),(1,2),(1,2);""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, 1)]
db.close()`,
      },
      {
        name: "Additional: handles negative or zero product IDs maintaining product_a < product_b",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,0),(1,-5),(1,5);""")
assert db.execute(submitted_sql).fetchall() == [(-5,0,1),(-5,5,1),(0,5,1)]
db.close()`,
      },
      {
        name: "Additional: orders ties on count by product_a ASC then product_b ASC",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,10),(1,2),(1,1),(1,5);""")
assert db.execute(submitted_sql).fetchall() == [(1,2,1),(1,5,1),(1,10,1),(2,5,1),(2,10,1),(5,10,1)]
db.close()`,
      },
      {
        name: "Additional: three orders with same pair yields count 3",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,7),(1,9),(2,9),(2,7),(3,7),(3,9);""")
assert db.execute(submitted_sql).fetchall() == [(7, 9, 3)]
db.close()`,
      },
      {
        name: "Additional: never emits self-pairs (x, x)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,4),(1,4),(1,4);""")
assert db.execute(submitted_sql).fetchall() == []
db.close()`,
      },
      {
        name: "Additional: counts partial overlaps across 3 distinct baskets cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,2),(1,3),(2,1),(2,2),(3,2),(3,3);""")
assert db.execute(submitted_sql).fetchall() == [(1,2,2),(2,3,2),(1,3,1)]
db.close()`,
      },
      {
        name: "Additional: handles reversed insertion order (larger product_id first)",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,99),(1,3);""")
assert db.execute(submitted_sql).fetchall() == [(3, 99, 1)]
db.close()`,
      },
      {
        name: "Additional: handles interleaved order_ids cleanly",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(2,2),(1,2),(2,1);""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, 2)]
db.close()`,
      },
      {
        name: "Additional: works cleanly on 5-item single order yielding 10 pairs",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(1,2),(1,3),(1,4),(1,5);""")
rows = db.execute(submitted_sql).fetchall()
assert len(rows) == 10 and all(a < b and c == 1 for a, b, c in rows)
db.close()`,
      },
      {
        name: "Additional: ignores single-item orders mixed alongside multi-item orders",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,1),(2,2),(3,1),(3,2);""")
assert db.execute(submitted_sql).fetchall() == [(1, 2, 1)]
db.close()`,
      },
      {
        name: "Additional: integer co_purchase_count >= 1 on every returned pair",
        code: `import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""CREATE TABLE order_items (order_id INTEGER, product_id INTEGER);
INSERT INTO order_items VALUES (1,10),(1,20),(2,10),(2,30);""")
rows = db.execute(submitted_sql).fetchall()
assert all(isinstance(c, int) and c >= 1 for _, _, c in rows)
db.close()`,
      },
    ],
    hints: ["Deduplicate (order_id, product_id) in a CTE before self-joining with a.product_id < b.product_id."],
  },
]
