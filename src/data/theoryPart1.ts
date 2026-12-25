import type { ProblemTheory } from '../problems.types'

export const theoryPart1: Record<number, ProblemTheory> = {
  1: {
    whereUsed:
      'Required in feature engineering pipelines feeding k-nearest neighbors, support vector machines, neural network input layers, and image pixel normalization before training.',
    whyItMatters:
      'Without bounded scaling, a feature spanning [0, 100000] dominates Euclidean distances and causes poorly conditioned loss contours compared to a feature spanning [0, 1].',
    mathIntuition: [
      'Min-max normalization is an affine transformation that shifts the minimum observation to 0 and divides by the range so the maximum lands at 1.',
      'Because every point shifts by the same constant and scales by the same positive factor, ratios of distances between any pair of points stay unchanged.',
      'When all observations share the exact same value, the range is zero, so every normalized deviation from the minimum is 0.0.',
    ],
    keyFormulas: ['x_scaled = (x - min(X)) / (max(X) - min(X))'],
    diagram: 'scaling-range',
    diagramCaption: 'Affine mapping from raw domain [x_min, x_max] onto [0.0, 1.0].',
  },
  5: {
    whereUsed:
      'Core optimization loop behind linear models, logistic regression, matrix factorization, and deep neural network parameter updates.',
    whyItMatters:
      'Updating weights in place before computing the bias gradient breaks simultaneous optimization; keeping exact 2/n scaling ensures step sizes behave consistently regardless of batch size.',
    mathIntuition: [
      'Mean Squared Error measures average squared residual error L(w, b) = (1/n) * ||X w + b - y||^2 across n examples.',
      'Differentiating with respect to w yields the vector gradient (2/n) X^T (X w + b - y), pointing along steepest ascent; stepping opposite reduces error.',
      'Both w and b belong to the same time step, so their partial derivatives must evaluate against the initial parameter state before either parameter moves.',
    ],
    keyFormulas: [
      '∇_w L = (2/n) · Xᵀ(Xw + b - y)',
      '∂L/∂b = (2/n) · Σ(Xw + b - y)',
      'w ← w - η · ∇_w L,   b ← b - η · ∂L/∂b',
    ],
    diagram: 'gd-landscape',
    diagramCaption: 'Simultaneous gradient step descending a convex squared-error bowl.',
  },
  7: {
    whereUsed:
      'Standard similarity metric in semantic vector search (RAG, FAISS/pgvector), TF-IDF document retrieval, user-item collaborative filtering, and contrastive representation learning.',
    whyItMatters:
      'Raw dot products favor long documents or high-norm embeddings even when topic direction differs; normalizing by vector norms isolates purely angular similarity.',
    mathIntuition: [
      'From Euclidean geometry, the inner product satisfies a · b = ||a||₂ ||b||₂ cos(θ), where θ is the angle separating a and b from the origin.',
      'Dividing by the product of norms projects both vectors onto the unit hypersphere before taking their inner product.',
      'A zero-length vector has no defined direction, so 0.0 serves as the safe non-matching baseline.',
    ],
    keyFormulas: ['cos(θ) = (a · b) / (||a||₂ · ||b||₂)  ∈ [-1, 1]'],
    diagram: 'vector-angle',
    diagramCaption: 'Angle θ between normalized unit vectors governs cosine similarity.',
  },
  9: {
    whereUsed:
      'Essential in medical imaging (multiple scans per patient), user-session modeling, fraud detection (transactions per card), and document-level NLP evaluation.',
    whyItMatters:
      'Standard row-level random splits allow the same patient or user to appear in both train and validation, artificially inflating offline metrics by memorizing entity traits.',
    mathIntuition: [
      'Cross-validation assumes validation examples are independent of training examples.',
      'When rows cluster by a latent entity ID g, observations inside group g correlate strongly; partitioning the unique group set instead of individual rows restores split independence.',
      'Fixing a local random seed guarantees reproducible experiments across runs and reviewers.',
    ],
    keyFormulas: ['train_groups ∩ val_groups = ∅', 'train_groups ∪ val_groups = unique(groups)'],
    diagram: 'leakage-split',
    diagramCaption: 'Partitioning at group boundaries prevents shared-entity leakage.',
  },
  11: {
    whereUsed:
      'Output probability head in multiclass classifiers, LLM token prediction layers, reinforcement learning policy heads, and attention weight normalization.',
    whyItMatters:
      'Unstabilized exp(z) overflows float64 once logits exceed ~709, turning valid confident predictions into NaN.',
    mathIntuition: [
      'Adding or subtracting any constant c across all logits leaves softmax probabilities completely identical because exp(z_i - c) / Σ exp(z_j - c) cancels exp(-c).',
      'Choosing c = max(z) guarantees the largest exponent equals 0 (exp(0) = 1.0) while all remaining terms fall strictly inside (0, 1].',
      'Because the denominator is at least 1.0, division never underflows to zero.',
    ],
    keyFormulas: ['softmax(z)ᵢ = exp(zᵢ - max(z)) / Σⱼ exp(zⱼ - max(z))'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Max-shift invariance keeps every exponential bounded in (0, 1].',
  },
  13: {
    whereUsed:
      'Standard preprocessing inside scikit-learn Pipelines, regularized linear models, SVMs, and PCA projections prior to evaluation or production serving.',
    whyItMatters:
      'Computing mean and standard deviation across the whole dataset leaks validation/test scale and center into training, invalidating generalization benchmarks.',
    mathIntuition: [
      'Standardization transforms each feature column j via (x - μ_j) / σ_j using only parameters estimated from the training fold.',
      'The validation and test sets act as unseen future samples and must reuse the stored training (μ_j, σ_j) tuple verbatim.',
      'Constant training columns carry zero information across training samples (σ_j = 0), so mapping them cleanly to 0.0 avoids singular division.',
    ],
    keyFormulas: ['z_train = (X_train - μ_train) / σ_train', 'z_other = (X_other - μ_train) / σ_train'],
    diagram: 'leakage-split',
    diagramCaption: 'Fit μ and σ exclusively on the training fold before transforming unseen splits.',
  },
  17: {
    whereUsed:
      'Baseline non-parametric classifier, embedding label propagation, anomaly detection neighborhoods, and local concept retrieval.',
    whyItMatters:
      'Ties in neighbor distances or class votes can quietly depend on row shuffling unless tie-breaking rules are explicit and deterministic.',
    mathIntuition: [
      'KNN makes zero parametric assumptions about the global decision boundary, approximating class posteriors locally within a Euclidean ball of the k closest training samples.',
      'Smaller k produces flexible high-variance boundaries; larger k smooths local noise at the cost of higher bias.',
    ],
    keyFormulas: ['d(x, q) = √(Σⱼ (xⱼ - qⱼ)²)', 'ŷ = mode({yᵢ : i ∈ Nₖ(q)})'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Decision label comes from majority vote inside the k-nearest neighborhood.',
  },
  18: {
    whereUsed:
      'Universal safeguard in Transformer and LLM pretraining, recurrent neural networks, and reinforcement learning actor-critic updates.',
    whyItMatters:
      'Steep loss cliffs or unlucky mini-batches can trigger huge gradients that fling weights into NaN or destabilize layer norms if unclipped.',
    mathIntuition: [
      'Treating all parameter gradients as a single concatenated vector g, its global L2 norm is ||g||₂ = √(Σ_tensors Σ_elements g²).',
      'Whenever ||g||₂ > c, scaling every tensor equally by c / ||g||₂ clamps total step magnitude to c without distorting the relative gradient direction across layers (unlike coordinate-wise clipping).',
    ],
    keyFormulas: ['||g||₂ = √(Σᵢ ||gᵢ||₂²)', 'if ||g||₂ > max_norm: gᵢ ← gᵢ · (max_norm / ||g||₂)'],
    diagram: 'gd-landscape',
    diagramCaption: 'Global scaling preserves gradient direction while capping total step radius.',
  },
  27: {
    whereUsed:
      'Foundation of k-nearest neighbors, RBF/Gaussian kernels, K-Means clustering, hierarchical clustering, and embedding spatial indexing.',
    whyItMatters:
      'While the algebraic shortcut ||x||² + ||y||² - 2x·y runs fast, it suffers catastrophic cancellation when vectors share large offsets, even yielding negative squared distances under float arithmetic.',
    mathIntuition: [
      'Euclidean distance measures straight-line L2 separation in R^d: √(Σ_k (X[i, k] - Y[j, k])²).',
      'Direct difference evaluation avoids subtracting huge nearly equal squared norms, keeping distances strictly nonnegative and accurate.',
    ],
    keyFormulas: ['D[i, j] = ||X[i] - Y[j]||₂ = √(Σₖ (X[i, k] - Y[j, k])²)'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Pairwise Euclidean separations induce nearest-point Voronoi partitions.',
  },
  28: {
    whereUsed:
      'Used whenever categorical strings or discrete tokens enter linear models, logistic regression, tree baselines requiring fixed schemas, or cross-entropy classification targets.',
    whyItMatters:
      'Dynamically inferring columns from a single batch drops unseen classes and silently scrambles column alignment between training and inference.',
    mathIntuition: [
      'One-hot encoding maps each discrete symbol from an ordered vocabulary V of size k to its unique canonical basis vector e_j ∈ {0, 1}^k.',
      'Fixing V upfront ensures every feature vector lives in the exact same k-dimensional linear space regardless of which subset of classes appears in a sample.',
    ],
    keyFormulas: ['M[i, idx(labels[i])] = 1,   M[i, j ≠ idx] = 0'],
    diagram: 'scaling-range',
    diagramCaption: 'Maps symbolic labels deterministically onto fixed canonical basis columns.',
  },
  29: {
    whereUsed:
      'Standard learning-rate schedule across modern LLM pretraining (GPT, LLaMA, ViT) and fine-tuning frameworks.',
    whyItMatters:
      'Full learning rates at step 0 often diverge because early Adam second-moment estimates are noisy; keeping high learning rates at the end prevents settling cleanly into narrow minima.',
    mathIntuition: [
      'Linear warmup ramps η from near zero up to base_lr over warmup_steps so adaptive statistics stabilize before taking full steps.',
      'Half-cosine decay smoothly traces 0.5·(1 + cos(π·p)) from 1 down to 0 as normalized post-warmup progress p goes from 0 to 1, spending most budget in moderate-to-small refinement steps.',
    ],
    keyFormulas: [
      'warmup: η = base_lr · (step + 1) / warmup_steps',
      'decay:  η = 0.5 · base_lr · (1 + cos(π · progress))',
    ],
    diagram: 'gd-landscape',
    diagramCaption: 'Warmup stabilizes early curvature estimates before cosine decay settles into a minimum.',
  },
  31: {
    whereUsed:
      'Primary training objective for multiclass classification networks, language model next-token prediction, and contrastive InfoNCE losses.',
    whyItMatters:
      'Evaluating -log(softmax(z)) naively underflows to log(0) = -inf on confident misclassifications, producing NaN gradients.',
    mathIntuition: [
      'For target class y, -log(exp(z_y) / Σ_c exp(z_c)) simplifies algebraically to log(Σ_c exp(z_c)) - z_y.',
      'Computing the log-partition function via shifted log-sum-exp keeps every intermediate exponential bounded in (0, 1] while computing exact cross-entropy.',
    ],
    keyFormulas: ['L(z, y) = log(Σⱼ exp(zⱼ - m)) + m - z_y,   m = max(z)'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Log-sum-exp computes negative log-softmax without exponential overflow or log(0).',
  },
  32: {
    whereUsed:
      'Dimensionality reduction before clustering, visualization, noise filtering, and low-latency similarity search.',
    whyItMatters:
      'Refitting PCA on evaluation splits rotates axes inconsistently; new inputs must subtract the original training mean and project onto frozen training eigenvectors.',
    mathIntuition: [
      'PCA finds k orthonormal directions V ∈ R^(k × d) capturing maximum variance around the training mean μ.',
      'Projecting an observation x computes inner products with each principal axis after centering: (x - μ) V^T.',
    ],
    keyFormulas: ['Z = (X - μ_train) @ Vᵀ   ∈ R^(n × k)'],
    diagram: 'pca-eigen',
    diagramCaption: 'Centered observations project orthogonally onto pre-fitted principal axes.',
  },
  33: {
    whereUsed:
      'Feature engineering for linear regression, logistic classifiers, response-surface modeling, and quadratic physics/pricing baselines.',
    whyItMatters:
      'Explicit interaction and squared terms let fast, interpretable linear models fit parabolic curves and feature synergies without switching to black-box trees or deep nets.',
    mathIntuition: [
      'A degree-2 polynomial basis lifts 2D coordinates (x₁, x₂) into a 5D lifted space [x₁, x₂, x₁², x₁x₂, x₂²].',
      'Linear hyperplanes in this 5D space correspond directly to arbitrary conic sections (ellipses, hyperbolas, parabolas) in original 2D space.',
    ],
    keyFormulas: ['φ(x₁, x₂) = [x₁, x₂, x₁², x₁x₂, x₂²]'],
    diagram: 'scaling-range',
    diagramCaption: 'Nonlinear coordinate lifting allows linear separation of curved boundaries.',
  },
  34: {
    whereUsed:
      'Used in weighted PCA, importance-sampled policy estimation, Gaussian Mixture Model (GMM) covariance updates, and survey analytics.',
    whyItMatters:
      'Using an unweighted sample mean or dividing by n - 1 when probability weights already sum to 1 biases covariance estimates away from the true weighted distribution.',
    mathIntuition: [
      'When sample i carries probability mass w_i (Σ w_i = 1), expectation E_w[X] equals Σ w_i x_i.',
      'Weighted population covariance averages outer products of deviations around that weighted mean: Σ w_i (x_i - μ_w)(x_i - μ_w)^T.',
    ],
    keyFormulas: ['μ_w = Σᵢ wᵢ xᵢ', 'Σ_w = (X - μ_w)ᵀ diag(w) (X - μ_w)'],
    diagram: 'pca-eigen',
    diagramCaption: 'Weighted outer products define the ellipsoid shape of a weighted point cloud.',
  },
  35: {
    whereUsed:
      'Standard gradient-check verification tool when implementing custom backward passes in PyTorch/JAX/NumPy optimizers or physics simulations.',
    whyItMatters:
      'Silent sign or broadcasting bugs in hand-derived gradients still let loss look plausible; central finite differences provide an independent second-order oracle.',
    mathIntuition: [
      'By Taylor expansion, f(x + h e_i) = f(x) + h ∂_i f + (h²/2) ∂²_i f + O(h³) and f(x - h e_i) = f(x) - h ∂_i f + (h²/2) ∂²_i f - O(h³).',
      'Subtracting cancels both f(x) and the quadratic h² error term, leaving O(h²) truncation error vs O(h) for one-sided forward differences.',
    ],
    keyFormulas: ['∂f/∂xᵢ ≈ (f(x + h·eᵢ) - f(x - h·eᵢ)) / (2h) + O(h²)'],
    diagram: 'gd-landscape',
    diagramCaption: 'Symmetric secant slope around x cancels O(h) curvature bias.',
  },
  36: {
    whereUsed:
      'Binary classification output heads, LSTM/GRU gate activations, and logistic probability calibration.',
    whyItMatters:
      'Raw 1 / (1 + exp(-z)) overflows exp(-z) once z < -709, raising runtime warnings or inf propagation.',
    mathIntuition: [
      'Algebraically, 1 / (1 + exp(-z)) equals exp(z) / (1 + exp(z)).',
      'Using 1 / (1 + exp(-z)) whenever z >= 0 and exp(z) / (1 + exp(z)) whenever z < 0 ensures every exponential takes a non-positive argument in [-∞, 0].',
    ],
    keyFormulas: ['σ(z) = 1/(1+e⁻ᶻ) if z ≥ 0, else eᶻ/(1+eᶻ)'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Branching at z = 0 keeps every exp argument non-positive.',
  },
  37: {
    whereUsed:
      'Top-K candidate generation in vector databases, beam search decoding in LLMs, and ranking evaluation pipelines.',
    whyItMatters:
      'Unstable sorting scrambles tied candidates unpredictably across inputs or hardware backends, breaking reproducibility.',
    mathIntuition: [
      'Sorting negated scores with a stable algorithm places larger values first while automatically preserving ascending original index order on ties.',
      'Alternatively, lexicographic key (-score, index) strictly enforces deterministic ranking.',
    ],
    keyFormulas: ['order = stable_argsort(-scores)[:k]'],
    diagram: 'confusion-roc',
    diagramCaption: 'Deterministic descending selection with ascending index tie-breaking.',
  },
  38: {
    whereUsed:
      'Go-to linear baseline in tabular ML, high-dimensional genomics/finance regression, and kernel ridge approximations.',
    whyItMatters:
      'When columns are collinear or d > n, X^T X is singular and unregularized OLS explodes; penalizing the intercept would incorrectly shrink mean predictions toward zero.',
    mathIntuition: [
      'Centering X and y removes the intercept from the penalized quadratic objective because the optimal intercept satisfies b = mean(y) - mean(X) · w regardless of w.',
      'Adding αI (α > 0) shifts every eigenvalue of X_c^T X_c upward by α, guaranteeing strict positive definiteness and unique invertibility.',
    ],
    keyFormulas: ['(X_cᵀ X_c + αI) w = X_cᵀ y_c', 'b = ȳ - x̄ · w'],
    diagram: 'gd-landscape',
    diagramCaption: 'Adding αI turns flat or singular valleys into a strictly convex bowl.',
  },
  39: {
    whereUsed:
      'E-step inside K-Means clustering, vector quantization (VQ-VAE / product quantization), and radial basis function centers.',
    whyItMatters:
      'Consistent tie-breaking ensures cluster assignments remain deterministic even on symmetric grids.',
    mathIntuition: [
      'Because √t is strictly increasing for t ≥ 0, minimizing squared Euclidean distance ||x - c||₂² picks the exact same centroid as minimizing ||x - c||₂ while avoiding unnecessary square roots.',
      'Partitioning space by nearest centroid yields convex polygonal Voronoi cells.',
    ],
    keyFormulas: ['c*(x) = argmin_j ||x - μⱼ||₂²'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Each point routes to the nearest centroid inside its Voronoi cell.',
  },
  44: {
    whereUsed:
      'Model selection for choosing cluster count k via the elbow curve, convergence checks inside K-Means, and quantization distortion monitoring.',
    whyItMatters:
      'Confusing squared distance with unsquared Euclidean distance or mean vs sum invalidates elbow plots and objective monotonicity checks.',
    mathIntuition: [
      'K-Means optimizes WCSS = Σ_i min_c ||x_i - μ_c||₂².',
      'Notice both the assignment step (fixing centroids) and mean-update step (fixing assignments) can only decrease or preserve WCSS at every iteration.',
    ],
    keyFormulas: ['Inertia = Σᵢ min_c ||xᵢ - μ_c||₂²'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Total inertia sums squared edge lengths connecting points to assigned centroids.',
  },
  45: {
    whereUsed:
      'Default adaptive optimizer in Transformers, diffusion models, reinforcement learning, and vision backbones.',
    whyItMatters:
      'Returning bias-corrected moments instead of raw (m_t, v_t) into state corrupts exponential decay across future iterations.',
    mathIntuition: [
      'Adam tracks a momentum mean m_t of gradients and an uncentered variance estimate v_t of squared gradients.',
      'Because m_0 = 0 and v_0 = 0 bias early steps toward zero, dividing by (1 - β^t) restores unbiased moment expectations while storing raw (m_t, v_t) for subsequent updates.',
    ],
    keyFormulas: [
      'm_t = β₁ m + (1 - β₁) g,   m̂ = m_t / (1 - β₁^t)',
      'v_t = β₂ v + (1 - β₂) g²,  v̂ = v_t / (1 - β₂^t)',
      'w ← w - η · m̂ / (√v̂ + ε)',
    ],
    diagram: 'gd-landscape',
    diagramCaption: 'Adaptive per-coordinate step sizes combine momentum direction and curvature scaling.',
  },
  46: {
    whereUsed:
      'Standard regularization callback in neural network, GBDT (XGBoost/LightGBM), and fine-tuning loops.',
    whyItMatters:
      'Training beyond optimal validation loss memorizes training noise; requiring strict improvement by min_delta stops plateau noise from endlessly resetting patience.',
    mathIntuition: [
      'Validation loss typically drops cleanly at first, flattens, and rises once overfitting sets in.',
      'Maintaining (best_loss, best_epoch) while counting consecutive non-improvements >= patience identifies both when to halt and which historical checkpoint to restore.',
    ],
    keyFormulas: ['improves iff loss[e] < best_loss - min_delta'],
    diagram: 'gd-landscape',
    diagramCaption: 'Stops after patience consecutive checks fail to beat best_loss - min_delta.',
  },
  47: {
    whereUsed:
      'Regularization layer in image classification (ResNet/ViT), Transformer sequence-to-sequence cross-entropy, and calibration improvement.',
    whyItMatters:
      'Hard one-hot [0, 1] targets incentivize logits to diverge toward ±∞; label smoothing bounds optimal logit margins and reduces overconfidence.',
    mathIntuition: [
      'Instead of placing probability 1 on class y, we form a mixture (1 - ε) e_y + ε u where u = (1/K, ..., 1/K) is uniform across all K classes.',
      'Every row continues summing strictly to 1.0.',
    ],
    keyFormulas: ['y_smooth[y] = (1 - ε) + ε/K', 'y_smooth[j ≠ y] = ε/K'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Distributes ε probability mass uniformly so target rows stay non-degenerate.',
  },
  48: {
    whereUsed:
      'Sparse feature optimization (click prediction, NLP bag-of-words embeddings) and foundation behind RMSProp/Adam.',
    whyItMatters:
      'In sparse models, rare words need larger updates when they finally appear while stop-words must avoid oscillating under big learning rates.',
    mathIntuition: [
      'AdaGrad sums every historical squared gradient coordinate-wise into G_t = G_{t-1} + g_t².',
      'Scaling steps by 1 / (√G_t + ε) shrinks step size inversely to cumulative gradient energy along frequent coordinates.',
    ],
    keyFormulas: ['G_t = G_{t-1} + g²', 'w_t = w_{t-1} - η · g / (√G_t + ε)'],
    diagram: 'gd-landscape',
    diagramCaption: 'Accumulated squared gradients dampen frequent coordinates automatically.',
  },
  49: {
    whereUsed:
      'Inference path inside convolutional networks (ResNet), tabular MLPs, and frozen feature extractors.',
    whyItMatters:
      'Leaving batch norm in training mode at test time causes single-sample inference to output zeros (variance = 0) and makes predictions depend on other items in the batch.',
    mathIntuition: [
      'During inference, frozen population estimates (μ_pop, σ²_pop) replace dynamic mini-batch statistics, turning BatchNorm into a deterministic per-channel affine rescaling.',
    ],
    keyFormulas: ['y = ((X - μ_pop) / √(σ²_pop + ε)) · γ + β'],
    diagram: 'scaling-range',
    diagramCaption: 'Frozen training mean/variance decouple predictions from inference batch size.',
  },
  57: {
    whereUsed:
      'Core update step for calibrated binary classification (spam, churn, ad click prediction) with weight decay.',
    whyItMatters:
      'Applying L2 penalty to the intercept biases overall predicted probabilities toward 0.5 instead of matching class base rates.',
    mathIntuition: [
      'Binary cross-entropy plus (λ/2)||w||² differentiates cleanly with sigmoid predictions p = σ(Xw + b): residual error is p - y.',
      'Only weights w receive the linear shrinkage term λ w; bias b updates solely from mean(p - y).',
    ],
    keyFormulas: ['∇_w = (1/n) Xᵀ(p - y) + λw', '∂/∂b = mean(p - y)'],
    diagram: 'gd-landscape',
    diagramCaption: 'L2 decay pulls feature weights toward origin while keeping bias unpenalized.',
  },
  58: {
    whereUsed:
      'M-step inside Lloyd K-Means clustering, codebook refinement, and Gaussian Mixture coordinate updates.',
    whyItMatters:
      'Taking np.mean() on an empty cluster slice yields NaN, poisoning every subsequent iteration of clustering.',
    mathIntuition: [
      'Under squared Euclidean loss, the point minimizing sum of squared distances to a nonempty subset S is uniquely its arithmetic centroid (1/|S|) Σ_{x ∈ S} x.',
      'When a cluster receives no points in an iteration, retaining its prior center keeps the vector finite for future assignments.',
    ],
    keyFormulas: ['μ_c ← (1 / |S_c|) · Σ_{x ∈ S_c} x   (if |S_c| > 0)'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Each cluster center moves to the arithmetic mean of its assigned points.',
  },
  59: {
    whereUsed:
      'Fast real-time baselines for tabular classification, text filtering, sensor diagnostics, and low-resource edge inference.',
    whyItMatters:
      'Multiplying Gaussian likelihoods across many features underflows float64 rapidly; log-space addition stays exact.',
    mathIntuition: [
      'Conditional feature independence implies log P(y=c, x) = log P(y=c) + Σ_j log N(x_j | μ_{c,j}, σ²_{c,j}).',
      'Since log is strictly monotonic, maximizing log joint density selects the exact maximum a posteriori (MAP) class.',
    ],
    keyFormulas: ['score_c(x) = log π_c - ½ Σⱼ [log(2π σ²_{c,j}) + (xⱼ - μ_{c,j})² / σ²_{c,j}]'],
    diagram: 'sigmoid-softmax',
    diagramCaption: 'Summing log-densities avoids product underflow across high-dimensional features.',
  },
  61: {
    whereUsed:
      'Splitting criterion in ID3/C4.5 decision trees and feature discretization pipelines.',
    whyItMatters:
      'Testing raw feature observations instead of midpoints biases splits arbitrarily toward training point positions; checking midpoints produces max-margin thresholds.',
    mathIntuition: [
      'Information gain measures how much Shannon entropy H drops after partitioning S into left (x ≤ t) and right (x > t) subsets.',
      'Weighting child entropies by |S_L|/n and |S_R|/n prevents tiny pure leaves from winning unfairly.',
    ],
    keyFormulas: ['IG(t) = H(S) - (|S_L|/n) H(S_L) - (|S_R|/n) H(S_R)'],
    diagram: 'tree-split',
    diagramCaption: 'Threshold t maximizes entropy drop between parent and weighted children.',
  },
  62: {
    whereUsed:
      'Scree plots in PCA, SVD rank selection, and dimensionality reduction reporting.',
    whyItMatters:
      'Retaining enough components to explain 90–95% of total variance compresses high-dimensional features while discarding minor noise directions.',
    mathIntuition: [
      'Covariance eigenvalues measure data variance captured along each orthogonal principal eigenvector.',
      'Dividing each eigenvalue by their total sum expresses variance proportions directly as a normalized spectrum summing to 1.0.',
    ],
    keyFormulas: ['explained_ratio_i = λᵢ / Σⱼ λⱼ'],
    diagram: 'pca-eigen',
    diagramCaption: 'Eigenvalue spectrum expresses each principal axis share of total variance.',
  },
  63: {
    whereUsed:
      'Normalizing text embeddings, image retrieval vectors, face recognition descriptors, and spherical K-Means inputs.',
    whyItMatters:
      'Zero-norm rows (such as out-of-vocabulary empty documents) cause division by zero unless explicitly preserved as zero vectors.',
    mathIntuition: [
      'Dividing vector x by ||x||₂ maps x onto the unit hypersphere S^(d-1) while keeping its orientation intact.',
      'Once rows lie on the unit sphere, pairwise cosine similarities reduce to a single matrix multiply X_norm @ X_norm^T.',
    ],
    keyFormulas: ['x_norm = x / ||x||₂   (if ||x||₂ > 0 else 0)'],
    diagram: 'vector-angle',
    diagramCaption: 'Row normalization projects every nonzero vector onto the unit sphere.',
  },
  64: {
    whereUsed:
      'Exploratory feature selection, multicollinearity diagnostics before OLS regression, and asset co-movement analysis in finance.',
    whyItMatters:
      'Standard library calls emit NaN across rows and columns whenever a feature column happens to be constant, breaking downstream pipelines.',
    mathIntuition: [
      'Pearson correlation between columns j and k equals the cosine similarity between centered columns (X_j - μ_j) and (X_k - μ_k).',
      'Centering removes location shifts and dividing by L2 norms removes feature scale shifts.',
    ],
    keyFormulas: ['r_{jk} = cov(Xⱼ, Xₖ) / (σⱼ σₖ)   (0.0 if σⱼ = 0 or σₖ = 0)'],
    diagram: 'vector-angle',
    diagramCaption: 'Column correlation equals cosine similarity after subtracting column means.',
  },
  65: {
    whereUsed:
      'PageRank eigenvector calculation, top-1 PCA extraction on massive sparse matrices, and spectral graph clustering.',
    whyItMatters:
      'Full O(d³) eigendecomposition is infeasible on huge matrices; matrix-vector power iteration finds the top mode in O(iter · d²) or faster.',
    mathIntuition: [
      'Expanding any vector v_0 in A’s eigenbasis yields A^k v_0 = Σ c_i λ_i^k u_i. Since |λ_1| > |λ_2|, dividing by ||A^k v_0|| exponentially amplifies u_1 relative to all other modes.',
      'Testing fallback basis directions avoids getting trapped if an initial guess has c_1 = 0.',
    ],
    keyFormulas: ['v ← A v / ||A v||₂', 'λ = vᵀ A v'],
    diagram: 'pca-eigen',
    diagramCaption: 'Repeated multiplication aligns unit vectors toward the dominant eigenvector.',
  },
  66: {
    whereUsed:
      'Causal decoder attention, padded sequence Transformers, and reinforcement learning action masking over invalid moves.',
    whyItMatters:
      'Letting huge padded logit values leak into max(logits) shifts valid logits downward enough to underflow valid weights to zero.',
    mathIntuition: [
      'Temperature τ scales logit contrast before softmax: τ < 1 sharpens toward argmax, while τ > 1 flattens toward uniform.',
      'Masking must filter out False positions BEFORE computing the numerical stabilization max.',
    ],
    keyFormulas: ['p_i = softmax(logits[mask] / τ)_i  for mask_i = True, else 0'],
    diagram: 'attention-matrix',
    diagramCaption: 'Only unmasked logits participate in temperature scaling and max subtraction.',
  },
  67: {
    whereUsed:
      'Fundamental building block inside every Multi-Head Self-Attention and Cross-Attention Transformer layer.',
    whyItMatters:
      'Without 1/√d_k scaling, dot-product variance grows linearly with d_k, saturating softmax into tiny vanishing gradients.',
    mathIntuition: [
      'Assuming independent unit-variance query/key coordinates, their dot product has variance d_k; dividing by √d_k restores unit variance.',
      'Masking impossible key columns and zeroing completely masked query rows prevents NaN propagation across causal or padding blocks.',
    ],
    keyFormulas: ['Attention(Q, K, V) = softmax_masked((Q Kᵀ) / √d_k) V'],
    diagram: 'attention-matrix',
    diagramCaption: 'Scaled compatibility matrix weighted by masked softmax mixes value rows V.',
  },
  68: {
    whereUsed:
      'Histogram-based gradient boosting (LightGBM/HistGBDT), reliability binning, and integer embedding tokenization of continuous signals.',
    whyItMatters:
      'Boundary rounding at the exact maximum x == x_max naturally produces num_bins rather than num_bins - 1, causing off-by-one out-of-bounds array indexing.',
    mathIntuition: [
      'Scaling (x - min) / (max - min) maps data onto [0, 1]; multiplying by B partitions it into B equal intervals [0, 1), [1, 2), ..., [B-1, B].',
      'Explicitly clamping exact max into B - 1 preserves exact B bucket indices 0 .. B-1.',
    ],
    keyFormulas: ['bin(x) = clip(floor((x - min)/(max - min) · B), 0, B - 1)'],
    diagram: 'scaling-range',
    diagramCaption: 'Continuous range maps cleanly into B equal-width discrete bins.',
  },
  76: {
    whereUsed:
      'Standard train/validation/cross-validation splitting across classification problems, especially with rare fraud/medical labels.',
    whyItMatters:
      'Purely random splitting risks putting zero rare-class examples into validation, making recall or AUC impossible to measure cleanly.',
    mathIntuition: [
      'Stratification samples validation observations independently within each label stratum at the target validation_fraction.',
      'Guaranteeing at least 1 train and 1 validation member whenever a class has ≥ 2 samples preserves evaluation validity on small datasets.',
    ],
    keyFormulas: ['∀ class c: |val_c| / |class_c| ≈ validation_fraction'],
    diagram: 'leakage-split',
    diagramCaption: 'Proportional per-class sampling keeps class balance matched across splits.',
  },
  78: {
    whereUsed:
      'Exact splitting algorithm used inside CART decision trees and Random Forest classifiers.',
    whyItMatters:
      'Gini reduction evaluates faster than Shannon entropy (no logarithms required) while closely matching Information Gain splits in practice.',
    mathIntuition: [
      'For any candidate threshold t separating x ≤ t from x > t, weighted impurity reduction equals Gini(parent) - (n_L/n)Gini(left) - (n_R/n)Gini(right).',
      'Because impurity is concave, midpoints between adjacent distinct values capture every possible unique partition.',
    ],
    keyFormulas: ['ΔGini(t) = Gini(S) - (n_L/n) Gini(S_L) - (n_R/n) Gini(S_R)'],
    diagram: 'tree-split',
    diagramCaption: 'CART selects midpoint threshold maximizing weighted Gini drop.',
  },
  79: {
    whereUsed:
      'Non-parametric embedding quality benchmark (e.g., testing metric learning or PCA projections without tuning split ratios).',
    whyItMatters:
      'Forgetting to mask self-distance (d[i, i] = 0) matches every sample to itself and reports a misleading 100% accuracy.',
    mathIntuition: [
      'LOOCV fits on n - 1 points and evaluates the held-out sample—for 1-NN, that simply finds the smallest pairwise distance among j ≠ i.',
      'Breaking distance ties toward smaller row index ensures exact reproducibility.',
    ],
    keyFormulas: ['nn(i) = argmin_{j ≠ i} ||X[i] - X[j]||₂'],
    diagram: 'kmeans-voronoi',
    diagramCaption: 'Masking the self-distance diagonal reveals each point’s true nearest neighbor.',
  },
  80: {
    whereUsed:
      'Core iterative step in ISTA / FISTA / coordinate descent solvers for Lasso (L1) regression and sparse dictionary learning.',
    whyItMatters:
      'Because |w| is non-differentiable at w = 0, subgradient descent fluctuates near zero; soft-thresholding snaps small weights cleanly to exact sparsity.',
    mathIntuition: [
      'The proximal operator argmin_z ½(z - x)² + λ|z| solves analytically to sign(x) · max(|x| - λ, 0).',
      'Any magnitude inside [-λ, +λ] shrinks exactly to 0.0 while larger entries pull inward by λ.',
    ],
    keyFormulas: ['S_λ(x) = sign(x) · max(|x| - λ, 0)'],
    diagram: 'scaling-range',
    diagramCaption: 'Deadzone [-λ, +λ] induces exact zeros while shifting outer values linearly.',
  },
  82: {
    whereUsed:
      'Classic sparse retrieval, hybrid lexical + dense search (BM25/TF-IDF + embeddings), and fast text classification baselines.',
    whyItMatters:
      'Raw word counts over-emphasize long documents and ubiquitous stop words; smoothed TF-IDF balances per-doc length normalization with inverse corpus rarity.',
    mathIntuition: [
      'Normalized TF scales raw counts by document length len(d), while smoothed IDF ln((1 + N) / (1 + df(t))) + 1 avoids log(0) and preserves nonzero weights even for words occurring in every document.',
    ],
    keyFormulas: ['tf(d,t) = count(t,d)/|d|', 'idf(t) = ln((1+N)/(1+df(t))) + 1', 'tfidf = tf · idf'],
    diagram: 'attention-matrix',
    diagramCaption: 'Document-term matrix scales normalized term frequencies by smoothed rarity.',
  },
  90: {
    whereUsed:
      'MinHash / LSH near-duplicate detection, recommendation set overlap, token/shingle evaluation, and bioinformatics sequence comparison.',
    whyItMatters:
      'Unlike frequency-weighted cosine similarity, Jaccard measures pure set overlap independent of document repetition counts.',
    mathIntuition: [
      'Given sets A and B, Jaccard index |A ∩ B| / |A ∪ B| equals 0 for disjoint sets and 1 for identical sets.',
      'Defining J(∅, ∅) = 1.0 keeps empty-vs-empty identity comparisons continuous and division-safe.',
    ],
    keyFormulas: ['J(A, B) = |A ∩ B| / |A ∪ B|   (1.0 if A = B = ∅)'],
    diagram: 'vector-angle',
    diagramCaption: 'Intersection-over-union quantifies normalized set membership overlap.',
  },
}
