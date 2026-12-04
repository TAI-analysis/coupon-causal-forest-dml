# Heterogeneous Coupon Effects with Causal Forest + DML

> Moving from an **average** treatment effect to **who responds how much** — a causal-inference approach to coupon targeting for an e-commerce promotion.

During a Singles' Day style campaign, the business question is not just *whether* coupons increase purchase amount, but **which users should receive which denomination** (¥10 / 20 / 30 / 40 / 50). This project uses a **Causal Forest DML** model on A/B experiment data to estimate a personalized treatment effect for each user, then converts those estimates into tiered marketing recommendations and an interpretable policy tree.

## From ATE to CATE

A plain Double Machine Learning pipeline with a linear final stage residualizes the outcome and treatment, then regresses one on the other. That yields only the **Average Treatment Effect (ATE)** — a single number `α` in `Y = αT + β` for the whole population.

Replacing the linear final stage with a **causal forest** models the *residuals* with a random forest, which recovers the **Conditional Average Treatment Effect (CATE)** — the effect for users with specific characteristics:

```
ATE  = E[Y(1) - Y(0)]            one number for everyone
CATE = E[Y(1) - Y(0) | X = x]    a different number for every user profile
```

## Why Confounders Need to Be Removed

The `W` variables (`purchase_freq`, `avg_order_value`, `days_since_last`, `device_type`) influence **both** the chance of receiving a coupon and the purchase amount. Left in the model, they bias the effect estimate. DML handles this by cross-fitting nuisance models for `E[Y | X, W]` and `E[T | X, W]` and using the resulting residuals, so the causal forest learns from variation that is orthogonal to the confounders.

## How the Causal Forest Splits

Unlike a standard random forest, which splits to maximize prediction accuracy of the outcome, a causal forest splits to **maximize differences in treatment effects** between child nodes. For example, it will prefer a split on `income > 10k` if the coupon lift in that group is +¥30 versus +¥5 in the complementary group. Each tree grows on a random subsample of users and a random subset of features; a new user's effect is the average of the effects predicted by all trees.

## Data

`ecommerce_data.csv` with the following roles:

| Role | Variables | Notes |
|---|---|---|
| `Y` — outcome | `purchase_amount` | Continuous |
| `T` — treatment | `coupon_amount > 0` | Binarized: 1 = coupon received, 0 = control |
| `X` — effect moderators | `age`, `income`, `member_level` | Features used for heterogeneity |
| `W` — confounders | `purchase_freq`, `avg_order_value`, `days_since_last`, `device_type` | Residualized out via DML |

A 70/30 train/test split is used with `random_state = 42`.

## Model

`CausalForestDML` from the `econml` library:

- `model_y = RandomForestRegressor(n_estimators=100, max_depth=5)` — continuous outcome
- `model_t = RandomForestClassifier(n_estimators=100, max_depth=5)` — binary treatment
- `n_estimators = 100`, `min_samples_leaf = 20`, `discrete_treatment = True`

## Analysis Pipeline

1. **Individual treatment effects** — `model.effect(X_test)` gives an ITE for every test user; the distribution and its mean are visualized.
2. **Marketing recommendations** — users are split into terciles by predicted effect, each mapped to an action:

   | Effect group | Denomination | Rationale |
   |---|---|---|
   | High | ¥30–50 | Highest expected ROI |
   | Medium | ¥10–20 | Moderate expected ROI |
   | Low | Advertisement instead | Coupon budget better spent elsewhere |

3. **Heterogeneity analysis** — effects are compared across age groups (`<30`, `30–45`, `>45`) and membership levels using box plots and group means, showing which profiles drive the variation.
4. **Qini evaluation** — users are ranked by predicted effect, and a Qini curve plots cumulative incremental purchase amount against the fraction of users targeted. The Qini coefficient (area above the random-targeting baseline) quantifies how much better the model's ranking is than random.
5. **Policy tree** — `SingleTreeCateInterpreter` distills the forest into a shallow decision tree over `Age`, `Income`, and `Member Level`, giving marketers a compact, readable targeting rule.

## Project Structure

```
coupon-causal-forest-dml/
├── README.md
├── analysis.ipynb          # End-to-end notebook: DML, CATE, evaluation, policy tree
├── ecommerce_data.csv      # A/B experiment data
└── images/                 # Effect distribution, heterogeneity, Qini, policy tree plots
```

## Getting Started

```bash
git clone https://github.com/<your-username>/coupon-causal-forest-dml.git
cd coupon-causal-forest-dml
pip install numpy pandas matplotlib seaborn scikit-learn econml jupyter
jupyter notebook analysis.ipynb
```

Note: `econml` is the key non-standard dependency; the causal forest, DML estimators, and `SingleTreeCateInterpreter` all come from it.

## Tech Stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · econml (`CausalForestDML`, `SingleTreeCateInterpreter`) · Jupyter Notebook

## References

- Athey, S., & Imbens, G. (2016). *Recursive Partitioning for Heterogeneous Causal Effects*. PNAS, 113(27), 7353–7360.
- Wager, S., & Athey, S. (2018). *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*. JASA, 113(523), 1228–1242.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters*. Econometrics Journal, 21(1), C1–C68.
- Künzel, S. R., et al. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS, 116(10), 4156–4165.
