# What Drives the Price of a Car?

A regression analysis of **426,880 used-car listings** to identify which vehicle attributes drive market price — and what that means for a used-car dealership trying to fine-tune its inventory.

📓 **[View the full analysis notebook → `prompt_II.ipynb`](prompt_II.ipynb)**

📊 **Dataset:** [Used Cars on Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)
🛠 **Framework:** CRISP-DM (Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment)

---

## Business question

A used-car dealership wants to know **what drives the price of a used car** so they can make smarter inventory decisions — which cars to acquire, which to avoid, and how to price them.

Translated into a data-science problem: build an interpretable **regression model** with `price` as the target, then translate the strongest coefficients into plain-English drivers a dealer can act on.

---

## Approach

| Step | What we did |
|------|-------------|
| **Data understanding** | 426,880 rows × 18 columns. Identified heavy missingness in `size` (72%), `cylinders` (42%), `condition` (41%); contaminated price column (mean $75K vs median $14K, max $3.7B). |
| **Cleaning** | Dropped identifiers (`id`, `VIN`, `model`, `region`, `size`). Filtered prices to $1K–$100K, years to 1990–2022, odometer ≤ 400K mi. Filled categorical missingness with `'unknown'`. Engineered `age = 2022 − year`. **352,812 clean rows remained.** |
| **Target** | `log(price)` — stabilizes variance, makes coefficients interpretable as percentage effects. |
| **Models** | Linear Regression, Ridge (grid-searched α), Lasso (grid-searched α), Random Forest. All wrapped in `sklearn` Pipelines so cross-validation never leaks. |
| **Evaluation** | Primary: **RMSE in dollars** (penalizes large mispricings). Secondary: MAE and R² on log-price. 5-fold CV throughout. |

---

## Results

| Model | Test MAE | Test RMSE | R² (log) |
|---|---:|---:|---:|
| **Random Forest** | **$2,906** | **$5,113** | **0.853** |
| Lasso (tuned) | $4,931 | $7,619 | 0.743 |
| Linear Regression | $4,942 | $7,737 | 0.750 |
| Ridge (tuned) | $4,942 | $7,737 | 0.750 |

**Random Forest predicts best** — non-linear interactions (age × mileage, condition × title, brand × body type) are real and matter. **Ridge interprets best** — its coefficients translate cleanly to percentage effects per feature, which is what the dealer needs to understand *why* prices are where they are.

---

## What drives price (the answer for the dealer)

### 🟢 Features that increase price

- **Diesel work trucks** (F-250, Ram 2500): +95% premium
- **Trucks, pickups, SUVs, off-road vehicles**: +30% to +66%
- **4WD drivetrain**: +36% over FWD
- **Convertibles**: +47%
- **`new` / `like new` condition**: +20% to +30%
- **Premium brands** (Lexus, etc.): +20% to +35%

### 🔴 Features that decrease price

- **Title problems** (`missing`, `parts only`, `salvage`): **−30% to −45%** — the single biggest avoidable discount
- **`salvage` or `fair` condition**: −41% to −43%
- **`rebuilt` title**: −22% (permanent discount even after fix)
- **Each ~7 years of age**: −34%
- **Each ~62K additional miles**: −22%

### 🟡 Features that barely matter

- **Paint color** — standard colors are essentially identical in pricing
- **Brand prestige beyond the mid-tier** — condition and title quality dominate

---

## Recommendations

**Buy:** clean-title, `good`-or-better condition vehicles under 7 years old and under 100K miles. Trucks/pickups/SUVs over equivalent sedans. Mid-tier reliable brands (Toyota, Honda, Subaru) when luxury is out of reach.

**Avoid:** anything with a non-clean title (the discount is permanent), sub-`good` condition cars, high-mileage older sedans from bottom-tier brands.

**Don't bother optimizing:** paint color, brand name beyond mid-tier.

---

## Repository layout