# E-Commerce Landing Page A/B Test Analysis

An end-to-end A/B testing project evaluating whether a redesigned e-commerce landing page (`new_page`) improves user conversion rates compared to the existing page (`old_page`).

> **Final Decision: Do Not Ship (`new_page`)**  
> The redesigned page converted slightly lower than the legacy page (**11.88%** vs. **12.04%**, $p = 0.19$), with no statistically significant gain globally or across any country segment.

---

## 1. Theory & Statistical Concepts Used

This project applies industry-standard experimentation practices rather than relying on a single naive p-value:

* **Sample Ratio Mismatch (SRM):** A Chi-Square Goodness-of-Fit test checking that traffic splits match the expected 50/50 design. If SRM fails ($p < 0.001$), hidden randomization or logging bugs invalidate the test.
* **Statistical Power & Minimum Detectable Effect (MDE):** Verifies that the sample size (~145k users per group) is large enough to reliably detect a meaningful conversion change ($\alpha = 0.05$, Power $= 80\%$).
* **Frequentist Two-Proportion Z-Test:** Tests the null hypothesis ($H_0: p_{\text{new}} = p_{\text{old}}$) and estimates the 95% confidence interval for conversion lift.
* **Bayesian Beta-Binomial Modeling:** Uses $\text{Beta}(1,1)$ priors to calculate the direct probability that `new_page` beats `old_page` and estimates **Expected Loss** (the average conversion drop incurred if we ship an inferior variant).
* **Multiple-Testing Correction (FDR) & Interaction Regression:** Prevents false positives when slicing results across countries (`US`, `UK`, `CA`) using Benjamini-Hochberg adjustment and Logistic Regression (`is_treatment * country`) to check for Simpson's Paradox.

---

## 2. Exploratory Data Analysis (EDA)

Before running hypothesis tests, exploratory profiling was conducted across `ab_data.csv` (294,478 event logs) and `countries.csv` (290,584 user locations):

### Dataset Structure & Hygiene Findings
* **Experiment Window:** 22 full days of continuous user sessions from **January 2, 2017 to January 24, 2017** (~13,200 daily unique users on average).
* **Telemetry Mismatch Discovery (~1.32% of raw logs):** Cross-tabulating `group` against `landing_page` uncovered **3,893 cross-contaminated events** where `treatment` users were served `old_page` (1,965 rows) or `control` users were served `new_page` (1,928 rows).
* **Duplicate User Exposures:** Exactly **1 `user_id`** appeared twice in the cleaned logs; retaining only the first timestamp preserved Intent-to-Treat independence.
* **Zero Missing Values:** After joining `ab_data.csv` and `countries.csv` on `user_id`, all **290,584 clean records** had complete timestamps, group assignments, binary outcomes (`converted` $\in \{0, 1\}$), and country codes.

### Traffic & Geographic Distribution
* **Balanced Variant Exposure:** Control (`145,274` users, `49.99%`) and Treatment (`145,310` users, `50.01%`) maintained a steady daily ~50/50 split without weekend/weekday traffic distortions.
* **Market Concentration:** Traffic is heavily concentrated in North America and the UK:
  * **United States (`US`):** `203,619` users (**70.07%**)
  * **United Kingdom (`UK`):** `72,466` users (**24.94%**)
  * **Canada (`CA`):** `14,499` users (**4.99%**)
* **Baseline Conversion Consistency:** Across all three countries, baseline conversion rates on `old_page` clustered tightly around **~11.9%–12.1%**, indicating homogeneous baseline user behavior prior to treatment effects.

---

## 3. Analytical Process

```text
Raw Logs (294,478) ──▶ EDA & Cleaning (290,584) ──▶ SRM & Power Audit ──▶ Frequentist & Bayesian Tests ──▶ Country Slices & Temporal Check
```
## 4. Key Results

### Overall Performance Summary

| Metric | Control (`old_page`) | Treatment (`new_page`) | Difference / Result |
| :--- | :---: | :---: | :---: |
| **Clean Unique Users** | 145,274 | 145,310 | 50.01% Treatment Share (SRM $p = 0.9468$) |
| **Conversion Rate** | **12.039%** | **11.881%** | **-0.158 pp** (95% CI: `[-0.394, +0.078]`) |
| **Two-Sided Z-Test** | — | — | $Z = -1.3109$, **$p = 0.1899$** (Not Significant) |
| **Bayesian Win Probability** | 90.63% | **9.37%** | Expected Loss if Shipped: **0.1638 pp** |

### Geographic Segmentation (`US`, `UK`, `CA`)

| Country | Users | Control CR | Treatment CR | Absolute Lift | Raw p-value | FDR Adjusted p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **US** | 203,619 | 12.063% | 11.847% | -0.216 pp | 0.1323 | 0.2920 |
| **UK** | 72,466 | 12.002% | 12.117% | +0.115 pp | 0.6349 | 0.6349 |
| **CA** | 14,499 | 11.878% | 11.190% | -0.688 pp | 0.1947 | 0.2920 |

### Visual Findings

![Cumulative Conversion and SRM](reports/figures/01_cumulative_conversion_and_srm.png)
![Bayesian Posterior Lift](reports/figures/02_bayesian_posterior_lift.png)
![Country Lift Forest Plot](reports/figures/03_country_lift_forest_plot.png)

### Takeaways & Next Steps
* **Keep `old_page`:** With less than a 10% Bayesian probability of beating the baseline and no regional segment showing significant lift, rolling out `new_page` carries downside risk with no proven upside.
* **Fix Tracking Glitch:** Engineering should investigate the frontend routing bug that caused 3,893 `group` vs. `landing_page` mismatches before running future experiments.

## 5. Repository Structure & How to Use Scripts

### Folder & File Overview

```text
ab_testing/
├── data/
│   └── raw/                           # Stores downloaded raw CSV files (ab_data.csv, countries.csv)
├── notebooks/
│   └── experiment_analysis.ipynb      # Step-by-step interactive walkthrough with tables, charts & business insights
├── reports/
│   └── figures/                       # Output directory where visualization PNGs are saved automatically
├── src/
│   ├── download_data.py               # Fetches ab_data.csv and countries.csv directly into data/raw/
│   ├── ab_pipeline.py                 # Core statistical engine (cleaning, SRM, power, Z-test, Bayesian, Logit)
│   └── visualizations.py              # Generates and exports high-resolution PNG charts to reports/figures/
├── requirements.txt                   # Python package dependencies
└── README.md                          # Project overview, methodology, and executive decision summary
```


### How to Run the Project (Step-by-Step)

Open your terminal, navigate into the `ab_testing/` root directory, and run the scripts in the following order:

#### Step 1: Set Up Environment & Install Dependencies
```bash
# (Optional) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1

# Install required libraries
pip install -r requirements.txt
```

#### Step 2: Download Raw Datasets (`src/download_data.py`)
Downloads `ab_data.csv` (294,478 rows) and `countries.csv` (290,584 rows) into `ab_testing/data/raw/`:
```bash
python src/download_data.py
```
* **Expected Output:** Confirmation messages showing both CSV files saved inside `data/raw/` along with their row and column counts.

#### Step 3: Run the Statistical Pipeline (`src/ab_pipeline.py`)
Executes the end-to-end telemetry audit, SRM check, power calculation, Frequentist Z-test, Bayesian expected loss simulation, country segmentation, and logistic regression summary in your terminal:
```bash
python src/ab_pipeline.py
```
* **Expected Output:** Printed console report displaying cleaned user counts (`290,584`), SRM pass status (`p = 0.9468`), conversion lift (`-0.158 pp`), Bayesian win probability (`9.37%`), and country-level results.

#### Step 4: Generate Charts (`src/visualizations.py`)
Creates and saves the three portfolio charts inside `ab_testing/reports/figures/`:
```bash
python src/visualizations.py
```
* **Expected Output:** Three PNG files saved to `reports/figures/`:
  1. `01_cumulative_conversion_and_srm.png`
  2. `02_bayesian_posterior_lift.png`
  3. `03_country_lift_forest_plot.png`

#### Step 5: Explore the Interactive Notebook (`notebooks/experiment_analysis.ipynb`)
To inspect every step interactively with inline tables, charts, and non-technical explanations:
```bash
jupyter notebook notebooks/experiment_analysis.ipynb
```
*(Or open `notebooks/experiment_analysis.ipynb` directly in VS Code and click **Run All**.)*