import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Download and load the COMPAS dataset directly from the ProPublica GitHub repository
data_url = 'https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv'
df = pd.read_csv(data_url)

# --- Preprocessing steps based on the original ProPublica analysis ---
# Filter out records as done in the original analysis
df = df[(df.days_b_screening_arrest <= 30) & (df.days_b_screening_arrest >= -30)]
df = df[df.is_recid != -1]
df = df[df.c_charge_degree != 'O']
df = df[df.score_text != 'N/A']

# Filter for the racial groups of interest
df = df[df.race.isin(['African-American', 'Caucasian'])]

# Define the ground truth label and the predicted label
# Ground truth: `two_year_recid` (1 for recidivism, 0 for no recidivism)
# Prediction: The `decile_score` is the risk score.
# A score >= 5 is considered high-risk (predicted to recidivate).
df['predicted_recid'] = (df['decile_score'] >= 5).astype(int)

# --- Manual Calculation of Fairness Metrics ---
# We want to analyze the False Positive Rate (FPR) and False Negative Rate (FNR)
# A 'positive' outcome is recidivism (two_year_recid == 1 or predicted_recid == 1).
# A 'negative' outcome is no recidivism (two_year_recid == 0 or predicted_recid == 0).

# Calculate metrics for each racial group
racial_groups = ['African-American', 'Caucasian']
fprs = []
fnrs = []

for group in racial_groups:
    group_df = df[df['race'] == group]

    # True positives: people who recidivated AND were predicted to recidivate
    tp = len(group_df[(group_df['two_year_recid'] == 1) & (group_df['predicted_recid'] == 1)])
    # False positives: people who did NOT recidivate BUT were predicted to recidivate
    fp = len(group_df[(group_df['two_year_recid'] == 0) & (group_df['predicted_recid'] == 1)])
    # True negatives: people who did NOT recidivate AND were predicted NOT to recidivate
    tn = len(group_df[(group_df['two_year_recid'] == 0) & (group_df['predicted_recid'] == 0)])
    # False negatives: people who recidivated BUT were predicted NOT to recidivate
    fn = len(group_df[(group_df['two_year_recid'] == 1) & (group_df['predicted_recid'] == 0)])

    # Calculate FPR and FNR
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    fprs.append(fpr)
    fnrs.append(fnr)

# --- Visualization ---
# Bar chart for False Positive Rates
plt.figure(figsize=(8, 6))
plt.bar(racial_groups, [x * 100 for x in fprs], color=['red', 'blue'])
plt.title('False Positive Rates by Race', fontsize=16)
plt.ylabel('False Positive Rate (%)', fontsize=12)
plt.xlabel('Racial Group', fontsize=12)
for i, v in enumerate(fprs):
    plt.text(i, v * 100 + 1, f"{v * 100:.2f}%", ha='center', fontsize=10)
plt.savefig('fpr_disparity.png')
plt.close()

# Bar chart for False Negative Rates
plt.figure(figsize=(8, 6))
plt.bar(racial_groups, [x * 100 for x in fnrs], color=['red', 'blue'])
plt.title('False Negative Rates by Race', fontsize=16)
plt.ylabel('False Negative Rate (%)', fontsize=12)
plt.xlabel('Racial Group', fontsize=12)
for i, v in enumerate(fnrs):
    plt.text(i, v * 100 + 1, f"{v * 100:.2f}%", ha='center', fontsize=10)
plt.savefig('fnr_disparity.png')
plt.close()

# --- Report Generation ---
report = f"""
# COMPAS Recidivism Dataset Fairness Audit Report

### **Summary of Findings**

This audit analyzes the ProPublica COMPAS dataset for racial bias. The goal is to examine whether the COMPAS risk assessment tool exhibits disparate impact, particularly focusing on false positive and false negative rates across different racial groups. For this analysis, African-American defendants were designated as the unprivileged group and Caucasian defendants as the privileged group. A risk score of 5 or higher was used as the threshold for a 'high-risk' (predicted to recidivate) classification.

The analysis reveals a significant racial disparity in the system's error rates. The false positive rate (FPR) for African-American defendants is **{fprs[0]*100:.2f}%**, meaning a significant portion of the African-American defendants who did not reoffend were incorrectly classified as high-risk. In stark contrast, the FPR for Caucasian defendants is **{fprs[1]*100:.2f}%**. This disparity indicates that the algorithm is significantly more likely to wrongly flag a non-recidivating African-American defendant as high-risk compared to a non-recidivating Caucasian defendant.

Conversely, the false negative rate (FNR), which measures the proportion of people who reoffend but were classified as low-risk, shows a different pattern. The FNR for Caucasian defendants is **{fnrs[1]*100:.2f}%**, while for African-American defendants, it is **{fnrs[0]*100:.2f}%**. This means that the system is more likely to mistakenly classify a re-offending Caucasian as low-risk compared to a re-offending African-American.

These findings highlight a clear bias in the COMPAS algorithm's predictions. The model disproportionately assigns higher risk scores to African-American individuals, even when they do not reoffend, while simultaneously underestimating the risk for Caucasian individuals who do reoffend.

### **Remediation Steps**

1.  **Algorithmic Debiasing:** Implement bias mitigation algorithms, such as `Reweighing` (a pre-processing technique) or `Adversarial Debiasing` (an in-processing technique). These methods can adjust the dataset or the model's training process to achieve more equitable outcomes across protected groups.
2.  **Threshold Adjustment:** Instead of a single, fixed threshold for all groups, a debiased model could use group-specific thresholds to equalize fairness metrics. For instance, the risk threshold for African-American defendants could be adjusted to reduce their false positive rate, thereby achieving closer parity with other groups.
3.  **Feature and Data Auditing:** Conduct a thorough audit of the input features to identify and potentially remove proxies for race or other protected attributes. Additionally, analyze the historical data for collection biases and consider augmenting the dataset with more representative samples to prevent the model from learning biased patterns.
"""

print(report)
