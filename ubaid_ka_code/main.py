# ============================
# FINAL, WORKING main.py
# (NO supplier-level join)
# ============================

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ============================
# Load datasets
# ============================
df_risk = pd.read_csv("supplier_risk.csv")
df_dis = pd.read_csv("Supplier_Disruption_LogTable_Coded.csv")

print("Risk rows:", df_risk.shape)
print("Disruption rows:", df_dis.shape)

# ============================
# STRUCTURAL RISK (per supplier)
# ============================
structural_features = [
    "Financial_Stability_Score",
    "Delivery_Performance_Score",
    "Quality_Compliance_Score",
    "Regulatory_Adherence_Score",
    "Sustainability_Score",
    "ERP_Transactions",
    "Incidents_Count",
    "MCDM_Score"
]

scaler = MinMaxScaler()

df_risk["structural_risk_norm"] = scaler.fit_transform(
    df_risk[structural_features]
).mean(axis=1)

# ============================
# DISRUPTION RISK (portfolio-level)
# ============================
disruption_features = [
    "kg_score",
    "Em_Score",
    "twitter_alert",
    "weather_risk",
    "economic_risk",
    "geo_risk",
    "tech_risk",
    "downtime_hours"
]

df_dis["disruption_risk_norm"] = scaler.fit_transform(
    df_dis[disruption_features]
).mean(axis=1)

global_disruption_risk = df_dis["disruption_risk_norm"].mean()
print("Global disruption risk:", global_disruption_risk)

# Apply same disruption risk to all suppliers
df_risk["disruption_risk_norm"] = global_disruption_risk

# ============================
# FINAL 0–100 RISK SCORE
# ============================
df_risk["final_risk_score_0_100"] = (
    0.6 * df_risk["structural_risk_norm"] +
    0.4 * df_risk["disruption_risk_norm"]
) * 100

# ============================
# RISK CATEGORY (demo-friendly)
# ============================
def classify(score):
    if score < 30:
        return "Low"
    elif score < 55:
        return "Medium"
    else:
        return "High"

df_risk["final_risk_category"] = df_risk["final_risk_score_0_100"].apply(classify)

# ============================
# SAVE OUTPUT
# ============================
final_df = df_risk[
    ["Supplier_ID", "final_risk_score_0_100", "final_risk_category"]
]

final_df.to_csv("final_supplier_risk_scores.csv", index=False)

print("\n✅ SUCCESS")
print(final_df.head())
print("Total suppliers:", len(final_df))
