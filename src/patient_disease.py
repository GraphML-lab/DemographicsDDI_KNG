import pandas as pd

# Load files
df_ind = pd.read_csv("/Users/mahsaakhavanfard/PyCharmMiscProject/indications.csv", dtype=str)
df_umls = pd.read_csv("/Users/mahsaakhavanfard/PyCharmMiscProject/indications_with_umls_6.csv", dtype=str)

# Clean join column (very important to avoid mismatch)
df_ind["indication_name_eng"] = df_ind["indication_name_eng"].str.strip().str.lower()
df_umls["indication_name_eng"] = df_umls["indication_name_eng"].str.strip().str.lower()

# Perform LEFT JOIN (keeps all reports)
df_joined = df_ind.merge(
    df_umls[["indication_name_eng", "cui"]],
    on="indication_name_eng",
    how="left"
)

# Keep only required columns
df_final = df_joined[["report_id", "indication_name_eng", "cui"]].drop_duplicates()

# Save result
df_final.to_csv("/Users/mahsaakhavanfard/PyCharmMiscProject/reports_indications_mapped.csv", index=False)

print("Join completed.")
print("Total rows:", len(df_final))
print("Matched CUIs:", df_final["cui"].notna().sum())
