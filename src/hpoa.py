import os
import pandas as pd

# -------------------------
# Paths
# -------------------------
base = r"/Users/mahsaakhavanfard/PyCharmMiscProject"
input_raw = f"{base}/phenotype.hpoa"
input_clean = f"{base}/phenotype_formatted2.hpoa"
out_neg = f"{base}/disease_phenotype_neg1.csv"
out_pos = f"{base}/disease_phenotype_pos2.csv"

# -------------------------
# 1. Load & clean HPOA file (remove all comment lines starting with "#")
# -------------------------
with open(input_raw, "r", encoding="utf-8") as f:
    lines = [line for line in f if not line.startswith("#")]

# Save cleaned version
with open(input_clean, "w", encoding="utf-8") as f:
    f.writelines(lines)

# -------------------------
# 2. Read cleaned table (IMPORTANT: release file handle)
# -------------------------
df = pd.read_csv(input_clean, sep="\t", low_memory=False).copy()

# -------------------------
# 3. Extract ontology fields
# -------------------------
df[["disease_ontology", "disease_ontology_id"]] = df["database_id"].str.split(
    pat=":", n=1, expand=True
)

df["hp_id"] = (
    df["hpo_id"].astype(str)
)

# -------------------------
# 4. Save outputs
# -------------------------
df.query('qualifier == "NOT"')[["hp_id", "disease_ontology", "disease_ontology_id"]] \
  .drop_duplicates() \
  .to_csv(out_neg, index=False)

df.query('qualifier != "NOT"')[["hp_id", "disease_ontology", "disease_ontology_id"]] \
  .drop_duplicates() \
  .to_csv(out_pos, index=False)

# -------------------------
# 5. Delete temporary cleaned file
# -------------------------
if os.path.exists(input_clean):
    os.remove(input_clean)
