import pandas as pd
import numpy as np

# Paths
PATH_ALL = "/Users/mahsaakhavanfard/PyCharmMiscProject/all.csv"
PATH_NCBI2UP = "/Users/mahsaakhavanfard/PyCharmMiscProject/NCBI2Uniprot.csv"
PATH_DB_VOCAB = "/Users/mahsaakhavanfard/PyCharmMiscProject/drugbank_vocabulary.csv"
OUT_CSV = "/Users/mahsaakhavanfard/PyCharmMiscProject/drugbank_drug_protein.csv"


df_target = pd.read_csv(PATH_ALL, low_memory=False)
df_target = df_target.query('Species == "Humans"').copy()

gene_vocab = pd.read_csv(PATH_NCBI2UP, delimiter="\t", dtype=str)
db_vocab = pd.read_csv(PATH_DB_VOCAB, dtype=str)

# 2) Build mapping dicts

# UniProt -> NCBI Gene ID
up2ncbi = (
    gene_vocab[["UniProt ID(supplied by UniProt)", "NCBI Gene ID(supplied by NCBI)"]]
    .dropna()
    .drop_duplicates()
    .set_index("UniProt ID(supplied by UniProt)")["NCBI Gene ID(supplied by NCBI)"]
    .to_dict()
)

# NCBI -> UniProt
ncbi2up = (
    gene_vocab[["NCBI Gene ID(supplied by NCBI)", "UniProt ID(supplied by UniProt)"]]
    .dropna()
    .drop_duplicates()
    .set_index("NCBI Gene ID(supplied by NCBI)")["UniProt ID(supplied by UniProt)"]
    .to_dict()
)

# DrugBank ID -> Common name
dbid2name = (
    db_vocab[["DrugBank ID", "Common name"]]
    .dropna()
    .drop_duplicates()
    .set_index("DrugBank ID")["Common name"]
    .to_dict()
)


# 3) Add NCBI Gene ID to df_target (vectorized, strict string dtype)

df_target["UniProt ID"] = df_target["UniProt ID"].astype(str)

df_target["NCBIGeneID"] = df_target["UniProt ID"].map(up2ncbi).astype("string")


# 4) Build edges: one row per (drug, protein)

df_target["Drug IDs"] = df_target["Drug IDs"].fillna("").astype(str)

# Split "Drug IDs" (e.g. "DB00001; DB00002") into long format
df_edges = (
    df_target.assign(DrugBank=df_target["Drug IDs"].str.split("; "))
             .explode("DrugBank")
             .dropna(subset=["DrugBank"])
)

# Clean possible blanks from split
df_edges["DrugBank"] = df_edges["DrugBank"].astype(str).str.strip()
df_edges = df_edges[df_edges["DrugBank"] != ""]

# Add drug common name from vocabulary
df_edges["DrugBankName"] = df_edges["DrugBank"].map(dbid2name).astype("string")

# Drop edges missing gene id or drug id
df_edges = df_edges.dropna(subset=["NCBIGeneID", "DrugBank"])


df_prot_drug_raw = pd.DataFrame({
    "DrugBank": df_edges["DrugBank"].astype(str),
    "NCBIGeneID": df_edges["NCBIGeneID"].astype(str),
    "UniProtName": df_edges["Name"].astype(str) if "Name" in df_edges.columns else pd.Series("", index=df_edges.index),
    "UniProtID": df_edges["UniProt ID"].astype(str),
    "DrugBankName": df_edges["DrugBankName"].astype(str),
}).drop_duplicates()

df_prot_drug_raw.to_csv(OUT_CSV, index=False)

print("Saved:", OUT_CSV)
print(df_prot_drug_raw.head(3))