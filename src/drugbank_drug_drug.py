import pandas as pd
from lxml import etree

xml_path = "/Users/mahsaakhavanfard/PyCharmMiscProject/full database.xml"

df_report_drugs = pd.read_csv("/Users/mahsaakhavanfard/PyCharmMiscProject/report_drugs.csv", low_memory=False)

valid_ids = set(
    df_report_drugs["drugbank_id"]
    .dropna()
    .astype(str)
    .str.strip()
)

rows = []

# Detect namespace automatically
context = etree.iterparse(xml_path, events=("start", "end"))

_, root = next(context)  # get root
ns = root.tag.split("}")[0].strip("{")  # extract namespace
NS = {"db": ns}

# Re-parse with correct tag
context = etree.iterparse(xml_path, events=("end",), tag=f"{{{ns}}}drug")

for _, drug in context:
    dbid_elem = drug.find("db:drugbank-id", namespaces=NS)
    if dbid_elem is None:
        drug.clear()
        continue

    drug_id = dbid_elem.text

    interactions = drug.findall(".//db:drug-interaction", namespaces=NS)

    for interaction in interactions:
        target = interaction.find("db:drugbank-id", namespaces=NS)
        if target is not None:
            rows.append((drug_id, target.text))

    drug.clear()

df_interactions = pd.DataFrame(rows, columns=["drug1", "drug2"])

df_interactions_filtered = df_interactions[
    df_interactions["drug1"].isin(valid_ids) &
    df_interactions["drug2"].isin(valid_ids)
].copy()

df_interactions_filtered.to_csv("/Users/mahsaakhavanfard/PyCharmMiscProject/drug_drug.csv", index=False)