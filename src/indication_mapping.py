# import time
# import requests
# import pandas as pd
#
# # =========================
# # CONFIGURATION
# # =========================
# UMLS_API_KEY = "e9b1a858-bf82-40ff-8582-d442bfd79689"
#
# INPUT_CSV = "D:/Research/Stats/indications_.csv"
# OUTPUT_CSV = "D:/Research/Stats/indications_with_umls.csv"
#
# INDICATION_COL = "indication_name_eng"
#
# BASE_URL = "https://uts-ws.nlm.nih.gov"
# VERSION = "current"
#
# SLEEP_SECONDS = 0.25  # be polite to the API
#
#
# # =========================
# # UMLS SEARCH FUNCTION
# # =========================
# def umls_search(indication: str):
#     url = f"{BASE_URL}/rest/search/{VERSION}"
#     params = {
#         "apiKey": UMLS_API_KEY,
#         "string": indication,
#         "searchType": "exact",   # change to "words" if needed
#         "pageSize": 5,
#     }
#
#     response = requests.get(url, params=params, timeout=30)
#     response.raise_for_status()
#     data = response.json()
#
#     results = data.get("result", {}).get("results", [])
#     if not results:
#         return None
#
#     top = results[0]
#     if top.get("ui") in (None, "NONE", "NO RESULTS"):
#         return None
#
#     return {
#         "umls_cui": top.get("ui"),
#         "umls_name": top.get("name"),
#         "umls_uri": top.get("uri"),
#         "umls_score": top.get("score"),
#         "umls_source": top.get("rootSource"),
#     }
#
#
# # =========================
# # MAIN PIPELINE
# # =========================
# def main():
#     df = pd.read_csv(INPUT_CSV)
#
#     if INDICATION_COL not in df.columns:
#         raise ValueError(f"Column '{INDICATION_COL}' not found in input file")
#
#     output_rows = []
#
#     for i, indication in enumerate(df[INDICATION_COL].astype(str)):
#         indication = indication.strip()
#
#         row = {
#             "indication_name_eng": indication,
#             "umls_cui": None,
#             "umls_name": None,
#             "umls_uri": None,
#             "umls_score": None,
#             "umls_source": None,
#             "status": "OK",
#         }
#
#         if not indication:
#             row["status"] = "EMPTY"
#             output_rows.append(row)
#             continue
#
#         try:
#             match = umls_search(indication)
#             if match:
#                 row.update(match)
#             else:
#                 row["status"] = "NO_MATCH"
#         except Exception as e:
#             row["status"] = "ERROR"
#             row["error"] = str(e)
#
#         output_rows.append(row)
#         time.sleep(SLEEP_SECONDS)
#
#         if (i + 1) % 50 == 0:
#             print(f"Processed {i + 1} indications")
#
#     out_df = pd.DataFrame(output_rows)
#     out_df.to_csv(OUTPUT_CSV, index=False)
#
#     print(f"Saved output to: {OUTPUT_CSV}")


# =========================
# RUN
# =========================
#

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ SEPERATED



# import time
# import json
# import os
# import requests
# import pandas as pd
#
# # =========================
# # CONFIGURATION
# # =========================
# UMLS_API_KEY = "e9b1a858-bf82-40ff-8582-d442bfd79689"
#
# INPUT_CSV = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/inputs/indications.csv"
# OUTPUT_CSV = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/indications_with_umls.csv"
# CACHE_FILE = "D:/Research/pythonProject/canada-vigilance-med-norm-main/src/umls_cache.json"
#
# BASE_URL = "https://uts-ws.nlm.nih.gov"
# VERSION = "current"
#
# SLEEP_SECONDS = 0.25
#
#
# # =========================
# # CACHE UTILITIES
# # =========================
# def load_cache(path):
#     if os.path.exists(path):
#         with open(path, "r", encoding="utf-8") as f:
#             return json.load(f)
#     return {}
#
# def save_cache(cache, path):
#     tmp = path + ".tmp"
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(cache, f, indent=2)
#     os.replace(tmp, path)
#
# def normalize_indication(text: str) -> str:
#     """
#     Cache key normalization:
#     - lowercase
#     - collapse whitespace
#     - DO NOT include report_id
#     """
#     return " ".join(text.lower().strip().split())
#
#
# # =========================
# # UMLS SEARCH FUNCTION
# # =========================
# def umls_search(indication: str):
#     url = f"{BASE_URL}/rest/search/{VERSION}"
#     params = {
#         "apiKey": UMLS_API_KEY,
#         "string": indication,
#         "searchType": "exact",
#         "pageSize": 5,
#     }
#
#     response = requests.get(url, params=params, timeout=30)
#     response.raise_for_status()
#     data = response.json()
#
#     results = data.get("result", {}).get("results", [])
#     if not results:
#         return None
#
#     top = results[0]
#     if top.get("ui") in (None, "NONE", "NO RESULTS"):
#         return None
#
#     return {
#         "umls_cui": top.get("ui"),
#         "umls_name": top.get("name"),
#         "umls_uri": top.get("uri"),
#         "umls_score": top.get("score"),
#         "umls_source": top.get("rootSource"),
#     }
#
#
# # =========================
# # MAIN PIPELINE
# # =========================
# def main():
#     df = pd.read_csv(INPUT_CSV)
#
#     for col in ("indication_name_eng", "report_id"):
#         if col not in df.columns:
#             raise ValueError(f"Column '{col}' not found in input file")
#
#     cache = load_cache(CACHE_FILE)
#     print(f"Loaded cache entries: {len(cache)}")
#
#     output_rows = []
#
#     for i, row_in in df.iterrows():
#         indication = str(row_in["indication_name_eng"]).strip()
#         report_id = row_in["report_id"]
#         drug_name = str(row_in["drugname"]).strip()
#
#         row = {
#             "report_id": report_id,
#             "drugname": drug_name,
#             "indication_name_eng": indication,
#             "umls_cui": None,
#             "umls_name": None,
#             "umls_uri": None,
#             "umls_score": None,
#             "umls_source": None,
#             "status": "OK",
#         }
#
#         if not indication:
#             row["status"] = "EMPTY"
#             output_rows.append(row)
#             continue
#
#         cache_key = normalize_indication(indication)
#
#         # ---------- CACHE HIT ----------
#         if cache_key in cache:
#             cached = cache[cache_key]
#             if cached is None:
#                 row["status"] = "NO_MATCH"
#             else:
#                 row.update(cached)
#             output_rows.append(row)
#             continue
#
#         # ---------- API CALL ----------
#         try:
#             match = umls_search(indication)
#             if match:
#                 row.update(match)
#                 cache[cache_key] = match
#             else:
#                 row["status"] = "NO_MATCH"
#                 cache[cache_key] = None
#         except Exception as e:
#             row["status"] = "ERROR"
#             row["error"] = str(e)
#             cache[cache_key] = None
#
#         output_rows.append(row)
#         time.sleep(SLEEP_SECONDS)
#
#         if (i + 1) % 50 == 0:
#             save_cache(cache, CACHE_FILE)
#             print(f"Processed {i + 1} rows | cache size = {len(cache)}")
#
#     save_cache(cache, CACHE_FILE)
#
#     out_df = pd.DataFrame(output_rows)
#     out_df.to_csv(OUTPUT_CSV, index=False)
#
#     print(f"Saved output to: {OUTPUT_CSV}")
#     print(f"Final cache size (unique indications): {len(cache)}")
#
#
# # =========================
# # RUN
# # =========================
# if __name__ == "__main__":
#     main()

# import time
# import json
# import os
# import requests
# import pandas as pd
#
# # =========================
# # CONFIGURATION
# # =========================
# UMLS_API_KEY = "e9b1a858-bf82-40ff-8582-d442bfd79689"
#
# INPUT_CSV = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/inputs/indications.csv"
# OUTPUT_CSV = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/indications_with_umls_2.csv"
#
# SEARCH_CACHE_FILE = "D:/Research/pythonProject/canada-vigilance-med-norm-main/src/umls_search_cache.json"
# ATOM_CACHE_FILE   = "D:/Research/pythonProject/canada-vigilance-med-norm-main/src/umls_atom_cache.json"
#
# BASE_URL = "https://uts-ws.nlm.nih.gov"
# VERSION = "current"
#
# SLEEP_SECONDS = 0.25
#
# # =========================
# # CACHE UTILITIES
# # =========================
# def load_cache(path):
#     if os.path.exists(path):
#         with open(path, "r", encoding="utf-8") as f:
#             return json.load(f)
#     return {}
#
# def save_cache(cache, path):
#     tmp = path + ".tmp"
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(cache, f, indent=2)
#     os.replace(tmp, path)
#
# def normalize_indication(text: str) -> str:
#     return " ".join(text.lower().strip().split())
#
#
# # =========================
# # UMLS SEARCH (TEXT → CUI)
# # =========================
# def umls_search(indication: str):
#     url = f"{BASE_URL}/rest/search/{VERSION}"
#     params = {
#         "apiKey": UMLS_API_KEY,
#         "string": indication,
#         "searchType": "exact",
#         "pageSize": 5,
#     }
#
#     r = requests.get(url, params=params, timeout=30)
#     r.raise_for_status()
#     data = r.json()
#
#     results = data.get("result", {}).get("results", [])
#     if not results:
#         return None
#
#     top = results[0]
#     if top.get("ui") in (None, "NONE", "NO RESULTS"):
#         return None
#
#     return {
#         "cui": top.get("ui"),
#         "umls_name": top.get("name"),
#         "umls_uri": top.get("uri"),
#         "umls_score": top.get("score"),
#     }
#
#
# # =========================
# # UMLS ATOMS (CUI → SOURCES)
# # =========================
# def umls_atoms(cui: str):
#     url = f"{BASE_URL}/rest/content/{VERSION}/CUI/{cui}/atoms"
#     params = {"apiKey": UMLS_API_KEY, "pageSize": 50}
#
#     r = requests.get(url, params=params, timeout=30)
#     r.raise_for_status()
#     data = r.json()
#
#     atoms = data.get("result", [])
#     if not atoms:
#         return None
#
#     # choose first atom (you can later restrict to MedDRA/SNOMED)
#     a = atoms[0]
#
#     return {
#         "source": a.get("rootSource"),
#         "source_code": a.get("code"),
#         "source_cui": a.get("sourceConcept"),
#         "source_descriptor_dui": a.get("sourceDescriptor"),
#     }
#
#
# # =========================
# # MAIN PIPELINE
# # =========================
# def main():
#     df = pd.read_csv(INPUT_CSV)
#
#     for col in ("indication_name_eng", "report_id", "drugname"):
#         if col not in df.columns:
#             raise ValueError(f"Column '{col}' not found in input file")
#
#     search_cache = load_cache(SEARCH_CACHE_FILE)
#     atom_cache = load_cache(ATOM_CACHE_FILE)
#
#     print(f"Loaded search cache: {len(search_cache)}")
#     print(f"Loaded atom cache: {len(atom_cache)}")
#
#     output_rows = []
#
#     for i, row_in in df.iterrows():
#         indication = str(row_in["indication_name_eng"]).strip()
#         report_id = row_in["report_id"]
#         drug_name = str(row_in["drugname"]).strip()
#
#         row = {
#             "report_id": report_id,
#             "drugname": drug_name,
#             "indication_name_eng": indication,
#             "cui": None,
#             "source": None,
#             "source_code": None,
#             "source_cui": None,
#             "source_descriptor_dui": None,
#             "umls_name": None,
#             "umls_uri": None,
#             "umls_score": None,
#             "status": "OK",
#         }
#
#         if not indication:
#             row["status"] = "EMPTY"
#             output_rows.append(row)
#             continue
#
#         key = normalize_indication(indication)
#
#         # -------- SEARCH CACHE --------
#         if key in search_cache:
#             search_res = search_cache[key]
#         else:
#             try:
#                 search_res = umls_search(indication)
#                 search_cache[key] = search_res
#             except Exception as e:
#                 row["status"] = "ERROR"
#                 row["error"] = str(e)
#                 search_cache[key] = None
#                 output_rows.append(row)
#                 continue
#
#         if not search_res:
#             row["status"] = "NO_MATCH"
#             output_rows.append(row)
#             continue
#
#         row.update(search_res)
#
#
#         cui = search_res["cui"]
#
#         # -------- ATOM CACHE --------
#         if cui in atom_cache:
#             atom_res = atom_cache[cui]
#         else:
#             try:
#                 atom_res = umls_atoms(cui)
#                 atom_cache[cui] = atom_res
#             except Exception as e:
#                 atom_cache[cui] = None
#                 output_rows.append(row)
#                 print(row)
#                 continue
#
#         if atom_res:
#             row.update(atom_res)
#
#         output_rows.append(row)
#         time.sleep(SLEEP_SECONDS)
#
#         if (i + 1) % 50 == 0:
#             save_cache(search_cache, SEARCH_CACHE_FILE)
#             save_cache(atom_cache, ATOM_CACHE_FILE)
#             print(f"Processed {i + 1} rows")
#
#     save_cache(search_cache, SEARCH_CACHE_FILE)
#     save_cache(atom_cache, ATOM_CACHE_FILE)
#
#     pd.DataFrame(output_rows).to_csv(OUTPUT_CSV, index=False)
#
#     print(f"Saved output to: {OUTPUT_CSV}")
#
#
# if __name__ == "__main__":
#     main()


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ SEPERATED

import time
import requests
import pandas as pd

# =========================
# CONFIGURATION
# =========================
# UMLS_API_KEY = "e9b1a858-bf82-40ff-8582-d442bfd79689"
#
# # ✅ Attached file (input)
# INPUT_CSV = "D:/Research/Stats/indications_.csv"
#
# # ✅ Output file
# OUTPUT_CSV = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/indications_with_umls_3.csv"
#
# INDICATION_COL = "indication_name_eng"
#
# BASE_URL = "https://uts-ws.nlm.nih.gov"
# VERSION = "current"
# SLEEP_SECONDS = 0.25
#
#
# # =========================
# # UMLS SEARCH FUNCTION
# # =========================
# def umls_search(indication: str):
#     url = f"{BASE_URL}/rest/search/{VERSION}"
#     params = {
#         "apiKey": UMLS_API_KEY,
#         "string": indication,
#         "searchType": "exact",
#         "pageSize": 5,
#     }
#
#     r = requests.get(url, params=params, timeout=30)
#     r.raise_for_status()
#     data = r.json()
#
#     results = data.get("result", {}).get("results", [])
#     if not results:
#         return None
#
#     top = results[0]
#     if top.get("ui") in (None, "NONE", "NO RESULTS"):
#         return None
#
#     return {
#         "umls_cui": top.get("ui"),
#         "umls_name": top.get("name"),
#         "umls_uri": top.get("uri"),
#         "umls_score": top.get("score"),
#         "umls_source": top.get("rootSource"),
#     }
#
#
# # =========================
# # UMLS RELATIONS (Strategy 2)
# # =========================
# def get_parent_cui(cui: str):
#     url = f"{BASE_URL}/rest/content/{VERSION}/CUI/{cui}/relations"
#     params = {"apiKey": UMLS_API_KEY, "pageSize": 100}
#
#     r = requests.get(url, params=params, timeout=30)
#     r.raise_for_status()
#     data = r.json()
#
#     rels = data.get("result", [])
#     if not rels:
#         return None
#
#     preferred = []
#
#     for rel in rels:
#         rel_code = str(rel.get("relation") or rel.get("rel") or "")
#         rel_label = str(rel.get("relationLabel") or rel.get("relLabel") or "").lower()
#
#         parent_id = rel.get("relatedId")
#         parent_name = rel.get("relatedIdName")
#
#         if not parent_id:
#             continue
#
#         if rel_code == "RB" or "broader" in rel_label:
#             preferred.append((1, parent_id, parent_name, rel_code))
#         elif "isa" in rel_label:
#             preferred.append((2, parent_id, parent_name, rel_code))
#
#     if not preferred:
#         return None
#
#     preferred.sort(key=lambda x: x[0])
#     _, parent_id, parent_name, parent_rel = preferred[0]
#
#     return {
#         "parent_cui": parent_id,
#         "parent_name": parent_name,
#         "parent_relation": parent_rel,
#     }


# =========================
# MAIN PIPELINE
# =========================
# def main():
#     df = pd.read_csv(INPUT_CSV)
#
#     if INDICATION_COL not in df.columns:
#         raise ValueError(f"Column '{INDICATION_COL}' not found. Found: {list(df.columns)}")
#
#     output_rows = []
#
#     for i, row_in in df.iterrows():
#         indication = str(row_in[INDICATION_COL]).strip()
#
#         # ✅ preserve ALL input columns (e.g., total_reports)
#         row = row_in.to_dict()
#
#         # ✅ append new columns
#         row.update({
#             "umls_cui": None,
#             "umls_name": None,
#             "umls_uri": None,
#             "umls_score": None,
#             "umls_source": None,
#             "parent_cui": None,
#             "parent_name": None,
#             "parent_relation": None,
#             "status": "OK",
#         })
#
#         if not indication:
#             row["status"] = "EMPTY"
#             output_rows.append(row)
#             continue
#
#         try:
#             match = umls_search(indication)
#
#             if match:
#                 row.update(match)
#
#                 try:
#                     parent_info = get_parent_cui(match["umls_cui"])
#                     if parent_info:
#                         row.update(parent_info)
#                 except Exception as e:
#                     row["parent_error"] = str(e)
#
#             else:
#                 row["status"] = "NO_MATCH"
#
#         except Exception as e:
#             row["status"] = "ERROR"
#             row["error"] = str(e)
#
#         output_rows.append(row)
#         time.sleep(SLEEP_SECONDS)
#
#         if (i + 1) % 50 == 0:
#             print(f"Processed {i + 1} rows")
#
#     out_df = pd.DataFrame(output_rows)
#
#     # ✅ keep original columns first, then appended cols
#     new_cols = [c for c in out_df.columns if c not in df.columns]
#     out_df = out_df[list(df.columns) + new_cols]
#
#     out_df.to_csv(OUTPUT_CSV, index=False)
#     print(f"Saved output to: {OUTPUT_CSV}")
#
#
# if __name__ == "__main__":
#     main()

############################################################################################################

# import pandas as pd
#
# # -------------------------
# # File paths
# # -------------------------
# indications_file = "D:/Research/Stats/indications_.csv"
# umls_file = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/umls.csv"
# output_file = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/indications_with_umls_4.csv"
#
# # -------------------------
# # Load files
# # -------------------------
# df_ind = pd.read_csv(indications_file)
#
# df_umls = pd.read_csv(
#     umls_file,
#     dtype=str,
#     encoding="latin1",
#     low_memory=False,
#     on_bad_lines="skip"
# )
#
# # -------------------------
# # Exact match
# # -------------------------
# indications_set = set(
#     df_ind["indication_name_eng"]
#     .dropna()
#     .astype(str)
# )
#
# matched_umls = df_umls[
#     df_umls["str"].isin(indications_set)
# ].copy()
#
# # -------------------------
# # Add indication column (optional but useful)
# # -------------------------
# matched_umls["matched_indication"] = matched_umls["str"]
#
# # -------------------------
# # Save
# # -------------------------
# matched_umls.to_csv(output_file, index=False)
#
# print(f"✅ Exact matches found: {len(matched_umls)}")
# print(f"📄 Saved to {output_file}")

# -------------------------
# matched_umls.to_csv(output_file, index=False)

import pandas as pd

# -------------------------
# File paths
# -------------------------
indications_file = "D:/Research/Stats/indications_.csv"
umls_file = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/umls.csv"
output_file = "D:/Research/pythonProject/canada-vigilance-med-norm-main/data/outputs/indications_with_umls_6.csv"

# -------------------------
# Load files
# -------------------------
df_ind = pd.read_csv(indications_file, dtype=str)
df_umls = pd.read_csv(
    umls_file,
    dtype=str,
    encoding="latin1",
    engine="python",
    on_bad_lines="skip"
)

# -------------------------
# Clean key columns
# -------------------------
df_ind["indication_name_eng"] = df_ind["indication_name_eng"].astype(str)
df_umls["str"] = df_umls["str"].astype(str)

# -------------------------
# Exact match using set (fast)
# -------------------------
indications_set = set(df_ind["indication_name_eng"].dropna())

matched_umls = df_umls[df_umls["str"].isin(indications_set)].copy()

# -------------------------
# Add matched indication column
# -------------------------
matched_umls["matched_indication"] = matched_umls["str"]

# -------------------------
# Save
# -------------------------
matched_umls.to_csv(output_file, index=False)

print(f"✅ Exact matches found: {len(matched_umls)}")
print(f"📄 Saved to {output_file}")