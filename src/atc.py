import xml.etree.ElementTree as ET
import pandas as pd

DRUGBANK_XML = r"full database.xml"
OUT_CSV = r"drugbank_atc.csv"

def get_namespace(tag: str) -> str | None:
    if tag.startswith("{") and "}" in tag:
        return tag.split("}")[0].strip("{")
    return None

def parse_drugbank_atc_with_levels(drugbank_xml: str) -> pd.DataFrame:
    rows = []
    ns = None

    for event, elem in ET.iterparse(drugbank_xml, events=("end",)):
        if ns is None:
            ns = get_namespace(elem.tag)

        drug_tag = f"{{{ns}}}drug" if ns else "drug"
        if elem.tag != drug_tag:
            continue

        # --- primary DrugBank ID ---
        dbid = None
        id_tag = f"{{{ns}}}drugbank-id" if ns else "drugbank-id"
        for id_el in elem.findall(f".//{id_tag}"):
            if id_el.get("primary") == "true":
                dbid = (id_el.text or "").strip()
                break

        if not dbid:
            elem.clear()
            continue

        # --- ATC codes + levels ---
        atc_tag = f"{{{ns}}}atc-code" if ns else "atc-code"
        level_tag = f"{{{ns}}}level" if ns else "level"

        for atc_el in elem.findall(f".//{atc_tag}"):
            atc_code = (atc_el.get("code") or "").strip()
            if not atc_code:
                continue

            level_codes = []
            level_names = []
            for lv in atc_el.findall(f".//{level_tag}"):
                level_codes.append((lv.get("code") or "").strip())
                level_names.append((lv.text or "").strip())

            # put each level into its own column (up to 4 levels)
            row = {
                "drugbank_id": dbid,
                "atc_code": atc_code,
                "level1_code": level_codes[0] if len(level_codes) > 0 else None,
                "level1_name": level_names[0] if len(level_names) > 0 else None,
                "level2_code": level_codes[1] if len(level_codes) > 1 else None,
                "level2_name": level_names[1] if len(level_names) > 1 else None,
                "level3_code": level_codes[2] if len(level_codes) > 2 else None,
                "level3_name": level_names[2] if len(level_names) > 2 else None,
                "level4_code": level_codes[3] if len(level_codes) > 3 else None,
                "level4_name": level_names[3] if len(level_names) > 3 else None,
            }
            rows.append(row)

        # free memory
        elem.clear()

    return pd.DataFrame(rows).drop_duplicates()

df = parse_drugbank_atc_with_levels(DRUGBANK_XML)
df.to_csv(OUT_CSV, index=False)
print(f"✅ Saved {len(df)} rows to {OUT_CSV}")