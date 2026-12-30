import csv, re
from urllib.parse import unquote_plus

def base(s):
    s = unquote_plus(unquote_plus(s)).lower()
    s = re.sub(r"/\*.*?\*/", "", s)
    s = re.sub(r"\s+", "", s)
    return s

rows = [r for r in csv.DictReader(open("data/juiceshop_lab/raw_labeled.csv", encoding="utf-8")) if r["label"] == "1"]
forms = set()
for r in rows:
    forms.add(base(r["params"] + "|" + r["body"] + "|" + r["path"]))
print("injections :", len(rows))
print("charges de base distinctes :", len(forms))
