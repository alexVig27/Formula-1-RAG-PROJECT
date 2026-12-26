import json
import os

folder = "fragments"
records = []
for filename in sorted(os.listdir(folder)):
    if filename.startswith("f1_"):
        with open(os.path.join(folder, filename), "r", encoding="utf-8") as file:
            lines = file.readlines()
        fragment_id = lines[0].strip()
        text = lines[1].strip()
        source = lines[2].strip()
        record = {
            "id": fragment_id,
            "text": text,
            "source": source
        }
        records.append(record)

with open("corpus.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)