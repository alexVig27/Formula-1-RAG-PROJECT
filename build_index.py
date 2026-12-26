import os
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("API_KEY")
EMB_DOC_MODEL = os.getenv("EMB_DOC_MODEL")
EMB_BASE_URL = os.getenv("EMB_BASE_URL")

client = OpenAI(
    api_key=API_KEY,
    base_url=EMB_BASE_URL
)

with open("corpus.json", "r", encoding="utf-8") as file:
    records = json.load(file)

print("Количество фрагментов:", len(records))

for record in records:
    response = client.embeddings.create(
        model=EMB_DOC_MODEL,
        input=record["text"],
        encoding_format="float"
    )
    record["embedding"] = response.data[0].embedding

with open("index.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

dimensions = {len(record["embedding"]) for record in records}
print("Размерности векторов:", dimensions)
print("Количество записей в индексе:", len(records))
print("Все векторы непустые:", all(record["embedding"] for record in records))