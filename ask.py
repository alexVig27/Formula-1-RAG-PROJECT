import os
import json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("API_KEY")
EMB_Q_MODEL = os.getenv("EMB_Q_MODEL")
EMB_BASE_URL = os.getenv("EMB_BASE_URL")
QUERY_PREFIX = os.getenv("QUERY_PREFIX")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")

client = OpenAI(
    api_key=API_KEY,
    base_url=EMB_BASE_URL
)

llm_client = OpenAI(
    api_key=API_KEY,
    base_url=LLM_BASE_URL
)

with open("index.json", "r", encoding="utf-8") as file:
    records = json.load(file)

question = input("Задайте вопрос о Формуле-1: ")

response = client.embeddings.create(
    model=EMB_Q_MODEL,
    input=QUERY_PREFIX + question,
    encoding_format="float"

)
question_embedding = response.data[0].embedding

def cosine_similarity(a, b):
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))

results = []
for record in records:
    score = cosine_similarity(
        question_embedding,
        record["embedding"]
    )
    results.append((score, record))

results.sort(key=lambda x: x[0], reverse=True)

top_res = results[:3]

for score, record in top_res:
    print("ID:", record["id"])
    print("Оценка:", round(score, 3))
    print("Источник:", record["source"])
    print("Текст:", record["text"])

labelled_text = []
for score, record in top_res:
    labelled_text.append(f'[{record["id"]}] {record["text"]}')

context = "\n\n".join(labelled_text)

instruction = """
Ты помощник, отвечающий на вопросы о Формуле-1.
Отвечай на русском языке.
Если предоставлены фрагменты, используй информацию только из них.
Обосновывай ответ ссылками на ID фрагментов в квадратных скобках.
Если информации недостаточно, прямо скажи об этом.
Не придумывай факты.
"""

rag_promt = f'''
Вопрос: {question}
Найденные фрагменты:
{context}

Ответь на вопрос, используя эти фрагменты.
'''



print("\n========== ЗАПРОС С RAG ==========")
print(rag_promt)
rag_response = llm_client.responses.create(
    model=LLM_MODEL,
    instructions=instruction,
    input=rag_promt
)

rag_answer = rag_response.output_text

no_rag_response = llm_client.responses.create(
    model=LLM_MODEL,
    instructions=instruction,
    input=question
)
no_rag_answer = no_rag_response.output_text
print()
print("========== ОТВЕТ С RAG ==========")
print(rag_answer)
print()
print("========== ОТВЕТ БЕЗ RAG ==========")
print(no_rag_answer)