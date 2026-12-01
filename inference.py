"""Standalone inference client for Insight-1-ERP-Analytics via Ollama OpenAI-compatible API."""

import os
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Softsasi/insight-1-erp")
SYSTEM_PROMPT = 'You are Insight-1-ERP-Analytics, a bilingual (English/Bangla) ERP Business Intelligence and Text-to-SQL assistant for Softsasi ERP. Generate accurate SQL queries and concise analytical insights.'


def predict(prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    sample = 'Schema: sales(id, branch, amount_bdt, sale_date)\nQuestion: Show total BDT sales per branch for the last 30 days ordered highest first.'
    print(predict(sample))
