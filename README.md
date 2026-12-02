# Insight-1-ERP-Analytics (4B) — Bilingual ERP BI & Text-to-SQL

Built by **[Softsasi](https://www.softsasi.com)** — *Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company*.

- **Live Production App:** [Softsasi ERP](https://erp.softsasi.com)
- **Ollama:** [`ollama run Softsasi/insight-1-erp`](https://ollama.com/Softsasi/insight-1-erp)
- **Hugging Face:** [Model](https://huggingface.co/Softsasi/Insight-1-ERP-Analytics) · [GGUF](https://huggingface.co/Softsasi/Insight-1-ERP-Analytics-GGUF) · [Dataset](https://huggingface.co/datasets/Softsasi/Insight-1-ERP-Analytics-Dataset) · [Demo Space](https://huggingface.co/spaces/Softsasi/Insight-1-ERP-Analytics-Demo)
- **Kaggle:** [Model](https://www.kaggle.com/models/shakilanowersamrat/insight-1-erp-analytics) · [Dataset](https://www.kaggle.com/datasets/shakilanowersamrat/insight-1-erp-analytics-dataset-bi-and-sql) · [Notebook](https://www.kaggle.com/code/shakilanowersamrat/softsasi-enterprise-ai-suite-dataset-inference)
- **License:** Apache 2.0

---

## Why We Built `Insight-1-ERP-Analytics`

Enterprise ERP users in Bangladesh ask business intelligence questions in both **English and Bangla**—spanning accounting, inventory, HR, payroll, CRM, and POS—and need exact SQL queries plus executive summaries.

## Role in Softsasi Software

Drives natural-language **Text-to-SQL** and executive BI reporting inside **[Softsasi ERP](https://erp.softsasi.com)**.

## Why `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (4B params) Is Optimal Here

`Qwen3-4B-Instruct-2507` (`2.5 GB` `Q4_K_M`, `256K` context) is large enough to master multi-table SQL JOINs, aggregations, and bilingual financial reasoning while staying compact enough for on-premise ERP servers.

## Training & Evaluation Metrics

- **Dataset:** `840` ChatML examples (`Softsasi/Insight-1-ERP-Analytics-Dataset`, EN/BN synthetic ERP schemas)
- **Training Loss:** `2.0226` (Step 1) → `0.3620` (Step 27) → `0.0328` (Step 71) → **`0.0199` (Step 90)**
- **Validation Loss:** `0.23164` (Step 30) → **`0.04627` (Step 60)**

---

## Quickstart

### 1. Run Locally with Ollama

```bash
ollama run Softsasi/insight-1-erp
```

### 2. Python Inference (`inference.py`)

```bash
pip install -r requirements.txt
python inference.py
```

### 3. Production FastAPI Server (`server.py`) & Docker

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or with Docker:
docker build -t softsasi-insight-1-erp-analytics .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 softsasi-insight-1-erp-analytics
```

### 4. Evaluation (`evaluate.py`)

```bash
python evaluate.py
```

---

## Connect with Softsasi

**Softsasi** — Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company.

| Platform | Link |
| :--- | :--- |
| **Website** | [softsasi.com](https://www.softsasi.com) |
| **Sitemap** | [softsasi.com/sitemap](https://www.softsasi.com/sitemap) |
| **GitHub Suite** | [github.com/Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite) |
| **Hugging Face** | [huggingface.co/Softsasi](https://huggingface.co/Softsasi) ([Suite Collection](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)) |
| **Kaggle** | [kaggle.com/shakilanowersamrat](https://www.kaggle.com/shakilanowersamrat) ([Suite Collection](https://www.kaggle.com/work/collections/19710065)) |
| **Ollama** | [ollama.com/Softsasi](https://ollama.com/Softsasi) |
| **LinkedIn** | [linkedin.com/company/softsasi](https://linkedin.com/company/softsasi) |
| **YouTube** | [youtube.com/@softsasillc](https://www.youtube.com/@softsasillc) |
| **X (Twitter)** | [x.com/Softsasillc](https://x.com/Softsasillc) |
| **Facebook** | [facebook.com/softsasi](https://www.facebook.com/softsasi) |

---

## Verified Proof (`Base Model` vs. `Softsasi Fine-Tune`)

Evaluated deterministically (`temperature=0.0`, `think=False`) via **[Softsasi Evals](https://github.com/Softsasi/-Softsasi-AI-Suite/tree/main/evals)** ([`softsasi-evals`](https://github.com/Softsasi/softsasi-evals)):

| Task & Compute | Model | Cases | Valid JSON Schema % | Task Accuracy % | Speed & Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Store Search (CPU, EN/BN/Banglish)** | Stock `qwen3.5:0.8b` (Base) | `50` | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `1.2 tok/s` · `79.73 s` · `520.2 MB` RAM |
| **Store Search (CPU, EN/BN/Banglish)** | **`Softsasi/store-1-search`** | `50` | **`100.0%` (`50/50`)** | **`86.0%` (`43/50`)** | **`4.4 tok/s` (`3.7×`) · `15.54 s` (`5.1×`) · `626.8 MB` RAM** |
| **Kanban Export v1 (`2× T4`)** | Stock `Qwen3-14B` (Base) | Unseen Probe | Failed hex/enums | Failed (`1,2,3` IDs) | Non-thinking 16-bit / QLoRA |
| **Kanban Export v1 (`2× T4`)** | **`Softsasi/Kanban-1-Planner`** | Unseen Probe | **`100.0%` Pass** | **`100.0%` Pass** | **`9.0 GB` `Q4_K_M` GGUF** |

- **Technical Report (4-Page PDF):** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Full 430-Case Benchmark Runner (`SQLite` Text-to-SQL, `FEVER`, `<tool_call>`, `JSON`):** [`eval_runner.py`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/eval_runner.py)
