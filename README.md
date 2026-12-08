# AZ4C Campus Challenge Level 4 · HR Policy Assistant

Tarangini Softworks is a fictional company with a 25-chapter handbook. Employees need quick answers about leave, hybrid work, reimbursements and other policies, with the original section available for reference.

The assistant uses retrieval-augmented generation (RAG). It reads the generated Markdown handbook, splits it at numbered headings and indexes current sections with BM25 and MiniLM embeddings. Reciprocal Rank Fusion combines both rankings. The top three current sections go to an OpenAI-compatible model as numbered lines. A request for a historical rule uses matching superseded sections. Comparisons require references from both periods. The assistant checks citations and quantities, and calculates grade-based hotel caps from the cited table and location rule. If it cannot establish an answer from the evidence, it asks the employee to contact HR.

## Project files

| Path | Purpose |
| --- | --- |
| `assistant/qa.py` | Public `answer(question)` function, prompt and response validation |
| `assistant/policy_math.py` | Grade-based hotel caps from handbook tables and location adjustments |
| `assistant/chunking.py` | Numbered sections and policy status |
| `assistant/retrieval.py`, `assistant/vector_retrieval.py`, `assistant/hybrid_retrieval.py` | BM25, Sentence Transformers and rank fusion |
| `assistant/llm.py` | Standard-library HTTP client for chat completions |
| `data/generate.py` | Generates an invitation-specific handbook and sample questions |
| `tests/` | Pytest sample suite and separate retrieval and answer evaluations |
| `RESEARCH.md` | Design comparisons and measured results |

## Setup on Windows

Run from the project root in PowerShell with Python 3.11. Use the email from your challenge invitation when generating a fresh handbook. If your generated files already exist for that invitation, skip the generation command.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python data/generate.py --me your.email@example.com
```

Install and open Ollama using its Windows installer, then pull the runtime model. [Ollama for Windows](https://ollama.com/download/windows)

```powershell
ollama pull llama3.2
ollama list
```

The first retrieval run downloads the MiniLM embedding model. Once it is cached, you can set `$env:HF_HUB_OFFLINE = '1'` to use the cached model offline.

| Variable | Default / use |
| --- | --- |
| `LLM_BASE_URL` | `http://localhost:11434/v1`. Set this to use another OpenAI-compatible endpoint. |
| `LLM_MODEL` | `llama3.2`. Set this to the model or deployment name for your endpoint. |
| `LLM_API_KEY` | Optional for local Ollama. Set through the environment when required by your endpoint. |
| `HANDBOOK_PATH` | `data/handbook.md`. Set to an alternate handbook when needed. |

## Run the assistant

```powershell
python -c "from assistant import answer; print(answer('What is the sum insured for my parents?')); print(answer('Is there a free bus from the railway station to the office?'))"
```

For the handbook used in this project, the first response should give ₹3,00,000 per year and cite `11.2 Cover for parents`. Values can differ between generated handbooks. The second response should be exactly:

```python
{"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

For the narrated demo, run these four questions in one Python process so the embedding index is reused:

```powershell
@'
from assistant import answer

questions = [
    "How many casual leaves do I get in a year?",
    "What is the sum insured for my parents?",
    "How much memory do software engineers get in their laptop?",
    "Is there a free bus from the railway station to the office?",
]
for question in questions:
    print(question)
    print(answer(question))
'@ | python -X utf8 -
```

The function returns exactly two keys, `answer` and `section`, and the answer is shorter than 800 characters.

## Run the checks

```powershell
python -m pytest -v tests/test_sample.py -k "parents or railway"
python -m pytest -v tests/test_sample.py
python tests/evaluate_retrieval.py
python tests/evaluate_answers.py
python -m pytest -q
git diff --check
```

Run the research evaluations with the handbook used to label `tests/evaluation_questions.json`. The retrieval benchmark uses section IDs. The answer evaluation also checks handbook-specific facts and exact abstention. Pytest uses the sample questions generated alongside the current default handbook.

## Limitations

Retrieval can miss the right section or surface similar policies. A small local model can misread an exception or omit part of a multi-part question. Reference, wording and quantity checks catch some unsupported answers. The model still interprets natural-language conditions and the question's intent. Historical requests depend on matching a labelled appendix section. Employees can check the cited section for the full policy. The first call loads the local embedding model and builds the index. Responses can take longer on CPU, and an unavailable model produces the fallback with a warning in the log.

## AI usage

ChatGPT supported conceptual explanations, implementation guidance, debugging and documentation during development. The developer reviewed the implementation and ran local tests during development. The application uses Ollama with Llama 3.2 as its default runtime model for HR responses.

## Submission

Publish the code, tests, README and research note in a public GitHub repository. Keep the generated invitation-specific files and API keys out of the repository. Record a narrated screen demo of at most five minutes showing supported questions, an unsupported question and one design decision. Upload it unlisted and submit both links through the invitation.
