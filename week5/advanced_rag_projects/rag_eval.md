# RAG Evaluation — Complete Reference Notes

---

## 1. Mental Model: Where RAG Fails

```
[User Query] → [Retriever] → [Chunks] → [Generator] → [Answer]
                    ↑              ↑            ↑
              Did we fetch    Is context    Is answer
              right chunks?   clean/full?   faithful?
```

**Rule**: Eval each leg independently. A high answer score can hide a broken retriever.

---

## 2. The Test Schema (Ground Truth Layer)

```python
class TestQuestion(BaseModel):
    question: str          # what to ask the RAG
    keywords: list[str]    # what MUST appear in retrieved chunks
    reference_answer: str  # ground truth — needed for answer eval
    category: str          # direct_fact | spanning | temporal | ...
```

**Store in `.jsonl`** — one JSON object per line, version-controllable.

**Category field** lets you slice by failure type:
```python
from collections import Counter
Counter([t.category for t in tests])
# → {'direct_fact': 20, 'temporal': 8} → tells you WHERE you're weak
```

**Keywords vs Semantic Similarity**:
- Keywords = fast, free, deterministic (no API call)
- Semantic sim = catches synonyms ("President" ≈ "head of state") but needs embeddings
- Use keywords first; add semantic fallback if keyword coverage seems unfair

---

## 3. Retrieval Metrics

### 3.1 MRR — Mean Reciprocal Rank

**Answers**: "How early does the right chunk appear?"

```python
def calculate_mrr(keyword, retrieved_docs):
    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword.lower() in doc.page_content.lower():
            return 1.0 / rank
    return 0.0
```

**Score table**:
```
Rank 1 → 1.0   ✅ perfect
Rank 2 → 0.5   ⚠️ okay
Rank 5 → 0.2   ❌ bad
Not found → 0.0  💀 retrieval failure
```

**Per question**: average MRR across all keywords.

**Use when**: single answer per question, you care about first hit.

---

### 3.2 nDCG — Normalized Discounted Cumulative Gain

**Answers**: "How good is the overall chunk ranking?"

```python
def calculate_dcg(relevances, k):
    dcg = 0.0
    for i in range(min(k, len(relevances))):
        dcg += relevances[i] / math.log2(i + 2)   # position penalty
    return dcg

def calculate_ndcg(keyword, retrieved_docs, k=10):
    relevances = [1 if keyword.lower() in doc.page_content.lower() else 0
                  for doc in retrieved_docs[:k]]
    dcg = calculate_dcg(relevances, k)
    idcg = calculate_dcg(sorted(relevances, reverse=True), k)   # best possible
    return dcg / idcg if idcg > 0 else 0.0
```

**Position discount** — `log2(i + 2)`:
```
Rank 1 → full credit (÷ 1.0)
Rank 2 → 63% credit  (÷ 1.58)
Rank 5 → 39% credit  (÷ 2.58)
Rank 8 → 32% credit  (÷ 3.17)
```

**Use when**: multi-chunk questions, you care about the whole ranked list.

---

### 3.3 Keyword Coverage

**Answers**: "Did we retrieve ALL needed information?"

```python
keywords_found = sum(1 for score in mrr_scores if score > 0)
keyword_coverage = keywords_found / total_keywords * 100
```

**Key insight**: Low coverage → predicts low completeness in the answer. This is an *early warning signal* before you even call the LLM judge.

---

### MRR vs nDCG — When to Use Which

| | MRR | nDCG |
|---|---|---|
| Cares about | First hit only | All hits + positions |
| Best for | Single-answer Q | Multi-chunk Q |
| Speed | Fast | Slightly slower |

Always compute both — they catch different bugs.

---

## 4. LLM-as-Judge (Answer Evaluation)

### 4.1 The Three Dimensions

```python
class AnswerEval(BaseModel):
    feedback: str        # explanation of the score
    accuracy: float      # 1–5: factually correct vs reference?
    completeness: float  # 1–5: covers all aspects of the question?
    relevance: float     # 1–5: on-topic, no fluff?
```

**Score semantics**:
```
1 = very poor / wrong
3 = acceptable
5 = perfect (rare — use sparingly)
```

### 4.2 Prompt Design — Leniency Bias Prevention

LLMs naturally give 4/5 to mediocre answers. Fix with explicit guardrails:

```python
# Bad (too vague):
"Rate the answer from 1 to 5."

# Good (calibrated):
"If the answer is wrong in any way, accuracy MUST be 1.
 Only give 5 if ALL information from the reference is present.
 Only give 5 for relevance if the answer gives NO extra information."
```

### 4.3 Structured Output — Always Use Pydantic

```python
judge_response = completion(
    model=MODEL,
    messages=judge_messages,
    response_format=AnswerEval   # forces structured JSON
)
answer_eval = AnswerEval.model_validate_json(
    judge_response.choices[0].message.content
)
# → typed object, no parsing fragility
```

### 4.4 Full Judge Call Pattern

```python
def evaluate_answer(test: TestQuestion):
    generated_answer, retrieved_docs = answer_question(test.question)
    
    messages = [
        {"role": "system", "content": "You are an expert evaluator..."},
        {"role": "user", "content": f"""
Question: {test.question}
Generated: {generated_answer}
Reference: {test.reference_answer}

Evaluate accuracy, completeness, relevance (1-5).
Wrong answers must score 1 for accuracy."""}
    ]
    
    response = completion(model=MODEL, messages=messages, response_format=AnswerEval)
    return AnswerEval.model_validate_json(response.choices[0].message.content)
```

---

## 5. Generator Pattern for Progress Streaming

```python
def evaluate_all_answers():
    tests = load_tests()
    for index, test in enumerate(tests):
        result = evaluate_answer(test)[0]
        progress = (index + 1) / len(tests)
        yield test, result, progress   # ← yield, not append to list
```

**Why `yield`?** The UI (Gradio/Streamlit) can stream progress in real-time instead of waiting for all N evals to finish. Never collect into a list when evaluating large test sets.

---

## 6. How the Metrics Connect

```
Low keyword coverage  → predicts → Low completeness score
Low MRR              → predicts → Low accuracy score
Low nDCG             → predicts → Inconsistent answers

Retrieval metrics are EARLY WARNING SIGNALS for answer quality.
Fix retrieval first — don't tune the generator on a broken retriever.
```

---

## 7. Architecture Pattern (Clean Separation)

```
evaluation/
├── test.py        → Data layer   (TestQuestion schema, load_tests)
├── eval.py        → Eval logic   (metrics, judge, CLI runner)
└── tests.jsonl    → Ground truth (your golden test set)

implementation/
├── answer.py      → RAG logic    (answer_question, fetch_context)
```

**Key rule**: `eval.py` imports from `implementation/` but **`implementation/` never imports from `evaluation/`**. The eval system is a wrapper, not part of the pipeline.

---

## 8. CLI Evaluation Pattern

```python
def run_cli_evaluation(test_number: int):
    tests = load_tests()
    test = tests[test_number]
    
    # Retrieval eval (fast, no LLM call)
    retrieval_result = evaluate_retrieval(test)
    print(f"MRR: {retrieval_result.mrr:.4f}")
    print(f"Coverage: {retrieval_result.keyword_coverage:.1f}%")
    
    # Answer eval (LLM call)
    answer_result, answer, docs = evaluate_answer(test)
    print(f"Accuracy: {answer_result.accuracy}/5")
    print(f"Feedback: {answer_result.feedback}")

# Run as:
# python eval.py 0    ← evaluates test #0
# python eval.py 5    ← evaluates test #5
```

---

## 9. What to Build First (Priority Order)

```
1. Golden test set (tests.jsonl) — 50-100 Q&A pairs for your domain
2. fetch_context() wrapper       — isolate retrieval from generation
3. Keyword-based retrieval eval  — free, fast, deterministic
4. LLM judge                     — accuracy/completeness/relevance
5. Category slicing              — find WHERE you're weak
6. Score persistence             — save results.jsonl per eval run
7. Track over time               — score drift = something broke
```

---

## 10. Common Gaps to Fix Later

```python
# Gap 1: Sequential evaluation is slow
# Fix: ThreadPoolExecutor or asyncio.gather()
with ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(evaluate_answer, tests))

# Gap 2: Results not saved
# Fix: append each result as you go
with open("results.jsonl", "a") as f:
    f.write(json.dumps(result.model_dump()) + "\n")

# Gap 3: Single judge = single bias
# Fix: average two judges
score = (judge_gpt4(sample).accuracy + judge_claude(sample).accuracy) / 2

# Gap 4: Keywords miss synonyms
# Fix: semantic similarity fallback
from sklearn.metrics.pairwise import cosine_similarity
sim = cosine_similarity(embed(keyword), embed(chunk_text))
is_relevant = sim > 0.75
```

---

## Quick Reference Card

```
METRIC          QUESTION IT ANSWERS                  API CALLS?
─────────────────────────────────────────────────────────────────
MRR             Is the right chunk near the top?     No
nDCG            How good is the full ranking?        No
Keyword cov.    Did we get ALL needed chunks?        No
Accuracy        Factually correct vs reference?      Yes (judge)
Completeness    Covers all aspects?                  Yes (judge)
Relevance       On-topic, no fluff?                  Yes (judge)
```