import sys
import math
from pydantic import BaseModel, Field
from litellm import completion
from dotenv import load_dotenv

from implementation.answer import fetch_context
from test import TestQuestion

load_dotenv(override=True)
MODEL = "gpt-4.1-nano"
DB_NAME = "vector_db"


class RetrievalEval(BaseModel):
    """Evaluation metrics for retrieval performance."""

    mrr: float = Field(description="Mean Reciprocal Rank - average across all keywords")
    ndcg: float = Field(description="Normalized Discounted Cumulative Gain (binary relevance)")
    keywords_found: int = Field(description="Number of keywords found in top-k results")
    total_keywords: int = Field(description="Total number of keywords to find")
    keyword_coverage: float = Field(description="Percentage of keywords found")
    

class AnswerEval(BaseModel):
    """LLM-as-a-judge evaluation of answer quality."""

    feedback: str = Field(
        description="Concise feedback on the answer quality, comparing it to the reference answer and evaluating based on the retrieved context"
    )
    accuracy: float = Field(
        description="How factually correct is the answer compared to the reference answer? 1 (wrong. any wrong answer must score 1) to 5 (ideal - perfectly accurate). An acceptable answer would score 3."
    )
    completeness: float = Field(
        description="How complete is the answer in addressing all aspects of the question? 1 (very poor - missing key information) to 5 (ideal - all the information from the reference answer is provided completely). Only answer 5 if ALL information from the reference answer is included."
    )
    relevance: float = Field(
        description="How relevant is the answer to the specific question asked? 1 (very poor - off-topic) to 5 (ideal - directly addresses question and gives no additional information). Only answer 5 if the answer is completely relevant to the question and gives no additional information."
    )
    
def calculate_mrr(keyword: str, retrieved_docs: list) -> float:
  """
  
  What it measures: How early does the relevant chunk appear?
  
  Keyword found at rank 1 → MRR = 1.0   ✅ perfect
  Keyword found at rank 2 → MRR = 0.5   ⚠️ okay
  Keyword found at rank 5 → MRR = 0.2   ❌ bad
  Not found              → MRR = 0.0   💀 retrieval failure"""
  
  keyword_lower = keyword.lower()
  for rank,doc in enumerate(retrieved_docs,start=1):
    if keyword_lower in doc.page_content.lower():
      return 1.0/rank
  return 0.0

def calculate_dcg(relevances: list[int], k: int) -> float:
  """Calculate Discounted Cumulative Gain."""
  dcg = 0.0
  for i in range(min(k, len(relevances))):
    dcg += relevances[i] / math.log2(i + 2)  # i+2 because rank starts at 1
  return dcg

def calculate_ndcg(keyword: str, retrieved_docs: list, k: int = 10) -> float:
  """Calculate nDCG for a single keyword (binary relevance, case-insensitive)."""
  keyword_lower = keyword.lower()
  relevances = [1 if keyword_lower in doc.page_content.lower() else 0 for doc in retrieved_docs[:k]]
  dcg = calculate_dcg(relevances, k)
  ideal_relevances = sorted(relevances, reverse=True)
  ideal_dcg = calculate_dcg(ideal_relevances, k)
  return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


    