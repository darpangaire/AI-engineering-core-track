import json
from pathlib import Path
from pydantic import BaseModel, Field

class TestQuestion(BaseModel):
  """A test question with expected keywords and reference answer."""
  
  question:str = Field(description="The question to ask the RAG system")
  keywords:list[str] = Field(description="Keywords that must appear in retrieved context")
  reference_answer:str = Field(description="The reference answer for this question")
  category:str = Field(description="Question category (e.g., direct_fact, spanning, temporal)")
  
  
  