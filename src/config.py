import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

    EVALUATOR_MODEL = "llama-3.1-8b-instant"
    GENERATOR_MODEL = "llama-3.3-70b-versatile"

    THRESHOLD_CORRECT = 0.8
    THRESHOLD_AMBIGUOUS = 0.4

    MAX_WEB_TOKENS = 2500 
    
    MAX_EVAL_CHUNKS = 8