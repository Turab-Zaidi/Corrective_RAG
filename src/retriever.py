import asyncio
from groq import AsyncGroq
from sentence_transformers import CrossEncoder
from src.config import Config

class PDFRetriever:
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.client = AsyncGroq(api_key=Config.GROQ_API_KEY)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    async def generate_hyde_text(self, query: str) -> str:
        """
        Turns a messy query into a hypothetical technical paragraph.
        """
        prompt = f"""
        Act as an FAA-certified Aviation Maintenance Technician. 
        Write a factual, technical paragraph that would appear in an AMT General Handbook answering: '{query}'
        Use terms like 'torque specifications', 'safety wire', 'micrometer readings', or 'structural repair manual'.
        """
        response = await self.client.chat.completions.create(
            model=Config.EVALUATOR_MODEL, 
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        hyde_text = response.choices[0].message.content
        return hyde_text

    async def retrieve_and_rerank(self, query: str):

        hyde_text = await self.generate_hyde_text(query)
        
        initial_docs = self.vector_db.similarity_search(hyde_text, k=30)
        
        doc_texts = [doc.page_content for doc in initial_docs]
        scores = self.reranker.predict([(query, doc) for doc in doc_texts])
        
        combined = sorted(zip(initial_docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, score in combined[:15]]