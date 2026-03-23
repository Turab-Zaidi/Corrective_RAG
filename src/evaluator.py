import asyncio
import json
import os
from groq import AsyncGroq
from src.config import Config

class RetrievalEvaluator:
    def __init__(self):
        self.client = AsyncGroq(api_key=Config.GROQ_API_KEY)
        self.model = Config.EVALUATOR_MODEL
        self.max_eval_chunks = Config.MAX_EVAL_CHUNKS

    def _extract_table_markdown(self, content: str) -> str:
        """
        Splits the chunk by your UI_SEPARATOR and returns only the 
        raw markdown if it's a table chunk.
        """
        if "---UI_SEPARATOR---" in content:
            parts = content.split("---UI_SEPARATOR---")
            return parts[1].strip() if len(parts) > 1 else content
        return content

    def _build_prompt(self, query: str, chunk_id: int, content: str) -> str:

        return f"""
        Query: {query}
        Data (ID {chunk_id}): 
        {content}

        Task: Rate relevance from 0.0 to 1.0.
        - 1.0: Table/Text contains the exact technical answer.
        - 0.7: Highly relevant context.
        - 0.0: Irrelevant.

        Return strictly JSON: {{"id": {chunk_id}, "score": float}}
        """

    async def grade_single_chunk(self, query: str, chunk_id: int, raw_content: str, attempt: int = 0) -> dict:

        clean_content = self._extract_table_markdown(raw_content)
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": self._build_prompt(query, chunk_id, clean_content)}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=30
            )
            return json.loads(response.choices[0].message.content)
        
        except Exception as e:
            if "rate_limit" in str(e).lower() and attempt < 2:
                await asyncio.sleep(5)
                return await self.grade_single_chunk(query, chunk_id, raw_content, attempt + 1)
            return {"id": chunk_id, "score": 0.0}

    async def evaluate_retrieval(self, query: str, retrieved_docs: list) -> list:
        results = []
        target_chunks = retrieved_docs[:self.max_eval_chunks]
        
        for i, doc in enumerate(target_chunks):
            grade = await self.grade_single_chunk(query, i, doc.page_content)
            doc.metadata["relevance_score"] = grade.get("score", 0.0)
            results.append(grade)
            await asyncio.sleep(0.4) 
            
        return results

    def get_crag_action(self, results: list) -> str:
        if not results: return "INCORRECT"
        max_score = max([r['score'] for r in results])
        
        if max_score >= Config.THRESHOLD_CORRECT:
            return "CORRECT"
        elif max_score >= Config.THRESHOLD_AMBIGUOUS:
            return "AMBIGUOUS"
        else:
            return "INCORRECT"