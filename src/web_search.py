import os
import asyncio
from tavily import AsyncTavilyClient
from dotenv import load_dotenv
from src.config import Config

load_dotenv()

class WebSearchTool:
    def __init__(self):

        self.tavily = AsyncTavilyClient(api_key=Config.TAVILY_API_KEY)

    async def rewrite_query(self, client, original_query: str) -> str:

        prompt = f"""
        Original Query: {original_query}
        Task: Rewrite this into a high-precision technical search query for an architectural manual.
        Rules: Output ONLY the rewritten string. No conversational filler.
        """
        
        response = await client.chat.completions.create(
            model=Config.EVALUATOR_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        new_query = response.choices[0].message.content.strip()
        print(f"Rewritten Query: {new_query}")
        return new_query

    async def get_web_context(self, query: str, max_results: int = 3) -> str:

        print(f"🌐 Searching the web for: {query}")
        
        response = await self.tavily.search(
            query=query, 
            search_depth="advanced",
            max_results=max_results,
            include_raw_content=False 
        )
        
        results = response.get("results", [])
        context_parts = []
        
        for res in results:
            content = res.get("content", "")
            url = res.get("url", "")
            context_parts.append(f"Source: {url}\nContent: {content}")
        
        return "\n\n---\n\n".join(context_parts)