from groq import AsyncGroq
from src.config import Config

class ResponseGenerator:
    def __init__(self):
        self.client = AsyncGroq(api_key=Config.GROQ_API_KEY)
        self.model = Config.GENERATOR_MODEL

    def _generate_system_prompt(self, context: str):
        return f"""
        ROLE: FAA Senior Aviation Maintenance Instructor.
        CONTEXT:
        ---
        {context}
        ---
        
        TASK: Answer the question using ONLY the context provided above.
        
        CITATION RULES:
        1. Use ONLY the bracketed labels provided in the context (e.g., [1], [2], [Web]).
        2. If a fact comes from a Handbook document, use its specific number: [1], [2], etc.
        3. If a fact comes from the web search section, use [Web].
        4. DO NOT invent citation numbers that are not present in the context.
        
        If the context only contains Document [2], your only handbook citation should be [2].
        """

    async def get_response(self, query: str, context: str):
        """Generates the final answer with streaming enabled for a better UX."""
        system_prompt = self._generate_system_prompt(context)
        
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1, 
            stream=True
        )
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content