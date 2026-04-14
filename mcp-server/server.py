"""
MCP Server for Deep Research Tools
Each tool uses an LLM (Ollama/Groq) for actual reasoning - no hardcoded logic
"""

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from ddgs import DDGS
from pydantic import BaseModel, Field
from typing import List, Optional
import asyncio
import json
import os
import re
import httpx
from urllib.parse import quote_plus, unquote, urlparse, parse_qs

# Initialize MCP server
# Explicit host allow-list avoids 421 responses when clients connect from Docker
# using host.docker.internal while preserving DNS rebinding protection.
mcp = FastMCP(
    "deep-research-tools",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            "[::1]:*",
            "host.docker.internal:*",
        ],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            "http://host.docker.internal:*",
        ],
    ),
)

# ============ LLM Configuration ============

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # ollama or groq
LLM_MODEL = os.getenv("LLM_MODEL", "mistral:7b")     # ollama model
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TEMPERATURE = 0.7
TEXT_BACKENDS = os.getenv("DDGS_TEXT_BACKENDS", "duckduckgo,brave,wikipedia")
NEWS_BACKENDS = os.getenv("DDGS_NEWS_BACKENDS", "duckduckgo,bing")

async def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call LLM via Ollama or Groq API"""
    
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        model = GROQ_MODEL
    else:
        url = f"{LLM_BASE_URL}/chat/completions"
        headers = {"Content-Type": "application/json"}
        model = LLM_MODEL
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": TEMPERATURE,
        "max_tokens": 4096
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

# ============ Models ============

class WebSearchItem(BaseModel):
    reason: str = Field(description="Why this search is important")
    query: str = Field(description="The search query")

class WebSearchPlan(BaseModel):
    complexity: str = Field(description="One of: simple, medium, complex")
    search_count: int = Field(description="Number of searches: 3, 5, or 8")
    searches: List[WebSearchItem] = Field(description="List of searches to perform")

class SourceItem(BaseModel):
    title: str = Field(description="Source title")
    url: str = Field(description="Source URL")

class SearchResult(BaseModel):
    query: str = Field(description="The executed search query")
    summary: str = Field(description="Concise synthesis of results")
    sources: List[SourceItem] = Field(description="Key sources supporting the summary")

class ReflectionReview(BaseModel):
    needs_more_search: bool = Field(description="Whether more search is needed")
    follow_up_queries: List[str] = Field(description="Follow-up queries if needed")
    reason: str = Field(description="Justification for decision")

class ReportData(BaseModel):
    short_summary: str = Field(description="2-3 sentence summary")
    markdown_report: str = Field(description="Final markdown report")
    follow_up_questions: List[str] = Field(description="Suggested further research")

# ============ Planner Tool (Uses LLM) ============

@mcp.tool()
async def planner_agent(query: str) -> str:
    """Analyze a research query and create a search plan.
    
    Args:
        query: The research query to analyze
    """
    system_prompt = """You are a research planning expert. Analyze the given research query and create a search plan.

Rules:
1. Determine complexity:
   - "simple" → 3 searches (narrow, specific topic)
   - "medium" → 5 searches (moderate breadth, some nuance)
   - "complex" → 8 searches (broad, multi-faceted, comparative)

2. Generate diverse, non-overlapping search queries that cover:
   - Primary overview/definition
   - Recent developments (2024-2025)
   - Academic/expert analysis
   - Practical applications/case studies
   - Critical perspectives/limitations
   - Historical context (if complex)
   - Future trends (if complex)
   - Comparative analysis (if complex)

3. Each query should be specific and actionable.
4. Each reason should explain why that search matters.

Respond with ONLY valid JSON matching this schema:
{"complexity": "simple|medium|complex", "search_count": 3|5|8, "searches": [{"query": "...", "reason": "..."}]}"""

    user_prompt = f"Research query to plan: {query}"
    
    try:
        response = await call_llm(system_prompt, user_prompt)
        # Extract JSON from response
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        plan = json.loads(response)
        
        # Validate and fix common issues
        if plan.get("search_count") not in [3, 5, 8]:
            plan["search_count"] = 5
        if len(plan.get("searches", [])) > plan["search_count"]:
            plan["searches"] = plan["searches"][:plan["search_count"]]
        
        return json.dumps(plan)
    except Exception as e:
        # Fallback: return a basic plan
        return json.dumps({
            "complexity": "medium",
            "search_count": 5,
            "searches": [
                {"query": query, "reason": "Primary research"},
                {"query": f"{query} 2024 2025 recent", "reason": "Recent developments"},
                {"query": f"{query} research analysis", "reason": "Expert analysis"},
                {"query": f"{query} examples applications", "reason": "Practical examples"},
                {"query": f"{query} criticism limitations", "reason": "Critical perspectives"}
            ]
        })

# ============ Search Tool ============

@mcp.tool()
async def search_agent(query: str, reason: str = "") -> str:
    """Perform a web search and return synthesized results.
    
    Args:
        query: The search query to execute
        reason: Why this search is being performed (optional)
    """
    
    system_prompt = """You are a research assistant. Synthesize the following web search results into a concise, coherent summary.

Rules:
1. Create a clear, analytical summary of the key information
2. Focus on factual claims and diverse perspectives
3. Keep it under 1000 words
4. Identify the 3-5 most credible sources
5. If results are irrelevant or sparse, say so honestly

Respond with ONLY valid JSON:
{"query": "...", "summary": "...", "sources": [{"title": "...", "url": "..."}]}"""

    def _normalize_results(items: list[dict]) -> list[dict]:
        normalized = []
        for item in items:
            title = item.get("title") or ""
            href = item.get("href") or item.get("url") or ""
            body = item.get("body") or item.get("snippet") or ""
            if title and href:
                normalized.append({"title": title, "href": href, "body": body})
        return normalized

    async def _http_fallback_search(search_query: str) -> list[dict]:
        # Fallback scraper for environments where DDGS transport fails.
        url = f"https://duckduckgo.com/html/?q={quote_plus(search_query)}"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36"
            )
        }
        async with httpx.AsyncClient(timeout=20.0, verify=False, follow_redirects=True) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text

        # Parse DDG HTML results without extra dependencies.
        pattern = re.compile(
            r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        matches = pattern.findall(html)
        results = []
        for href, title_html in matches[:10]:
            clean_title = re.sub(r"<[^>]+>", "", title_html).strip()
            # DuckDuckGo HTML may return redirect links like /l/?uddg=<encoded_url>.
            parsed = urlparse(href)
            if parsed.path.startswith("/l/"):
                q = parse_qs(parsed.query)
                if "uddg" in q and q["uddg"]:
                    href = unquote(q["uddg"][0])
            results.append({"title": clean_title, "href": href, "body": ""})
        return results

    try:
        # Multi-strategy search:
        # 1) DDGS text
        # 2) DDGS news
        # 3) Direct DuckDuckGo HTML fallback via httpx
        search_results = []
        search_errors = []

        for use_news in (False, True):
            if search_results:
                break
            try:
                with DDGS() as ddgs:
                    raw = list(
                        ddgs.news(query, max_results=10, backend=NEWS_BACKENDS)
                        if use_news
                        else ddgs.text(query, max_results=10, backend=TEXT_BACKENDS)
                    )
                search_results = _normalize_results(raw)
            except Exception as e:
                search_errors.append(str(e))
                try:
                    with DDGS(verify=False) as ddgs:
                        raw = list(
                            ddgs.news(query, max_results=10, backend=NEWS_BACKENDS)
                            if use_news
                            else ddgs.text(query, max_results=10, backend=TEXT_BACKENDS)
                        )
                    search_results = _normalize_results(raw)
                except Exception as inner_e:
                    search_errors.append(str(inner_e))

        if not search_results:
            try:
                search_results = await _http_fallback_search(query)
            except Exception as e:
                search_errors.append(str(e))
                search_results = []
        
        if not search_results:
            diagnostic = " | ".join(search_errors[:3]) if search_errors else "No search backend returned results"
            return json.dumps({
                "query": query,
                "summary": f"Error during search: {diagnostic}",
                "sources": []
            })
        
        # Extract sources
        sources = [
            {"title": r.get("title", ""), "url": r.get("href", "")}
            for r in search_results
            if r.get("href") and r.get("title")
        ][:5]
        
        # Create context for LLM synthesis
        search_context = "\n\n".join([
            f"Result {i+1}:\nTitle: {r.get('title', '')}\nURL: {r.get('href', '')}\nSnippet: {r.get('body', '')}"
            for i, r in enumerate(search_results[:8])
        ])
        
        user_prompt = f"Search query: {query}\n\nReason: {reason or 'N/A'}\n\nSearch results to synthesize:\n{search_context}"
        
        # LLM synthesizes results. If synthesis fails, degrade gracefully using
        # deterministic snippets so the pipeline can continue.
        try:
            response = await call_llm(system_prompt, user_prompt)
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()

            result = json.loads(response)
            result["query"] = query
            if "sources" not in result or not isinstance(result["sources"], list):
                result["sources"] = sources
            return json.dumps(result)
        except Exception:
            top_points = []
            for item in search_results[:5]:
                title = item.get("title", "").strip()
                snippet = (item.get("body") or "").strip()
                line = f"- {title}"
                if snippet:
                    line += f": {snippet[:220]}"
                top_points.append(line)

            fallback_summary = (
                f"Collected {len(search_results)} live web results for '{query}'.\n\n"
                + ("\n".join(top_points) if top_points else "Results were collected but snippets were limited.")
            )
            return json.dumps({
                "query": query,
                "summary": fallback_summary,
                "sources": sources
            })
        
    except Exception as e:
        return json.dumps({
            "query": query,
            "summary": f"Error during search: {str(e)}",
            "sources": []
        })

# ============ Critic Tool (Uses LLM) ============

@mcp.tool()
async def critic_agent(original_query: str, search_results: str = "[]") -> str:
    """Review collected research and determine if more searches are needed.
    
    Args:
        original_query: The original research query
        search_results: JSON string array of collected search results
    """
    
    system_prompt = """You are a research quality critic. Review the collected research and determine if more searches are needed.

Evaluate:
1. Are there enough diverse perspectives? (need multiple viewpoints)
2. Are sources credible and varied? (academic, news, expert, etc.)
3. Is there recent information? (2024-2025 preferred)
4. Are there counterarguments or limitations addressed?
5. Are major claims supported by sources?
6. Is there sufficient depth on the topic?

If quality is insufficient, set needs_more_search=true and provide 1-3 specific follow-up queries.
If quality is sufficient, set needs_more_search=false and keep follow_up_queries empty.

Respond with ONLY valid JSON:
{"needs_more_search": true|false, "follow_up_queries": ["query1", "query2"], "reason": "explanation"}"""

    try:
        # Parse search_results if it's a JSON string
        if isinstance(search_results, str):
            try:
                search_results_list = json.loads(search_results)
            except:
                search_results_list = [{"query": "unknown", "summary": search_results, "sources": []}]
        else:
            search_results_list = search_results
        
        # Format search_results for LLM review
        results_summary = "\n\n".join([
            f"Search {i+1}: \"{r.get('query', 'Unknown')}\"\nSummary: {r.get('summary', 'No summary')}\nSources: {len(r.get('sources', []))}"
            for i, r in enumerate(search_results_list)
        ])
        
        user_prompt = f"""Original query: {original_query}

Collected research ({len(search_results)} searches):

{results_summary}

Review this research and determine if more searches are needed."""
        
        response = await call_llm(system_prompt, user_prompt)
        
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        review = json.loads(response)
        return json.dumps(review)
        
    except Exception as e:
        return json.dumps({
            "needs_more_search": False,
            "follow_up_queries": [],
            "reason": f"Error in review: {str(e)}"
        })

# ============ Writer Tool (Uses LLM) ============

@mcp.tool()
async def writer_agent(original_query: str, research_inputs: str = "[]") -> str:
    """Generate a comprehensive markdown report from research.
    
    Args:
        original_query: The original research query
        research_inputs: JSON string array of research results to base the report on
    """
    
    system_prompt = """You are a senior researcher writing a comprehensive markdown report.

Required sections (use these exact headings):
# Introduction
# Key Findings
# Detailed Analysis
# Counterarguments
# Conclusion
# References

Rules:
1. Every major factual claim MUST include a citation marker like [1], [2], [3]
2. Map each citation number to a specific source in the References section
3. References must include: citation number, source title, and URL
4. Do NOT include unsupported claims or fabricated sources
5. Present balanced perspectives including counterarguments
6. Use clear, analytical, professional language
7. Start with an Introduction that frames the topic and research scope

Use the provided research inputs as your ONLY source of information.
Number sources sequentially [1], [2], [3], etc. as you cite them.
In References, list each source as: [1] [Source Title](URL)

Respond with ONLY valid JSON:
{"short_summary": "2-3 sentence overview", "markdown_report": "full markdown", "follow_up_questions": ["q1", "q2"]}"""

    try:
        # Parse research_inputs if it's a JSON string
        if isinstance(research_inputs, str):
            try:
                research_inputs_list = json.loads(research_inputs)
            except:
                research_inputs_list = [{"query": "unknown", "summary": research_inputs, "sources": []}]
        else:
            research_inputs_list = research_inputs
        
        # Format research inputs for LLM
        research_context = "\n\n".join([
            f"Research {i+1}: \"{r.get('query', 'Unknown')}\"\n{r.get('summary', 'No summary')}\nSources: {json.dumps(r.get('sources', []), indent=2)}"
            for i, r in enumerate(research_inputs_list)
        ])
        
        user_prompt = f"""Original research query: {original_query}

Research inputs:

{research_context}

Write a comprehensive, citation-grounded report based ONLY on the above research."""
        
        response = await call_llm(system_prompt, user_prompt)
        
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        report = json.loads(response)
        return json.dumps(report)
        
    except Exception as e:
        return json.dumps({
            "short_summary": f"Error generating report: {str(e)}",
            "markdown_report": f"# Error\n\nFailed to generate report: {str(e)}",
            "follow_up_questions": []
        })

# ============ Run Server ============

if __name__ == "__main__":
    import uvicorn
    
    print(f"Starting MCP server on http://0.0.0.0:3001")
    print(f"LLM Provider: {LLM_PROVIDER}")
    print(f"LLM Model: {LLM_MODEL if LLM_PROVIDER == 'ollama' else GROQ_MODEL}")
    print(f"SSE endpoint: http://localhost:3001/sse")
    
    app = mcp.sse_app()
    uvicorn.run(app, host="0.0.0.0", port=3001, log_level="info",
                proxy_headers=True, forwarded_allow_ips="*")
