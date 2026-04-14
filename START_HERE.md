# 🎯 START HERE - LibreChat Deep Search Agent

## Quick Navigation

📖 **New User?** → Read [`QUICKSTART.md`](QUICKSTART.md) for 5-minute setup

📚 **Want Details?** → Read [`README.md`](README.md) for full documentation

🏗️ **Curious About Architecture?** → Read [`ARCHITECTURE.md`](ARCHITECTURE.md)

📂 **Want File List?** → Read [`FILES.md`](FILES.md)

---

## 🚀 Super Quick Start (2 minutes)

### 1. Get Free API Key
Go to https://console.groq.com/ and sign up (takes 1 minute)

### 2. Run Setup Script
```bash
setup.bat
```

### 3. Edit .env File
Add your Groq API key to `.env` file

### 4. Start MCP Server
```bash
cd mcp-server
python server.py
```

### 5. Configure LibreChat
- Copy `librechat.yaml` to LibreChat root
- Copy `.env` to LibreChat root
- Restart LibreChat

### 6. Create Agent in UI
Name: `Deep Research Agent`
Model: `llama-3.3-70b-versatile`
Tools: Add all deep search tools

### 7. Start Researching! 🎉

---

## 💡 What You Get

✅ **Professional research reports** with citations and references  
✅ **100% free** - no costs for LLM or search  
✅ **Multi-agent workflow** - planner → search → critic → writer  
✅ **Iterative refinement** - automatic quality checks  
✅ **Markdown output** - easy to copy and share  

---

## 📊 Example Research Query

**Input:**
```
Research the impact of AI on healthcare
```

**Output:**
```markdown
# Deep Research Report: Impact Of AI On Healthcare

## Executive Summary
This report presents a comprehensive analysis of AI's impact on healthcare...

## Key Findings
- AI diagnostics achieve 94% accuracy...
- Machine learning reduces drug discovery time by 60%...

## Detailed Analysis
...

## References
[1] [AI in Medical Diagnostics - Nature](https://...)
[2] [Machine Learning Drug Discovery - Science](https://...)
```

---

## 🎯 Choose Your Path

### Path 1: MCP Server (Recommended)
- ✅ Cleaner architecture
- ✅ Easier to maintain
- ✅ Follow LibreChat's recommended approach

**Start with:** `mcp-server/server.py`

### Path 2: Legacy Tools
- ✅ Simpler deployment
- ✅ No separate server needed
- ✅ Well-documented approach

**Start with:** `librechat-tools/`

---

## 🆘 Troubleshooting

**Issue**: Tools not showing up  
**Fix**: Check MCP server is running, restart LibreChat

**Issue**: LLM errors  
**Fix**: Verify API key in `.env`, check model name

**Issue**: Search fails  
**Fix**: Check internet connection, retry

**More help**: See `README.md` → Troubleshooting section

---

## 💰 Cost

**$0** - Everything is free!
- LLM: Groq free tier or local Ollama
- Search: DuckDuckGo (free)
- Platform: LibreChat (open source)

---

## 📞 Resources

- LibreChat: https://www.librechat.ai/docs
- Groq: https://console.groq.com/
- MCP: https://modelcontextprotocol.io/

---

**Ready? Open [`QUICKSTART.md`](QUICKSTART.md) and let's go! 🚀**
