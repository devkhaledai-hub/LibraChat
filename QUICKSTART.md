# Quick Start Guide - LibreChat Deep Search Agent

## 🚀 5-Minute Setup

### Step 1: Get Free Groq API Key (2 minutes)

1. Go to https://console.groq.com/
2. Sign up for free account
3. Create API key
4. Copy the key

### Step 2: Configure Environment (1 minute)

```bash
cd E:\Areeb\el3b\librechat-deep-search
copy .env.example .env
notepad .env
```

Add your Groq API key:
```
GROQ_API_KEY=gsk_your_key_here
```

### Step 3: Start MCP Server (1 minute)

```bash
cd mcp-server
pip install -r requirements.txt
python server.py
```

You should see:
```
Starting MCP server on http://0.0.0.0:3001/mcp
```

### Step 4: Configure LibreChat (1 minute)

1. Copy `librechat.yaml` to your LibreChat root directory
2. Copy `.env` to your LibreChat root directory
3. Restart LibreChat:
   ```bash
   docker-compose down
   docker-compose up -d
   ```

### Step 5: Create Agent in UI

1. Open LibreChat: http://localhost:3080
2. Click **Agents** → **Create New**
3. Settings:
   - Name: `Deep Research Agent`
   - Model: `llama-3.3-70b-versatile`
   - Temperature: `0.7`
4. Add Tools:
   - Click **Add Tools**
   - Select all 4 deep search tools
5. Save

### Step 6: Start Researching!

Example queries:
```
Research the impact of AI on healthcare

Compare electric vehicles vs gas cars

Analyze the benefits and risks of cryptocurrency
```

---

## 🎯 Alternative: Completely Local (No API Keys)

### Use Ollama (100% Free)

1. Install Ollama: https://ollama.ai/
2. Pull model:
   ```bash
   ollama pull llama3.1:8b
   ```
3. In `.env`, comment out Groq and uncomment Ollama:
   ```
   # GROQ_API_KEY=...
   OLLAMA_BASE_URL=http://localhost:11434/v1
   ```
4. In LibreChat, select Ollama endpoint

---

## 📊 What You Get

### Professional Reports Like This:

```markdown
# Deep Research Report: Impact Of AI On Healthcare

## Executive Summary

This report presents a comprehensive analysis of AI's impact on healthcare,
synthesizing insights from 23 diverse sources...

## Key Findings

- AI diagnostics achieve 94% accuracy in medical imaging [1]
- Machine learning reduces drug discovery time by 60% [2]
- ...

## Detailed Analysis

### AI diagnostics 2024 2025 recent developments
Recent advances in...

### AI healthcare research study analysis academic
Studies show that...

## Counterarguments

While the research presents various perspectives...

## Conclusion

This research on AI's impact on healthcare demonstrates...

## References

[1] [AI in Medical Diagnostics - Nature](https://...)
[2] [Machine Learning Drug Discovery - Science](https://...)
```

---

## 🆘 Common Issues

### "No tools available"
- MCP server not running → Start with `python mcp-server/server.py`
- Tools not registered → Check LibreChat logs

### "Model not found"
- Wrong model name → Use `llama-3.3-70b-versatile` for Groq
- API key invalid → Regenerate at console.groq.com

### "Search failed"
- DuckDuckGo rate limit → Wait a moment and retry
- Network issue → Check internet connection

---

## 💡 Pro Tips

1. **Use specific queries** for better results
2. **Wait for completion** - research takes 1-3 minutes
3. **Copy the markdown** report for your records
4. **Check citations** - click reference links for sources
5. **Try complex topics** - the agent shines with 8-search analyses

---

**Need Help?** Check `README.md` for detailed documentation.
