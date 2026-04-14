# LibreChat Deep Search Agent

A professional deep research system for LibreChat using **free tools and LLMs** with MCP (Model Context Protocol) support. Inspired by OpenAI's deep research architecture.

## 🎯 Features

- ✅ **100% Free Stack** - Uses Groq free tier or local Ollama + DuckDuckGo search
- ✅ **Multi-Agent Workflow** - Planner → Search → Critic → Writer architecture
- ✅ **Iterative Refinement** - Automatic quality review with reflection loops (max 2 iterations)
- ✅ **Professional Reports** - Citation-grounded markdown reports with proper structure
- ✅ **MCP Support** - Modern Model Context Protocol for tool integration
- ✅ **Legacy Tools** - Traditional LibreChat tools also available
- ✅ **Dynamic Complexity** - Automatically adjusts search depth (3/5/8 searches)

## 📋 Architecture

```
User Query
   ↓
Planner Agent (determines complexity: simple/medium/complex)
   ↓
Search Agent (executes 3, 5, or 8 parallel searches via DuckDuckGo)
   ↓
Critic Agent (reviews quality, identifies gaps)
   ↓
Need more information?
   ├── Yes → generate follow-up queries → Search again (max 2 loops)
   └── No  → continue
   ↓
Writer Agent (generates comprehensive markdown report)
   ↓
Final Report with citations and references
```

## 🚀 Quick Start

### Option 1: MCP Server (Recommended)

#### 1. Install Dependencies

```bash
cd mcp-server
pip install -r requirements.txt
```

#### 2. Start MCP Server

```bash
python server.py
```

The server will start on `http://localhost:3001/mcp`

#### 3. Configure LibreChat

Copy the configuration files to your LibreChat installation:

```bash
# Copy librechat.yaml to LibreChat root
cp librechat.yaml /path/to/LibreChat/librechat.yaml

# Copy .env.example and fill in your API keys
cp .env.example /path/to/LibreChat/.env
```

#### 4. Set API Keys

Edit `.env` file:

```bash
# For Groq (free tier)
GROQ_API_KEY=your_groq_api_key_here

# OR for Ollama (local, completely free)
# OLLAMA_BASE_URL=http://localhost:11434/v1
```

Get free Groq API key: https://console.groq.com/

#### 5. Start LibreChat

```bash
docker-compose up -d
```

### Option 2: Legacy Tools

#### 1. Install Dependencies

```bash
cd /path/to/LibreChat
npm install duckduckgo-search
```

#### 2. Copy Tools to LibreChat

```bash
# Copy tools to LibreChat tools directory
cp librechat-tools/*.js /path/to/LibreChat/api/app/clients/tools/structured/

# Copy manifest
cp librechat-tools/manifest.json /path/to/LibreChat/api/app/clients/tools/manifest.json
```

#### 3. Register Tools in LibreChat

Edit `api/app/clients/tools/handleTools.js`:

```javascript
const { 
  DeepSearchTool, 
  ResearchPlannerTool, 
  ResearchCriticTool, 
  ReportWriterTool 
} = require('./structured');

const toolConstructors = {
  // ... existing tools
  'deep-search': DeepSearchTool,
  'research-planner': ResearchPlannerTool,
  'research-critic': ResearchCriticTool,
  'report-writer': ReportWriterTool
};
```

Edit `api/app/clients/tools/index.js`:

```javascript
const DeepSearchTool = require('./structured/DeepSearchTool');
const ResearchPlannerTool = require('./structured/ResearchPlannerTool');
const ResearchCriticTool = require('./structured/ResearchCriticTool');
const ReportWriterTool = require('./structured/ReportWriterTool');

module.exports = {
  // ... existing exports
  DeepSearchTool,
  ResearchPlannerTool,
  ResearchCriticTool,
  ReportWriterTool
};
```

#### 4. Restart LibreChat

```bash
docker-compose restart
```

## 🤖 Create Deep Research Agent

### Via LibreChat UI

1. Go to **Agents** → **Create New Agent**
2. Fill in the configuration:
   - **Name**: Deep Research Agent
   - **Model**: `llama-3.3-70b-versatile` (Groq) or `llama3.1:8b` (Ollama)
   - **Temperature**: 0.7
   - **Instructions**: Copy from `agent-config.json`
3. Add Tools:
   - Click **Add Tools**
   - Select: `deep-search`, `research-planner`, `research-critic`, `report-writer`
   - Or select `deep-research-tools` MCP server
4. Save and start chatting!

### Via API

```bash
curl -X POST http://localhost:3080/api/agents \
  -H "Content-Type: application/json" \
  -d @agent-config.json
```

## 📊 Usage Examples

### Simple Query
```
Research: "Benefits of meditation"
→ 3 searches (simple complexity)
→ Quick report with key findings
```

### Medium Complexity
```
Research: "Impact of AI on education"
→ 5 searches (medium complexity)
→ Includes recent developments and academic sources
```

### Complex Query
```
Research: "Compare renewable energy solutions: solar vs wind vs hydro"
→ 8 searches (complex)
→ Comprehensive analysis with multiple perspectives, comparisons, and future trends
```

## 📝 Report Structure

Every report includes:

```markdown
# Executive Summary          - 2-3 sentence overview
# Key Findings               - Bullet points from research
# Detailed Analysis          - Structured subsections
# Counterarguments           - Balanced perspective
# Conclusion                 - Summary and future outlook
# References                 - Numbered citations with URLs
```

## 🔧 Configuration

### librechat.yaml

Key sections:

```yaml
# Free LLM Providers
endpoints:
  custom:
    - name: "Groq"              # Fast, free tier
      apiKey: "${GROQ_API_KEY}"
      baseURL: "https://api.groq.com/openai/v1"
      models:
        - "llama-3.3-70b-versatile"   # Powerful for research
        - "llama-3.1-8b-instant"      # Fast for planning

# MCP Server Configuration
tools:
  mcp:
    servers:
      deep-research-tools:
        url: "http://localhost:3001/mcp"
```

### Environment Variables

See `.env.example` for all required variables.

## 🎓 Free LLM Options

### 1. Groq (Recommended)
- **Speed**: Very fast (~100 tokens/sec)
- **Free Tier**: 30 requests/min
- **Models**: Llama 3.3 70B, Mixtral 8x7B
- **Sign up**: https://console.groq.com/

### 2. Ollama (Local)
- **Cost**: Completely free
- **Speed**: Depends on your hardware
- **Models**: Any Ollama model (Llama, Qwen, Mistral)
- **Install**: https://ollama.ai/

### 3. OpenRouter
- **Free Models**: Available
- **Variety**: Many providers
- **Sign up**: https://openrouter.ai/

## 🛠️ Tools Overview

### MCP Tools
- `search_agent` - Web search with DuckDuckGo
- `planner_agent` - Research planning and complexity analysis
- `critic_agent` - Quality review and reflection
- `writer_agent` - Report generation

### Legacy Tools
- `deep-search` - Comprehensive web search
- `research-planner` - Search plan generation
- `research-critic` - Quality evaluation
- `report-writer` - Markdown report generation

## 🧪 Testing

### Test MCP Server

```bash
cd mcp-server
python server.py
# Server starts on http://localhost:3001/mcp
```

### Test Legacy Tools

```bash
cd librechat-tools
node -e "
const { DeepResearchOrchestrator } = require('./DeepResearchOrchestrator');
const orchestrator = new DeepResearchOrchestrator();
orchestrator.execute('Benefits of exercise').then(console.log);
"
```

## 📚 Project Structure

```
librechat-deep-search/
├── mcp-server/                 # MCP server implementation
│   ├── server.py              # Main MCP server
│   └── requirements.txt       # Python dependencies
├── librechat-tools/           # Legacy LibreChat tools
│   ├── DeepSearchTool.js
│   ├── ResearchPlannerTool.js
│   ├── ResearchCriticTool.js
│   ├── ReportWriterTool.js
│   ├── DeepResearchOrchestrator.js
│   ├── index.js
│   └── manifest.json
├── librechat.yaml             # LibreChat configuration
├── agent-config.json          # Agent configuration
├── .env.example               # Environment variables template
└── README.md                  # This file
```

## 🎯 Comparison with Original Deep Research

| Feature | Original (OpenAI) | LibreChat Version |
|---------|------------------|-------------------|
| LLM | GPT-4o (paid) | Llama 3.3 70B (free) |
| Search | OpenAI Web Search | DuckDuckGo (free) |
| Architecture | OpenAI Agents | Multi-tool workflow |
| Cost | $0.10-0.50/query | **FREE** |
| Reports | Markdown + PDF | Markdown |
| Reflection | ✅ | ✅ |
| Citations | ✅ | ✅ |

## ⚠️ Troubleshooting

### MCP Server Not Connecting
- Ensure server is running: `python mcp-server/server.py`
- Check URL in librechat.yaml: `http://localhost:3001/mcp`
- Restart LibreChat after config changes

### Tools Not Appearing
- Verify tools are in correct directory
- Check `handleTools.js` and `index.js` registrations
- Restart LibreChat: `docker-compose restart`

### LLM Errors
- Verify API key in `.env`
- Check model name is available for your provider
- View LibreChat logs: `docker-compose logs api`

## 🤝 Contributing

Feel free to:
- Report issues
- Suggest improvements
- Add new tools
- Enhance report formatting

## 📄 License

MIT License - Use freely for personal and commercial projects

## 🙏 Acknowledgments

- Inspired by OpenAI's deep research architecture
- Built with LibreChat framework
- Powered by free LLM providers (Groq, Ollama)
- Search by DuckDuckGo

---

**Happy Researching! 🔬📚**
