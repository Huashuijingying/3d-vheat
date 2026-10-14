---
name: headroom
description: Use when you need to compress tool outputs, logs, files, and RAG chunks before they reach the LLM. Provides 60-95% token reduction with same answers. Integrates as proxy, MCP server, or inline library. Use "headroom proxy", "headroom compress", "headroom stats", "headroom wrap", "CCR" keywords.
---

# Headroom - Context Compression for AI Agents

Headroom compresses everything the AI agent reads — tool outputs, logs, RAG chunks, files, and conversation history — before it reaches the LLM. Same answers, fraction of the tokens.

## Quick Start

### Start the Proxy (Zero Code Changes)

```bash
# Start Headroom proxy on port 8787
headroom proxy --port 8787

# Or with a specific backend
headroom proxy --port 8787 --backend litellm --model gpt-4o
```

### Use MCP Server

```bash
# Install MCP tools
headroom mcp install

# Available tools: headroom_compress, headroom_retrieve, headroom_stats
```

### CLI Wrapper

```bash
# Wrap any AI agent
headroom wrap opencode
headroom wrap claude
headroom wrap codex
headroom wrap aider
```

## Integration with OpenCode

### Option 1: Proxy + Provider Config (Recommended)

Start the proxy and add to `opencode.json`:

```json
{
  "provider": {
    "headroom": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Headroom Proxy",
      "options": {
        "baseURL": "http://127.0.0.1:8787/v1"
      },
      "models": {
        "claude-sonnet-4-6": { "name": "Claude Sonnet 4.6 (compressed)", "limit": { "context": 200000, "output": 8192 } },
        "gpt-4o": { "name": "GPT-4o (compressed)", "limit": { "context": 128000, "output": 16384 } }
      }
    }
  },
  "model": "headroom/claude-sonnet-4-6"
}
```

### Option 2: MCP Server in OpenCode

Add to `opencode.json`:

```json
{
  "mcp": {
    "headroom": {
      "type": "local",
      "command": ["headroom", "mcp", "serve"],
      "enabled": true
    }
  }
}
```

### Option 3: Python SDK (Inline)

```python
from headroom import HeadroomClient, OpenAIProvider
from openai import OpenAI

client = HeadroomClient(
    original_client=OpenAI(),
    provider=OpenAIProvider(),
    default_mode="optimize",
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

## Key Features

- **SmartCrusher** — universal JSON compression (arrays, nested objects, mixed)
- **CodeCompressor** — AST-aware compression for Python, TypeScript, Go, Rust, Java, C++
- **CCR (Compress-Cache-Retrieve)** — reversible compression, originals stored for on-demand retrieval
- **Cross-agent memory** — shared store across Claude, Codex, Gemini, auto-dedup
- **`headroom learn`** — mines failed sessions, writes corrections to AGENTS.md

## Commands

| Command | Description |
|---------|-------------|
| `headroom proxy --port 8787` | Start compression proxy |
| `headroom mcp install` | Install MCP tools |
| `headroom wrap <agent>` | Wrap an AI agent |
| `headroom learn` | Learn from failed sessions |
| `headroom stats` | Show compression statistics |

## Environment Variables

```bash
# API keys (forwarded through proxy to upstream)
export ANTHROPIC_API_KEY=your-key
export OPENAI_API_KEY=your-key

# Proxy settings
export HEADROOM_PORT=8787
export HEADROOM_BACKEND=litellm
```

## Granular Install

```bash
pip install "headroom-ai[proxy]"    # Proxy server + MCP tools
pip install "headroom-ai[mcp]"      # MCP tools only
pip install "headroom-ai[ml]"       # ML compression (Kompress-base)
pip install "headroom-ai[code]"     # Code-aware compression
pip install "headroom-ai[memory]"   # Cross-agent memory
pip install "headroom-ai[all]"      # Everything
```
