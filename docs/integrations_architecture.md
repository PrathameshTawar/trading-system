# SignalForge Integrations — Architecture Overview

## Nine External Libraries

| # | Repo | Language | Role |
|---|------|----------|------|
| 1 | `xai-org/xai-sdk-python` | Python | xAI Grok LLM |
| 2 | `browser-use/browser-use` | Python | Browser automation for web scraping |
| 3 | `GMGNAI/gmgn-skills` | TypeScript/Node | Solana/BSC on-chain analytics |
| 4 | `degenfrends/solana-rugchecker` | TypeScript/Node | Token rug-pull risk scoring |
| 5 | `0xfnzero/sol-trade-sdk` | Rust | Solana DEX trading (Jupiter, Pump.fun) |
| 6 | `Shyft-to/solana-defi` | TypeScript/Node | Shyft DeFi pool and wallet data |
| 7 | `atilaahmettaner/tradingmcp` | Python | MCP: prices, backtests, news, smart-money |
| 8 | `dcajasn/Riskfolio-Lib` | Python | Portfolio optimisation (HRP, CVaR, MV, ERC) |
| 9 | `rotki/rotki` | Python/Rust | Crypto portfolio tracking and tax |

All repos are shallow-cloned to `e:/quant/libs/`.

---

## LLM Provider Selection

`LLMAdapter` checks environment variables in this priority order:

```
XAI_API_KEY       → xAI Grok        grok-3-mini
GEMINI_API_KEY    → Google Gemini   gemini-2.0-flash
ANTHROPIC_API_KEY → Claude          claude-3-5-haiku-20241022
OPENAI_API_KEY    → OpenAI          gpt-4o-mini
```

Set `LLM_PROVIDER=gemini` (or any provider name) to override the auto-detection.
`XAIAdapter` is a backward-compatible shim that locks the provider to `xai`.

---

## Daily Workflow (Orchestrator)

```
python main.py orchestrate
        │
        ▼
Orchestrator.daily_report()
        │
        ├─ 1. TradingMCPAdapter.get_market_snapshot()    Global indices, BTC, FX
        ├─ 2. TradingMCPAdapter.get_sentiment()          NSE news sentiment
        ├─ 3. SignalForge score_universe()               ML signal scoring
        │     └─ RiskfolioAdapter.blend_with_signals()   HRP/CVaR weight optimisation
        ├─ 4. GMGNAdapter.get_trending_tokens()          Solana trending tokens
        │     └─ SolanaAdapter.batch_rug_check()         Rug-pull risk per mint
        ├─ 5. RotkiAdapter.get_balances()                Crypto portfolio (optional)
        └─ 6. LLMAdapter.chat()                          Executive brief summary
```

---

## MCP Tools (stdio JSON-RPC)

Run `python main.py mcp` to expose these tools to any MCP client (Claude Desktop, Cursor, etc.):

| Tool | Description |
|------|-------------|
| `daily_report` | Full morning workflow |
| `market_snapshot` | Global market data |
| `solana_risk_screen` | GMGN trending + rug checks |
| `optimise_portfolio` | Riskfolio portfolio weights |
| `fetch_eod` | Download NSE daily bars |
| `score_universe` | Score frozen ML model |
| `get_paper_status` | Paper trading ledger state |
| `sync_desk_ledger` | Export ledger to CSV |

---

## CLI Modes

```bash
# Full morning report (all modules)
python main.py orchestrate

# Market snapshot only
python main.py orchestrate --mode snapshot --symbols "^NSEI,BTC-USD,GC=F"

# Solana rug-check
python main.py orchestrate --mode solana --mints "So1111...,EPjFW..."

# Portfolio optimisation
python main.py orchestrate --mode optimise --opt-method hrp --signal-alpha 0.4

# Force a specific LLM provider
LLM_PROVIDER=claude python main.py orchestrate
```
