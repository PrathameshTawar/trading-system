# SignalForge — External Library Integrations

All nine external repos live under `e:/quant/libs/` (shallow-cloned).
This directory wires them into SignalForge via thin adapter classes and
a unified `Orchestrator`.

---

## Repo Map

| # | Repo | Adapter | Role in SignalForge |
|---|------|---------|---------------------|
| 1 | `xai-org/xai-sdk-python` | `XAIAdapter` | Replace Anthropic/OpenAI with xAI Grok LLM for all agent narration |
| 2 | `browser-use/browser-use` | `BrowserAdapter` | Browser automation – scrape NSE filings, Moneycontrol movers, news |
| 3 | `GMGNAI/gmgn-skills` | `GMGNAdapter` | Real-time Solana/BSC/Base trending tokens, smart money, KOL analytics |
| 4 | `degenfrends/solana-rugchecker` | `SolanaAdapter.rug_check()` | Rug-pull risk scoring for Solana token mints |
| 5 | `0xfnzero/sol-trade-sdk` | `SolanaAdapter._cargo_run()` | Rust DEX SDK – Jupiter quotes, Pump.fun token data |
| 6 | `Shyft-to/solana-defi` | `SolanaAdapter` (Shyft HTTP) | DeFi pool data, wallet transactions, NFT portfolios |
| 7 | `atilaahmettaner/tradingmcp` | `TradingMCPAdapter` | MCP-served market data, backtests, smart-money, news sentiment |
| 8 | `dcajasn/Riskfolio-Lib` | `RiskfolioAdapter` | HRP, CVaR, mean-variance, ERC portfolio optimisation |
| 9 | `rotki/rotki` | `RotkiAdapter` | Crypto portfolio tracking, PnL, tax reporting |

---

## Quick Start

### 1. Python deps

```bash
# Core integrations (TradingMCP + Riskfolio)
pip install riskfolio-lib
pip install -e e:/quant/libs/tradingmcp

# xAI SDK
pip install -e e:/quant/libs/xai-sdk-python

# browser-use (async browser automation)
pip install browser-use playwright langchain-openai
playwright install chromium
```

### 2. Solana / Node tools

```bash
# solana-rugchecker
cd e:/quant/libs/solana-rugchecker
pnpm install        # or: npm install

# GMGN skills (Node.js)
cd e:/quant/libs/gmgn-skills
npm install
```

### 3. Rust (sol-trade-sdk)

```bash
# Install Rust if needed: https://rustup.rs
cd e:/quant/libs/sol-trade-sdk
cargo build --release
```

### 4. Environment variables

```
# ── LLM providers (set whichever you have; first found wins) ──
XAI_API_KEY=...              # xAI Grok          → grok-3-mini
GEMINI_API_KEY=...           # Google Gemini      → gemini-2.0-flash
ANTHROPIC_API_KEY=...        # Anthropic Claude   → claude-3-5-haiku-20241022
OPENAI_API_KEY=...           # OpenAI ChatGPT     → gpt-4o-mini

LLM_PROVIDER=gemini          # (optional) force a specific provider
                             # values: xai | gemini | claude | openai

# ── Data & market sources ──────────────────────────────────────
GMGN_API_KEY=...             # GMGN API key (optional – public endpoints work without)
SHYFT_API_KEY=...            # Shyft.to for Solana DeFi data
MARKETAUX_TOKEN=...          # Marketaux for financial news (TradingMCP)

# ── Crypto portfolio (rotki) ───────────────────────────────────
ROTKI_HOST=http://localhost:4242
ROTKI_USER=myuser
ROTKI_PASS=mypassword

# ── Solana ────────────────────────────────────────────────────
SOLANA_RPC_URL=https://api.mainnet-beta.solana.com
SOL_TRADE_WALLET=/path/to/keypair.json
```

Priority order when multiple LLM keys are set:
`XAI_API_KEY` → `GEMINI_API_KEY` → `ANTHROPIC_API_KEY` → `OPENAI_API_KEY`

## LLM Providers

`LLMAdapter` auto-detects which key is set and picks that provider. You can also force one with `LLM_PROVIDER`.

| Env var | Provider | Default model | Install |
|---------|----------|---------------|---------|
| `XAI_API_KEY` | xAI Grok | `grok-3-mini` | `pip install -e e:/quant/libs/xai-sdk-python` |
| `GEMINI_API_KEY` | Google Gemini | `gemini-2.0-flash` | `pip install google-generativeai` |
| `ANTHROPIC_API_KEY` | Anthropic Claude | `claude-3-5-haiku-20241022` | `pip install anthropic` |
| `OPENAI_API_KEY` | OpenAI ChatGPT | `gpt-4o-mini` | `pip install openai` |

```python
from integrations.llm_adapter import LLMAdapter

llm = LLMAdapter()               # auto-detects from env
print(llm.describe())            # "LLMAdapter(provider=gemini, model=gemini-2.0-flash)"

# Force a specific provider
llm = LLMAdapter(provider="claude")
llm = LLMAdapter(provider="openai", model="gpt-4o")

# Convenience methods (same on all providers)
llm.market_commentary("RELIANCE +2%, INFY -1%")
llm.analyse_signals(signals_csv_text)
llm.solana_narrative(token_data)
```

---

## CLI Usage

### Full morning report
```bash
python main.py orchestrate
```

### Market snapshot only
```bash
python main.py orchestrate --mode snapshot --symbols "^NSEI,BTC-USD,GC=F"
```

### Solana rug-check specific mints
```bash
python main.py orchestrate --mode solana --mints "So1111...,EPjFW..."
```

### Portfolio optimisation (HRP)
```bash
python main.py orchestrate --mode optimise --opt-method hrp --signal-alpha 0.4
```

### Full report with rotki crypto portfolio
```bash
python main.py orchestrate --crypto-portfolio
```

---

## Orchestrator API

```python
from integrations.orchestrator import Orchestrator

orch = Orchestrator()

# Individual modules
snapshot = orch.market_snapshot()
signals  = orch.score_and_optimise(optimisation_method="hrp")
solana   = orch.solana_risk_screen()
crypto   = orch.crypto_portfolio_status()

# Full workflow
report   = orch.daily_report()
print(report["summary"])        # xAI executive brief
print(report["signals"])        # ML signals + Riskfolio weights
print(report["solana"])         # GMGN trending + rug checks
```

---

## MCP Tools Added

The SignalForge MCP server (`python main.py mcp`) now exposes four new tools:

| Tool | Description |
|------|-------------|
| `daily_report` | Full morning workflow |
| `market_snapshot` | Global market data via TradingMCP |
| `solana_risk_screen` | GMGN trending + rug checks |
| `optimise_portfolio` | Riskfolio-Lib portfolio weights |

---

## Architecture

```
main.py orchestrate
       │
       ▼
integrations/orchestrator.py
       ├── LLMAdapter          →  auto-selects: Grok / Gemini / Claude / ChatGPT
       │     ├── XAIAdapter    →  xai-sdk-python   (Grok, shim for backward compat)
       │     ├── Gemini        →  google-generativeai
       │     ├── Claude        →  anthropic
       │     └── OpenAI        →  openai
       ├── TradingMCPAdapter   →  tradingmcp        (prices, backtests, news)
       ├── RiskfolioAdapter    →  Riskfolio-Lib     (portfolio optimisation)
       ├── GMGNAdapter         →  gmgn-skills       (on-chain Solana analytics)
       ├── SolanaAdapter       →  solana-rugchecker (Node.js rug check)
       │                       →  sol-trade-sdk     (Rust DEX SDK)
       │                       →  solana-defi       (Shyft HTTP API)
       ├── RotkiAdapter        →  rotki             (crypto portfolio / tax)
       └── BrowserAdapter      →  browser-use       (web scraping)
              │
              ▼
       signalforge/            (existing: ML pipeline, paper trading, MCP server)
```
