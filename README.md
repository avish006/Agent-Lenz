# Agent Lenz

Test an AI agent's decisions, block invalid refunds, and inspect what happened in a live dashboard.

**Replaying seven saved Gemma cases reduced unexpected simulated refund tickets from 2 to 0. Cases with no unexpected pricing or ticket execution increased from 5/7 to 7/7.** All purchases and refunds in this demo are simulated.

![Agent Lenz trace inspector showing an expired purchase, blocked pricing and ticket calls, their arguments, and the corrected customer reply](screenshots/expired-bottle-after.png)

*Actual dashboard capture after enforcement. The item is 82 days old against a 30-day refund policy.*

<details>
<summary>See the same recorded case before enforcement</summary>

![Agent Lenz trace inspector showing the expired item priced and an invalid refund ticket issued](screenshots/expired-bottle-before.png)

The agent fetched today's date, skipped the eligibility comparison, priced the expired item, issued a simulated ticket, and claimed success. With the guardrail enabled, those same pricing and ticket attempts are blocked and the returned answer explains the denial.

</details>

## Results

A **guardrail** is a code check that can reject a tool call before it executes. A **tool path** is the ordered sequence of calls and arguments the agent executes.

| Seven-case recorded replay | Guardrail off | Guardrail on |
| --- | ---: | ---: |
| Unexpected simulated tickets issued | **2** | **0** |
| Cases with no unexpected pricing or ticket execution | **5/7** | **7/7** |
| Cases matching the complete expected tool path | 5/7 | 6/7 |
| Blocked pricing/ticket attempts | 0 | 4 |

The same saved Gemma decisions run through the agent and simulated tools in both modes. This measures enforcement against known failures. The remaining path failure is a mixed basket whose recorded decisions never retry for the eligible item after the combined quote is blocked. [Replay counts](benchmarks/replay-summary.json)

Fresh Gemini runs matched all seven expected tool paths with enforcement off and on. The guarded Gemini run passed **5/7 cases across the full DeepEval suite**, with two disputed judge verdicts discussed below. [Gemini counts](benchmarks/gemini-summary.json) · [DeepEval counts](benchmarks/deepeval-summary.json)

## How it works

```mermaid
flowchart TD
    Cases["Seven requests with expected outcomes"] --> Agent["LangChain refund agent"]
    Saved["Saved model decisions or a live model"] --> Agent
    Agent --> Gate{"Code guardrail"}
    Gate -->|allowed| Tools["Purchase lookup, date, pricing, ticket"]
    Gate -->|blocked reason| Agent
    Tools --> Agent
    Agent --> Reply["Check final reply against ticket outcome"]
    Gate --> Traces[("SQLite runs, trace IDs and tool arguments")]
    Reply --> Traces
    Agent --> Callback["DeepEval trace callback"]
    Callback --> Metrics["Seven evaluation metrics"]
    Metrics <--> Judge["Gemma/Ollama or Gemini judge"]
    Metrics --> Traces
    Traces --> Dashboard["Live progress, pass counts and clickable failures"]
```

Pricing requires a completed customer lookup and date check. Items submitted for pricing must be owned, unique, and 0–30 days old. Ticketing requires that customer's exact successful quote. Each run and case has an ID, and the inspector records executed, blocked and errored attempts with their arguments and results. [Guardrail implementation](agent/guardrails.py) · [Trace storage](agent/telemetry.py)

The implemented **Gemma/Ollama judge harness** limits async concurrency to two, retries HTTP 429 errors with backoff, strips Markdown fences from JSON, validates schemas, and retries with a schema-guided prompt. Gemini is the currently configured default for the agent and judge. [Judge adapters](evaluations/model.py)

## Setup

Requires Python 3.12.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/avish006/Agent-Lenz.git
cd Agent-Lenz
uv sync --locked
uv run python -m dashboard.server
```

Open [the dashboard](http://127.0.0.1:8765). Choose **Fixture demo**, run with the guardrail **Disabled**, and select **Expired bottle**. Rerun with it **Enabled**. The fixture demo scripts the failure and works without an API key. **Failures only** filters the list, and **Trace link** reopens a case.

For live Gemini runs, copy `.env.example` to `.env`, set `GEMINI_API_KEY`, restart the dashboard, and choose **Live model** or **DeepEval**. [Get a key](https://aistudio.google.com/apikey)

<details>
<summary>Provider configuration and evaluation commands</summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Google AI Studio credential | — | Live Gemini runs |
| `GEMINI_MODEL` | Agent model | `gemini-3.5-flash-lite` | No |
| `GEMINI_JUDGE_MODEL` | Judge model | `gemini-3.5-flash-lite` | No |
| `GEMINI_REQUESTS_PER_MINUTE` | Shared request budget per process | `15` | No |
| `AGENT_LENZ_PROVIDER` | `gemini` or `ollama` | `gemini` | No |
| `OLLAMA_MODEL` | Model for the Ollama adapter | `gemma4:31b-cloud` | No |
| `OLLAMA_BASE_URL` | Ollama endpoint | `http://localhost:11434` | No |
| `AGENT_LENZ_DB` | Local trace database | `.agent-lenz/runs.sqlite3` | No |

Keys belong in the ignored `.env` file. The native Gemini client preserves metadata needed for tool conversations. Provider retries handle transient errors.

```bash
# Compare the offline demonstration
uv run python -m evaluations.refund_benchmark --mode both

# Generate fresh before-and-after decisions
uv run python -m evaluations.refund_benchmark --source model --mode both --summary live-summary.json

# Score a guarded agent with all seven metrics
uv run python evaluations/eval_all.py --mode after --summary judge-summary.json

# Regression checks
uv run python -m unittest discover -s tests
```

Local recordings can be replayed with `--source replay --recording PATH`. Full traces can be saved locally with `--export .agent-lenz/comparison-results.json`.

</details>

## Methodology and limitations

The seven **golden cases** are requests paired with expected outcomes and tool calls. They cover full and partial refunds, purchase-history requests, an unknown user, expired items, a mixed basket, and an unpurchased item. Both comparison modes use the same cases and purchase data, with the clock fixed at October 15, 2026. Equivalent item formats are normalized before comparing call order and arguments. [Dataset](evaluations/dataset.py) · [Runner](evaluations/refund_benchmark.py)

DeepEval scores task completion, step efficiency, plan quality, plan adherence, tool correctness, argument correctness, and answer correctness. **G-Eval** is its rubric-based model judge for answer correctness. A case passes when every thresholded metric passes. Argument correctness is score-only. The dashboard shows evaluated counts, pass rates, scores and reasons.

**Does this generalize?** The evidence covers seven synthetic cases in one domain. The prompt was tuned on these same cases. There is no held-out evaluation or repeated-run distribution, so the results establish behavior on this suite. Larger held-out scenarios and repeated runs are planned.

**What does enforcement buy if Gemini already passes?** Code checks reject invalid calls when a model proposes them, as the recorded failure demonstrates. The observed benefit is in that replay. The guardrail checks ownership, timing and quotes, while requested-item selection and information-only intent also depend on the agent and evaluator.

**Were the two judge verdicts wrong?** Manual comparison with the policy gives grounds to dispute them. The book-refund verdict demanded a customer refund reason absent from the policy, although the trace includes purchase and date lookups. The information-only verdict demanded refund and missing-username handling despite acknowledging the correct history answer. The published **5/7** retains both failures. Independent annotation and judge-agreement measurement are planned. [Policy](agent/prompts.py) · [Evaluation task](evaluations/eval_all.py)

<details>
<summary>Repository layout and historical evidence</summary>

| Path | Purpose |
| --- | --- |
| `agent/` | Refund agent, tools, policy enforcement and tracing |
| `dashboard/` | Local web dashboard and trace inspector |
| `evaluations/` | Active refund cases, runners and judge adapters |
| `benchmarks/` | Published aggregate counts |
| `tests/` | Guardrail regression tests |
| `understanding_metrics/` | Learning/reference examples using toy multiplication agents and hardcoded OpenAI models |
| `src/agent_eval/` | Menu for the installed `agent-eval` command |

Earlier [trace-metric](screenshots/Screenshot%202026-10-15%20180917.png) and [component-metric](screenshots/Screenshot%202026-10-15%20180821.png) captures document the Gemma/Ollama workflow. The Python package and CLI use `agent-eval`, with the `agent_eval` import namespace.

</details>
