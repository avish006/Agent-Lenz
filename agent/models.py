import os
import sys
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

provider = os.getenv("AGENT_LENZ_PROVIDER", "gemini").lower()
gemini_limiter = InMemoryRateLimiter(
    requests_per_second=float(os.getenv("GEMINI_REQUESTS_PER_MINUTE", "15")) / 60,
    check_every_n_seconds=0.1, max_bucket_size=1,
)


def gemini_api_key():
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY in .env before running a live Gemini evaluation.")
    return key


def make_gemini_model(model_name=None, max_tokens=1024):
    return ChatGoogleGenerativeAI(
        model=model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        # Offline fixture runs construct the graph without calling the API.
        api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "not-configured",
        vertexai=False,
        max_tokens=max_tokens, timeout=30, max_retries=2, rate_limiter=gemini_limiter,
    )


if provider == "gemini":
    model = make_gemini_model()
elif provider == "ollama":
    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
else:
    raise ValueError("AGENT_LENZ_PROVIDER must be gemini or ollama.")
