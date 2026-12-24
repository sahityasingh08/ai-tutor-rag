import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Hosted mode uses Vercel AI Gateway; otherwise Ollama is used
ON_VERCEL = bool(os.getenv("VERCEL"))  # Vercel sets this itself
AI_URL = "https://ai-gateway.vercel.sh/v1"
AI_TOKEN = os.getenv("AI_GATEWAY_API_KEY") or os.getenv("VERCEL_OIDC_TOKEN", "")
HOSTED = ON_VERCEL or bool(AI_TOKEN)

if HOSTED:
    EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "meta/llama-3.1-8b")
    DOC_PREFIX = QUERY_PREFIX = ""  # this embedding model needs no prefixes
else:
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1" # offline dry-run for tests
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.63"))  # below this => "not in the chapter"
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.72"))  # below this => no diagram
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "4" if ON_VERCEL else "20"))  # Vercel limit: 4.5 MB
DATA_DIR = os.getenv("DATA_DIR", "/tmp/data" if ON_VERCEL else "data")  # only /tmp is writable there
SAMPLE_PDF = "Sound.pdf"  # chapter that is ready without an upload
