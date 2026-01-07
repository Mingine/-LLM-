MODEL_ROOT_PATH = "/root/autodl-tmp/CM_Chat/models"
LLM_MODELS = ['Qwen-7B-CM']
LLM_DEVICE = "cuda"
HISTORY_LEN = 3
MAX_TOKENS = 2048
TEMPERATURE = 0.7

EMBEDDING_MODEL = "bge-large-zh-v1.5"
EMBEDDING_DEVICE = "auto"

RERANKER_MODEL = "bge-reranker-large"
USE_RERANKER = True
RERANKER_MAX_LENGTH = 1024

MODEL_PATH = {
    "embed_model": {
        "bge-base-zh-v1.5": "BAAI/bge-base-zh-v1.5",
        "bge-large-zh-v1.5": "BAAI/bge-large-zh-v1.5",
    },
    "llm_model": {
        "chatglm3-lora": "chatglm3-lora",
        "Qwen-7B-CM": "Qwen-7B-CM",
        "Qwen-1_8B-CM": "Qwen-1_8B-CM",
    },
    "reranker": {
        "bge-reranker-large": "BAAI/bge-reranker-large",
    }
}

Agent_MODEL = None
SUPPORT_AGENT_MODEL = [
    "Qwen",
]