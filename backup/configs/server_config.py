from configs.model_config import LLM_DEVICE
HTTPX_DEFAULT_TIMEOUT = 300.0
OPEN_CROSS_DOMAIN = False
DEFAULT_BIND_HOST = "0.0.0.0"
FSCHAT_CONTROLLER = {
    "host": DEFAULT_BIND_HOST,
    "port": 20001,
    "dispatch_method": "shortest_queue",
}
FSCHAT_MODEL_WORKERS = {
    "default": {
        "host": DEFAULT_BIND_HOST,
        "port": 20002,
        "device": LLM_DEVICE,
    },
    "chatglm3-6b": {
        "device": "cuda",
    },
}
FSCHAT_OPENAI_API = {
    "host": DEFAULT_BIND_HOST,
    "port": 20000,
}
API_SERVER = {
    "host": DEFAULT_BIND_HOST,
    "port": 7861,
}
WEBUI_SERVER = {
    "host": DEFAULT_BIND_HOST,
    "port": 8501,
}