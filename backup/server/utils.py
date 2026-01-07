from typing import Literal
def detect_device() -> Literal["cuda", "cpu"]:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except:
        pass
    return "cpu"
from configs import LLM_DEVICE
def llm_device(device: str = None) -> Literal["cuda",  "cpu"]:
    device = device or LLM_DEVICE
    if device not in ["cuda",  "cpu"]:
        device = detect_device()
    return device


from pathlib import Path
from configs import MODEL_PATH, MODEL_ROOT_PATH
from typing import Optional


def get_model_path(model_name: str) -> Optional[str]:
    paths = {}
    for v in MODEL_PATH.values():
        paths.update(v)

    if path_str := paths.get(model_name):  # 以 "chatglm-6b": "THUDM/chatglm-6b" 为例，支持下面几种情况的路径
        path = Path(path_str)
        if path.is_dir():  # 任意绝对路径
            return str(path)

        root_path = Path(MODEL_ROOT_PATH)
        if root_path.is_dir():
            path = root_path / model_name
            if path.is_dir():  # {MODEL_ROOT_PATH}/chatglm-6b
                return str(path)
            path = root_path / path_str
            if path.is_dir():  # {MODEL_ROOT_PATH}/THUDM/chatglm-6b
                return str(path)
            path = root_path / path_str.split("/")[-1]
            if path.is_dir():  # {MODEL_ROOT_PATH}/chatglm-6b
                return str(path)
        return path_str

from configs import FSCHAT_MODEL_WORKERS
import os
def get_model_worker_config(model_name: str = None) -> dict:
    config = FSCHAT_MODEL_WORKERS.get("default", {}).copy()
    config.update(FSCHAT_MODEL_WORKERS.get(model_name, {}).copy())
    if model_name in MODEL_PATH["llm_model"]:
        path = get_model_path(model_name)
        config["model_path"] = path
        if path and os.path.isdir(path):
            config["model_path_exists"] = True
        config["device"] = llm_device(config.get("device"))
    return config

def torch_gc():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        ...

def fschat_controller_address() -> str:
    from configs.server_config import FSCHAT_CONTROLLER
    host = FSCHAT_CONTROLLER["host"]
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = FSCHAT_CONTROLLER["port"]
    return f"http://{host}:{port}"

from configs import LLM_MODELS
def fschat_model_worker_address(model_name: str = LLM_MODELS[0]) -> str:
    if model := get_model_worker_config(model_name):
        host = model["host"]
        if host == "0.0.0.0":
            host = "127.0.0.1"
        port = model["port"]
        return f"http://{host}:{port}"
    return ""

def fschat_openai_api_address() -> str:
    from configs.server_config import FSCHAT_OPENAI_API
    host = FSCHAT_OPENAI_API["host"]
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = FSCHAT_OPENAI_API["port"]
    return f"http://{host}:{port}/v1"

from server.minx_chat_openai import MinxChatOpenAI
from langchain.chat_models import ChatOpenAI
from typing import Callable,Any,List
def get_ChatOpenAI(
        model_name: str,
        temperature: float,
        max_tokens: int = None,
        streaming: bool = True,
        callbacks: List[Callable] = [],
        verbose: bool = True,
        **kwargs: Any,
) -> ChatOpenAI:
    config = get_model_worker_config(model_name)
    # 设置分词器
    ChatOpenAI._get_encoding_model = MinxChatOpenAI.get_encoding_model
    model = ChatOpenAI(
        streaming=streaming,
        verbose=verbose,
        callbacks=callbacks,
        openai_api_key=config.get("api_key", "EMPTY"),
        openai_api_base=config.get("api_base_url", fschat_openai_api_address()),
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs
    )
    return model

import logging
from typing import Awaitable
import asyncio
from configs import logger,log_verbose
async def wrap_done(fn: Awaitable, event: asyncio.Event):
    try:
        await fn
    except Exception as e:
        logging.exception(e)
        msg = f"Caught exception: {e}"
        logger.error(f'{e.__class__.__name__}: {msg}',
                     exc_info=e if log_verbose else None)
    finally:
        event.set()

def get_prompt_template(type: str, name: str) -> Optional[str]:
    from configs import prompt_config
    import importlib
    importlib.reload(prompt_config)
    return prompt_config.PROMPT_TEMPLATES[type].get(name)


import pydantic
from pydantic import BaseModel
from typing import Any


class BaseResponse(BaseModel):
    code: int = pydantic.Field(200, description="API status code")
    msg: str = pydantic.Field("success", description="API status message")
    data: Any = pydantic.Field(None, description="API data")

    # 内部类，用于为响应模型提供配置信息
    class Config:
        schema_extra = {
            "example": {
                "code": 200,
                "msg": "success",
            }
        }

from fastapi import FastAPI
def MakeFastAPIOffline(
        app: FastAPI,
        static_dir=Path(__file__).parent / "static",
        static_url="/static-offline-docs",
        docs_url: Optional[str] = "/docs",
        redoc_url: Optional[str] = "/redoc",
) -> None:
    from fastapi import Request
    from fastapi.openapi.docs import (
        get_redoc_html,
        get_swagger_ui_html,
        get_swagger_ui_oauth2_redirect_html,
    )
    from fastapi.staticfiles import StaticFiles
    from starlette.responses import HTMLResponse

    openapi_url = app.openapi_url  # openapi_url参数用于指定OpenAPI规范的JSON文件的路径
    swagger_ui_oauth2_redirect_url = app.swagger_ui_oauth2_redirect_url # 该参数用于指定oauth2的重定向路径

    # 从FastAPI实例中删除指定的原始路由
    def remove_route(url: str) -> None:
        index = None
        for i, r in enumerate(app.routes):
            if r.path.lower() == url.lower():
                index = i
                break
        if isinstance(index, int):
            app.routes.pop(index)

    # 将静态文件服务挂载到应用中
    app.mount(
        static_url,
        StaticFiles(directory=Path(static_dir).as_posix()),
        name="static-offline-docs",
    )
    # 重新定义Swagger UI页面样式
    if docs_url is not None:
        remove_route(docs_url)
        remove_route(swagger_ui_oauth2_redirect_url)

        @app.get(docs_url, include_in_schema=False)
        async def custom_swagger_ui_html(request: Request) -> HTMLResponse:
            root = request.scope.get("root_path")
            favicon = f"{root}{static_url}/caoyao.png"
            # 设置Swagger UI页面样式
            return get_swagger_ui_html(
                openapi_url=f"{root}{openapi_url}",
                title=app.title + " - Swagger UI",
                oauth2_redirect_url=swagger_ui_oauth2_redirect_url,
                swagger_js_url=f"{root}{static_url}/swagger-ui-bundle.js",
                swagger_css_url=f"{root}{static_url}/swagger-ui.css",
                swagger_favicon_url=favicon,
            )
        # 生成带有oauth2重定向的Swagger UI的HTML响应
        @app.get(swagger_ui_oauth2_redirect_url, include_in_schema=False)
        async def swagger_ui_redirect() -> HTMLResponse:
            return get_swagger_ui_oauth2_redirect_html()

    # 定义ReDoc页面样式
    if redoc_url is not None:
        remove_route(redoc_url)

        @app.get(redoc_url, include_in_schema=False)
        async def redoc_html(request: Request) -> HTMLResponse:
            root = request.scope.get("root_path")
            favicon = f"{root}{static_url}/caoyao.png"

            return get_redoc_html(
                openapi_url=f"{root}{openapi_url}",
                title=app.title + " - ReDoc",
                redoc_js_url=f"{root}{static_url}/redoc.standalone.js",
                with_google_fonts=False,
                redoc_favicon_url=favicon,
            )

import httpx
from typing import Union
from configs import HTTPX_DEFAULT_TIMEOUT
def get_httpx_client(
        use_async: bool = False,
        timeout: float = HTTPX_DEFAULT_TIMEOUT,
        **kwargs,
) -> Union[httpx.Client, httpx.AsyncClient]:

    # 不对本地地址使用代理
    default_proxies = {
        "all://127.0.0.1": None,
        "all://localhost": None,
    }
    # 对于FastChat部署的服务，不使用代理
    for x in [
        fschat_controller_address(),
        fschat_model_worker_address(),
        fschat_openai_api_address(),
    ]:
        host = ":".join(x.split(":")[:2])
        default_proxies.update({host: None})

    # 构造客户端
    kwargs.update(timeout=timeout, proxies=default_proxies)

    # 是否使用详细日志
    if log_verbose:
        logger.info(f'{get_httpx_client.__class__.__name__}:kwargs: {kwargs}')

    # 是否返回异步客户端
    if use_async:
        return httpx.AsyncClient(**kwargs)
    else:
        return httpx.Client(**kwargs)

def set_httpx_config(
        timeout: float = HTTPX_DEFAULT_TIMEOUT,
):
    import httpx
    import os
    httpx._config.DEFAULT_TIMEOUT_CONFIG.connect = timeout
    httpx._config.DEFAULT_TIMEOUT_CONFIG.read = timeout
    httpx._config.DEFAULT_TIMEOUT_CONFIG.write = timeout

    no_proxy = [x.strip() for x in os.environ.get("no_proxy", "").split(",") if x.strip()]
    no_proxy += [
        "http://127.0.0.1",
        "http://localhost",
    ]
    # do not use proxy for user deployed fastchat servers
    for x in [
        fschat_controller_address(),
        fschat_model_worker_address(),
        fschat_openai_api_address(),
    ]:
        host = ":".join(x.split(":")[:2])
        if host not in no_proxy:
            no_proxy.append(host)
    os.environ["NO_PROXY"] = ",".join(no_proxy)

def api_address() -> str:
    from configs.server_config import API_SERVER

    host = API_SERVER["host"]
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = API_SERVER["port"]
    return f"http://{host}:{port}"

def webui_address() -> str:
    from configs.server_config import WEBUI_SERVER

    host = WEBUI_SERVER["host"]
    port = WEBUI_SERVER["port"]
    return f"http://{host}:{port}"

from typing import Dict
def list_config_llm_models() -> Dict[str, Dict]:
    workers = FSCHAT_MODEL_WORKERS.copy()
    workers.pop("default", None)
    return {
        "local": MODEL_PATH["llm_model"].copy(),
        "worker": workers,
    }

def get_server_configs() -> Dict:
    _custom = {
        "controller_address": fschat_controller_address(),
        "openai_api_address": fschat_openai_api_address(),
        "api_address": api_address(),
    }
    return {**{k: v for k, v in locals().items() if k[0] != "_"}, **_custom}

from configs import EMBEDDING_DEVICE
def embedding_device(device: str = None) -> Literal["cuda",  "cpu"]:
    device = device or EMBEDDING_DEVICE
    if device not in ["cuda", "cpu"]:
        device = detect_device()
    return device

def list_embed_models() -> List[str]:
    return list(MODEL_PATH["embed_model"])

def load_local_embeddings(model: str = None, device: str = embedding_device()):
    from server.knowledge_base.kb_cache.base import embeddings_pool
    from configs import EMBEDDING_MODEL
    model = model or EMBEDDING_MODEL
    return embeddings_pool.load_embeddings(model=model, device=device)

from typing import Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
def run_in_thread_pool(
        func: Callable,
        params: List[Dict] = [],
) -> Generator:
    tasks = []
    with ThreadPoolExecutor() as pool:
        for kwargs in params:
            thread = pool.submit(func, **kwargs)
            tasks.append(thread)

        for obj in as_completed(tasks):
            yield obj.result()

class ListResponse(BaseResponse):
    data: List[str] = pydantic.Field(..., description="List of names")
    class Config:
        schema_extra = {
            "example": {
                "code": 200,
                "msg": "success",
                "data": ["doc1.docx", "doc2.pdf", "doc3.txt"],
            }
        }


from typing import Tuple
def get_temp_dir(id: str = None) -> Tuple[str, str]:

    from configs.basic_config import BASE_TEMP_DIR
    import tempfile

    if id is not None:  # 如果指定的临时目录已存在，直接返回
        path = os.path.join(BASE_TEMP_DIR, id)
        if os.path.isdir(path):
            return path, id

    path = tempfile.mkdtemp(dir=BASE_TEMP_DIR)
    return path, os.path.basename(path)


