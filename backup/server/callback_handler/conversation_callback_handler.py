from typing import Any, Dict, List
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import LLMResult
from server.db.repository import update_message
class ConversationCallbackHandler(BaseCallbackHandler):
    raise_error: bool = True

    def __init__(self, conversation_id: str, message_id: str, chat_type: str, query: str):
        self.conversation_id = conversation_id
        self.message_id = message_id
        self.chat_type = chat_type
        self.query = query
        self.start_at = None

    # 通过@property装饰器将always_verbose方法转化成一个只读的属性，无论verbose是否为True，都返回True，即使用详细模式，获得完整的信息输出
    @property
    def always_verbose(self) -> bool:
        return True

    # LLM开始运行时执行
    def on_llm_start(
            self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        pass

    # 在LLM响应后调用
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        answer = response.generations[0][0].text # 从LLM的响应消息中取出文本，即LLM的回答
        update_message(self.message_id, answer) # 更新指定的消息记录