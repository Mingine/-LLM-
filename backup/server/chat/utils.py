from pydantic import BaseModel, Field
from langchain.prompts.chat import ChatMessagePromptTemplate
from typing import List, Tuple, Dict, Union
class History(BaseModel):
    role: str = Field(...)
    content: str = Field(...)

    # 将对话历史内容转换为元组,格式为(角色,内容),其中,如果角色是"assistant",则转换为"ai",否则返回"human"
    def to_msg_tuple(self):
        return "ai" if self.role=="assistant" else "human", self.content

    def to_msg_template(self, is_raw=True) -> ChatMessagePromptTemplate:
        # 映射角色名称
        role_maps = {
            "ai": "assistant",
            "human": "user",
        }
        role = role_maps.get(self.role, self.role)
        # 根据is_raw参数确定是否在内容前后添加{% raw %}和{% endraw %}
        if is_raw:
            content = "{% raw %}" + self.content + "{% endraw %}"
        else:
            content = self.content

        # 创建聊天模型的Prompt模板
        return ChatMessagePromptTemplate.from_template(
            content,
            "jinja2",
            role=role,
        )

    @classmethod  # 将from_data()方法声明为类方法,该方法用于使用不同类型的数据(List, Tuple, Dict)创建History类的实例
    def from_data(cls, h: Union[List, Tuple, Dict]) -> "History":
        if isinstance(h, (list,tuple)) and len(h) >= 2:
            h = cls(role=h[0], content=h[1])
        elif isinstance(h, dict):
            h = cls(**h)

        return h