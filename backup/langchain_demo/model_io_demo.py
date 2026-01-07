from langchain.chat_models import ChatOpenAI
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
openai_api_base = "http://localhost:8000/v1"
openai_api_key = "EMPTY"

model = ChatOpenAI(model_name="Qwen",
                  temperature=0.5,
                   openai_api_base=openai_api_base,
                   openai_api_key=openai_api_key)

# 创建System角色
system_template = '''你是一名出色的鲁菜厨师。'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)

# 用户作为Human提出问题
human_template = "{test}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

# 创建提示词模板
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

chat_test=chat_prompt.format(test="请为我推荐午饭饭菜")

print('-----------------构建的提示词------------------')
print(chat_test)

print('-----------------LLM模型回答结果------------------')
llm_output = model.invoke(chat_test).content
print(llm_output)