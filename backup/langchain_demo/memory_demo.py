print('************使用ConversationBufferWindowMemory×××××××××××××××××')
from langchain.memory import ConversationBufferWindowMemory
from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

openai_api_base = "http://localhost:8000/v1"
openai_api_key = "EMPTY"
model = ChatOpenAI(model_name="Qwen",
                  temperature=0,
                   openai_api_base=openai_api_base,
                   openai_api_key=openai_api_key)

system_template = '''你是青岛的一名出色的鲁菜厨师，现在正在网上回答来青岛旅游的游客的问题，你的回答需要满足以下要求:
1. 你的回答必须是中文
2. 回答限制在200个字以内
{chat_history}
'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{input}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

memory = ConversationBufferWindowMemory(memory_key="chat_history", k=3)
llm_chain = LLMChain(
    llm=model,
    prompt=chat_prompt,
    memory=memory,
    verbose=True
)

print(llm_chain.predict(input="请为我推荐一家合适的鲁菜菜馆"))

print(llm_chain.predict(input="请为我推荐这家餐厅中的菜品"))

print(llm_chain.predict(input="请告诉我青岛啤酒烤虾的具体做法"))

print(llm_chain.predict(input="我向你提问的第一个问题是什么？"))

print('×××××××××××××××××使用ConversationSummaryMemory×××××××××××××××××××')
from langchain.memory import ConversationSummaryMemory
from langchain.chains import ConversationChain
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

system_template = '''你是青岛的一名出色的鲁菜厨师，现在正在网上回答来青岛旅游的游客的问题，你的回答需要满足以下要求:
1. 你的回答必须是中文
2. 回答限制在200个字以内
{chat_history}
'''

system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{input}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

memory = ConversationSummaryMemory(memory_key="chat_history", llm=model)
conversation_with_summary = ConversationChain(
    llm=model,
    prompt=chat_prompt,
    memory=memory,
    verbose=True
)

print(conversation_with_summary.predict(input="请为我推荐一家合适的鲁菜菜馆"))

print(conversation_with_summary.predict(input="请为我推荐这家餐厅中的菜品"))

print(conversation_with_summary.predict(input="请告诉我葱烧海参的具体做法"))

print(conversation_with_summary.predict(input="我向你提问的第一个问题是什么？"))