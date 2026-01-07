
print('*****构造函数回调，在初始化链时显式设置StdOutCallbackHandler*****')
from langchain.callbacks import StdOutCallbackHandler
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

system_template = '''你需要根据用户的饮食需求推荐位于青岛的合适的餐厅。'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{input}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])
handler = StdOutCallbackHandler()
restaurant_chain = LLMChain(llm=model, prompt=chat_prompt, callbacks=[handler])
print(restaurant_chain.run(input='鲁菜'))