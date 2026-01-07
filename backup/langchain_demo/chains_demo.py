from langchain.chat_models import ChatOpenAI
from langchain.chains import SimpleSequentialChain
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
openai_api_base = "http://localhost:8000/v1"
openai_api_key = "EMPTY"
model = ChatOpenAI(model_name="Qwen",
                  temperature=0.5,
                   openai_api_base=openai_api_base,
                   openai_api_key=openai_api_key)
system_template = '''你是一名出色的鲁菜厨师。'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{test}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

restaurant_chain = LLMChain(llm = model, prompt = chat_prompt)

print(restaurant_chain('请为我推荐一家位于青岛的著名鲁菜菜馆', return_only_outputs=True))

print(restaurant_chain.run('请为我推荐一家位于青岛的著名鲁菜菜馆'))

system_template = '''请在菜馆中为我的午饭推荐三道饭菜'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{test}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])
meal_chain = LLMChain(llm = model, prompt = chat_prompt)

system_template = '''请讲解这些饭菜的具体做法'''
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_template = '''{test}'''
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])
recipe_chain = LLMChain(llm = model, prompt = chat_prompt)

overall_chain = SimpleSequentialChain(chains=[restaurant_chain, meal_chain, recipe_chain], verbose = True)  #verbose开启提示符

review = overall_chain.run("请为我推荐一家位于青岛的著名鲁菜菜馆")