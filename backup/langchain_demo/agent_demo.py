from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMMathChain
from langchain.agents import initialize_agent, Tool

openai_api_base = "http://localhost:8000/v1"
openai_api_key = "EMPTY"
model = ChatOpenAI(model_name="Qwen",
                  temperature=0,
                   openai_api_base=openai_api_base,
                   openai_api_key=openai_api_key)


# 定义计算器过程
def calculate(query: str)->str:
    llm_math = LLMMathChain.from_llm(model, verbose=True)
    ans = llm_math.run(query)
    return ans


# 定义饭菜推荐过程
def recommend_meal(query:str)->str:
    return "葱烧海参"


# 初始化tools
math_tool = Tool(
    name='calculator',
    func=calculate,
    description='计算数学问题时请使用calculator工具'
)
meal_tool = Tool(
    name="recommend_meal",
    func=recommend_meal,
    description="当你被要求为顾客推荐饭菜时请用这个工具"
)

tools = [math_tool, meal_tool]

zero_shot_agent = initialize_agent(
    agent="zero-shot-react-description",
    tools=tools,
    llm=model,
    verbose=True,
    max_iterations=3
)

zero_shot_agent("请使用calculator工具，计算(4.5*2.1)**2.1?")
zero_shot_agent('中午不知道吃什么，请为我推荐')
