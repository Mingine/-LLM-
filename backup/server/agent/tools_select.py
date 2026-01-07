from langchain.tools import Tool
from server.agent.tools import *

tools = [
    Tool.from_function(
        func=cm_herb_recognition,
        name="cm_herb_recognition",
        description="Use this tool to identify the herb in the image",
        args_schema=RecognitionInput,
    ),
]

tool_names = [tool.name for tool in tools]