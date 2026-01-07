from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import SentenceTransformerEmbeddings

openai_api_base = "http://localhost:8000/v1"
openai_api_key = "EMPTY"
model = ChatOpenAI(model_name="Qwen",
                  temperature=0,
                   openai_api_base=openai_api_base,
                   openai_api_key=openai_api_key)


# 文档加载
loader = TextLoader("note.txt")
# 将数据转成 document 对象
documents = loader.load()

# 文本拆分
text_splitter = CharacterTextSplitter(separator = "\n",chunk_size=300, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# 初始化本地部署的 embeddings 模型
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# 文档存储：将 document使用embeddings模型进行向量化处理，并临时存入 Chroma 向量数据库，用于后续匹配查询
docsearch = Chroma.from_documents(texts, embeddings)
index_count = docsearch._collection.count()
print('文档数量：',index_count)
# 先检索，后生成
qa = RetrievalQA.from_chain_type(llm=model, chain_type="stuff", retriever=docsearch.as_retriever(search_kwargs={"k": index_count}))

query = "萧炎在拍卖场争夺的斗技叫什么"
#query = "萧炎的老婆叫什么"
print(qa.run(query))