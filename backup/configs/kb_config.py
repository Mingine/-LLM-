import os
KB_ROOT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge_base")
if not os.path.exists(KB_ROOT_PATH):
    os.mkdir(KB_ROOT_PATH)
# 数据库默认存储路径。
DB_ROOT_PATH = os.path.join(KB_ROOT_PATH, "info.db")
SQLALCHEMY_DATABASE_URI = f"sqlite:///{DB_ROOT_PATH}"

NLTK_DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nltk_data")
PDF_OCR_THRESHOLD = (0.6, 0.6)

ZH_TITLE_ENHANCE = False
text_splitter_dict = {
    "ChineseRecursiveTextSplitter": {
        "source": "huggingface",
        "tokenizer_name_or_path": "",
    }
}
TEXT_SPLITTER_NAME = "ChineseRecursiveTextSplitter"
KB_INFO = {
    "知识库名称": "知识库介绍",
    "samples": "关于本项目issue的解答",
}
DEFAULT_KNOWLEDGE_BASE = "samples"
CHUNK_SIZE = 250
OVERLAP_SIZE = 50
VECTOR_SEARCH_TOP_K = 3
SCORE_THRESHOLD = 1.0
kbs_config = {
    "faiss": {},
    "chromadb": {}
}

DEFAULT_VS_TYPE = "faiss"
CACHED_VS_NUM = 1

CACHED_MEMO_VS_NUM = 10