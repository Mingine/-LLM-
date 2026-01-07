from configs import DEFAULT_KNOWLEDGE_BASE,KB_ROOT_PATH,EMBEDDING_MODEL, DEFAULT_VS_TYPE
from server.knowledge_base.kb_service.base import KBServiceFactory
from server.db.base import Base, engine
from server.db.models.knowledge_base_model import KnowledgeBaseModel
from server.db.session import with_session
import os
def create_tables():
    Base.metadata.create_all(bind=engine)

@with_session
def create_kb_to_db(session, kb_info=None):
    kb = KnowledgeBaseModel(kb_name=DEFAULT_KNOWLEDGE_BASE, kb_info=kb_info, vs_type=DEFAULT_VS_TYPE, embed_model=EMBEDDING_MODEL)
    session.add(kb)

if __name__ == "__main__":
    create_tables()
    create_kb_to_db()
    kb_path = os.path.join(KB_ROOT_PATH,DEFAULT_KNOWLEDGE_BASE)
    content_path = os.path.join(kb_path,'content')
    if not os.path.exists(content_path):
        os.makedirs(content_path)

