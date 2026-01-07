from functools import wraps
from contextlib import contextmanager
from server.db.base import SessionLocal
from sqlalchemy.orm import Session
@contextmanager
def session_scope() -> Session:
    session = SessionLocal() # 创建会话
    try:
        yield session  # 返回一个可以迭代的生成器
        session.commit() # 提交事务
    except:
        session.rollback() # 回滚事务,即撤销未提交的事务,确保数据一致性
        raise
    finally:
        session.close() # 关闭会话,释放资源

def with_session(f):
    @wraps(f) # 将原始函数的一些属性复制到装饰器内部的函数wrapper上
    def wrapper(*args, **kwargs):
        # 执行数据库操作
        with session_scope() as session:
            try:
                result = f(session, *args, **kwargs)
                session.commit()
                return result
            except:
                session.rollback()
                raise

    return wrapper # 在调用被@with_session装饰的函数时,实际上在调用wrapper()函数

def get_db() -> SessionLocal:
    db = SessionLocal() # 创建数据库会话
    try:
        yield db # 提供数据库会话给调用者,调用者可以继续使用这个会话进行数据库操作
    finally:
        db.close() # 关闭数据库

def get_db0() -> SessionLocal:
    db = SessionLocal()
    return db