import streamlit as st
from webui_pages.utils import *
from streamlit_chatbox import *
from datetime import datetime
import os
import time
from configs import (TEMPERATURE, HISTORY_LEN, PROMPT_TEMPLATES)
import uuid
from typing import List, Dict
from server.knowledge_base.utils import LOADER_DICT

import re
def extract_image_path(text, image_extensions=['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'tif']):

    index = text.find('file://')
    if index != -1:
        text = text[index + len('file://'):]

    pattern = r'([\w\s./()-]*\.(' + '|'.join(re.escape(ext) for ext in image_extensions) + r'))'
    matches = re.findall(pattern, text)
    if matches:
        return matches[0][0]
    else:
        return None

chat_box = ChatBox(
    assistant_avatar=os.path.join(
        "img",
        "AI.jpg"
    ),

    user_avatar = os.path.join(
        "img",
        "usr.jpg"
    )
)
@st.cache_data
def upload_temp_docs(files, _api: ApiRequest) -> str:
    return _api.upload_temp_docs(files).get("data", {}).get("id")

# 返回消息历史
def get_messages_history(history_len: int, content_in_expander: bool = False) -> List[Dict]:

    def filter(msg):
        content = [x for x in msg["elements"] if x._output_method in ["markdown", "text"]]
        if not content_in_expander:
            content = [x for x in content if not x._in_expander]
        content = [x.content for x in content]

        return {
            "role": msg["role"],
            "content": "\n\n".join(content),
        }

    return chat_box.filter_history(history_len=history_len, filter=filter)


def dialogue_page(api: ApiRequest, is_lite: bool = False):
    st.session_state.setdefault("conversation_ids", {})
    st.session_state["conversation_ids"].setdefault(chat_box.cur_chat_name, uuid.uuid4().hex)
    default_model = api.get_default_llm_model()[0]

    # 初始化会话,并弹出欢迎消息
    if not chat_box.chat_inited:
        st.toast(
            f"欢迎来到 [`小青中医`]! \n\n"
            f"当前运行的模型`{default_model}`, 您可以开始提问了."
        )
        chat_box.init_session()

    # 侧边栏操作
    with st.sidebar:
        conv_names = chat_box.get_chat_names()
        name = None
        # 设置新建对话和删除对话按钮
        cols = st.columns(2)
        if cols[0].button(
                "新建对话",
                use_container_width=True,
        ):

            if not name:
                i = 1
                while True:
                    name = f"会话{i}"
                    if name not in conv_names:
                        break
                    i += 1
            if name in st.session_state["conversation_ids"]:
                st.error(f"该会话名称 “{name}” 已存在")
                time.sleep(1)
            else:
                st.session_state["conversation_ids"][name] = uuid.uuid4().hex
                st.session_state["cur_conv_name"] = name

        if cols[1].button(
            "删除对话",
            use_container_width=True,
        ):
            name = st.session_state.get("cur_conv_name")
            if len(conv_names) == 1:
                st.error("这是最后一个对话,无法删除")
                time.sleep(1)
            elif name not in st.session_state["conversation_ids"]:
                st.error(f"无效的会话名称{name}?")
                time.sleep(1)
            else:
                st.session_state["conversation_ids"].pop(name, None)
                chat_box.del_chat_name(name)
                st.session_state["cur_conv_name"] =""
        # 多会话
        conv_names = list(st.session_state["conversation_ids"].keys())
        index = 0
        if st.session_state.get("cur_conv_name") in conv_names:
            index = conv_names.index(st.session_state.get("cur_conv_name"))
        conversation_name = st.selectbox("当前会话：", conv_names, index=index)
        chat_box.use_chat_name(conversation_name)
        conversation_id = st.session_state["conversation_ids"][conversation_name]
        st.session_state["cur_conv_name"] = conversation_name

        # 选择中医模型
        def on_llm_change():
            if llm_model:
                st.session_state["prev_llm_model"] = llm_model
                st.session_state["cur_llm_model"] = st.session_state.llm_model

        def llm_model_format_func(x):
            if x in running_models:
                return f"{x} (Running)"
            return x

        running_models = list(api.list_running_models())
        available_models = []
        config_models = api.list_config_models()
        if not is_lite:
            for k, v in config_models.get("local", {}).items():
                if (v.get("model_path_exists")
                        and k not in running_models):
                    available_models.append(k)
        llm_models = running_models + available_models
        cur_llm_model = st.session_state.get("cur_llm_model", default_model)
        if cur_llm_model in llm_models:
            index = llm_models.index(cur_llm_model)
        else:
            index = 0
        llm_model = st.selectbox("中医模型库：",
                                 llm_models,
                                 index,
                                 format_func=llm_model_format_func,
                                 on_change=on_llm_change,
                                 key="llm_model",
                                 )
        if (st.session_state.get("prev_llm_model") != llm_model
                and not is_lite
                and llm_model not in running_models):
            with st.spinner(f"正在加载模型： {llm_model}，请勿进行操作或刷新页面"):
                prev_model = st.session_state.get("prev_llm_model")
                r = api.change_llm_model(prev_model, llm_model)
                if msg := api.check_error_msg(r):
                    st.error(msg)
                elif msg := api.check_success_msg(r):
                    st.success(msg)
                    st.session_state["prev_llm_model"] = llm_model


        def on_mode_change():
            mode = st.session_state.dialogue_mode
            text = f"已切换到 {mode} 模式。"
            if mode == "中医药知识问答":
                cur_kb = st.session_state.get("selected_kb")
                if cur_kb:
                    text = f"{text} 当前知识库： `{cur_kb}`。"
            st.toast(text)

        dialogue_modes = ["中医问诊",
                          "中医药知识问答",
                          "中医文献问答",
                          "中医Agent"
                          ]
        dialogue_mode = st.selectbox("请选择服务模式：",
                                     dialogue_modes,
                                     index=0,
                                     on_change=on_mode_change,
                                     key="dialogue_mode",
                                     )

        def on_kb_change():
            st.toast(f"已加载知识库： {st.session_state.selected_kb}")

        from configs import DEFAULT_KNOWLEDGE_BASE,VECTOR_SEARCH_TOP_K,SCORE_THRESHOLD
        if dialogue_mode == "中医药知识问答":
            with st.expander("知识库配置", True):
                kb_list = api.list_knowledge_bases()
                index = 0
                if DEFAULT_KNOWLEDGE_BASE in kb_list:
                    index = kb_list.index(DEFAULT_KNOWLEDGE_BASE)
                selected_kb = st.selectbox(
                    "请选择知识库：",
                    kb_list,
                    index=index,
                    on_change=on_kb_change,
                    key="selected_kb",
                )
                kb_top_k = st.number_input("匹配知识条数：", 1, 20, VECTOR_SEARCH_TOP_K)

                ## Bge 模型会超过1
                score_threshold = st.slider("知识匹配分数阈值：", 0.0, 2.0, float(SCORE_THRESHOLD), 0.01)

        elif dialogue_mode == "中医文献问答":
            from server.knowledge_base.utils import LOADER_DICT
            with st.expander("文件对话配置", True):
                files = st.file_uploader("上传文献：",
                                         [i for ls in LOADER_DICT.values() for i in ls],
                                         accept_multiple_files=True,
                                         )
                if st.button("开始上传", disabled=len(files) == 0):
                    st.session_state["file_chat_id"] = upload_temp_docs(files, api)

                kb_top_k = st.number_input("匹配知识条数：", 1, 20, VECTOR_SEARCH_TOP_K)

                ## Bge 模型会超过1
                score_threshold = st.slider("知识匹配分数阈值：", 0.0, 2.0, float(SCORE_THRESHOLD), 0.01)

        # 创建滑动条,可以通过拖动滑动条设置温度参数,范围从0.0到2.0
        temperature = st.slider("Temperature：", 0.0, 2.0, TEMPERATURE, 0.05)
        # 创建滑动条,可以通过拖动滑动条设置历史对话轮数,范围从0到20
        history_len = st.slider("历史对话轮数：", 0, 20, HISTORY_LEN)
    # 输出对话消息
    chat_box.output_messages()
    chat_input_placeholder = "请输入问题，换行请使用Shift+Enter。 "

    # 反馈用户评价结果
    def on_feedback(
            feedback,
            message_id: str = "",
            history_index: int = -1,
    ):
        reason = feedback["text"]
        score_int = chat_box.set_feedback(feedback=feedback, history_index=history_index)
        api.chat_feedback(message_id=message_id,
                          score=score_int,
                          reason=reason)
        st.session_state["need_rerun"] = True

    feedback_kwargs = {
        "feedback_type": "thumbs",
        "optional_text_label": "欢迎反馈您打分的理由",
    }

    # 接收用户输入,并根据用户指定的历史对话轮数获取历史消息,调用chat_chat()函数,向/chat/chat接口发送post请求,请求LLM回答
    if prompt := st.chat_input(chat_input_placeholder, key="prompt"):
        history = get_messages_history(history_len)
        chat_box.user_say(prompt)
        if dialogue_mode =='中医Agent':
            img_path = extract_image_path(prompt)
            if img_path is not None:
                st.image(img_path)
        if dialogue_mode == "中医问诊":
            chat_box.ai_say("正在诊断...")
            text = ""
            message_id = ""
            r = api.chat_chat(prompt,
                            history=history,
                            conversation_id=conversation_id,
                            model=llm_model,
                            temperature=temperature)
            # 解析响应消息,如果调用接口调用出现错误,则返回错误信息,并结束;调用成功,则输出回答结果
            for t in r:
                if error_msg := api.check_error_msg(t):
                    st.error(error_msg)
                    break
                text += t.get("text", "")
                chat_box.update_msg(text)
                message_id = t.get("message_id", "")

            metadata = {
                "message_id": message_id,
            }
            chat_box.update_msg(text, streaming=False, metadata=metadata)  # 更新最终的字符串，去除光标
            # 展示用户评价标签
            chat_box.show_feedback(**feedback_kwargs,
                                key=message_id,
                                on_submit=on_feedback,
                                kwargs={"message_id": message_id, "history_index": len(chat_box.history) - 1})

        elif dialogue_mode == "中医药知识问答":
            chat_box.ai_say([
                f"正在查询知识库 `{selected_kb}` ...",
                Markdown("...", in_expander=True, title="知识库匹配结果", state="complete"),
            ])
            text = ""
            for d in api.knowledge_base_chat(prompt,
                                                knowledge_base_name=selected_kb,
                                                top_k=kb_top_k,
                                                score_threshold=score_threshold,
                                                history=history,
                                                model=llm_model,
                                                temperature=temperature):
                if error_msg := api.check_error_msg(d):  # check whether error occured
                    st.error(error_msg)
                elif chunk := d.get("answer"):
                    text += chunk
                    chat_box.update_msg(text, element_index=0)
            chat_box.update_msg(text, element_index=0, streaming=False)
            chat_box.update_msg("\n\n".join(d.get("docs", [])), element_index=1, streaming=False)

        elif dialogue_mode == "中医文献问答":
            if st.session_state["file_chat_id"] is None:
                st.error("请先上传文件再进行对话")
                st.stop()
            chat_box.ai_say([
                f"正在查询文件 `{st.session_state['file_chat_id']}` ...",
                Markdown("...", in_expander=True, title="文件匹配结果", state="complete"),
            ])
            text = ""
            for d in api.file_chat(prompt,
                                    knowledge_id=st.session_state["file_chat_id"],
                                    top_k=kb_top_k,
                                    score_threshold=score_threshold,
                                    history=history,
                                    model=llm_model,
                                    temperature=temperature):
                if error_msg := api.check_error_msg(d):  # check whether error occured
                    st.error(error_msg)
                elif chunk := d.get("answer"):
                    text += chunk
                    chat_box.update_msg(text, element_index=0)
            chat_box.update_msg(text, element_index=0, streaming=False)
            chat_box.update_msg("\n\n".join(d.get("docs", [])), element_index=1, streaming=False)

        elif dialogue_mode == "中医Agent":
            from configs import SUPPORT_AGENT_MODEL
            if not any(agent in llm_model for agent in SUPPORT_AGENT_MODEL):
                chat_box.ai_say([
                    f"正在思考... \n\n <span style='color:red'>该模型并没有进行Agent对齐，请更换支持Agent的模型获得更好的体验！</span>\n\n\n",
                    Markdown("...", in_expander=True, title="思考过程", state="complete"),

                ])
            else:
                chat_box.ai_say([
                    f"正在思考...",
                    Markdown("...", in_expander=True, title="思考过程", state="complete"),

                ])
            text = ""
            ans = ""
            for d in api.agent_chat(prompt,
                                    history=history,
                                    model=llm_model,
                                    temperature=temperature,
                                    ):
                try:
                    d = json.loads(d)
                except:
                    pass
                if error_msg := api.check_error_msg(d):  # check whether error occured
                    st.error(error_msg)
                if chunk := d.get("answer"):
                    text += chunk
                    chat_box.update_msg(text, element_index=1)
                if chunk := d.get("final_answer"):
                    ans += chunk
                    chat_box.update_msg(ans, element_index=0)
                if chunk := d.get("tools"):
                    text += "\n\n".join(d.get("tools", []))
                    chat_box.update_msg(text, element_index=1)
            chat_box.update_msg(ans, element_index=0, streaming=False)
            chat_box.update_msg(text, element_index=1, streaming=False)
    # 重新运行
    if st.session_state.get("need_rerun"):
        st.session_state["need_rerun"] = False
        st.rerun()

    # 侧边栏操作,设置"清空对话"和"导出记录"按钮.
    now = datetime.now()
    with st.sidebar:

        cols = st.columns(2)
        export_btn = cols[0]
        if cols[1].button(
                "清空对话",
                use_container_width=True,
        ):
            chat_box.reset_history()
            st.rerun()

    export_btn.download_button(
        "导出记录",
        "".join(chat_box.export2md()),
        file_name=f"{now:%Y-%m-%d %H.%M}_对话记录.md",
        mime="text/markdown",
        use_container_width=True,
    )