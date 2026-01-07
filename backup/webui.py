import streamlit as st
from webui_pages.utils import *
from streamlit_option_menu import option_menu
from webui_pages.dialogue.dialogue import dialogue_page
import os
import sys
from server.utils import api_address
from webui_pages.knowledge_base.knowledge_base import knowledge_base_page
api = ApiRequest(base_url=api_address())
if __name__ == "__main__":
    is_lite = "lite" in sys.argv

    st.set_page_config(
        "小青中医",
        os.path.join("img", "caoyao.png"),
        initial_sidebar_state="expanded",
        layout="wide",
    )

    pages = {
        "小青中医助手": {
            "icon": "chat",
            "func": dialogue_page,
        },
        "中医知识库管理": {
            "icon": "hdd-stack",
            "func": knowledge_base_page,
        },
    }

    with st.sidebar:
        options = list(pages)
        icons = [x["icon"] for x in pages.values()]

        default_index = 0
        selected_page = option_menu(
            "",
            options=options,
            icons=icons,
            default_index=default_index
        )
    if selected_page in pages:
        pages[selected_page]["func"](api=api, is_lite=is_lite)

