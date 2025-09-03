import streamlit as st
import openai
import json
import base64
from main import get_response
import copy

# 侧边栏
st.set_page_config(
    page_title="GraphFactory",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS样式
st.markdown("""
<style>
    .main .block-container {
        max-width: 95% !important;
        padding-bottom: 120px !important;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    div[data-testid="stHorizontalBlock"]:last-of-type {
        position: fixed !important;
        bottom: 20px !important;
        z-index: 1000 !important;
        background: white !important;
        padding: 20px !important;
        border-radius: 15px !important;
        box-shadow: 0px -4px 20px rgba(0, 0, 0, 0.15) !important;
        border: 1px solid #e0e0e0 !important;
        backdrop-filter: blur(10px) !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;

        left: 50% !important;
        transform: translateX(-50%) !important;
        width: 80% !important;
        max-width: 800px !important;
    }

    body[data-st-sidebar-opened="true"] div[data-testid="stHorizontalBlock"]:last-of-type {
        width: 75% !important;
        left: calc(var(--sidebar-width) + 2rem) !important;
        transform: none !important;
        justify-content: flex-start !important;
    }

    div[data-testid="stHorizontalBlock"]:last-of-type [data-testid="column"] {
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: stretch !important;
        height: 100% !important;
        margin: 0 !important;
        padding: 0 10px !important;
    }

    div[data-testid="stHorizontalBlock"]:last-of-type .stChatInput {
        width: 100% !important;
        max-width: 800px !important;
        margin: 0 !important;
        align-self: center !important;
    }
    div[data-testid="stHorizontalBlock"]:last-of-type .stChatInput > div {
        height: 54px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    .stChatMessage {
        margin-bottom: 10px !important;
    }

    .sidebar .stFileUploader {
        margin-bottom: 10px;
    }
    .sidebar .uploadedFile {
        margin: 5px 0;
        padding: 5px;
        background: #f0f2f6;
        border-radius: 5px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# 取用户提示词模板和系统提示词模板
user_prompt_path = "Prompt/UserPrompt.json"
system_prompt_path = "Prompt/SystemPrompt.json"
with open(user_prompt_path, 'r', encoding="utf8") as f:
    user_prompt = json.load(f)
with open(system_prompt_path, 'r', encoding="utf8") as f:
    system_prompt = json.load(f)
api_key = user_prompt['Convert']['api_key']
model_name = user_prompt['Convert']['model_name']
base_url = user_prompt['Convert']['base_url']

# 初始化OpenAI客户端
client = openai.OpenAI(api_key=api_key, base_url=base_url)


# 获取AI响应函数 - 修复文件读取问题
def get_ai_response_with_files(user_message, uploaded_files):
    try:
        messages = [
            {"role": "system", "content": system_prompt['Format Conversion Assistant']},
            {"role": "user", "content": []}
        ]

        if user_message:
            messages[1]["content"].append({"type": "text", "text": user_message})

        for file in uploaded_files:
            # 重置文件指针到开头
            file.seek(0)

            if file.type.startswith("image/"):
                # 图片文件直接编码为base64
                base64_image = base64.b64encode(file.read()).decode('utf-8')
                messages[1]["content"].append({
                    "type": "image_url",
                    "image_url": f"data:{file.type};base64,{base64_image}"
                })
            else:
                # 重置文件指针到开头
                file.seek(0)
                # 读取文件内容
                file_content = file.read().decode('utf-8', errors='ignore')
                messages[1]["content"].append({
                    "type": "text",
                    "text": f"文件名: {file.name}\n文件类型: {file.type}\n内容:\n{file_content}"
                })

        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=2000
        )
        question = response.choices[0].message.content
        response = get_response(question)
        return response
    except Exception as e:
        return f"调用AI接口时出错: {str(e)}"


# 修改会话状态初始化
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": system_prompt['Format Conversion Assistant']}]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 存储上传的文件内容到session state
if "uploaded_files_content" not in st.session_state:
    st.session_state.uploaded_files_content = {}

# 侧边栏内容
with st.sidebar:
    st.title("🤖 GraphFactory")
    st.markdown("---")
    st.markdown("### 📎 文件上传")
    uploaded_files = st.file_uploader(
        "选择文件",
        type=["txt", "csv"],
        accept_multiple_files=True,
        help="支持文本等文件",
        key="file_uploader"
    )

# 主界面内容
st.title("💬 GraphFactory")

# 显示聊天记录
for message in st.session_state.messages:
    if message["role"] == "system":
        continue
    with st.chat_message(message["role"]):
        if isinstance(message["content"], list):
            # 处理多模态消息
            for content in message["content"]:
                if content["type"] == "text":
                    st.markdown(content["text"])
                elif content["type"] == "image_url":
                    st.image(content["image_url"])
        else:
            st.markdown(message["content"])

# 固定底部输入区域
input_container = st.container()
with input_container:
    col1, _ = st.columns([1, 0.01])
    with col1:
        prompt = st.chat_input("请输入您的问题或上传文件后按回车发送...")

# 聊天逻辑
if prompt:
    user_message = prompt

    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(user_message)
        if uploaded_files:
            for file in uploaded_files:
                st.info(f"📎 已上传: {file.name}")

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("思考中...")

        # 复制文件对象以避免指针问题
        files_to_process = []
        for file in uploaded_files:
            # 创建文件副本
            import io

            file_copy = io.BytesIO(file.getvalue())
            file_copy.name = file.name
            file_copy.type = file.type
            files_to_process.append(file_copy)

        # 调用支持多模态的API
        response = get_ai_response_with_files(user_message, files_to_process)
        message_placeholder.markdown(response)

    # 更新聊天历史
    st.session_state.messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": user_message},
            *[{"type": "file", "name": f.name} for f in uploaded_files]
        ]
    })
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()