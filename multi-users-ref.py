import os
import streamlit as st
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader

# 환경변수 로드 (.env 파일에서 읽기 - 로컬 개발용)
load_dotenv()
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import SupabaseVectorStore
from typing import Any, List, Dict
from datetime import datetime
import logging
import re
import json
import requests
from supabase import create_client, Client

# LangSmith 추적 비활성화 (인증 오류 방지)
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
os.environ['LANGCHAIN_ENDPOINT'] = ''
os.environ['LANGCHAIN_API_KEY'] = ''

# 로깅 설정
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

log_filename = os.path.join(log_dir, f"multi_users_{datetime.now().strftime('%Y%m%d')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# HTTP 요청 로그 비활성화
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_openai").setLevel(logging.WARNING)

# Supabase 클라이언트 초기화 (Streamlit Cloud Secrets에서 읽기)
# 먼저 os.getenv에서 읽기 시도 (로컬 개발 환경 또는 환경변수)
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "") or os.getenv("SUPABASE_KEY", "")

# os.getenv에 없으면 st.secrets에서 읽기 시도 (Streamlit Cloud)
# 로컬에서는 secrets.toml 파일이 없을 수 있으므로 StreamlitSecretNotFoundError 처리
if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    try:
        # StreamlitSecretNotFoundError를 명시적으로 처리
        from streamlit.errors import StreamlitSecretNotFoundError
        try:
            if hasattr(st, 'secrets'):
                if not SUPABASE_URL:
                    SUPABASE_URL = st.secrets.get("SUPABASE_URL", "")
                if not SUPABASE_ANON_KEY:
                    SUPABASE_ANON_KEY = st.secrets.get("SUPABASE_ANON_KEY", "") or st.secrets.get("SUPABASE_KEY", "")
        except StreamlitSecretNotFoundError:
            # secrets 파일이 없는 경우 (로컬 개발) - 무시하고 계속 진행
            pass
        except (AttributeError, TypeError, KeyError):
            # 기타 예외 처리
            pass
    except ImportError:
        # StreamlitSecretNotFoundError를 임포트할 수 없는 경우 (구 버전 Streamlit)
        try:
            if hasattr(st, 'secrets'):
                if not SUPABASE_URL:
                    SUPABASE_URL = st.secrets.get("SUPABASE_URL", "")
                if not SUPABASE_ANON_KEY:
                    SUPABASE_ANON_KEY = st.secrets.get("SUPABASE_ANON_KEY", "") or st.secrets.get("SUPABASE_KEY", "")
        except Exception:
            # 모든 예외 무시 (로컬 개발 환경에서 secrets 파일이 없을 때)
            pass

if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    st.error("""
    **SUPABASE_URL과 SUPABASE_ANON_KEY를 Streamlit Cloud Secrets에 설정해주세요.**
    
    설정 방법:
    1. Streamlit Cloud 대시보드 → 앱 선택 → Settings → Secrets
    2. 아래 형식으로 입력:
    
    ```
    SUPABASE_URL = "https://your-project-id.supabase.co"
    SUPABASE_ANON_KEY = "your-anon-key-here"
    ```
    
    3. Save 버튼 클릭하여 저장
    """)
    st.stop()

supabase: Client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)

# 구분선 및 취소선 제거 함수
def remove_separators(text: str) -> str:
    """답변에서 구분선(---, ===, ___)과 취소선(~~텍스트~~)을 제거합니다."""
    if not text:
        return text
    # 취소선 마크다운 제거 (~~텍스트~~ -> 텍스트)
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    # 여러 줄에 걸친 구분선 제거 (공백 포함)
    text = re.sub(r'\n\s*-{3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*={3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*_{3,}\s*\n', '\n\n', text)
    # 단독 라인의 구분선 제거
    text = re.sub(r'^\s*-{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*={3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*_{3,}\s*$', '', text, flags=re.MULTILINE)
    # 연속된 빈 줄 정리 (최대 2개)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# LLM 모델 선택 함수
def get_llm(model_name: str, api_keys: Dict[str, str], temperature: float = 0.7) -> Any:
    """선택된 모델명에 따라 적절한 LLM 인스턴스를 반환합니다."""
    if model_name == "gpt-5.1":
        openai_key = api_keys.get("OPENAI_API_KEY")
        if not openai_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        os.environ["OPENAI_API_KEY"] = openai_key
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, streaming=True)
    elif model_name == "claude-sonnet-4-5":
        from langchain_anthropic import ChatAnthropic
        anthropic_key = api_keys.get("ANTHROPIC_API_KEY")
        if not anthropic_key:
            st.error("Anthropic API 키를 입력해주세요.")
            st.stop()
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
        return ChatAnthropic(model="claude-sonnet-4-5", temperature=temperature, streaming=True)
    elif model_name == "gemini-3-pro-preview":
        from langchain_google_genai import ChatGoogleGenerativeAI
        google_key = api_keys.get("GOOGLE_API_KEY")
        if not google_key:
            st.error("Google API 키를 입력해주세요.")
            st.stop()
        return ChatGoogleGenerativeAI(model="gemini-3-pro-preview", google_api_key=google_key, temperature=temperature)
    else:
        # 기본값: gpt-5.1
        openai_key = api_keys.get("OPENAI_API_KEY")
        if not openai_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        os.environ["OPENAI_API_KEY"] = openai_key
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, streaming=True)

# 세션 제목 생성 함수
def generate_session_title(first_question: str, first_answer: str, api_keys: Dict[str, str]) -> str:
    """첫 번째 질문과 답변을 기반으로 세션 제목을 생성합니다."""
    try:
        openai_key = api_keys.get("OPENAI_API_KEY")
        if not openai_key:
            return f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        os.environ["OPENAI_API_KEY"] = openai_key
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        prompt = f"""다음 질문과 답변을 요약하여 간결한 세션 제목을 만들어주세요.
        
질문: {first_question[:200]}
답변: {first_answer[:500]}

요구사항:
- 제목은 최대 50자 이내로 작성
- 질문의 핵심 주제를 반영
- 한국어로 작성
- 제목만 출력하고 설명은 하지 마세요"""
        
        response = llm.invoke(prompt)
        title = response.content.strip()
        # 따옴표나 불필요한 문자 제거
        title = re.sub(r'^["\']|["\']$', '', title)
        return title[:50] if title else "새 세션"
    except Exception as e:
        logger.error(f"세션 제목 생성 실패: {e}")
        return f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"

# 세션 저장 함수
def save_session_to_db(title: str, chat_history: List[Dict], user_id: str, session_id: int = None) -> int:
    """세션을 Supabase에 저장합니다."""
    try:
        if session_id is None:
            # 새 세션 생성
            result = supabase.table('sessions').insert({
                'title': title,
                'user_id': user_id,
                'created_at': datetime.now().isoformat()
            }).execute()
            session_id = result.data[0]['id']
        else:
            # 기존 세션 업데이트
            supabase.table('sessions').update({
                'title': title,
                'updated_at': datetime.now().isoformat()
            }).eq('id', session_id).eq('user_id', user_id).execute()
        
        # 기존 메시지 삭제 (업데이트 시)
        if session_id:
            supabase.table('session_messages').delete().eq('session_id', session_id).execute()
        
        # 메시지 저장
        messages_to_insert = []
        for msg in chat_history:
            messages_to_insert.append({
                'session_id': session_id,
                'role': msg['role'],
                'content': msg['content'],
                'created_at': datetime.now().isoformat()
            })
        
        if messages_to_insert:
            supabase.table('session_messages').insert(messages_to_insert).execute()
        
        return session_id
    except Exception as e:
        logger.error(f"세션 저장 실패: {e}")
        st.error(f"세션 저장 중 오류가 발생했습니다: {e}")
        return None

# 세션 로드 함수
def load_session_from_db(session_id: int, user_id: str) -> Dict:
    """Supabase에서 세션을 로드합니다."""
    try:
        # 세션 정보 가져오기 (user_id 확인)
        session_result = supabase.table('sessions').select('*').eq('id', session_id).eq('user_id', user_id).execute()
        if not session_result.data:
            return None
        
        session = session_result.data[0]
        
        # 메시지 가져오기
        messages_result = supabase.table('session_messages').select('*').eq('session_id', session_id).order('created_at').execute()
        
        chat_history = []
        for msg in messages_result.data:
            chat_history.append({
                'role': msg['role'],
                'content': msg['content']
            })
        
        return {
            'id': session['id'],
            'title': session['title'],
            'chat_history': chat_history
        }
    except Exception as e:
        logger.error(f"세션 로드 실패: {e}")
        st.error(f"세션 로드 중 오류가 발생했습니다: {e}")
        return None

# 세션 삭제 함수
def delete_session_from_db(session_id: int, user_id: str):
    """Supabase에서 세션을 삭제합니다."""
    try:
        # user_id 확인 후 삭제
        supabase.table('sessions').delete().eq('id', session_id).eq('user_id', user_id).execute()
        return True
    except Exception as e:
        logger.error(f"세션 삭제 실패: {e}")
        st.error(f"세션 삭제 중 오류가 발생했습니다: {e}")
        return False

# 세션 목록 가져오기
def get_all_sessions(user_id: str) -> List[Dict]:
    """사용자의 모든 세션 목록을 가져옵니다."""
    try:
        result = supabase.table('sessions').select('*').eq('user_id', user_id).order('updated_at', desc=True).execute()
        return result.data
    except Exception as e:
        logger.error(f"세션 목록 가져오기 실패: {e}")
        return []

# 페이지 설정
st.set_page_config(
    page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇",
    page_icon="📚",
    layout="wide"
)

# 초기 상태 설정
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "use_rag" not in st.session_state:
    st.session_state.use_rag = True

if "llm_model" not in st.session_state:
    st.session_state.llm_model = "gpt-5.1"

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

if "api_keys" not in st.session_state:
    st.session_state.api_keys = {
        "OPENAI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "GOOGLE_API_KEY": ""
    }

# CSS 스타일 (ref.py 참고)
st.markdown("""
<style>
/* 헤딩 스타일 */
h1 {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: #ff69b4 !important; /* 분홍색 */
}
h2 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: #ffd700 !important; /* 노랑색 */
}
h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #1f77b4 !important; /* 청색 */
}

/* 채팅 메시지 스타일 */
.stChatMessage {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
}

.stChatMessage p {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

/* 리스트 스타일 */
.stChatMessage ul, .stChatMessage ol {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

.stChatMessage li {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.3rem 0 !important;
}

/* 버튼 스타일 */
.stButton > button {
    background-color: #ff69b4 !important;
    color: white !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.5rem 1rem !important;
    font-weight: bold !important;
}

.stButton > button:hover {
    background-color: #ff1493 !important;
}
</style>
""", unsafe_allow_html=True)

# 제목 영역
st.markdown("""
<div style="margin-top: -3rem; margin-bottom: 1rem;">
""", unsafe_allow_html=True)

col_title, col_empty = st.columns([4, 1])

with col_title:
    st.markdown("""
    <div style="text-align: center; margin-top: 0.5rem; margin-bottom: 0.5rem;">
        <h1 style="font-size: 3rem; font-weight: bold; margin: 0; line-height: 1.2;">
            <span style="color: #1f77b4;">PDF 기반 멀티유저</span> 
            <span style="color: #ffd700;">멀티세션 RAG 챗봇</span>
        </h1>
    </div>
    """, unsafe_allow_html=True)

with col_empty:
    st.empty()

st.markdown("</div>", unsafe_allow_html=True)

# 사이드바 설정
with st.sidebar:
    # Supabase Auth 세션 확인
    try:
        current_session = supabase.auth.get_session()
        if current_session.session and st.session_state.user_id is None:
            # 세션이 있지만 세션 상태에 저장되지 않은 경우
            st.session_state.user_id = current_session.user.id
            st.session_state.user_email = current_session.user.email
    except Exception as e:
        # 세션이 없거나 만료된 경우
        if st.session_state.user_id:
            # 세션 상태에만 저장되어 있는 경우 초기화
            st.session_state.user_id = None
            st.session_state.user_email = None
    
    # 로그인 상태 확인
    if st.session_state.user_id is None:
        st.markdown('<h2 style="color: #1f77b4;">로그인 / 회원가입</h2>', unsafe_allow_html=True)
        
        login_email = st.text_input("이메일 (Login ID)", key="login_email")
        login_password = st.text_input("비밀번호", type="password", key="login_password")
        
        col_login, col_signup = st.columns(2)
        
        with col_login:
            if st.button("로그인", use_container_width=True):
                try:
                    if not login_email or not login_password:
                        st.warning("이메일과 비밀번호를 입력해주세요.")
                    else:
                        response = supabase.auth.sign_in_with_password({
                            "email": login_email.strip().lower(),  # 공백 제거 및 소문자 변환
                            "password": login_password
                        })
                        if response.user:
                            st.session_state.user_id = response.user.id
                            st.session_state.user_email = response.user.email
                            st.success(f"로그인 성공: {response.user.email}")
                            st.rerun()
                        else:
                            st.warning("로그인 응답이 없습니다. 다시 시도해주세요.")
                except Exception as e:
                    error_msg = str(e)
                    # 사용자 친화적인 오류 메시지로 변환
                    if "invalid login credentials" in error_msg.lower() or "email" in error_msg.lower() and "password" in error_msg.lower():
                        st.error("❌ 이메일 또는 비밀번호가 올바르지 않습니다.")
                    elif "email not confirmed" in error_msg.lower():
                        st.error("❌ 이메일 인증이 완료되지 않았습니다. 이메일을 확인해주세요.")
                    else:
                        st.error(f"❌ 로그인 실패: {error_msg}")
                    logger.error(f"로그인 오류: {e}")
        
        with col_signup:
            if st.button("회원가입", use_container_width=True):
                try:
                    if not login_email or not login_password:
                        st.warning("이메일과 비밀번호를 입력해주세요.")
                    else:
                        # 이메일 형식 기본 검증
                        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                        if not re.match(email_pattern, login_email):
                            st.error("올바른 이메일 형식을 입력해주세요. (예: user@example.com)")
                        elif len(login_password) < 6:
                            st.error("비밀번호는 최소 6자 이상이어야 합니다.")
                        else:
                            response = supabase.auth.sign_up({
                                "email": login_email.strip().lower(),  # 공백 제거 및 소문자 변환
                                "password": login_password
                            })
                            if response.user:
                                st.success(f"회원가입 성공: {response.user.email}")
                                st.info("이제 로그인 버튼을 눌러주세요.")
                            else:
                                st.warning("회원가입 응답이 없습니다. 다시 시도해주세요.")
                except Exception as e:
                    error_msg = str(e)
                    # 사용자 친화적인 오류 메시지로 변환
                    if "invalid format" in error_msg.lower() or "email" in error_msg.lower():
                        st.error("❌ 올바른 이메일 형식을 입력해주세요.\n\n예: user@example.com")
                    elif "already registered" in error_msg.lower() or "already exists" in error_msg.lower():
                        st.error("❌ 이미 등록된 이메일입니다. 로그인을 시도해주세요.")
                    elif "password" in error_msg.lower():
                        st.error(f"❌ 비밀번호 오류: {error_msg}")
                    else:
                        st.error(f"❌ 회원가입 실패: {error_msg}")
                    logger.error(f"회원가입 오류: {e}")
        
        st.stop()  # 로그인하지 않으면 앱 중지
    
    else:
        # 로그인된 사용자 화면
        st.markdown(f'<h3 style="color: #1f77b4;">로그인: {st.session_state.user_email}</h3>', unsafe_allow_html=True)
        if st.button("로그아웃", use_container_width=True):
            try:
                supabase.auth.sign_out()
                st.session_state.user_id = None
                st.session_state.user_email = None
                st.session_state.chat_history = []
                st.session_state.current_session_id = None
                st.session_state.vectorstore = None
                st.session_state.retriever = None
                st.session_state.processed_files = []
                st.rerun()
            except Exception as e:
                logger.error(f"로그아웃 오류: {e}")
        
        st.markdown("---")
        
        # API 키 입력 (sidebar 상단)
        st.markdown('<h2 style="color: #ff69b4;">API 키 설정</h2>', unsafe_allow_html=True)
        
        st.session_state.api_keys["OPENAI_API_KEY"] = st.text_input(
            "OpenAI API Key",
            value=st.session_state.api_keys.get("OPENAI_API_KEY", ""),
            type="password",
            key="openai_key_input"
        )
        
        st.session_state.api_keys["ANTHROPIC_API_KEY"] = st.text_input(
            "Anthropic API Key",
            value=st.session_state.api_keys.get("ANTHROPIC_API_KEY", ""),
            type="password",
            key="anthropic_key_input"
        )
        
        st.session_state.api_keys["GOOGLE_API_KEY"] = st.text_input(
            "Google API Key",
            value=st.session_state.api_keys.get("GOOGLE_API_KEY", ""),
            type="password",
            key="google_key_input"
        )
        
        st.markdown("---")
        
        # 1. LLM 모델 선택
        st.markdown('<h2 style="color: #1f77b4;">1. LLM 모델 선택</h2>', unsafe_allow_html=True)
        all_models = ["gpt-5.1", "claude-sonnet-4-5", "gemini-3-pro-preview"]
        
        selected_model = st.radio(
            "사용할 언어모델을 선택하세요",
            options=all_models,
            index=all_models.index(st.session_state.llm_model) if st.session_state.llm_model in all_models else 0,
            key='llm_model_radio'
        )
        st.session_state.llm_model = selected_model

        # 2. RAG 선택
        st.markdown('<h2 style="color: #ff69b4;">2. RAG (PDF 검색)</h2>', unsafe_allow_html=True)
        use_rag = st.radio(
            "RAG를 사용하시겠습니까?",
            [
                "사용 안 함",
                "RAG 사용"
            ],
            index=0 if not st.session_state.use_rag else 1
        )
        st.session_state.use_rag = (use_rag == "RAG 사용")

        # 3. PDF 파일 업로드
        st.markdown('<h2 style="color: #d62728;">3. PDF 파일 업로드</h2>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader("PDF 파일을 선택하세요", type="pdf", accept_multiple_files=True)
        
        if uploaded_files:
            process_button = st.button("파일 처리하기")
            
            if process_button:
                # OpenAI API 키 확인
                if not st.session_state.api_keys.get("OPENAI_API_KEY"):
                    st.error("PDF 처리를 위해 OpenAI API 키를 입력해주세요.")
                else:
                    with st.spinner("PDF 파일을 처리 중입니다..."):
                        try:
                            # 임시 파일 생성 및 처리
                            temp_dir = tempfile.TemporaryDirectory()
                            
                            all_docs = []
                            new_files = []
                            
                            # 각 파일 처리
                            for uploaded_file in uploaded_files:
                                # 이미 처리된 파일 스킵
                                if uploaded_file.name in st.session_state.processed_files:
                                    continue
                                    
                                temp_file_path = os.path.join(temp_dir.name, uploaded_file.name)
                                
                                # 업로드된 파일을 임시 파일로 저장
                                with open(temp_file_path, "wb") as f:
                                    f.write(uploaded_file.getbuffer())
                                
                                # PDF 로더 생성 및 문서 로드
                                loader = PyPDFLoader(temp_file_path)
                                documents = loader.load()
                                
                                # 메타데이터에 파일 이름 추가
                                for doc in documents:
                                    doc.metadata["source"] = uploaded_file.name
                                    doc.metadata["file_name"] = uploaded_file.name
                                
                                all_docs.extend(documents)
                                new_files.append(uploaded_file.name)
                    
                            if not all_docs:
                                st.success("모든 파일이 이미 처리되었습니다.")
                            else:
                                # 텍스트 분할
                                text_splitter = RecursiveCharacterTextSplitter(
                                    chunk_size=500,
                                    chunk_overlap=100,
                                    length_function=len
                                )
                                chunks = text_splitter.split_documents(all_docs)
                                
                                # OpenAI API 키 설정
                                os.environ["OPENAI_API_KEY"] = st.session_state.api_keys["OPENAI_API_KEY"]
                                
                                # 임베딩 생성
                                embeddings = OpenAIEmbeddings()
                                
                                # SupabaseVectorStore에 저장
                                try:
                                    # 세션이 없으면 먼저 생성
                                    if not st.session_state.current_session_id:
                                        title = f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                                        session_id = save_session_to_db(title, [], st.session_state.user_id, None)
                                        if session_id:
                                            st.session_state.current_session_id = session_id
                                    
                                    # 문서를 직접 삽입
                                    documents_to_insert = []
                                    for chunk in chunks:
                                        # 임베딩 생성
                                        embedding = embeddings.embed_query(chunk.page_content)
                                        
                                        # 문서 데이터 준비
                                        doc_data = {
                                            'content': chunk.page_content,
                                            'metadata': chunk.metadata,
                                            'embedding': embedding,
                                            'session_id': int(st.session_state.current_session_id),
                                            'file_name': chunk.metadata.get('file_name', chunk.metadata.get('source', '')) if isinstance(chunk.metadata, dict) else ''
                                        }
                                        documents_to_insert.append(doc_data)
                                    
                                    # 개별 삽입
                                    inserted_count = 0
                                    for doc_data in documents_to_insert:
                                        try:
                                            supabase.table('documents').insert(doc_data).execute()
                                            inserted_count += 1
                                        except Exception as doc_error:
                                            error_str = str(doc_error)
                                            if "SyncRPCFilterRequestBuilder" in error_str or "params" in error_str:
                                                try:
                                                    headers = {
                                                        'apikey': SUPABASE_ANON_KEY,
                                                        'Authorization': f'Bearer {SUPABASE_ANON_KEY}',
                                                        'Content-Type': 'application/json',
                                                        'Prefer': 'return=minimal'
                                                    }
                                                    
                                                    response = requests.post(
                                                        f"{SUPABASE_URL}/rest/v1/documents",
                                                        headers=headers,
                                                        json=doc_data,
                                                        timeout=30
                                                    )
                                                    response.raise_for_status()
                                                    inserted_count += 1
                                                    logger.debug(f"PostgREST API로 문서 삽입 성공")
                                                except requests.exceptions.RequestException as req_error:
                                                    logger.error(f"PostgREST API 연결 오류: {req_error}")
                                                except Exception as api_error:
                                                    logger.error(f"PostgREST API 호출 오류: {api_error}")
                                            else:
                                                logger.warning(f"문서 삽입 실패 (계속 진행): {doc_error}")
                                    
                                    if inserted_count == 0:
                                        raise Exception("모든 문서 삽입이 실패했습니다. Supabase 연결을 확인해주세요.")
                                    
                                    logger.info(f"{inserted_count}/{len(documents_to_insert)}개 문서 삽입 완료")
                                    
                                    # SupabaseVectorStore 객체 생성 (검색용)
                                    vectorstore = SupabaseVectorStore(
                                        embedding=embeddings,
                                        client=supabase,
                                        table_name="documents",
                                        query_name="match_documents"
                                    )
                                    
                                    # 세션 상태에 저장
                                    st.session_state.vectorstore = vectorstore
                                    
                                    # 검색기 생성
                                    st.session_state.retriever = vectorstore.as_retriever(
                                        search_type="similarity",
                                        search_kwargs={
                                            "k": 10
                                        }
                                    )
                                    
                                    # 처리된 파일 목록 업데이트
                                    st.session_state.processed_files.extend(new_files)
                                    st.success(f"{len(new_files)}개의 파일이 처리되었습니다.")
                                    
                                except Exception as e:
                                    st.error(f"벡터 저장소 생성 중 오류: {e}")
                                    logger.error(f"벡터 저장소 생성 오류: {e}")
                    
                        except Exception as e:
                            st.error(f"파일 처리 중 오류가 발생했습니다: {str(e)}")
                            logger.error(f"PDF 파일 처리 오류: {e}")

        # 처리된 파일 목록 표시
        if st.session_state.processed_files:
            st.markdown('<h3 style="color: #ffd700;">처리된 파일 목록</h3>', unsafe_allow_html=True)
            for file in st.session_state.processed_files:
                st.write(f"- {file}")

        # 세션 관리 섹션
        st.markdown('<h2 style="color: #ff69b4;">세션 관리</h2>', unsafe_allow_html=True)
        
        # 세션 목록 가져오기
        all_sessions = get_all_sessions(st.session_state.user_id)
        session_options = {s['id']: s['title'] for s in all_sessions}
        
        if session_options:
            # 현재 선택된 세션 ID 가져오기
            current_selected = st.session_state.get('session_selectbox', list(session_options.keys())[0] if session_options.keys() else None)
            if current_selected and current_selected not in session_options.keys():
                current_selected = list(session_options.keys())[0] if session_options.keys() else None
            
            if current_selected:
                selected_session_id = st.selectbox(
                    "세션 선택",
                    options=list(session_options.keys()),
                    format_func=lambda x: session_options[x],
                    index=list(session_options.keys()).index(current_selected) if current_selected in session_options.keys() else 0,
                    key='session_selectbox'
                )
                
                # 세션 선택 시 자동 로드
                if selected_session_id and selected_session_id != st.session_state.current_session_id:
                    session_data = load_session_from_db(selected_session_id, st.session_state.user_id)
                    if session_data:
                        st.session_state.current_session_id = session_data['id']
                        st.session_state.chat_history = session_data['chat_history']
                        # VectorStore도 로드
                        try:
                            if st.session_state.api_keys.get("OPENAI_API_KEY"):
                                os.environ["OPENAI_API_KEY"] = st.session_state.api_keys["OPENAI_API_KEY"]
                                embeddings = OpenAIEmbeddings()
                                vectorstore = SupabaseVectorStore(
                                    embedding=embeddings,
                                    client=supabase,
                                    table_name="documents",
                                    query_name="match_documents"
                                )
                                st.session_state.vectorstore = vectorstore
                                st.session_state.retriever = vectorstore.as_retriever(
                                    search_type="similarity",
                                    search_kwargs={
                                        "k": 10
                                    }
                                )
                                # 처리된 파일 목록도 로드
                                result = supabase.table('documents').select('file_name').eq('session_id', selected_session_id).execute()
                                file_names = set([doc['file_name'] for doc in result.data if doc.get('file_name')])
                                st.session_state.processed_files = list(file_names)
                        except Exception as e:
                            logger.error(f"VectorStore 로드 오류: {e}")
                        st.rerun()
            else:
                st.info("저장된 세션이 없습니다.")
        else:
            st.info("저장된 세션이 없습니다.")
        
        # 세션 관리 버튼들
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("세션저장", use_container_width=True):
                if len(st.session_state.chat_history) >= 2:
                    # 첫 번째 질문과 답변으로 제목 생성
                    first_question = st.session_state.chat_history[0]['content'] if st.session_state.chat_history[0]['role'] == 'user' else ""
                    first_answer = st.session_state.chat_history[1]['content'] if len(st.session_state.chat_history) > 1 and st.session_state.chat_history[1]['role'] == 'assistant' else ""
                    
                    if first_question and first_answer:
                        title = generate_session_title(first_question, first_answer, st.session_state.api_keys)
                    else:
                        title = f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                    
                    # 세션 저장
                    session_id = save_session_to_db(title, st.session_state.chat_history, st.session_state.user_id, st.session_state.current_session_id)
                    if session_id:
                        st.session_state.current_session_id = session_id
                        st.success(f"세션이 저장되었습니다: {title}")
                        st.rerun()
                else:
                    st.warning("저장할 대화 내용이 없습니다. 먼저 질문을 해주세요.")
        
        with col2:
            if st.button("세션로드", use_container_width=True):
                if session_options:
                    selected_session_id = st.session_state.get('session_selectbox', list(session_options.keys())[0] if session_options.keys() else None)
                    if selected_session_id:
                        session_data = load_session_from_db(selected_session_id, st.session_state.user_id)
                        if session_data:
                            st.session_state.current_session_id = session_data['id']
                            st.session_state.chat_history = session_data['chat_history']
                            # VectorStore도 로드
                            try:
                                if st.session_state.api_keys.get("OPENAI_API_KEY"):
                                    os.environ["OPENAI_API_KEY"] = st.session_state.api_keys["OPENAI_API_KEY"]
                                    embeddings = OpenAIEmbeddings()
                                    vectorstore = SupabaseVectorStore(
                                        embedding=embeddings,
                                        client=supabase,
                                        table_name="documents",
                                        query_name="match_documents"
                                    )
                                    st.session_state.vectorstore = vectorstore
                                    st.session_state.retriever = vectorstore.as_retriever(
                                        search_type="similarity",
                                        search_kwargs={
                                            "k": 10
                                        }
                                    )
                                    # 처리된 파일 목록도 로드
                                    result = supabase.table('documents').select('file_name').eq('session_id', selected_session_id).execute()
                                    file_names = set([doc['file_name'] for doc in result.data if doc.get('file_name')])
                                    st.session_state.processed_files = list(file_names)
                            except Exception as e:
                                logger.error(f"VectorStore 로드 오류: {e}")
                            st.success(f"세션이 로드되었습니다: {session_data['title']}")
                            st.rerun()
                    else:
                        st.warning("세션을 선택해주세요.")
                else:
                    st.warning("저장된 세션이 없습니다.")
        
        if st.button("세션삭제", use_container_width=True):
            if st.session_state.current_session_id:
                if delete_session_from_db(st.session_state.current_session_id, st.session_state.user_id):
                    st.success("세션이 삭제되었습니다.")
                    st.session_state.current_session_id = None
                    st.session_state.chat_history = []
                    st.session_state.vectorstore = None
                    st.session_state.retriever = None
                    st.session_state.processed_files = []
                    st.rerun()
            else:
                st.warning("삭제할 세션이 없습니다.")
        
        if st.button("화면초기화", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.current_session_id = None
            st.success("화면이 초기화되었습니다.")
            st.rerun()
        
        if st.button("vectordb", use_container_width=True):
            if st.session_state.current_session_id:
                try:
                    # 현재 세션의 파일명 가져오기
                    result = supabase.table('documents').select('file_name').eq('session_id', st.session_state.current_session_id).execute()
                    file_names = set([doc['file_name'] for doc in result.data if doc.get('file_name')])
                    if file_names:
                        st.info("현재 세션의 벡터DB 파일명:")
                        for fname in sorted(file_names):
                            st.write(f"- {fname}")
                    else:
                        st.info("현재 세션에 저장된 파일이 없습니다.")
                except Exception as e:
                    st.error(f"벡터DB 조회 중 오류: {e}")
            else:
                st.warning("세션을 먼저 선택하거나 생성해주세요.")

# 대화 내용 표시
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if isinstance(message["content"], str):
            st.markdown(message["content"])
        else:
            st.write(message["content"])

# 사용자 입력 영역
if prompt := st.chat_input("질문을 입력하세요"):
    # 사용자 메시지 추가
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.write(prompt)
    
    # RAG 사용이 선택되었고 PDF 파일이 있는 경우
    if st.session_state.use_rag and st.session_state.vectorstore is not None:
        with st.spinner("PDF 기반 RAG 답변을 생성 중입니다..."):
            try:
                from langchain_core.documents import Document
                
                # 임베딩 생성
                if not st.session_state.api_keys.get("OPENAI_API_KEY"):
                    st.error("OpenAI API 키를 입력해주세요.")
                    st.stop()
                
                os.environ["OPENAI_API_KEY"] = st.session_state.api_keys["OPENAI_API_KEY"]
                embeddings = OpenAIEmbeddings()
                query_embedding = embeddings.embed_query(prompt)
                
                # PostgREST API를 통해 match_documents 함수 호출
                retrieved_docs = []
                try:
                    # session_id 필터 추가
                    filter_dict = {}
                    if st.session_state.current_session_id:
                        filter_dict['session_id'] = str(st.session_state.current_session_id)
                    
                    headers = {
                        'apikey': SUPABASE_ANON_KEY,
                        'Authorization': f'Bearer {SUPABASE_ANON_KEY}',
                        'Content-Type': 'application/json'
                    }
                    
                    payload = {
                        'query_embedding': query_embedding,
                        'match_count': 10,
                        'filter': filter_dict if filter_dict else {}
                    }
                    
                    response = requests.post(
                        f"{SUPABASE_URL}/rest/v1/rpc/match_documents",
                        headers=headers,
                        json=payload
                    )
                    response.raise_for_status()
                    
                    # 결과를 Document 객체로 변환
                    if response.json():
                        for row in response.json():
                            metadata = row.get('metadata', {})
                            if isinstance(metadata, str):
                                metadata = json.loads(metadata)
                            doc = Document(
                                page_content=row.get('content', ''),
                                metadata=metadata if isinstance(metadata, dict) else {}
                            )
                            retrieved_docs.append(doc)
                            
                except Exception as api_error:
                    logger.error(f"PostgREST API 호출 오류: {api_error}")
                    retrieved_docs = []
                
                if not retrieved_docs:
                    response = f"죄송합니다. '{prompt}'에 대한 관련 문서를 찾을 수 없습니다."
                else:
                    # 상위 3개 문서만 사용
                    top_docs = retrieved_docs[:3]
                    
                    # 컨텍스트 구성
                    context_text = ""
                    max_context_length = 8000
                    current_length = 0
                    
                    for i, doc in enumerate(top_docs):
                        doc_text = f"[문서 {i+1}]\n{doc.page_content}\n\n"
                        if current_length + len(doc_text) > max_context_length:
                            break
                        context_text += doc_text
                        current_length += len(doc_text)
                    
                    # 시스템 프롬프트 구성
                    system_prompt = f"""
                    질문: {prompt}
                    
                    관련 문서:
                    {context_text}
                    
                    위 문서 내용을 고려하여 질문에 답변해주세요.
                    
                    답변 형식:
                    - 답변은 반드시 제목과 본문으로 구분하여 작성하세요
                    - 제목(# H1)은 질문의 핵심을 짧고 명확하게 요약한 한 문장으로 작성하세요 (최대 20자 이내 권장)
                    - 제목 다음에 빈 줄을 하나 두고 본문을 작성하세요
                    - 본문은 ## (H2)와 ### (H3) 헤딩을 사용하여 구조화하세요
                    - 본문은 서술형으로 작성하되 존대말을 사용하세요
                    - 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요
                    
                    주의사항:
                    - 답변 중간에 (문서1), (문서2) 같은 참조 표시를 하지 마세요
                    - "참조 문서:", "제공된 문서", "문서 1, 문서 2" 같은 문구를 사용하지 마세요
                    - 답변은 순수한 내용만 포함하고, 참조 관련 문구는 전혀 포함하지 마세요
                    - 답변 끝에 참조 정보나 출처 관련 문구를 추가하지 마세요
                    - 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
                    - 마크다운 구분선이나 선을 그리는 기호를 절대 사용하지 마세요
                    - 취소선(~~텍스트~~)을 사용하지 마세요
                    """
                    
                    # LLM으로 답변 생성 (스트리밍 모드)
                    llm = get_llm(st.session_state.llm_model, st.session_state.api_keys, temperature=1)
                    
                    response = ""
                    with st.chat_message("assistant"):
                        stream_placeholder = st.empty()
                        # 스트리밍으로 답변 생성
                        try:
                            for chunk in llm.stream(system_prompt):
                                if hasattr(chunk, 'content'):
                                    chunk_text = chunk.content
                                else:
                                    chunk_text = str(chunk)
                                response += chunk_text
                                # 실시간으로 표시 (구분선 제거 포함)
                                cleaned_response = remove_separators(response)
                                stream_placeholder.markdown(cleaned_response)
                        except Exception as e:
                            # 스트리밍이 지원되지 않는 경우 일반 호출
                            response = llm.invoke(system_prompt).content
                            stream_placeholder.markdown(remove_separators(response))
                    
                    # 답변에서 구분선 제거
                    response = remove_separators(response)
                    
                    # 다음 질문 3개 생성
                    try:
                        next_questions_prompt = f"""
                        질문자가 한 질문: {prompt}
                        
                        생성된 답변:
                        {response}
                        
                        위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.
                        
                        요구사항:
                        - 답변 내용을 더 깊이 이해하기 위한 후속 질문
                        - 답변에서 언급된 내용을 구체화하거나 확장하는 질문
                        - 관련된 다른 주제나 관점을 탐색할 수 있는 질문
                        - 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
                        - 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성
                        
                        형식:
                        질문1
                        질문2
                        질문3
                        
                        참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
                        """
                        next_questions_response = llm.invoke(next_questions_prompt).content
                        next_questions = [q.strip() for q in next_questions_response.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                        next_questions = next_questions[:3]
                        
                        if next_questions:
                            response += "\n\n"
                            response += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                            for i, question in enumerate(next_questions, 1):
                                response += f"{i}. {question}\n\n"
                            # 다음 질문 추가 후 다시 표시
                            with st.chat_message("assistant"):
                                st.markdown(response)
                    except Exception as e:
                        logger.warning(f"다음 질문 생성 실패: {e}")
                    
                    # 대화 기록에 추가
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    
                    # 자동 세션 저장 (첫 대화 후)
                    if len(st.session_state.chat_history) == 2 and st.session_state.current_session_id is None:
                        first_question = st.session_state.chat_history[0]['content']
                        first_answer = st.session_state.chat_history[1]['content']
                        title = generate_session_title(first_question, first_answer, st.session_state.api_keys)
                        session_id = save_session_to_db(title, st.session_state.chat_history, st.session_state.user_id)
                        if session_id:
                            st.session_state.current_session_id = session_id
                    elif st.session_state.current_session_id:
                        # 기존 세션 업데이트
                        session_data = load_session_from_db(st.session_state.current_session_id, st.session_state.user_id)
                        if session_data:
                            title = session_data['title']
                            save_session_to_db(title, st.session_state.chat_history, st.session_state.user_id, st.session_state.current_session_id)
            
            except Exception as e:
                with st.chat_message("assistant"):
                    st.write(f"오류가 발생했습니다: {str(e)}")
                st.session_state.chat_history.append({"role": "assistant", "content": f"오류가 발생했습니다: {str(e)}"})
                logger.error(f"RAG 답변 생성 오류: {e}")
    
    # RAG 사용이 선택되지 않았거나 PDF 파일이 없는 경우 (직접 LLM 사용)
    else:
        if st.session_state.use_rag and st.session_state.vectorstore is None:
            with st.chat_message("assistant"):
                st.warning("RAG를 사용하려면 먼저 PDF 파일을 업로드하고 처리해주세요.")
            st.session_state.chat_history.append({"role": "assistant", "content": "RAG를 사용하려면 먼저 PDF 파일을 업로드하고 처리해주세요."})
        else:
            try:
                llm = get_llm(st.session_state.llm_model, st.session_state.api_keys, temperature=1)
                direct_prompt = f"""당신은 유능한 AI 어시스턴트입니다. 반드시 한국어로 답변해주세요.

질문: {prompt}

답변 형식:
- 답변은 반드시 제목과 본문으로 구분하여 작성하세요
- 제목(# H1)은 질문의 핵심을 짧고 명확하게 요약한 한 문장으로 작성하세요 (최대 20자 이내 권장)
- 제목 다음에 빈 줄을 하나 두고 본문을 작성하세요
- 본문은 ## (H2)와 ### (H3) 헤딩을 사용하여 구조화하세요
- 본문은 서술형으로 작성하되 존대말을 사용하세요
- 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요

주의사항:
- 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
- 마크다운 구분선이나 선을 그리는 기호를 절대 사용하지 마세요
- 취소선(~~텍스트~~)을 사용하지 마세요"""
                
                response = ""
                with st.chat_message("assistant"):
                    stream_placeholder = st.empty()
                    # 스트리밍으로 답변 생성
                    try:
                        for chunk in llm.stream(direct_prompt):
                            if hasattr(chunk, 'content'):
                                chunk_text = chunk.content
                            else:
                                chunk_text = str(chunk)
                            response += chunk_text
                            # 실시간으로 표시 (구분선 제거 포함)
                            cleaned_response = remove_separators(response)
                            stream_placeholder.markdown(cleaned_response)
                    except Exception as e:
                        # 스트리밍이 지원되지 않는 경우 일반 호출
                        response = llm.invoke(direct_prompt).content
                        stream_placeholder.markdown(remove_separators(response))
                
                # 답변에서 구분선 제거
                response = remove_separators(response)
                
                # 다음 질문 3개 생성
                try:
                    next_questions_prompt = f"""
                    질문자가 한 질문: {prompt}
                    
                    생성된 답변:
                    {response}
                    
                    위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.
                    
                    요구사항:
                    - 답변 내용을 더 깊이 이해하기 위한 후속 질문
                    - 답변에서 언급된 내용을 구체화하거나 확장하는 질문
                    - 관련된 다른 주제나 관점을 탐색할 수 있는 질문
                    - 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
                    - 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성
                    
                    형식:
                    질문1
                    질문2
                    질문3
                    
                    참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
                    """
                    next_questions_response = llm.invoke(next_questions_prompt).content
                    next_questions = [q.strip() for q in next_questions_response.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                    next_questions = next_questions[:3]
                    
                    if next_questions:
                        response += "\n\n"
                        response += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                        for i, question in enumerate(next_questions, 1):
                            response += f"{i}. {question}\n\n"
                        # 다음 질문 추가 후 다시 표시
                        with st.chat_message("assistant"):
                            st.markdown(response)
                except Exception as e:
                    logger.warning(f"다음 질문 생성 실패: {e}")
                
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                # 자동 세션 저장 (첫 대화 후)
                if len(st.session_state.chat_history) == 2 and st.session_state.current_session_id is None:
                    first_question = st.session_state.chat_history[0]['content']
                    first_answer = st.session_state.chat_history[1]['content']
                    title = generate_session_title(first_question, first_answer, st.session_state.api_keys)
                    session_id = save_session_to_db(title, st.session_state.chat_history, st.session_state.user_id)
                    if session_id:
                        st.session_state.current_session_id = session_id
                elif st.session_state.current_session_id:
                    # 기존 세션 업데이트
                    session_data = load_session_from_db(st.session_state.current_session_id, st.session_state.user_id)
                    if session_data:
                        title = session_data['title']
                        save_session_to_db(title, st.session_state.chat_history, st.session_state.user_id, st.session_state.current_session_id)
                        
            except Exception as e:
                error_message = f"LLM 생성 중 오류 발생: {e}"
                st.error(error_message)
                st.session_state.chat_history.append({"role": "assistant", "content": error_message})
                logger.error(f"LLM 답변 생성 오류: {e}")

