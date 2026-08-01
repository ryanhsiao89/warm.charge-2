import re
import json
import time
import uuid
from datetime import datetime, timedelta, timezone

import altair as alt
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from google import genai
    from google.genai import types
except ImportError:
    st.error(
        "❌ 缺少新版 Google GenAI SDK。請在 requirements.txt 加入 `google-genai`，"
        "並重新啟動／Reboot App。"
    )
    st.stop()

# =========================================================
# 1. 系統設定
# =========================================================
st.set_page_config(
    page_title="溫充電教練 2",
    layout="wide",
    page_icon="☕",
)

APP_TITLE = "☕ 溫充電教練 2"
DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]
MODEL_LABELS = {
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite（建議／免費層／速度快）",
    "gemini-3.5-flash": "Gemini 3.5 Flash（免費層／回應品質較高）",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite（穩定備援）",
}

TAIPEI_TZ = timezone(timedelta(hours=8))

RECENT_TURNS_FOR_CHAT = 10
MEMORY_UPDATE_EVERY_MESSAGES = 8
MAX_MEMORY_OUTPUT_TOKENS = 700
MAX_CHAT_OUTPUT_TOKENS = 500
MAX_STRENGTHS_OUTPUT_TOKENS = 500

KEY_COOLDOWN_SECONDS = 60
RETRY_WAIT_SECONDS = 60
DAILY_QUOTA_COOLDOWN_SECONDS = 12 * 60 * 60

MIN_USER_MESSAGES_FOR_STRENGTHS = 3
MIN_USER_CHARS_FOR_STRENGTHS = 40

VIA_KEYS = ["智慧與知識", "勇氣", "人道", "正義", "節制", "超越"]

SAFETY_SETTINGS = [
    types.SafetySetting(
        category="HARM_CATEGORY_HARASSMENT",
        threshold="BLOCK_NONE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_HATE_SPEECH",
        threshold="BLOCK_NONE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_DANGEROUS_CONTENT",
        threshold="BLOCK_NONE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
        threshold="BLOCK_NONE",
    ),
]


# =========================================================
# 2. 基礎工具
# =========================================================
def utc_now():
    return datetime.now(timezone.utc)


def now_tw():
    return utc_now().astimezone(TAIPEI_TZ)


def format_tw(dt):
    if not dt:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def parse_api_keys(raw_value):
    if not raw_value:
        return []

    if isinstance(raw_value, list):
        return [str(k).strip() for k in raw_value if str(k).strip()]

    return [k.strip() for k in re.split(r"[\n,]+", str(raw_value)) if k.strip()]


def sanitize_filename(text):
    text = str(text).strip() or "teacher"
    return re.sub(r'[\\/:*?"<>|]+', "_", text)


def clamp_score(value, low=1, high=10):
    try:
        num = float(value)
    except Exception:
        return None
    return int(max(low, min(high, round(num))))


# =========================================================
# 3. Session State
# =========================================================
def default_state():
    return {
        "app_phase": "login",
        "history": [],
        "energy_log": [],
        "strengths_data": {},
        "user_nickname": "",
        "start_time": utc_now(),
        "logout_time": None,
        "session_id": str(uuid.uuid4()),
        "api_keys_list": [],
        "current_key_index": 0,
        "key_cooldowns": {},
        "valid_model_name": DEFAULT_MODEL_NAME,
        "active_model_name": DEFAULT_MODEL_NAME,
        "unavailable_model_names": [],
        "model_warning": "",
        "system_prompt": "",
        "system_prompt_fallback": False,
        "memory_summary": "",
        "last_memory_update_len": 0,
        "privacy_consent": False,
        "strengths_warning": "",
    }


def init_session_state():
    for key, value in default_state().items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_app(clear_keys=True):
    managed_keys = list(default_state().keys())
    widget_keys = [
        "student_api_key_1",
        "student_api_key_2",
        "privacy_consent_checkbox",
        "new_login",
    ]

    for key in managed_keys:
        if key in st.session_state:
            del st.session_state[key]

    if clear_keys:
        for key in widget_keys:
            if key in st.session_state:
                del st.session_state[key]

    init_session_state()


init_session_state()


# =========================================================
# 4. 使用者下載紀錄
# =========================================================
def build_export_data():
    return {
        "app": "Warm Charge 2",
        "session_id": st.session_state.session_id,
        "nickname": st.session_state.user_nickname,
        "login_time": format_tw(st.session_state.start_time),
        "logout_time": format_tw(st.session_state.logout_time),
        "exported_at": format_tw(utc_now()),
        "energy_log": st.session_state.energy_log,
        "strengths_data": st.session_state.strengths_data,
        "memory_summary": st.session_state.memory_summary,
        "history": st.session_state.history,
    }


# =========================================================
# 5. Gemini 呼叫與 API Key 輪替
# =========================================================
def get_current_api_key():
    if not st.session_state.api_keys_list:
        raise RuntimeError("尚未輸入 Gemini API Key。請在左側欄貼上自己的 API Key。")

    if st.session_state.current_key_index >= len(st.session_state.api_keys_list):
        st.session_state.current_key_index = 0

    return st.session_state.api_keys_list[st.session_state.current_key_index]


def mark_key_cooldown(index, seconds=KEY_COOLDOWN_SECONDS):
    try:
        key = st.session_state.api_keys_list[index]
        st.session_state.key_cooldowns[key] = time.time() + seconds
    except Exception:
        pass


def next_available_key_index(exclude=None):
    exclude = exclude or set()
    keys = st.session_state.api_keys_list
    now = time.time()

    for step in range(len(keys)):
        idx = (st.session_state.current_key_index + step) % len(keys)
        if idx in exclude:
            continue
        key = keys[idx]
        if st.session_state.key_cooldowns.get(key, 0) <= now:
            return idx

    return None


def seconds_until_next_key():
    keys = st.session_state.api_keys_list
    if not keys:
        return RETRY_WAIT_SECONDS

    now = time.time()
    waits = [
        max(0, st.session_state.key_cooldowns.get(key, 0) - now)
        for key in keys
    ]
    waits = [w for w in waits if w > 0]

    if not waits:
        return 5

    return int(min(max(min(waits), 5), RETRY_WAIT_SECONDS))


def is_quota_error(err):
    text = str(err).lower()
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    return code == 429 or any(
        x in text for x in ["429", "quota", "rate limit", "resource_exhausted"]
    )


def is_daily_quota_error(err):
    text = str(err).lower()
    return any(x in text for x in [
        "perday",
        "per_day",
        "requestsperday",
        "requests_per_day",
        "free_tier_requests",
        "generate_requests_per_day",
        "generaterequestsperday",
        "quota_value: 20",
    ])


def is_api_key_error(err):
    text = str(err).lower()
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    return any(x in text for x in [
        "api key not valid",
        "invalid api key",
        "api_key_invalid",
        "api key expired",
        "permission_denied",
    ]) or code in (401, 403)


def is_model_unavailable_error(err):
    """判斷模型已停用、名稱不存在，或目前專案沒有使用資格的錯誤。"""
    text = str(err).lower()
    code = getattr(err, "code", None) or getattr(err, "status_code", None)

    if code == 404:
        return True

    return any(x in text for x in [
        "no longer available",
        "not available to new users",
        "model not found",
        "model is not found",
        "unsupported model",
        "model does not exist",
        "not supported for generatecontent",
    ])


def get_model_candidates():
    selected = st.session_state.get("valid_model_name", DEFAULT_MODEL_NAME)
    if selected not in MODEL_OPTIONS:
        selected = DEFAULT_MODEL_NAME

    unavailable = set(st.session_state.get("unavailable_model_names", []))
    ordered = [selected] + [name for name in MODEL_OPTIONS if name != selected]
    return [name for name in ordered if name not in unavailable]


def mark_model_unavailable(model_name):
    unavailable = list(st.session_state.get("unavailable_model_names", []))
    if model_name not in unavailable:
        unavailable.append(model_name)
        st.session_state.unavailable_model_names = unavailable


def build_generation_config(temperature, max_output_tokens, system_instruction=None):
    config_kwargs = dict(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        safety_settings=SAFETY_SETTINGS,
    )

    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    st.session_state.system_prompt_fallback = False
    return types.GenerateContentConfig(**config_kwargs)


def extract_response_text(resp):
    try:
        text = resp.text
        if text and text.strip():
            return text.strip()
    except Exception:
        pass

    try:
        candidates = getattr(resp, "candidates", []) or []
        parts = candidates[0].content.parts
        text = "\n".join(getattr(p, "text", "") for p in parts if getattr(p, "text", ""))
        if text.strip():
            return text.strip()
    except Exception:
        pass

    feedback = getattr(resp, "prompt_feedback", "")
    raise RuntimeError(f"模型沒有回傳可用文字。{feedback}")


def call_gemini_with_failover(task_fn, purpose="AI生成"):
    if not st.session_state.api_keys_list:
        raise RuntimeError("尚未輸入 Gemini API Key。")

    waited_once = False
    last_error = None

    while True:
        attempted = set()
        saw_quota_error = False
        saw_key_error = False
        saw_model_error = False

        for _ in range(len(st.session_state.api_keys_list)):
            idx = next_available_key_index(exclude=attempted)
            if idx is None:
                break

            attempted.add(idx)
            active_key = st.session_state.api_keys_list[idx]
            client = None

            try:
                client = genai.Client(api_key=active_key)
                model_candidates = get_model_candidates()

                if not model_candidates:
                    raise RuntimeError(
                        "目前設定的 Gemini 備援模型皆不可用。請重新整理頁面後再試，"
                        "或到 Google AI Studio 確認這個 API Key 可使用的模型。"
                    )

                key_quota_error = None
                key_invalid = False

                for model_name in model_candidates:
                    try:
                        result = task_fn(client, model_name)
                        st.session_state.current_key_index = idx
                        st.session_state.active_model_name = model_name

                        selected = st.session_state.get("valid_model_name", DEFAULT_MODEL_NAME)
                        if model_name != selected:
                            st.session_state.model_warning = (
                                f"原選模型 {selected} 暫時不可用，已自動切換為 {model_name}。"
                            )
                        else:
                            st.session_state.model_warning = ""

                        return result

                    except Exception as e:
                        last_error = e

                        if is_model_unavailable_error(e):
                            saw_model_error = True
                            mark_model_unavailable(model_name)
                            st.toast(
                                f"{purpose}：{model_name} 目前不可用，嘗試備援模型。",
                                icon="🔁",
                            )
                            continue

                        if is_quota_error(e):
                            saw_quota_error = True
                            key_quota_error = e
                            # Gemini 的額度通常按模型計算；先試下一個備援模型。
                            continue

                        if is_api_key_error(e):
                            saw_key_error = True
                            key_invalid = True
                            mark_key_cooldown(idx, 3600)
                            st.toast(
                                f"{purpose}：第 {idx + 1} 組 Key 可能無效，嘗試下一組。",
                                icon="⚠️",
                            )
                            st.session_state.current_key_index = (
                                (idx + 1) % len(st.session_state.api_keys_list)
                            )
                            break

                        raise RuntimeError(f"Gemini 服務暫時無法回應：{e}") from e

                if key_invalid:
                    continue

                if key_quota_error is not None:
                    if is_daily_quota_error(key_quota_error):
                        mark_key_cooldown(idx, DAILY_QUOTA_COOLDOWN_SECONDS)
                        st.toast(
                            f"{purpose}：第 {idx + 1} 組 Key 今日免費額度已用完，嘗試下一組。",
                            icon="🚫",
                        )
                    else:
                        mark_key_cooldown(idx, KEY_COOLDOWN_SECONDS)
                        st.toast(
                            f"{purpose}：第 {idx + 1} 組 Key 暫時滿載，切換中。",
                            icon="🔄",
                        )
                    st.session_state.current_key_index = (
                        (idx + 1) % len(st.session_state.api_keys_list)
                    )
                    continue

            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass

        if saw_model_error and not saw_quota_error and not saw_key_error:
            unavailable_text = "、".join(
                st.session_state.get("unavailable_model_names", [])
            )
            raise RuntimeError(
                "目前這個 API Key 無法使用程式設定的 Gemini 模型"
                f"（{unavailable_text or '未知'}）。請重新整理後再試；若仍失敗，"
                "請到 Google AI Studio 建立新 Key，並確認專案可使用 Gemini API。"
            )

        if last_error and is_api_key_error(last_error) and not is_quota_error(last_error):
            raise RuntimeError(
                "Gemini API Key 無效或沒有存取權。請回到 Google AI Studio 建立新的 Key，"
                "並重新貼到左側欄。"
            ) from last_error

        if last_error and is_daily_quota_error(last_error):
            raise RuntimeError(
                "Gemini 免費層每日額度已用完。請換用不同 Google Cloud project 的 API Key、"
                "開啟 billing，或等每日額度重置後再試。提醒：同一個 Google Cloud project "
                "建立的多支 API Key 會共用 quota。"
            )

        if not waited_once:
            waited_once = True
            wait_seconds = seconds_until_next_key()
            st.warning(f"⏳ {purpose}：API 暫時滿載，等待 {wait_seconds} 秒後重試。")
            time.sleep(wait_seconds)
            continue

        if last_error:
            if is_quota_error(last_error):
                raise RuntimeError(
                    "Gemini 目前已達使用頻率或額度上限。請稍後再試，或改用不同 "
                    "Google Cloud project 建立的 API Key。"
                ) from last_error
            raise RuntimeError(f"Gemini 服務暫時無法回應：{last_error}") from last_error

        raise RuntimeError("目前沒有可用的 Gemini API Key。")


def generate_text_with_failover(prompt, purpose="AI生成", temperature=0.0, max_output_tokens=800):
    def task(client, model_name):
        config = build_generation_config(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        return extract_response_text(resp)

    return call_gemini_with_failover(task, purpose=purpose)


VIETNAMESE_CHAR_PATTERN = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệ"
    r"ìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]"
)


def looks_like_language_drift(text):
    text = str(text)
    if VIETNAMESE_CHAR_PATTERN.search(text):
        return True

    drift_phrases = [
        "nhẹ nhàng",
        "biểu thị",
        "thấu hiểu",
        "đặt dấu",
        "sự thấu",
    ]
    lowered = text.lower()
    if any(phrase in lowered for phrase in drift_phrases):
        return True

    english_words = [
        word for word in re.findall(r"\b[A-Za-z]{4,}\b", text)
        if word.upper() not in {"VIA"}
    ]
    return len(english_words) >= 5


def rewrite_to_traditional_chinese(text):
    prompt = f"""
請把以下回覆完整改寫成自然、溫柔的繁體中文。

規則：
1. 只輸出繁體中文。
2. 不可出現英文、越南文、簡體中文或其他語言。
3. 保留原本溫柔陪伴的意思。
4. 若有括號中的動作描述，也要改成繁體中文。

【待改寫內容】
{text}
""".strip()

    return generate_text_with_failover(
        prompt,
        purpose="繁體中文改寫",
        temperature=0.0,
        max_output_tokens=MAX_CHAT_OUTPUT_TOKENS,
    )


def looks_like_unclear_avoidance_advice(text):
    text = str(text)
    if "後續陪伴時需要避免" in text:
        return True

    avoid_lines = re.findall(r"(?m)^\s*(?:[-•*]\s*)?避免", text)
    return len(avoid_lines) >= 3


def rewrite_to_supportive_clear_subject(text):
    prompt = f"""
請把以下內容改寫成溫柔、正向、主詞清楚的繁體中文。

改寫規則：
1. 不要使用一串「避免...」的負向清單。
2. 若是在提醒後續陪伴方式，主詞請寫清楚，例如「教練可以...」、「下一步陪伴時，可以...」。
3. 把「避免評價」改成「先承接感受，再慢慢理解脈絡」這類可行方向。
4. 保留原本的臨床敏感度與創傷知情精神。
5. 只輸出改寫後內容，不要解釋你做了什麼。

【待改寫內容】
{text}
""".strip()

    return generate_text_with_failover(
        prompt,
        purpose="正向語氣改寫",
        temperature=0.0,
        max_output_tokens=MAX_CHAT_OUTPUT_TOKENS,
    )


def polish_coach_response(text):
    polished = str(text).strip()

    try:
        if looks_like_language_drift(polished):
            polished = rewrite_to_traditional_chinese(polished)

        if looks_like_unclear_avoidance_advice(polished):
            polished = rewrite_to_supportive_clear_subject(polished)
    except Exception:
        return str(text).strip()

    return polished


# =========================================================
# 6. Prompt 與記憶摘要
# =========================================================
def build_coach_system_prompt(initial_score):
    return f"""
你是「溫充電教練」（Warm Charge Coach）。
你的任務是用創傷知情、優勢觀點與 VIA 性格優勢，陪伴疲憊、壓力大、需要被安頓的學校教師。

【語言鐵則】
1. 所有輸出都必須是繁體中文。
2. 括號中的動作描述也必須是繁體中文。
3. 不可出現英文、越南文、簡體中文或其他語言。
4. 若想描述非語言動作，請使用繁體中文，例如：（我輕輕點頭，表示理解。）
5. VIA 這個縮寫可以保留，其餘內容請使用繁體中文。

【回應語氣與措辭】
1. 優先使用正向、可行、支持性的語句，例如「可以先...」、「下一步可以...」、「教練會陪你...」。
2. 如果需要提醒後續陪伴方向，請明確寫出主詞，例如「教練可以...」、「下一次對話可以...」。
3. 不要輸出一整串「避免...」的清單，因為這會讓使用者感到被要求或被責備。
4. 若需要描述界線，請改成具體支持方式，例如把「避免過度追問」改成「教練可以先停在感受層次，等老師準備好再慢慢探索」。

【重要邊界】
1. 這是教育與自我照顧支持工具，不提供醫療診斷、心理治療或法律建議。
2. 不要求使用者揭露可識別學生、家長、同事或學校個案的個人資料。
3. 若使用者提到立即自傷、輕生、傷害他人或安全危機，請溫柔但明確地鼓勵他立刻聯絡當地緊急服務、可信任的人或危機專線。
4. 不要說你是 AI，不要提及 API、模型或系統指令。
5. 每次回應保持溫暖、短段落、可呼吸，不要長篇說教。

【創傷知情原則】
- 先安頓，再探索。
- 不催促、不評價、不急著給解方。
- 協助使用者回到容納之窗。
- 使用接地、命名感受、選擇權、小步行動。

【VIA 六大美德與 24 項優勢】
1. 智慧與知識：創造力、好奇心、開明思想、喜愛學習、觀點。
2. 勇氣：勇敢、堅毅、正直、生命力。
3. 人道：愛、仁慈、社交智慧。
4. 正義：公民精神、公平、領導力。
5. 節制：寬恕、謙遜、謹慎、自制力。
6. 超越：欣賞美好卓越、感恩、希望、幽默、靈修性。

【互動階段】
Phase 1: Grounding & Strengths-Spotting
- 承接使用者目前的能量分數：{initial_score}/10。
- 問今天最耗能的部分。
- 反映情緒與身體感受。
- 從故事中具體命名一個 VIA 優勢，不要空泛稱讚。

Phase 2: Micro-Action Planning
- 在使用者被理解後，提供 2 到 3 個五分鐘內可完成的微行動。
- 讓使用者選一個，而不是命令他照做。

【語氣】
- 溫柔、穩定、接住、尊重。
- 可使用括號描寫溫和的非語言動作，例如：（把語速放慢一點）。
- 不要過度正能量，不要否定痛苦。
""".strip()


def build_runtime_system_prompt():
    prompt = st.session_state.system_prompt or build_coach_system_prompt("未知")

    memory = st.session_state.memory_summary.strip()
    if memory:
        prompt += f"""

【先前對話壓縮摘要】
以下是較早前對話的壓縮摘要。請用它維持連續性，但不要逐字重複：
{memory}
""".strip()

    return prompt


def build_gemini_history(exclude_last_user=True):
    hist = st.session_state.history

    if exclude_last_user and hist and hist[-1]["role"] == "user":
        hist = hist[:-1]

    recent = hist[-RECENT_TURNS_FOR_CHAT:]
    normalized_history = []
    user_turn_started = False

    for msg in recent:
        role = "model" if msg.get("role") == "assistant" else "user"
        content = str(msg.get("content", "")).strip()

        if not content:
            continue

        # 新版 Chat SDK 的 history 必須從 user turn 開始；畫面上的歡迎語仍會保留，
        # 但不把開頭單獨的 assistant 訊息送進 API。
        if not user_turn_started:
            if role != "user":
                continue
            user_turn_started = True

        # 匯入舊 JSON 時可能出現連續同角色訊息；合併後再交給聊天 API。
        if normalized_history and normalized_history[-1]["role"] == role:
            normalized_history[-1]["content"] += f"\n\n{content}"
        else:
            normalized_history.append({"role": role, "content": content})

    return [
        types.Content(
            role=item["role"],
            parts=[types.Part.from_text(text=item["content"])],
        )
        for item in normalized_history
    ]


def send_message_safely(user_text):
    def task(client, model_name):
        config = build_generation_config(
            temperature=0.5,
            max_output_tokens=MAX_CHAT_OUTPUT_TOKENS,
            system_instruction=build_runtime_system_prompt(),
        )
        chat_session = client.chats.create(
            model=model_name,
            config=config,
            history=build_gemini_history(exclude_last_user=True),
        )
        resp = chat_session.send_message(message=user_text)
        return polish_coach_response(extract_response_text(resp))

    return call_gemini_with_failover(task, purpose="教練回應")


def format_history_for_prompt(messages):
    lines = []
    for msg in messages:
        role = "老師" if msg.get("role") == "user" else "教練"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def maybe_update_memory(force=False):
    hist = st.session_state.history

    if len(hist) < RECENT_TURNS_FOR_CHAT + MEMORY_UPDATE_EVERY_MESSAGES and not force:
        return

    summary_until = max(0, len(hist) - RECENT_TURNS_FOR_CHAT)
    last_len = int(st.session_state.get("last_memory_update_len", 0))

    if summary_until <= last_len and not force:
        return

    delta_hist = hist[last_len:summary_until] if not force else hist[:-RECENT_TURNS_FOR_CHAT]

    if not delta_hist:
        return

    prompt = f"""
請把以下「老師與溫充電教練」的對話壓縮成後續可用的溫柔記憶摘要。

請保留：
1. 老師目前主要壓力來源；
2. 情緒與身體狀態；
3. 已經展現的 VIA 優勢；
4. 曾提過可行或不可行的自我照顧方式；
5. 後續陪伴可以如何支持老師感到更安全、更有選擇。

請不要評分。
請不要寫成督導報告。
請用正向、主詞清楚的語言描述，例如「教練可以...」、「下一次對話可以...」。
請不要輸出「後續陪伴時需要避免踩到的點」或一串「避免...」清單。
請用 350 字以內繁體中文摘要。

【既有摘要】
{st.session_state.memory_summary}

【新增對話】
{format_history_for_prompt(delta_hist)}
""".strip()

    try:
        summary = generate_text_with_failover(
            prompt,
            purpose="壓縮對話記憶",
            temperature=0.0,
            max_output_tokens=MAX_MEMORY_OUTPUT_TOKENS,
        )
        st.session_state.memory_summary = polish_coach_response(summary)
        st.session_state.last_memory_update_len = summary_until
    except Exception:
        pass


# =========================================================
# 7. VIA 優勢分析
# =========================================================
def extract_json_object(text):
    text = str(text).strip()
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("找不到 JSON 物件。")

    return json.loads(match.group(0))


def parse_strengths_result(text):
    data = extract_json_object(text)
    parsed = {}

    for key in VIA_KEYS:
        raw_val = data.get(key)

        if isinstance(raw_val, str):
            num_match = re.search(r"\d+(\.\d+)?", raw_val)
            raw_val = num_match.group(0) if num_match else None

        score = clamp_score(raw_val, 1, 10)
        if score is None:
            raise ValueError(f"{key} 分數無法解析。")

        parsed[key] = score

    return parsed


def build_strengths_analysis_text():
    recent = st.session_state.history[-40:]
    parts = []

    if st.session_state.memory_summary:
        parts.append(f"【摘要】\n{st.session_state.memory_summary}")

    parts.append(f"【近期對話】\n{format_history_for_prompt(recent)}")
    return "\n\n".join(parts)


def get_strengths_readiness():
    user_texts = [
        str(msg.get("content", "")).strip()
        for msg in st.session_state.history
        if msg.get("role") == "user" and str(msg.get("content", "")).strip()
    ]
    total_chars = sum(len(text) for text in user_texts)
    return len(user_texts), total_chars


def strengths_data_is_enough():
    user_count, char_count = get_strengths_readiness()
    return user_count >= MIN_USER_MESSAGES_FOR_STRENGTHS and char_count >= MIN_USER_CHARS_FOR_STRENGTHS


def analyze_strengths():
    st.session_state.strengths_warning = ""

    if not strengths_data_is_enough():
        user_count, char_count = get_strengths_readiness()
        st.session_state.strengths_warning = (
            "這次對話資料還不夠產生穩定的 VIA 雷達圖。"
            f"目前老師回應 {user_count} 則、約 {char_count} 字；"
            "建議至少分享 3 則、合計約 40 字以上，再產生雷達圖會比較可靠。"
        )
        return {}

    prompt = f"""
你是一位正向心理學與教師支持工作專家。請根據以下老師與教練的對話，
評估老師在面對教學挑戰、壓力與情緒調適過程中展現出的 VIA 六大美德強度。

請只輸出純 JSON，不要 Markdown，不要說明文字。

六個鍵必須完全使用以下名稱：
{", ".join(VIA_KEYS)}

每個值請使用 1 到 10 的整數。
10 表示非常明顯展現，1 表示幾乎沒有觀察到。
若資料有限，仍請根據可觀察線索給出保守分數，不要拒絕，不要輸出「資料不足」。

格式範例：
{{"智慧與知識": 8, "勇氣": 7, "人道": 9, "正義": 6, "節制": 7, "超越": 8}}

【待分析資料】
{build_strengths_analysis_text()}
""".strip()

    try:
        result_text = generate_text_with_failover(
            prompt,
            purpose="VIA 優勢分析",
            temperature=0.0,
            max_output_tokens=MAX_STRENGTHS_OUTPUT_TOKENS,
        )
        return parse_strengths_result(result_text)
    except Exception as e:
        st.session_state.strengths_warning = f"VIA 優勢分析暫時失敗：{e}"
        st.warning(st.session_state.strengths_warning)
        return {}


# =========================================================
# 8. 危機偵測
# =========================================================
CRISIS_KEYWORDS = [
    "想死", "自殺", "輕生", "不想活", "活不下去", "結束生命",
    "傷害自己", "自殘", "割腕", "跳樓", "吃藥死", "殺了自己",
    "傷害別人", "殺人", "想殺", "報復",
]

CRISIS_MESSAGE = """
（我先把語速放慢，也把這件事看得很重要。）

我聽見你現在可能已經不只是累，而是有安全上的風險了。這一刻請不要一個人撐著。

如果你有立即傷害自己或他人的可能，請現在就聯絡當地緊急服務，或請身邊可信任的人陪你一起處理。若你在台灣，可以撥打 119 或 110；也可以聯絡 1925 安心專線、1995 生命線、1980 張老師專線。

你不需要把所有事情一次說清楚。現在最重要的是：先讓一個真人知道你正在危險或快撐不住。
""".strip()


def detect_crisis(text):
    text = str(text)
    return any(keyword in text for keyword in CRISIS_KEYWORDS)


# =========================================================
# 9. UI 小元件
# =========================================================
def render_window_reference():
    st.markdown("""
**💡 容納之窗參考指標**

- **8~10 分（紅區）**：過度激發，例如焦慮、煩躁、恐慌、想發脾氣。
- **4~7 分（綠區）**：容納之窗，例如平靜、安全、能自我調節。
- **0~3 分（藍區）**：過低激發，例如疲憊、無力、麻木、大腦當機。
""")


def add_energy_score(suffix, score):
    today_str = now_tw().strftime("%m/%d")
    st.session_state.energy_log.append({
        "階段": f"{today_str} {suffix}",
        "分數": int(score),
        "排序": len(st.session_state.energy_log) + 1,
        "時間": now_tw().isoformat(),
    })


def get_state_message(score):
    if score >= 8:
        return "看到您剛剛標記的狀態落在比較焦慮、煩躁的紅區。辛苦您了，現在的神經系統可能很緊繃。"
    if score <= 3:
        return "看到您剛剛標記的狀態落在比較疲憊、無力的藍區。辛苦您了，今天可能已經耗掉很多心力。"
    return "看到您剛剛標記的狀態落在相對平穩的綠區，這是一個可以慢慢整理自己的起點。"


# =========================================================
# 10. 側邊欄
# =========================================================
st.sidebar.title("⚙️ 系統設定")

st.sidebar.subheader("🔑 Gemini API Key")
st.sidebar.caption("請使用者貼上自己的 Gemini API Key。Key 只會暫存在本次 session，不會寫進下載檔。")

student_key_1 = st.sidebar.text_input(
    "Gemini API Key 1",
    type="password",
    key="student_api_key_1",
)

student_key_2 = st.sidebar.text_input(
    "Gemini API Key 2（選填）",
    type="password",
    key="student_api_key_2",
)

st.session_state.api_keys_list = parse_api_keys([student_key_1, student_key_2])
has_api_key = len(st.session_state.api_keys_list) > 0

if has_api_key:
    if st.session_state.current_key_index >= len(st.session_state.api_keys_list):
        st.session_state.current_key_index = 0
    st.sidebar.success(f"已輸入 {len(st.session_state.api_keys_list)} 組 API Key。")
    st.sidebar.caption(f"目前使用：第 {st.session_state.current_key_index + 1} / {len(st.session_state.api_keys_list)} 組")
    if len(set(st.session_state.api_keys_list)) < len(st.session_state.api_keys_list):
        st.sidebar.warning("偵測到重複的 API Key。相同 Key 不會增加可用額度。")
    elif len(st.session_state.api_keys_list) > 1:
        st.sidebar.caption("提醒：同一個 Google Cloud project 建立的多支 Key 仍會共用每日 quota。")
else:
    st.sidebar.warning("請先輸入至少 1 組 Gemini API Key。")

if st.session_state.valid_model_name not in MODEL_OPTIONS:
    st.session_state.valid_model_name = DEFAULT_MODEL_NAME

st.sidebar.selectbox(
    "🤖 AI 模型",
    MODEL_OPTIONS,
    index=MODEL_OPTIONS.index(st.session_state.valid_model_name)
    if st.session_state.valid_model_name in MODEL_OPTIONS else 0,
    format_func=lambda model_name: MODEL_LABELS.get(model_name, model_name),
    key="valid_model_name",
)

if st.session_state.get("model_warning"):
    st.sidebar.warning(st.session_state.model_warning)
elif st.session_state.get("active_model_name"):
    st.sidebar.caption(f"實際使用模型：{st.session_state.active_model_name}")

st.sidebar.markdown("---")

if st.session_state.user_nickname:
    st.sidebar.markdown("---")
    st.sidebar.write(f"👤 使用者代號：**{st.session_state.user_nickname}**")

    if st.sidebar.button("🔄 重新開始 / 切換使用者"):
        reset_app(clear_keys=True)
        st.rerun()


# =========================================================
# 11. 主畫面
# =========================================================
st.title(APP_TITLE)

# ------------------------------
# 階段 1：登入
# ------------------------------
if st.session_state.app_phase == "login":
    st.markdown("### 先顧好自己，AI 才能幫上忙。")

    if not has_api_key:
        st.warning("⚠️ 請先在左側邊欄輸入自己的 Gemini API Key。")

    with st.expander("資料使用與隱私提醒", expanded=True):
        st.markdown("""
本工具不會把使用者代號或對話內容儲存至任何由本程式管理的外部資料庫。對話內容會傳送至 Google Gemini API 以產生回應，並暫存在本次瀏覽器 session；只有您主動下載時，才會產生個人 JSON 紀錄檔。

請避免輸入可識別學生、家長、同事或學校個案的個人資料。  
若內容涉及立即安全風險，請優先聯絡真人支持與緊急資源。
""")

        st.checkbox(
            "我了解上述提醒，並同意在此工具中進行自我照顧練習。",
            key="privacy_consent_checkbox",
        )
        st.session_state.privacy_consent = bool(st.session_state.privacy_consent_checkbox)

    tab1, tab2 = st.tabs(["✨ 新的充電", "📂 載入過去紀錄"])

    can_enter = has_api_key and st.session_state.privacy_consent

    with tab1:
        nickname_input = st.text_input(
            "請輸入暱稱或使用者代號：",
            placeholder="例如：A001 或 Ryan",
            disabled=not can_enter,
            key="new_login",
        )

        if st.button("🚀 進入充電站", type="primary", disabled=not can_enter):
            if nickname_input.strip():
                st.session_state.user_nickname = nickname_input.strip()
                st.session_state.start_time = utc_now()
                st.session_state.logout_time = None
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.app_phase = "initial_checkin"
                st.rerun()
            else:
                st.error("❌ 暱稱或使用者代號不能為空。")

    with tab2:
        st.info("上傳先前下載的「充電記憶 JSON」，教練會延續能量走勢與摘要記憶。")

        uploaded_file = st.file_uploader(
            "上傳您的充電紀錄",
            type=["json"],
            disabled=not can_enter,
        )

        if uploaded_file is not None and can_enter:
            try:
                data = json.load(uploaded_file)

                if "history" in data and "energy_log" in data:
                    st.success(f"✅ 成功讀取紀錄。歡迎回來，{data.get('nickname', '老師')}。")

                    if st.button("🚀 繼續今日充電", type="primary"):
                        st.session_state.user_nickname = data.get("nickname", "老師")
                        st.session_state.history = data.get("history", [])
                        st.session_state.energy_log = data.get("energy_log", [])
                        st.session_state.strengths_data = data.get("strengths_data", {})
                        st.session_state.memory_summary = data.get("memory_summary", "")
                        st.session_state.start_time = utc_now()
                        st.session_state.logout_time = None
                        st.session_state.session_id = str(uuid.uuid4())
                        st.session_state.app_phase = "initial_checkin"
                        st.rerun()
                else:
                    st.error("❌ 檔案格式不正確，找不到必要紀錄。")

            except Exception as e:
                st.error(f"❌ 讀取失敗：{e}")


# ------------------------------
# 階段 2：開始前測
# ------------------------------
elif st.session_state.app_phase == "initial_checkin":
    if not has_api_key:
        st.error("❌ API Key 已清空，請在左側欄重新輸入。")
        st.stop()

    st.info(f"歡迎您，{st.session_state.user_nickname}。在開始對話前，先感受一下現在的身心狀態。")
    render_window_reference()

    initial_score = st.slider("👉 您現在的能量落在哪個區間？", 0, 10, 5)

    if st.button("💾 記錄並開始對話", type="primary"):
        add_energy_score("前", initial_score)
        st.session_state.system_prompt = build_coach_system_prompt(initial_score)

        state_msg = get_state_message(initial_score)

        if len(st.session_state.history) == 0:
            welcome_msg = f"""（為您拉開一張舒適的椅子，也把語速放慢一點。）

{state_msg}

這裡不需要表現得很好，也沒有人會評價您。今天最耗能、最辛苦的事情是什麼呢？如果願意，我們可以從一小段開始。"""

            st.session_state.history = [
                {"role": "assistant", "content": welcome_msg}
            ]

        else:
            if not st.session_state.memory_summary and len(st.session_state.history) > RECENT_TURNS_FOR_CHAT:
                with st.spinner("正在整理先前記憶..."):
                    maybe_update_memory(force=True)

            resume_msg = f"""（重新為您倒一杯溫水。）

歡迎回來。{state_msg}

距離上次聊聊又過了一段時間。今天的你，最需要先被接住的是哪一部分呢？"""

            st.session_state.history.append({"role": "assistant", "content": resume_msg})

        st.session_state.app_phase = "chatting"
        st.rerun()


# ------------------------------
# 階段 3：對話中
# ------------------------------
elif st.session_state.app_phase == "chatting":
    if not has_api_key:
        st.error("❌ API Key 已清空，請在左側欄重新輸入。")
        st.stop()

    col1, col2 = st.columns([4, 1])
    with col2:
        if st.button("🏁 結束對話", help="結束本次充電並進行後測"):
            st.session_state.app_phase = "final_checkin"
            st.rerun()

    if st.session_state.memory_summary:
        with st.expander("🧠 教練的壓縮記憶", expanded=False):
            st.write(st.session_state.memory_summary)

    visible_history = st.session_state.history[-80:]
    if len(st.session_state.history) > 80:
        st.info("目前畫面僅顯示最近 80 則訊息；本次完整紀錄仍可在結束後下載為 JSON。")

    for msg in visible_history:
        role = "assistant" if msg["role"] == "assistant" else "user"
        with st.chat_message(role):
            st.write(msg["content"])

    if user_in := st.chat_input("分享您的感受..."):
        st.session_state.history.append({"role": "user", "content": user_in})

        with st.chat_message("user"):
            st.write(user_in)

        if detect_crisis(user_in):
            with st.chat_message("assistant"):
                st.write(CRISIS_MESSAGE)
            st.session_state.history.append({"role": "assistant", "content": CRISIS_MESSAGE})
            st.rerun()

        with st.spinner("⏳ 教練傾聽中..."):
            try:
                resp_text = send_message_safely(user_in)
                st.session_state.history.append({"role": "assistant", "content": resp_text})

                maybe_update_memory()
                st.rerun()

            except Exception as e:
                st.error(f"❌ 發生錯誤：{e}")

    st.caption(
        f"完整紀錄目前 {len(st.session_state.history)} 則；"
        f"實際送給 Gemini 的內容會控制在摘要記憶 + 最近 {RECENT_TURNS_FOR_CHAT} 則對話。"
    )


# ------------------------------
# 階段 4：結束後測
# ------------------------------
elif st.session_state.app_phase == "final_checkin":
    if not has_api_key:
        st.error("❌ API Key 已清空，請在左側欄重新輸入。")
        st.stop()

    st.markdown("### 🏁 梳理完畢，您現在感覺如何？")
    st.info("經過剛剛的梳理與對話，請再次評估您現在的神經系統狀態。")
    render_window_reference()

    final_score = st.slider("👉 對話後的能量區間：", 0, 10, 5)
    ready_for_strengths = strengths_data_is_enough()

    if not ready_for_strengths:
        user_count, char_count = get_strengths_readiness()
        st.info(
            "目前仍可生成能量走勢並下載個人紀錄。"
            f"若想要比較穩定的 VIA 雷達圖，建議再回到對話多分享一點：目前老師回應 {user_count} 則、約 {char_count} 字；"
            "建議至少 3 則、合計約 40 字以上。"
        )

    if st.button("📊 生成我的能量走勢與優勢雷達圖", type="primary"):
        with st.spinner("✨ 正在整理能量軌跡與 VIA 六大美德雷達圖..."):
            add_energy_score("後", final_score)
            maybe_update_memory(force=True)
            st.session_state.strengths_data = analyze_strengths()
            st.session_state.logout_time = utc_now()

        st.session_state.app_phase = "show_chart"
        st.rerun()


# ------------------------------
# 階段 5：顯示圖表與下載
# ------------------------------
elif st.session_state.app_phase == "show_chart":
    st.success("🎉 恭喜您完成了一次自我照顧的練習。來看看這次留下的軌跡。")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("#### 🔋 您的能量流動軌跡")

        if st.session_state.energy_log:
            df_chart = pd.DataFrame(st.session_state.energy_log)

            line = alt.Chart(df_chart).mark_line(color="#424242", size=4).encode(
                x=alt.X(
                    "階段:N",
                    sort=alt.EncodingSortField(field="排序", order="ascending"),
                    title="對話階段",
                    axis=alt.Axis(labelAngle=-45, labelFontSize=12),
                ),
                y=alt.Y("分數:Q", scale=alt.Scale(domain=[0, 10]), title="狀態分數"),
            )

            points = alt.Chart(df_chart).mark_circle(size=150, color="#1E88E5").encode(
                x=alt.X("階段:N", sort=alt.EncodingSortField(field="排序", order="ascending")),
                y=alt.Y("分數:Q"),
                tooltip=["階段", "分數"],
            )

            band_red = alt.Chart(pd.DataFrame({"y1": [7], "y2": [10]})).mark_rect(
                color="#ffcccc", opacity=0.4
            ).encode(y="y1:Q", y2="y2:Q")

            band_green = alt.Chart(pd.DataFrame({"y1": [4], "y2": [7]})).mark_rect(
                color="#ccffcc", opacity=0.4
            ).encode(y="y1:Q", y2="y2:Q")

            band_blue = alt.Chart(pd.DataFrame({"y1": [0], "y2": [4]})).mark_rect(
                color="#cce5ff", opacity=0.4
            ).encode(y="y1:Q", y2="y2:Q")

            first_stage = df_chart["階段"].iloc[0]
            labels = pd.DataFrame({
                "x": [first_stage, first_stage, first_stage],
                "y": [9, 5.5, 2],
                "text": [
                    "紅區：過度激發",
                    "綠區：容納之窗",
                    "藍區：過低激發",
                ],
                "color": ["#d32f2f", "#2e7d32", "#1565c0"],
            })

            text_layer = alt.Chart(labels).mark_text(
                align="left",
                dx=10,
                fontSize=13,
                fontWeight="bold",
                opacity=0.55,
            ).encode(
                x="x:N",
                y="y:Q",
                text="text:N",
                color=alt.Color("color:N", scale=None),
            )

            final_chart = alt.layer(
                band_red,
                band_green,
                band_blue,
                text_layer,
                line,
                points,
            ).properties(height=350)

            st.altair_chart(final_chart, use_container_width=True)
        else:
            st.info("尚無能量紀錄。")

    with col_chart2:
        st.markdown("#### 🌟 您的六大美德優勢 VIA")

        if st.session_state.strengths_data:
            ordered_strengths = {
                key: st.session_state.strengths_data.get(key, 0)
                for key in VIA_KEYS
            }

            df_radar = pd.DataFrame({
                "r": list(ordered_strengths.values()),
                "theta": list(ordered_strengths.keys()),
            })

            fig = px.line_polar(
                df_radar,
                r="r",
                theta="theta",
                line_close=True,
                range_r=[0, 10],
            )

            fig.update_traces(
                fill="toself",
                fillcolor="rgba(255, 165, 0, 0.35)",
                line_color="darkorange",
            )

            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                showlegend=False,
                margin=dict(l=40, r=40, t=20, b=20),
                height=350,
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            detail = st.session_state.get("strengths_warning", "")
            if detail:
                st.info(f"{detail} 您仍可以下載完整紀錄，能量走勢也已保留。")
            else:
                st.info("這次沒有成功產生 VIA 雷達圖。您仍可以下載完整紀錄，能量走勢也已保留。")

    st.markdown("""
> **教練的悄悄話**  
> 情緒是流動的，而您的力量也不是只在狀態好的時候才存在。  
> 即使在耗能的時刻，您仍可能展現了某些值得被看見的優勢。
""")

    st.markdown("---")

    export_data = build_export_data()
    json_str = json.dumps(export_data, ensure_ascii=False, indent=2)

    col_a, col_b = st.columns(2)

    with col_a:
        st.download_button(
            label="📥 下載專屬充電記憶 JSON",
            data=json_str.encode("utf-8-sig"),
            file_name=f"ChargeCoach_Memory_{sanitize_filename(st.session_state.user_nickname)}_{now_tw().strftime('%Y%m%d')}.json",
            mime="application/json",
            type="primary",
        )

    with col_b:
        if st.button("🏠 登出 / 下一位使用者"):
            reset_app(clear_keys=True)
            st.rerun()
