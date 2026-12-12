"""Interactive Streamlit demo client for the FastAPI prediction service."""

import html
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Student Wellbeing Demo",
    page_icon="🧠",
    layout="wide",
)

api_url = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

PLATFORMS = [
    "Facebook",
    "Instagram",
    "KakaoTalk",
    "LINE",
    "LinkedIn",
    "Snapchat",
    "TikTok",
    "Twitter",
    "VKontakte",
    "WeChat",
    "WhatsApp",
    "YouTube",
]
PURPOSES = ["Education", "Entertainment", "Networking", "News"]
ACADEMIC_LEVELS = ["High School", "Undergraduate", "Graduate"]
STRESS_LEVELS = ["Low", "Medium", "High", "Very High"]

GENDER_LABELS = {"Female": "Nữ", "Male": "Nam"}
ACADEMIC_LABELS = {
    "High School": "Trung học phổ thông",
    "Undergraduate": "Đại học",
    "Graduate": "Sau đại học",
}
PURPOSE_LABELS = {
    "Education": "Giáo dục",
    "Entertainment": "Giải trí",
    "Networking": "Kết nối",
    "News": "Tin tức",
}
STRESS_LABELS = {
    "Low": "Thấp",
    "Medium": "Trung bình",
    "High": "Cao",
    "Very High": "Rất cao",
}
FEATURE_LABELS = {
    "Age": "Tuổi",
    "Gender": "Giới tính",
    "Country": "Quốc gia",
    "Academic_Level": "Bậc học",
    "Most_Used_Platform": "Nền tảng",
    "Purpose_Of_Use": "Mục đích",
    "Avg_Daily_Usage_Hours": "Giờ dùng/ngày",
    "Daily_Unlocks": "Mở khóa/ngày",
    "Study_Hours": "Giờ học/ngày",
    "Physical_Activity_Hours": "Vận động/ngày",
    "Sleep_Hours_Per_Night": "Giờ ngủ/đêm",
    "Stress_Level": "Căng thẳng",
}
MODEL_LABELS = {
    "random_forest": "Rừng ngẫu nhiên",
    "hist_gradient_boosting": "HistGradientBoosting",
    "linear_regression": "Hồi quy tuyến tính",
    "dummy": "Mô hình cơ sở",
}

PRESETS = {
    "Cân bằng": {
        "age": 21,
        "gender": "Female",
        "country": "Vietnam",
        "academic_level": "Undergraduate",
        "most_used_platform": "Instagram",
        "purpose_of_use": "Education",
        "avg_daily_usage_hours": 3.0,
        "daily_unlocks": 100,
        "study_hours": 4.0,
        "physical_activity_hours": 1.5,
        "sleep_hours_per_night": 7.5,
        "stress_level": "Medium",
    },
    "Dùng nhiều mạng xã hội": {
        "age": 21,
        "gender": "Female",
        "country": "Vietnam",
        "academic_level": "Undergraduate",
        "most_used_platform": "TikTok",
        "purpose_of_use": "Entertainment",
        "avg_daily_usage_hours": 7.5,
        "daily_unlocks": 240,
        "study_hours": 1.5,
        "physical_activity_hours": 0.5,
        "sleep_hours_per_night": 5.5,
        "stress_level": "Very High",
    },
    "Học tập cao": {
        "age": 21,
        "gender": "Male",
        "country": "Vietnam",
        "academic_level": "Graduate",
        "most_used_platform": "LinkedIn",
        "purpose_of_use": "Education",
        "avg_daily_usage_hours": 2.0,
        "daily_unlocks": 70,
        "study_hours": 7.0,
        "physical_activity_hours": 2.0,
        "sleep_hours_per_night": 8.0,
        "stress_level": "Low",
    },
}

LOW_THRESHOLD = 5.1
HIGH_THRESHOLD = 7.1


@st.cache_data(ttl=60)
def fetch_model_info(url: str) -> dict | None:
    try:
        response = requests.get(f"{url}/model-info", timeout=10)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def score_label(score: float) -> str:
    if score < LOW_THRESHOLD:
        return "thấp"
    if score > HIGH_THRESHOLD:
        return "cao"
    return "trung bình"


def render_score_card(score: float) -> None:
    label = score_label(score)
    tag_class = {"thấp": "tag-low", "trung bình": "tag-mid", "cao": "tag-high"}[label]
    pct = min(max(score / 10, 0.0), 1.0) * 100
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-top">
            <div>
              <div class="result-eyebrow">Điểm ước lượng · thang 0–10</div>
              <div class="result-score">{score:.2f}<span> / 10</span></div>
            </div>
            <div class="result-tag {tag_class}">Mức {label}</div>
          </div>
          <div class="meter"><div class="meter-fill" style="width:{pct:.1f}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_what_if(payload: dict, api_url: str) -> None:
    """Vary one habit, keep the rest, and plot the model's response (/predict/batch)."""
    st.markdown('<div class="section-title">Nếu thay đổi thói quen thì sao?</div>', unsafe_allow_html=True)
    st.caption(
        "Giữ nguyên các thông tin khác, chỉ thay đổi một yếu tố. Đây là phản ứng "
        "của mô hình, không phải quan hệ nhân quả."
    )
    tab_usage, tab_sleep = st.tabs(["📱 Giờ dùng mạng xã hội", "😴 Giờ ngủ"])
    for tab, field, label, grid in [
        (tab_usage, "avg_daily_usage_hours", "Giờ dùng/ngày", [x / 2 for x in range(2, 18)]),
        (tab_sleep, "sleep_hours_per_night", "Giờ ngủ/đêm", [x / 2 for x in range(8, 20)]),
    ]:
        with tab:
            items = [{**payload, field: value} for value in grid]
            try:
                batch = requests.post(
                    f"{api_url}/predict/batch", json={"items": items}, timeout=15
                )
                batch.raise_for_status()
            except requests.RequestException as exc:
                st.error(f"Không lấy được dữ liệu what-if: {exc}")
                continue
            scores = [p["mental_health_score"] for p in batch.json()["predictions"]]
            chart = pd.DataFrame({label: grid, "Điểm dự đoán": scores}).set_index(label)
            st.line_chart(chart, color="#6366f1")


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

    .stApp {
        background:
            radial-gradient(1100px 500px at 8% -10%, #eef2ff 0%, transparent 55%),
            radial-gradient(900px 460px at 100% 0%, #fdf2f8 0%, transparent 50%),
            #f6f7fb;
    }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"] { display: none; }
    #MainMenu, footer { visibility: hidden; }

    .block-container {
        max-width: 1150px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    /* Hero */
    .hero {
        position: relative;
        border-radius: 24px;
        padding: 36px 40px;
        color: #fff;
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 48%, #db2777 100%);
        box-shadow: 0 22px 48px -22px rgba(79, 70, 229, 0.65);
        overflow: hidden;
        margin-bottom: 1.6rem;
    }
    .hero::before {
        content: "";
        position: absolute;
        right: -70px; top: -90px;
        width: 280px; height: 280px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.13);
    }
    .hero::after {
        content: "";
        position: absolute;
        right: 120px; bottom: -120px;
        width: 200px; height: 200px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.09);
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0.55rem 0 0.45rem;
        color: #fff;
    }
    .hero p {
        margin: 0;
        max-width: 660px;
        font-size: 0.95rem;
        line-height: 1.55;
        opacity: 0.92;
    }

    .section-title {
        font-size: 0.76rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #475569;
        font-weight: 700;
        margin: 1.3rem 0 0.6rem;
    }

    /* Cards / bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #e7e9f3 !important;
        border-radius: 18px;
        box-shadow: 0 14px 34px -26px rgba(15, 23, 42, 0.35);
    }
    [data-testid="stVerticalBlockBorderWrapper"] h4 {
        margin: 0 0 0.85rem;
        font-size: 1rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Segmented control (presets) */
    button[data-variant="segmented_control"] {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid #e7e9f3;
        background: #ffffff;
        color: #334155;
    }
    button[data-variant="segmented_control"][data-selected="true"] {
        background: linear-gradient(120deg, #4f46e5, #7c3aed);
        color: #ffffff;
        border-color: transparent;
        box-shadow: 0 10px 22px -14px rgba(79, 70, 229, 0.9);
    }
    button[data-variant="segmented_control"] p { color: #334155 !important; }
    button[data-variant="segmented_control"][data-selected="true"] p,
    button[data-variant="segmented_control"][data-selected="true"] span {
        color: #ffffff !important;
    }

    code {
        background: #eef0f7;
        color: #4338ca;
        border-radius: 6px;
        padding: 1px 6px;
        font-size: 0.82em;
    }

    /* Inputs */
    [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {
        border-radius: 10px !important;
    }
    [data-baseweb="input"]:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.18) !important;
    }

    /* Buttons */
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.1rem;
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(120deg, #4f46e5, #7c3aed);
        color: #fff;
        border: none;
        box-shadow: 0 14px 28px -16px rgba(79, 70, 229, 0.9);
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 18px 34px -16px rgba(79, 70, 229, 0.95);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f7f8ff 0%, #eef0ff 100%);
        border-right: 1px solid #e7e9f3;
    }
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #e7e9f3;
        border-radius: 14px;
        padding: 12px 14px;
        box-shadow: 0 10px 24px -20px rgba(15, 23, 42, 0.5);
    }
    [data-testid="stMetricValue"] { color: #4f46e5; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; border: none; }
    .stTabs [data-baseweb="tab"] {
        background: #f1f2fa;
        border-radius: 10px;
        padding: 0.4rem 0.9rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #4f46e5, #7c3aed) !important;
        color: #fff !important;
    }

    /* Metric result card */
    .result-card {
        background: #fff;
        border: 1px solid #e7e9f3;
        border-radius: 22px;
        padding: 26px 30px 22px;
        box-shadow: 0 20px 46px -32px rgba(79, 70, 229, 0.75);
    }
    .result-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
    }
    .result-eyebrow {
        font-size: 0.74rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 700;
    }
    .result-score {
        font-size: 3.3rem;
        font-weight: 800;
        line-height: 1.05;
        color: #0f172a;
        letter-spacing: -0.03em;
    }
    .result-score span { font-size: 1.15rem; color: #94a3b8; font-weight: 600; }
    .result-tag { padding: 0.4rem 0.95rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem; white-space: nowrap; }
    .tag-low { background: #fee2e2; color: #b91c1c; }
    .tag-mid { background: #fef3c7; color: #b45309; }
    .tag-high { background: #dcfce7; color: #15803d; }
    .meter { height: 12px; background: #eef0f7; border-radius: 999px; overflow: hidden; margin-top: 16px; }
    .meter-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899); }

    [data-testid="stAlert"] { border-radius: 12px; }

    .app-footer {
        margin-top: 2rem;
        padding-top: 1.2rem;
        border-top: 1px solid #e7e9f3;
        text-align: center;
        color: #94a3b8;
        font-size: 0.8rem;
    }

    @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 0.8rem; }
        .hero { padding: 26px 22px; border-radius: 20px; }
        .hero h1 { font-size: 1.55rem; }
        .hero p { font-size: 0.9rem; }
        .result-card { padding: 20px 20px 18px; }
        .result-score { font-size: 2.6rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model_info = fetch_model_info(api_url)
version = html.escape(model_info["model_version"]) if model_info else "—"

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-badge">ML Demo · v{version}</div>
      <h1>Ước lượng điểm sức khỏe tinh thần</h1>
      <p>Demo học máy dùng dữ liệu thói quen mạng xã hội của sinh viên.
      Kết quả là ước lượng thống kê, không phải chẩn đoán hay tư vấn y tế.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="section-title">Mô hình</div>', unsafe_allow_html=True)
    if model_info is None:
        st.warning(
            "Không lấy được `/model-info`. Hãy khởi động FastAPI trước khi xem "
            "thông tin mô hình."
        )
    else:
        st.metric("Phiên bản", model_info["model_version"])
        model_label = MODEL_LABELS.get(model_info["selected_model"], model_info["selected_model"])
        st.caption(f"Mô hình được chọn: `{model_label}`")
        metrics = model_info["metrics"]
        st.write(
            f"Holdout · MAE {metrics['mae']:.3f} · "
            f"RMSE {metrics['rmse']:.3f} · R² {metrics['r2']:.3f}"
        )
        importance = pd.DataFrame(model_info["feature_importance"]).head(10)
        importance["feature"] = importance["feature"].replace(FEATURE_LABELS)
        st.caption("Mức ảnh hưởng (permutation importance, holdout)")
        st.bar_chart(importance.set_index("feature"), color="#8b5cf6", height=300)

    st.divider()
    st.markdown('<div class="section-title">Trạng thái API</div>', unsafe_allow_html=True)
    try:
        health_response = requests.get(f"{api_url}/health", timeout=5)
        health_response.raise_for_status()
        health = health_response.json()
        st.success(f"API: {health.get('status', 'unknown')}")
    except (requests.RequestException, ValueError):
        st.error("API chưa sẵn sàng")

st.markdown('<div class="section-title">Kịch bản mẫu</div>', unsafe_allow_html=True)
preset_name = st.segmented_control(
    "Chọn kịch bản để điền sẵn giá trị",
    list(PRESETS),
    default=list(PRESETS)[0],
    key="preset_name",
    label_visibility="collapsed",
) or list(PRESETS)[0]
preset = PRESETS[preset_name]
suffix = list(PRESETS).index(preset_name)

if st.session_state.get("last_preset") != preset_name:
    st.session_state.pop("prediction", None)
    st.session_state["last_preset"] = preset_name

with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### 👤 Hồ sơ")
            age = st.number_input(
                "Tuổi",
                min_value=18,
                max_value=24,
                value=preset["age"],
                step=1,
                key=f"age_{suffix}",
            )
            gender = st.selectbox(
                "Giới tính",
                ["Female", "Male"],
                index=["Female", "Male"].index(preset["gender"]),
                format_func=GENDER_LABELS.get,
                key=f"gender_{suffix}",
            )
            known_countries = (model_info or {}).get("categories", {}).get("Country", [])
            if known_countries:
                country = st.selectbox(
                    "Quốc gia (giá trị có trong dữ liệu huấn luyện)",
                    known_countries,
                    index=known_countries.index(preset["country"])
                    if preset["country"] in known_countries
                    else 0,
                    key=f"country_{suffix}",
                )
            else:
                country = st.text_input(
                    "Quốc gia", value=preset["country"], key=f"country_{suffix}"
                )
            academic_level = st.selectbox(
                "Bậc học",
                ACADEMIC_LEVELS,
                index=ACADEMIC_LEVELS.index(preset["academic_level"]),
                format_func=ACADEMIC_LABELS.get,
                key=f"academic_{suffix}",
            )
            platform = st.selectbox(
                "Nền tảng dùng nhiều nhất",
                PLATFORMS,
                index=PLATFORMS.index(preset["most_used_platform"]),
                key=f"platform_{suffix}",
            )
            purpose = st.selectbox(
                "Mục đích sử dụng",
                PURPOSES,
                index=PURPOSES.index(preset["purpose_of_use"]),
                format_func=PURPOSE_LABELS.get,
                key=f"purpose_{suffix}",
            )
    with right:
        with st.container(border=True):
            st.markdown("#### 📱 Thói quen")
            usage_hours = st.number_input(
                "Giờ dùng mạng xã hội mỗi ngày",
                min_value=0.0,
                max_value=24.0,
                value=preset["avg_daily_usage_hours"],
                key=f"usage_{suffix}",
            )
            daily_unlocks = st.number_input(
                "Số lần mở khóa mỗi ngày",
                min_value=0,
                max_value=1000,
                value=preset["daily_unlocks"],
                step=1,
                key=f"unlocks_{suffix}",
            )
            study_hours = st.number_input(
                "Giờ học mỗi ngày",
                min_value=0.0,
                max_value=24.0,
                value=preset["study_hours"],
                key=f"study_{suffix}",
            )
            activity_hours = st.number_input(
                "Giờ hoạt động thể chất mỗi ngày",
                min_value=0.0,
                max_value=24.0,
                value=preset["physical_activity_hours"],
                key=f"activity_{suffix}",
            )
            sleep_hours = st.number_input(
                "Giờ ngủ mỗi đêm",
                min_value=0.0,
                max_value=24.0,
                value=preset["sleep_hours_per_night"],
                key=f"sleep_{suffix}",
            )
            stress_level = st.selectbox(
                "Mức độ căng thẳng",
                STRESS_LEVELS,
                index=STRESS_LEVELS.index(preset["stress_level"]),
                format_func=STRESS_LABELS.get,
                key=f"stress_{suffix}",
            )

    submitted = st.form_submit_button("Ước lượng", use_container_width=True, type="primary")

if submitted:
    if not country.strip():
        st.error("Vui lòng nhập quốc gia.")
    else:
        payload = {
            "age": age,
            "gender": gender,
            "country": country.strip(),
            "academic_level": academic_level,
            "most_used_platform": platform,
            "purpose_of_use": purpose,
            "avg_daily_usage_hours": usage_hours,
            "daily_unlocks": daily_unlocks,
            "study_hours": study_hours,
            "physical_activity_hours": activity_hours,
            "sleep_hours_per_night": sleep_hours,
            "stress_level": stress_level,
        }
        try:
            response = requests.post(
                f"{api_url}/predict",
                json=payload,
                timeout=15,
            )
        except requests.RequestException as exc:
            st.error(
                f"Không kết nối được API ({api_url}). "
                f"Hãy khởi động FastAPI trước. Chi tiết: {exc}"
            )
        else:
            if response.status_code == 422:
                st.error(f"Dữ liệu không hợp lệ: {response.text}")
            elif response.status_code >= 400:
                st.error(f"API trả lỗi {response.status_code}: {response.text}")
            else:
                st.session_state["prediction"] = (payload, response.json())

if "prediction" in st.session_state:
    payload, result = st.session_state["prediction"]
    score = result["mental_health_score"]
    st.markdown('<div class="section-title">Kết quả</div>', unsafe_allow_html=True)
    render_score_card(score)
    st.caption(
        "Ngưỡng thấp/trung bình/cao dựa trên phân vị 25/75 của điểm "
        "trong dữ liệu huấn luyện."
    )
    for message in result.get("warnings", []):
        st.warning(message)
    st.info(
        "Đây là dự đoán từ dữ liệu khảo sát và mô hình học máy, "
        "không thể dùng để kết luận tình trạng sức khỏe của một cá nhân."
    )
    show_what_if(payload, api_url)

st.markdown(
    f'<div class="app-footer">API: {html.escape(api_url)} · '
    "Dùng <code>/docs</code> để thử REST API trực tiếp.</div>",
    unsafe_allow_html=True,
)
