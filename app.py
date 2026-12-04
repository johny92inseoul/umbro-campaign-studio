import json
import os
import re
import shutil
import uuid
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from prompt_builder import (
    ROLE_KEYS,
    analyze_product_artwork_items,
    auto_classify_moodboard_images,
    build_disentangled_campaign_prompt,
    crop_element_thumbnail,
    enhance_low_res_product_image,
    extract_disentangled_attributes,
)
from image_generator import generate_campaign_image, get_api_key as _default_get_api_key

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

ROLE_LABELS_KR = {
    "model": "모델(인물만)",
    "concept": "컨셉·무드",
    "background": "배경·공간",
    "tone": "이미지 톤·색감",
    "pose": "포즈·앵글",
}

CONCEPT_PRESETS = [
    "스트릿 (Streetwear)",
    "SF · 퓨처리스틱 (Sci-Fi)",
    "미니멀 (Minimalist)",
    "맥시멀 · 레이어드 (Maximalist)",
    "프레피 · 클래식 스포츠 (Preppy)",
    "아이돌 · K-POP 화보 무드 (Idol Editorial)",
    "고프코어 · 아웃도어 (Gorpcore)",
    "빈티지 풋볼 · 블록코어 (Blokecore)",
]

TONE_PRESETS = [
    "필름 톤 · 코닥/후지 그레인 (Film Grain)",
    "빈티지 페이드 톤 (Vintage Faded)",
    "네거티브 필름 반전 톤 (Negative Tone)",
    "파시티브 슬라이드 고대비 톤 (Positive Slide)",
    "지면 인쇄 · 매거진 하프톤 (Editorial Print)",
    "맑고 쨍한 하이키 톤 (Crisp & Vivid)",
    "흑백 모노톤 · 하이콘트라스트 (B&W Monochrome)",
    "차갑고 시네마틱한 블루/그레이 톤 (Cool Cinematic)",
]

CATEGORY_LABELS = {
    "all": "전체",
    "logo": "로고",
    "emblem": "엠블럼",
    "pattern": "패턴/무늬",
    "number": "숫자",
    "text": "텍스트",
    "detail": "디테일/패치/스트라이프",
}

IMAGE_MODEL_PRESETS = {
    "스튜디오 화보·고정밀 (Gemini 3 Pro Image)": "gemini-3-pro-image",
    "고효율 밸런스·다중합성 (Nano Banana 2.1)": "gemini-nano-banana-2.1",
    "일러스트·화풍 변환 (Gemini 3.1 Flash Image)": "gemini-3.1-flash-image",
    "초고속 시안 테스트 (Gemini 3.1 Flash-Lite Image)": "gemini-3.1-flash-lite-image",
    "직접 입력 (Custom Model ID)": "custom",
}

st.set_page_config(page_title="Umbro Campaign Studio", layout="wide")


def enable_shortcut_paste_bridge() -> None:
    """
    클릭 없이 마우스 커서만 업로드 영역(좌측: 제품, 우측: 통합 무드보드) 위에 올린 상태에서
    Ctrl+V / Cmd+V 단축키로 클립보드 이미지를 1회만 정확히 주입합니다.
    """
    components.html(
        """
        <script>
        (function() {
            const parentDoc = window.parent.document;
            if (parentDoc.__umbroShortcutPasteV4) return;
            parentDoc.__umbroShortcutPasteV4 = true;

            let mouseX = -1;
            let mouseY = -1;

            function getAllUploaders() {
                return Array.from(parentDoc.querySelectorAll('[data-testid="stFileUploader"]'));
            }

            parentDoc.addEventListener('mousemove', function(e) {
                mouseX = e.clientX;
                mouseY = e.clientY;
            }, true);

            function findUploaderUnderCursor() {
                const uploaders = getAllUploaders();
                if (!uploaders.length) return null;

                if (mouseX >= 0 && mouseY >= 0) {
                    for (const u of uploaders) {
                        const r = u.getBoundingClientRect();
                        if (mouseX >= r.left && mouseX <= r.right && mouseY >= r.top && mouseY <= r.bottom) {
                            return u;
                        }
                    }
                    let best = null;
                    let bestDist = Infinity;
                    for (const u of uploaders) {
                        const r = u.getBoundingClientRect();
                        const cx = r.left + r.width / 2;
                        const cy = r.top + r.height / 2;
                        const dist = Math.hypot(mouseX - cx, mouseY - cy);
                        if (dist < bestDist) {
                            bestDist = dist;
                            best = u;
                        }
                    }
                    if (best) return best;
                }
                // 기본값은 우측 통합 무드보드 업로더(인덱스 1)
                return uploaders[1] || uploaders[0];
            }

            parentDoc.addEventListener('paste', function(e) {
                const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
                if (tag === 'input' || tag === 'textarea') return;

                const clipboardData = e.clipboardData || window.parent.clipboardData;
                if (!clipboardData || !clipboardData.items) return;

                let singleImageFile = null;
                for (let i = 0; i < clipboardData.items.length; i++) {
                    const item = clipboardData.items[i];
                    if (item.kind === 'file' && item.type && item.type.startsWith('image/')) {
                        const blob = item.getAsFile();
                        if (blob) {
                            const ext = (item.type.split('/')[1] || 'png').replace('jpeg', 'jpg');
                            const stamp = new Date().toISOString().replace(/[-:.TZ]/g, '').slice(0, 14);
                            singleImageFile = new File([blob], `pasted_${stamp}.${ext}`, { type: item.type });
                            break;
                        }
                    }
                }

                if (!singleImageFile) return;

                const targetUploader = findUploaderUnderCursor();
                if (!targetUploader) return;

                const fileInput = targetUploader.querySelector('input[type="file"]');
                if (!fileInput) return;

                e.preventDefault();
                e.stopPropagation();
                e.stopImmediatePropagation();

                const dt = new DataTransfer();
                dt.items.add(singleImageFile);
                fileInput.files = dt.files;
                fileInput.dispatchEvent(new Event('change', { bubbles: true }));
            }, true);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def get_secret_or_env(key: str) -> str:
    try:
        if key in st.secrets and str(st.secrets[key]).strip():
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


def resolve_api_key() -> str:
    session_key = st.session_state.get("user_api_key", "").strip()
    if session_key:
        return session_key
    secret_key = get_secret_or_env("GEMINI_API_KEY")
    if secret_key:
        return secret_key
    return _default_get_api_key()


def check_access_gate() -> None:
    required_code = get_secret_or_env("APP_ACCESS_CODE")
    if not required_code:
        return
    if st.session_state.get("access_granted", False):
        return

    st.title("Umbro Campaign Studio")
    st.info("팀/승인된 사용자 전용 워크스페이스입니다. 접근 코드를 입력해 주세요.")
    with st.form("access_gate_form"):
        entered_code = st.text_input("접근 코드", type="password")
        submitted = st.form_submit_button("입장하기", type="primary")
        if submitted:
            if entered_code == required_code:
                st.session_state.access_granted = True
                st.rerun()
            else:
                st.error("접근 코드가 일치하지 않습니다.")
    st.stop()


check_access_gate()
enable_shortcut_paste_bridge()

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
if "history" not in st.session_state:
    st.session_state.history = []
if "product_notes_input" not in st.session_state:
    st.session_state.product_notes_input = ""
if "extracted_elements" not in st.session_state:
    st.session_state.extracted_elements = []
if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""
if "prompt_editor_text" not in st.session_state:
    st.session_state.prompt_editor_text = ""
if "last_auto_prompt" not in st.session_state:
    st.session_state.last_auto_prompt = ""
if "prompt_manually_edited" not in st.session_state:
    st.session_state.prompt_manually_edited = False
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "moodboard_registry" not in st.session_state:
    # {path_str: {"roles": {k: bool}, "note": str, "auto_classified": bool}}
    st.session_state.moodboard_registry = {}

# 사이드바: 유저/관리자 모드 및 기본 설정
with st.sidebar:
    st.header("화면 모드")
    if not st.session_state.is_admin:
        st.caption("현재: **유저 모드** (간편 제작 화면)")
        with st.expander("관리자 모드 전환", expanded=False):
            admin_pw = st.text_input("관리자 비밀번호", type="password", key="admin_pw_input")
            if st.button("관리자 로그인", use_container_width=True):
                expected_admin_pw = get_secret_or_env("ADMIN_MODE_PASSWORD") or "umbro2026"
                if admin_pw == expected_admin_pw:
                    st.session_state.is_admin = True
                    st.rerun()
                else:
                    st.error("관리자 비밀번호가 일치하지 않습니다.")
    else:
        st.success("현재: **관리자 모드** (전체 제어 활성)")
        if st.button("유저 모드로 돌아가기", use_container_width=True):
            st.session_state.is_admin = False
            st.rerun()

    is_admin = st.session_state.is_admin

    st.divider()
    st.header("작업 설정")

    work_mode_label = st.radio(
        "작업 목적 선택",
        options=["실사 캠페인 화보", "아트웍·일러스트 변환"],
        index=0,
    )
    work_mode = "illustration" if work_mode_label == "아트웍·일러스트 변환" else "editorial"

    aspect_ratio = st.selectbox("비율", options=["4:5", "1:1", "3:4", "16:9", "9:16"], index=0)
    num_images = st.slider("한 번에 생성할 장수", min_value=1, max_value=6, value=2)

    default_model_id = "gemini-3.1-flash-image" if work_mode == "illustration" else "gemini-nano-banana-2.1"
    default_vision_model = "gemini-3.5-flash-lite"
    asset_root_str = "./reference"
    output_dir_str = "./outputs"

    if is_admin:
        st.divider()
        st.header("관리자 · 엔진 및 경로 설정")
        default_preset_idx = 2 if work_mode == "illustration" else 1
        selected_preset = st.selectbox(
            "이미지 생성 엔진",
            options=list(IMAGE_MODEL_PRESETS.keys()),
            index=default_preset_idx,
        )
        if IMAGE_MODEL_PRESETS[selected_preset] == "custom":
            model_id = st.text_input("커스텀 이미지 모델 ID", value=default_model_id).strip()
        else:
            model_id = IMAGE_MODEL_PRESETS[selected_preset]
            st.caption(f"적용 모델 ID: `{model_id}`")

        vision_model_id = st.text_input("비전 분석 모델 ID", value=default_vision_model)
        st.caption(f"세션 ID: `{st.session_state.session_id}`")

        if bool(get_secret_or_env("GEMINI_API_KEY")):
            st.success("서버 Secrets API 키 연결됨")
        else:
            st.session_state.user_api_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.user_api_key,
                type="password",
            )

        asset_root_str = st.text_input("레퍼런스 기준 폴더 경로", value="./reference")
        output_dir_str = st.text_input("결과물 저장 폴더 경로", value="./outputs")
    else:
        model_id = default_model_id
        vision_model_id = default_vision_model
        if not get_secret_or_env("GEMINI_API_KEY"):
            st.divider()
            st.session_state.user_api_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.user_api_key,
                type="password",
            )

asset_root = Path(asset_root_str.strip() or "./reference")
outputs_dir = Path(output_dir_str.strip() or "./outputs")
session_upload_root = outputs_dir / "_uploads" / st.session_state.session_id
records_dir = outputs_dir / "_records"
RECORDS_INDEX_FILE = records_dir / "history_records.json"

for d in [asset_root, outputs_dir, session_upload_root, records_dir]:
    d.mkdir(parents=True, exist_ok=True)


def load_archive_records() -> list[dict]:
    if not RECORDS_INDEX_FILE.exists():
        return []
    try:
        data = json.loads(RECORDS_INDEX_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_archive_record(record: dict) -> None:
    records = load_archive_records()
    records.insert(0, record)
    RECORDS_INDEX_FILE.write_text(
        json.dumps(records[:100], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def recover_untracked_outputs(out_dir: Path) -> list[Path]:
    if not out_dir.exists():
        return []
    pngs = [p for p in out_dir.glob("*.png") if p.is_file()]
    return sorted(pngs, key=lambda p: p.stat().st_mtime, reverse=True)


def create_full_backup_zip(out_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out_dir.rglob("*"):
            if p.is_file() and "_uploads" not in p.parts:
                zf.write(p, arcname=str(p.relative_to(out_dir)))
    return buf.getvalue()


def save_uploaded_files(uploaded_list, category_name: str) -> list[Path]:
    if not uploaded_list:
        return []
    saved_paths: list[Path] = []
    cat_dir = session_upload_root / category_name
    cat_dir.mkdir(parents=True, exist_ok=True)
    for uf in uploaded_list:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uf.name).name) or "upload.png"
        dest = cat_dir / f"{st.session_state.session_id}_{safe_name}"
        if not dest.exists():
            dest.write_bytes(uf.getbuffer())
        saved_paths.append(dest)
    return saved_paths


is_illus = work_mode == "illustration"

st.title("Umbro Campaign Studio")
st.caption("좌측에 타겟 제품을, 우측 통합 무드보드에 레퍼런스를 한꺼번에 올린 뒤 칩(토글)으로 각 이미지에서 가져올 속성만 정확히 분리 지정하세요.")

left_col, right_col = st.columns([1, 1.35])

# =========================================================
# 좌측 영역: 타겟 제품 전용 (저해상도 자동 업스케일링 + 디테일 추출)
# =========================================================
with left_col:
    st.subheader("1. 타겟 제품 (착용·변환 대상)")
    uploaded_products = st.file_uploader(
        "제품 CAD·실사 이미지 업로드 (커서 올리고 Ctrl+V 가능)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_products_main",
    )
    selected_products = save_uploaded_files(uploaded_products, "products")

    if selected_products:
        p_cols = st.columns(min(len(selected_products), 3))
        for i, p_path in enumerate(selected_products):
            with p_cols[i % len(p_cols)]:
                st.image(str(p_path), caption=p_path.name, use_container_width=True)

    auto_upscale_lowres = st.checkbox(
        "저해상도 제품 이미지 자동 선명화 업스케일링 적용",
        value=True,
        help="작고 흐릿한 제품 이미지의 로고·패턴·봉제선을 고해상도로 선명하게 보정하여 전달합니다.",
    )

    if is_admin:
        has_real_photo = st.checkbox("실사 또는 디테일 컷 포함", value=True)
        if st.button("제품에서 개별 아트웍·디테일 추출", use_container_width=True):
            if not selected_products:
                st.warning("먼저 제품 이미지를 1장 이상 업로드해 주세요.")
            else:
                with st.spinner("저해상도 보정 후 로고, 엠블럼, 패턴, 봉제선을 선별 중입니다..."):
                    try:
                        api_key = resolve_api_key()
                        img_paths = [str(p) for p in selected_products]
                        analysis = analyze_product_artwork_items(
                            image_paths=img_paths,
                            api_key=api_key,
                            product_name=", ".join(p.stem for p in selected_products),
                            vision_model_id=vision_model_id,
                        )
                        st.session_state.extracted_elements = analysis.get("elements", [])
                        if analysis.get("summary") and not st.session_state.product_notes_input.strip():
                            st.session_state.product_notes_input = analysis["summary"]
                        st.success(f"개별 디테일 {len(st.session_state.extracted_elements)}개 추출 완료!")
                    except Exception as e:
                        st.error(f"아트웍 분석 오류: {e}")

        if st.session_state.extracted_elements:
            with st.container(border=True):
                st.markdown("**추출된 개별 아트웍·디테일 검수**")
                card_cols = st.columns(2)
                for idx, el in enumerate(st.session_state.extracted_elements):
                    with card_cols[idx % 2]:
                        with st.container(border=True):
                            crop_img = crop_element_thumbnail(
                                source_image_path=el.get("image_path", ""),
                                box_2d=el.get("box_2d"),
                            )
                            if crop_img is not None:
                                st.image(crop_img, use_container_width=True)
                            cat_kr = CATEGORY_LABELS.get(el.get("category", "detail"), "디테일")
                            el["enabled"] = st.checkbox(
                                f"[{cat_kr}] {el.get('name', '항목')}",
                                value=bool(el.get("enabled", True)),
                                key=f"chk_{el.get('id', idx)}",
                            )
                            el["content"] = st.text_input(
                                "상세 내용",
                                value=el.get("content", ""),
                                key=f"txt_{el.get('id', idx)}",
                            )
    else:
        has_real_photo = True

    product_notes = st.text_area(
        "제품 디테일 보존 메모",
        key="product_notes_input",
        height=95,
        placeholder="예: 가슴 중앙 엄브로 다이아몬드 로고와 소매 배색, 원단 퀼팅 질감 선명하게 유지",
    )

# =========================================================
# 우측 영역: 통합 캠페인 무드보드 + 1-Click 칩/토글 역할 분리
# =========================================================
with right_col:
    st.subheader("2. 통합 캠페인 무드보드 (컨셉 · 톤 · 모델 · 포즈 · 배경)")
    uploaded_moodboard = st.file_uploader(
        "모든 레퍼런스 이미지를 구분 없이 한꺼번에 업로드 (커서 올리고 Ctrl+V 연속 붙여넣기)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_moodboard_all",
    )
    moodboard_paths = save_uploaded_files(uploaded_moodboard, "moodboard")

    # 새로 추가된 이미지가 있으면 AI가 초기 역할 칩을 자동 추천
    unclassified_paths = [
        str(p) for p in moodboard_paths
        if str(p) not in st.session_state.moodboard_registry
    ]
    if unclassified_paths:
        api_key_check = resolve_api_key()
        if api_key_check:
            with st.spinner("업로드된 레퍼런스의 역할(모델/컨셉/배경/톤/포즈)을 자동 분류 중입니다..."):
                try:
                    auto_results = auto_classify_moodboard_images(
                        image_paths=unclassified_paths,
                        api_key=api_key_check,
                        vision_model_id=vision_model_id,
                    )
                    for item in auto_results:
                        st.session_state.moodboard_registry[item["image_path"]] = {
                            "roles": item["roles"],
                            "note": item["quick_note"],
                        }
                except Exception:
                    for p_str in unclassified_paths:
                        st.session_state.moodboard_registry[p_str] = {
                            "roles": {k: (k in ["concept", "tone"]) for k in ROLE_KEYS},
                            "note": "",
                        }
        else:
            for p_str in unclassified_paths:
                st.session_state.moodboard_registry[p_str] = {
                    "roles": {k: (k in ["concept", "tone"]) for k in ROLE_KEYS},
                    "note": "",
                }

    # 프리셋 빠른 선택 (컨셉 & 이미지 톤)
    pre_col1, pre_col2 = st.columns(2)
    with pre_col1:
        selected_concept_presets = st.multiselect(
            "컨셉 프리셋 (중복 선택 가능)",
            options=CONCEPT_PRESETS,
            placeholder="스트릿, SF, 미니멀, 프레피, 아이돌 등...",
        )
    with pre_col2:
        selected_tone_presets = st.multiselect(
            "이미지 톤 프리셋 (중복 선택 가능)",
            options=TONE_PRESETS,
            placeholder="필름톤, 빈티지, 네거티브, 지면인쇄 등...",
        )

    # 업로드된 각 무드보드 이미지별 1-Click 칩/토글 카드 렌더링
    active_moodboard_items: list[dict] = []
    if moodboard_paths:
        st.caption("각 이미지에서 가져올 속성만 켜주세요 (체크하지 않은 요소는 AI가 완전히 무시하여 간섭을 차단합니다):")
        mb_cols = st.columns(2)
        for idx, m_path in enumerate(moodboard_paths):
            p_str = str(m_path)
            reg_entry = st.session_state.moodboard_registry.setdefault(
                p_str,
                {"roles": {k: False for k in ROLE_KEYS}, "note": ""},
            )
            with mb_cols[idx % 2]:
                with st.container(border=True):
                    img_c, chip_c = st.columns([1, 1.35])
                    with img_c:
                        st.image(p_str, use_container_width=True)
                        if reg_entry.get("note"):
                            st.caption(reg_entry["note"])
                    with chip_c:
                        st.markdown(f"**Ref #{idx + 1}**")
                        # 5가지 역할 칩/토글
                        for rk in ROLE_KEYS:
                            reg_entry["roles"][rk] = st.toggle(
                                ROLE_LABELS_KR[rk],
                                value=bool(reg_entry["roles"].get(rk, False)),
                                key=f"chip_{st.session_state.session_id}_{idx}_{rk}",
                            )
            active_moodboard_items.append(
                {
                    "path": p_str,
                    "roles": reg_entry["roles"],
                    "note": reg_entry.get("note", ""),
                }
            )

    creative_notes = st.text_area(
        "통합 디렉팅 메모 (컨셉 · 톤 · 모델 · 포즈/앵글 자유 기술)",
        height=95,
        placeholder="예: 90년대 빈티지 매거진 인쇄 톤에 차가운 콘크리트 배경, 모델은 카메라를 내려다보는 광각 로우 앵글로 역동적인 포즈",
    )

st.divider()

prompt_lang = "en"
if is_admin:
    with st.expander("관리자 · 최종 프롬프트 미리보기 및 수동 편집 (영문 / 국문)", expanded=False):
        p_top_col1, p_top_col2, p_top_col3 = st.columns([2, 3, 1.5])
        with p_top_col1:
            prompt_lang_label = st.radio(
                "기본 프롬프트 언어",
                options=["영문 (English)", "국문 (한국어)"],
                horizontal=True,
                key="prompt_lang_radio",
            )
            prompt_lang = "ko" if prompt_lang_label.startswith("국문") else "en"

        preview_prompt = build_disentangled_campaign_prompt(
            product_names=[p.stem for p in selected_products],
            product_notes=product_notes,
            product_img_count=len(selected_products),
            has_real_photo=has_real_photo,
            concept_presets=selected_concept_presets,
            tone_presets=selected_tone_presets,
            creative_notes=creative_notes,
            disentangled_data={},
            assigned_pose_spec=None,
            aspect_ratio=aspect_ratio,
            variation_index=1,
            total_variations=num_images,
            extracted_elements=st.session_state.extracted_elements,
            work_mode=work_mode,
            prompt_lang=prompt_lang,
        )

        if not st.session_state.prompt_manually_edited:
            st.session_state.prompt_editor_text = preview_prompt
        st.session_state.last_auto_prompt = preview_prompt

        def _on_prompt_editor_change() -> None:
            current = st.session_state.prompt_editor_text.strip()
            auto_val = st.session_state.last_auto_prompt.strip()
            st.session_state.prompt_manually_edited = bool(current and current != auto_val)

        with p_top_col2:
            if st.session_state.prompt_manually_edited:
                st.warning("수동 편집 모드 활성 — 수정된 프롬프트가 우선 적용됩니다.")
            else:
                st.caption("생성 버튼 클릭 시 무드보드 속성 분리 분석 결과가 자동 결합됩니다.")
        with p_top_col3:
            if st.button("자동 프롬프트로 초기화", use_container_width=True):
                st.session_state.prompt_manually_edited = False
                st.session_state.prompt_editor_text = preview_prompt
                st.rerun()

        st.text_area(
            "최종 프롬프트 편집창",
            key="prompt_editor_text",
            height=240,
            on_change=_on_prompt_editor_change,
        )
else:
    st.session_state.prompt_manually_edited = False

btn_label = (
    f"일러스트 아트워크 {num_images}장 생성"
    if is_illus
    else f"캠페인 화보 {num_images}장 생성"
)

if st.button(btn_label, type="primary"):
    if not selected_products and not active_moodboard_items:
        st.warning("최소 1장 이상의 제품 또는 무드보드 레퍼런스를 업로드해 주세요.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uniq = uuid.uuid4().hex[:6]
        base_prefix = selected_products[0].stem if selected_products else ("illus" if is_illus else "campaign")
        label_prefix = f"{ts}_{st.session_state.session_id}_{uniq}_{base_prefix}"

        api_key = resolve_api_key()

        # 1단계: 저해상도 제품 이미지 업스케일링 전처리 저장
        prepared_product_paths: list[str] = []
        if selected_products:
            upscaled_dir = session_upload_root / "products_enhanced"
            upscaled_dir.mkdir(parents=True, exist_ok=True)
            for p_obj in selected_products:
                if auto_upscale_lowres:
                    enhanced_img = enhance_low_res_product_image(str(p_obj), min_dimension=1400)
                    enh_path = upscaled_dir / f"enh_{p_obj.name}"
                    enhanced_img.save(enh_path, format="PNG")
                    prepared_product_paths.append(str(enh_path))
                else:
                    prepared_product_paths.append(str(p_obj))

        # 2단계: 통합 무드보드에서 체크된 칩(토글)별 순수 속성 분리 추출 (간섭 차단)
        disentangled_data: dict = {}
        if active_moodboard_items:
            with st.spinner("무드보드에서 모델·컨셉·배경·톤·포즈 속성을 각각 분리 추출 중입니다..."):
                try:
                    disentangled_data = extract_disentangled_attributes(
                        moodboard_items=active_moodboard_items,
                        api_key=api_key,
                        vision_model_id=vision_model_id,
                    )
                except Exception as e:
                    st.warning(f"속성 분리 분석 중 경미한 오류 (기본 모드로 진행): {e}")

        # 이미지 직접 전달 그룹 (오직 모델/제품/배경/포즈만 선별 전달; 톤/컨셉 전용 이미지는 텍스트로만 전달해 간섭 0%)
        model_ref_paths = disentangled_data.get("model_paths", [])
        bg_ref_paths = disentangled_data.get("background_paths", [])
        pose_ref_paths = disentangled_data.get("pose_paths", [])
        pose_specs = disentangled_data.get("pose_specs", [])
        ext_pose_proposals = disentangled_data.get("extended_pose_proposals", [])

        base_labeled_imgs: list[tuple[str, str]] = (
            [("MODEL_ONLY (Extract Face, Hair, Skin & Body Build ONLY - Ignore Clothes & Background)", p) for p in model_ref_paths]
            + [("TARGET PRODUCT (Must Be Worn / Rendered with 100% Detail Fidelity)", p) for p in prepared_product_paths]
            + [("BACKGROUND_ONLY (Extract Spatial Architecture ONLY - Ignore People & Color Filter)", p) for p in bg_ref_paths]
        )

        progress_bar = st.progress(0)
        status_box = st.empty()
        generated_batch = []
        last_used_prompt = ""

        for idx in range(1, num_images + 1):
            active_pose_paths: list[str] = []
            assigned_spec: dict | None = None

            if pose_ref_paths:
                if idx <= len(pose_ref_paths):
                    p_idx = idx - 1
                    active_pose_paths = [pose_ref_paths[p_idx]]
                    if p_idx < len(pose_specs):
                        assigned_spec = pose_specs[p_idx]
                else:
                    ext_idx = idx - len(pose_ref_paths) - 1
                    if ext_idx < len(ext_pose_proposals):
                        ext_item = ext_pose_proposals[ext_idx]
                        assigned_spec = {
                            "file_name": "Extended Camera Angle Proposal",
                            "camera_angle": ext_item.get("camera_angle", "Complementary high/low editorial angle"),
                            "framing_and_depth": "Dynamic multi-depth framing distinct from previous cuts",
                            "body_formation": ext_item.get("body_formation", "Fresh dynamic choreography"),
                        }
                    else:
                        p_idx = (idx - 1) % len(pose_ref_paths)
                        active_pose_paths = [pose_ref_paths[p_idx]]
                        if p_idx < len(pose_specs):
                            assigned_spec = pose_specs[p_idx]

            status_box.info(f"{num_images}장 중 {idx}번째 이미지 생성 중...")

            step_labeled_imgs = base_labeled_imgs + [
                ("POSE_ANGLE_ONLY (Extract Camera Pitch, Lens Angle & Body Formation ONLY - Ignore Clothes)", p)
                for p in active_pose_paths
            ]
            step_all_imgs = [p for _, p in step_labeled_imgs]

            if is_admin and st.session_state.prompt_manually_edited and st.session_state.prompt_editor_text.strip():
                prompt = st.session_state.prompt_editor_text.strip()
                if assigned_spec:
                    prompt += (
                        f"\n\n[Cut {idx}/{num_images} Assigned Camera Angle & Pose: "
                        f"Angle={assigned_spec.get('camera_angle', '')}, "
                        f"Formation={assigned_spec.get('body_formation', '')}]"
                    )
            else:
                prompt = build_disentangled_campaign_prompt(
                    product_names=[p.stem for p in selected_products],
                    product_notes=product_notes,
                    product_img_count=len(prepared_product_paths),
                    has_real_photo=has_real_photo,
                    concept_presets=selected_concept_presets,
                    tone_presets=selected_tone_presets,
                    creative_notes=creative_notes,
                    disentangled_data=disentangled_data,
                    assigned_pose_spec=assigned_spec,
                    aspect_ratio=aspect_ratio,
                    variation_index=idx,
                    total_variations=num_images,
                    extracted_elements=st.session_state.extracted_elements if is_admin else [],
                    work_mode=work_mode,
                    prompt_lang=prompt_lang,
                )
            last_used_prompt = prompt

            try:
                saved_path = generate_campaign_image(
                    prompt=prompt,
                    image_paths=step_all_imgs,
                    output_dir=str(outputs_dir),
                    model_id=model_id,
                    aspect_ratio=aspect_ratio,
                    label_prefix=label_prefix,
                    index=idx,
                    api_key=api_key,
                    labeled_images=step_labeled_imgs,
                )
                generated_batch.append(saved_path)
                st.session_state.history.insert(0, saved_path)
            except TypeError:
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                saved_path = generate_campaign_image(
                    prompt=prompt,
                    image_paths=step_all_imgs,
                    output_dir=str(outputs_dir),
                    model_id=model_id,
                    aspect_ratio=aspect_ratio,
                    label_prefix=label_prefix,
                    index=idx,
                )
                generated_batch.append(saved_path)
                st.session_state.history.insert(0, saved_path)
            except Exception as e:
                st.error(f"{idx}번째 이미지 생성 중 오류: {e}")

            progress_bar.progress(idx / num_images)

        status_box.success(f"총 {len(generated_batch)}장 생성 완료!")
        if generated_batch:
            batch_ref_dir = records_dir / f"{ts}_{uniq}_refs"
            batch_ref_dir.mkdir(parents=True, exist_ok=True)

            def _snapshot_refs(paths: list[Path], sub: str) -> list[str]:
                saved = []
                sub_dir = batch_ref_dir / sub
                sub_dir.mkdir(parents=True, exist_ok=True)
                for src in paths:
                    if src.exists():
                        dst = sub_dir / src.name
                        shutil.copy2(src, dst)
                        saved.append(str(dst))
                return saved

            record_entry = {
                "id": f"{ts}_{uniq}",
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "work_mode": work_mode,
                "model_id": model_id,
                "aspect_ratio": aspect_ratio,
                "prompt": last_used_prompt,
                "product_notes": product_notes,
                "creative_notes": creative_notes,
                "concept_presets": selected_concept_presets,
                "tone_presets": selected_tone_presets,
                "ref_products": _snapshot_refs(selected_products, "products"),
                "ref_moodboard": _snapshot_refs(moodboard_paths, "moodboard"),
                "outputs": generated_batch,
            }
            save_archive_record(record_entry)

            st.subheader("생성 결과")
            cols = st.columns(min(len(generated_batch), 3))
            for i, img_path in enumerate(generated_batch):
                with cols[i % len(cols)]:
                    p_obj = Path(img_path)
                    st.image(img_path, use_container_width=True)
                    if p_obj.exists():
                        st.download_button(
                            label="이미지 다운로드",
                            data=p_obj.read_bytes(),
                            file_name=p_obj.name,
                            mime="image/png",
                            key=f"dl_{st.session_state.session_id}_{uniq}_{i}_{p_obj.name}",
                        )

# 하단 영역: 유저 모드는 이번 세션 결과만 심플하게 표시, 관리자 모드는 전체 아카이브 및 복구 표시
if is_admin:
    st.divider()
    hist_head_col1, hist_head_col2 = st.columns([3, 1])
    with hist_head_col1:
        st.subheader("관리자 · 생성 아카이브 및 과거 기록 복구")
    with hist_head_col2:
        all_existing_pngs = recover_untracked_outputs(outputs_dir)
        if all_existing_pngs:
            st.download_button(
                label="전체 결과·프롬프트 ZIP 백업",
                data=create_full_backup_zip(outputs_dir),
                file_name=f"umbro_studio_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
                mime="application/zip",
                use_container_width=True,
            )

    archive_records = load_archive_records()
    if archive_records:
        st.caption(f"총 {len(archive_records)}개의 작업 세트가 기록되어 있습니다.")
        for rec in archive_records[:10]:
            valid_outs = [p for p in rec.get("outputs", []) if Path(p).exists()]
            title_str = f"[{rec.get('created_at', '')}] 엔진: {rec.get('model_id', '')} | 결과 {len(valid_outs)}장"
            with st.expander(title_str, expanded=False):
                r_col1, r_col2 = st.columns([2, 1])
                with r_col1:
                    st.markdown("**사용된 최종 프롬프트**")
                    st.code(rec.get("prompt", ""), language="text")
                    if st.button("이 프롬프트로 편집창 복원", key=f"restore_prompt_{rec['id']}"):
                        st.session_state.prompt_editor_text = rec.get("prompt", "")
                        st.session_state.prompt_manually_edited = True
                        st.session_state.product_notes_input = rec.get("product_notes", "")
                        st.rerun()

                with r_col2:
                    st.markdown("**당시 사용한 레퍼런스 원본**")
                    all_saved_refs = rec.get("ref_products", []) + rec.get("ref_moodboard", [])
                    existing_refs = [p for p in all_saved_refs if Path(p).exists()]
                    if existing_refs:
                        st.image(existing_refs, width=85)
                    else:
                        st.caption("보관된 레퍼런스 파일이 없습니다.")

                if valid_outs:
                    st.markdown("**생성된 결과 이미지**")
                    out_cols = st.columns(min(len(valid_outs), 4))
                    for i, out_p in enumerate(valid_outs):
                        with out_cols[i % len(out_cols)]:
                            p_obj = Path(out_p)
                            st.image(str(p_obj), caption=p_obj.name, use_container_width=True)
                            st.download_button(
                                label="다운로드",
                                data=p_obj.read_bytes(),
                                file_name=p_obj.name,
                                mime="image/png",
                                key=f"arc_dl_{rec['id']}_{i}_{p_obj.name}",
                            )

    tracked_paths = {
        str(Path(p).resolve())
        for rec in archive_records
        for p in rec.get("outputs", [])
        if Path(p).exists()
    }
    recovered_only = [
        p for p in recover_untracked_outputs(outputs_dir)
        if str(p.resolve()) not in tracked_paths
    ]
    if recovered_only:
        with st.expander(f"디스크에서 자동 복구된 이전 생성 이미지 ({len(recovered_only)}장)", expanded=False):
            rec_cols = st.columns(4)
            for i, out_file in enumerate(recovered_only[:20]):
                with rec_cols[i % 4]:
                    st.image(str(out_file), caption=out_file.name, use_container_width=True)
                    st.download_button(
                        label="저장",
                        data=out_file.read_bytes(),
                        file_name=out_file.name,
                        mime="image/png",
                        key=f"rec_dl_{i}_{out_file.name}",
                    )
else:
    session_outputs = [Path(p) for p in st.session_state.history if Path(p).exists()]
    if session_outputs:
        st.divider()
        st.subheader("최근 생성한 이미지")
        hist_cols = st.columns(4)
        for i, out_file in enumerate(session_outputs[:8]):
            with hist_cols[i % 4]:
                st.image(str(out_file), use_container_width=True)
                st.download_button(
                    label="다운로드",
                    data=out_file.read_bytes(),
                    file_name=out_file.name,
                    mime="image/png",
                    key=f"user_hist_dl_{st.session_state.session_id}_{i}_{out_file.name}",
                )
