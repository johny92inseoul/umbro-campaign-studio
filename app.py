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
    analyze_pose_references,
    analyze_product_artwork_items,
    build_campaign_prompt,
    crop_element_thumbnail,
)
from image_generator import generate_campaign_image, get_api_key as _default_get_api_key

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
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
    클릭 없이 마우스 커서만 업로드 영역(또는 해당 섹션) 위에 올린 상태에서
    Ctrl+V / Cmd+V 단축키로 클립보드 이미지를 1회만 정확히 주입합니다.
    """
    components.html(
        """
        <script>
        (function() {
            const parentDoc = window.parent.document;
            if (parentDoc.__umbroShortcutPasteV3) return;
            parentDoc.__umbroShortcutPasteV3 = true;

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

                return uploaders[2] || uploaders[0];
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
if "analyzed_product_thumbs" not in st.session_state:
    st.session_state.analyzed_product_thumbs = []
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

# 사이드바: 화면 모드 전환 및 설정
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

    # 엔진 및 모델 설정 (유저 모드에서는 자동 권장 엔진 적용, 관리자 모드에서만 노출)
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

        vision_model_id = st.text_input("아트웍 분석 모델 ID", value=default_vision_model)
        st.caption(f"세션 ID: `{st.session_state.session_id}`")

        has_server_key = bool(get_secret_or_env("GEMINI_API_KEY"))
        if has_server_key:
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
models_dir = asset_root / "models"
products_dir = asset_root / "products"
bg_dir = asset_root / "backgrounds"
poses_dir = asset_root / "poses"
outputs_dir = Path(output_dir_str.strip() or "./outputs")
session_upload_root = outputs_dir / "_uploads" / st.session_state.session_id
records_dir = outputs_dir / "_records"
RECORDS_INDEX_FILE = records_dir / "history_records.json"

for d in [models_dir, products_dir, bg_dir, poses_dir, outputs_dir, session_upload_root, records_dir]:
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


def list_all_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: str(p).lower(),
    )


def format_rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return path.name


def save_uploaded_files(uploaded_list, category_name: str) -> list[Path]:
    if not uploaded_list:
        return []
    saved_paths: list[Path] = []
    cat_dir = session_upload_root / category_name
    cat_dir.mkdir(parents=True, exist_ok=True)
    for uf in uploaded_list:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uf.name).name) or "upload.png"
        dest = cat_dir / f"{st.session_state.session_id}_{safe_name}"
        dest.write_bytes(uf.getbuffer())
        saved_paths.append(dest)
    return saved_paths


def combine_sources(folder_selected: list[Path], uploaded_files, category_name: str) -> list[Path]:
    combined: list[Path] = list(folder_selected)
    seen = {str(p.resolve()) if p.exists() else str(p) for p in combined}
    for up_path in save_uploaded_files(uploaded_files, category_name):
        key = str(up_path.resolve()) if up_path.exists() else str(up_path)
        if key not in seen:
            seen.add(key)
            combined.append(up_path)
    return combined


model_files = list_all_images(models_dir)
product_files = list_all_images(products_dir)
bg_files = list_all_images(bg_dir)
pose_files = list_all_images(poses_dir)

is_illus = work_mode == "illustration"

# 상단 타이틀
st.title("Umbro Campaign Studio")
if is_admin:
    st.caption("관리자 모드 — 엔진 제어, 개별 아트웍 크롭 검수, 프롬프트 수동 편집 및 전체 아카이브 복구 기능이 활성화되어 있습니다.")
else:
    st.caption("레퍼런스 이미지를 업로드하거나 업로드 박스 위에서 Ctrl+V로 붙여넣어 캠페인 이미지를 생성하세요.")

col1, col2 = st.columns(2)

with col1:
    model_header = (
        "1. 모델 레퍼런스 (일러스트 변환 시 선택사항)"
        if is_illus
        else "1. 모델 레퍼런스"
    )
    st.subheader(model_header)
    selected_models_folder = (
        st.multiselect(
            "폴더 내 모델 레퍼런스 선택",
            options=model_files,
            format_func=lambda p: format_rel(p, models_dir),
        )
        if model_files
        else []
    )
    uploaded_models = st.file_uploader(
        "모델 이미지 업로드 (커서 올리고 Ctrl+V 가능)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_models",
    )
    selected_models = combine_sources(selected_models_folder, uploaded_models, "models")
    if selected_models:
        st.image([str(p) for p in selected_models], width=110)
    model_notes = st.text_area(
        "모델 메모",
        height=80,
        placeholder="예: 20대 후반 남성, 슬림 애슬레틱 체형, 차분한 표정",
    )

    bg_header = (
        "3. 화풍·매체 스타일 레퍼런스"
        if is_illus
        else "3. 배경 컨셉 레퍼런스"
    )
    st.subheader(bg_header)
    selected_bgs_folder = (
        st.multiselect(
            "폴더 내 배경/화풍 레퍼런스 선택",
            options=bg_files,
            format_func=lambda p: format_rel(p, bg_dir),
        )
        if bg_files
        else []
    )
    uploaded_bgs = st.file_uploader(
        "배경/화풍 이미지 업로드 (커서 올리고 Ctrl+V 가능)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_bgs",
    )
    selected_bgs = combine_sources(selected_bgs_folder, uploaded_bgs, "backgrounds")
    if selected_bgs:
        st.image([str(p) for p in selected_bgs], width=130)
    bg_notes = st.text_area(
        "화풍 또는 배경·조명 메모",
        height=80,
        placeholder=(
            "예: 수채화 번짐 기법과 거친 수채화지 질감"
            if is_illus
            else "예: 해 질 녘 도심 콘크리트 공간, 낮은 자연광과 긴 그림자"
        ),
    )

with col2:
    st.subheader("2. 제품 레퍼런스")
    selected_products_folder = (
        st.multiselect(
            "폴더 내 제품 레퍼런스 선택",
            options=product_files,
            format_func=lambda p: format_rel(p, products_dir),
        )
        if product_files
        else []
    )
    uploaded_products = st.file_uploader(
        "제품 CAD·실사 이미지 업로드 (커서 올리고 Ctrl+V 가능)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_products",
    )
    selected_products = combine_sources(selected_products_folder, uploaded_products, "products")
    if selected_products:
        st.image([str(p) for p in selected_products], width=120)

    # 관리자 모드에서만 노출되는 세부 아트웍 추출 및 크롭 검수 UI
    if is_admin:
        has_real_photo = st.checkbox("실사 또는 디테일 컷 포함", value=True)
        if st.button("선택한 제품 이미지에서 개별 아트웍·디테일 추출"):
            if not selected_products:
                st.warning("먼저 제품 이미지를 1장 이상 선택하거나 업로드해 주세요.")
            else:
                with st.spinner("로고, 엠블럼, 패턴, 디테일을 개별로 선별 중입니다..."):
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
                        st.session_state.analyzed_product_thumbs = img_paths
                        if analysis.get("summary") and not st.session_state.product_notes_input.strip():
                            st.session_state.product_notes_input = analysis["summary"]
                        st.success(f"개별 아트웍·디테일 {len(st.session_state.extracted_elements)}개 추출 완료!")
                    except Exception as e:
                        st.error(f"아트웍 분석 오류: {e}")

        if st.session_state.extracted_elements:
            with st.container(border=True):
                st.markdown("**추출된 개별 아트웍·디테일 항목 검수**")
                ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
                with ctrl_col1:
                    filter_cat = st.selectbox(
                        "유형 필터",
                        options=list(CATEGORY_LABELS.keys()),
                        format_func=lambda k: CATEGORY_LABELS[k],
                        key="element_category_filter",
                    )
                with ctrl_col2:
                    if st.button("전체 선택"):
                        for el in st.session_state.extracted_elements:
                            el["enabled"] = True
                        st.rerun()
                with ctrl_col3:
                    if st.button("전체 해제"):
                        for el in st.session_state.extracted_elements:
                            el["enabled"] = False
                        st.rerun()

                filtered_items = [
                    el
                    for el in st.session_state.extracted_elements
                    if filter_cat == "all" or el.get("category") == filter_cat
                ]

                if not filtered_items:
                    st.caption("선택한 유형에 해당하는 항목이 없습니다.")
                else:
                    card_cols = st.columns(2)
                    for idx, el in enumerate(filtered_items):
                        with card_cols[idx % 2]:
                            with st.container(border=True):
                                crop_img = crop_element_thumbnail(
                                    source_image_path=el.get("image_path", ""),
                                    box_2d=el.get("box_2d"),
                                )
                                if crop_img is not None:
                                    st.image(crop_img, use_container_width=True)

                                cat_kr = CATEGORY_LABELS.get(el.get("category", "detail"), "디테일")
                                checked = st.checkbox(
                                    f"[{cat_kr}] {el.get('name', '항목')}",
                                    value=bool(el.get("enabled", True)),
                                    key=f"chk_{el.get('id', idx)}",
                                )
                                el["enabled"] = checked
                                edited_content = st.text_input(
                                    "내용/위치 보완",
                                    value=el.get("content", ""),
                                    key=f"txt_{el.get('id', idx)}",
                                )
                                el["content"] = edited_content
    else:
        has_real_photo = True

    product_notes = st.text_area(
        "제품 디테일 메모",
        key="product_notes_input",
        height=80,
        placeholder="예: 가슴 중앙 엄브로 로고와 소매 배색 디테일 유지",
    )

    pose_header = (
        "4. 구도·각도 레퍼런스"
        if is_illus
        else "4. 포즈·앵글 레퍼런스"
    )
    st.subheader(pose_header)
    selected_poses_folder = (
        st.multiselect(
            "폴더 내 포즈/구도 레퍼런스 선택",
            options=pose_files,
            format_func=lambda p: format_rel(p, poses_dir),
        )
        if pose_files
        else []
    )
    uploaded_poses = st.file_uploader(
        "포즈/구도 이미지 업로드 (커서 올리고 Ctrl+V 가능)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_poses",
    )
    selected_poses = combine_sources(selected_poses_folder, uploaded_poses, "poses")
    if selected_poses:
        st.image([str(p) for p in selected_poses], width=110)
    pose_notes = st.text_area(
        "포즈·앵글 메모",
        height=80,
        placeholder=(
            "예: 레퍼런스와 동일한 3/4 측면 배치와 각도 유지"
            if is_illus
            else "예: 첨부한 레퍼런스와 비슷한 무드의 다양한 단체 포징 및 하이·로우 앵글 활용"
        ),
    )

st.divider()

prompt_lang = "en"
if is_admin:
    with st.expander("최종 프롬프트 미리보기 및 수동 편집 (영문 / 국문 모두 가능)", expanded=False):
        p_top_col1, p_top_col2, p_top_col3 = st.columns([2, 3, 1.5])
        with p_top_col1:
            prompt_lang_label = st.radio(
                "기본 프롬프트 언어",
                options=["영문 (English)", "국문 (한국어)"],
                horizontal=True,
                key="prompt_lang_radio",
            )
            prompt_lang = "ko" if prompt_lang_label.startswith("국문") else "en"

        auto_preview_prompt = build_campaign_prompt(
            model_names=[p.stem for p in selected_models],
            model_notes=model_notes,
            model_img_count=len(selected_models),
            product_names=[p.stem for p in selected_products],
            product_notes=product_notes,
            product_img_count=len(selected_products),
            has_real_photo=has_real_photo,
            bg_names=[p.stem for p in selected_bgs],
            bg_notes=bg_notes,
            bg_img_count=len(selected_bgs),
            pose_names=[p.stem for p in selected_poses],
            pose_notes=pose_notes,
            pose_img_count=len(selected_poses),
            aspect_ratio=aspect_ratio,
            variation_index=1,
            total_variations=num_images,
            extracted_elements=st.session_state.extracted_elements,
            work_mode=work_mode,
            prompt_lang=prompt_lang,
        )

        if not st.session_state.prompt_manually_edited:
            st.session_state.prompt_editor_text = auto_preview_prompt
        st.session_state.last_auto_prompt = auto_preview_prompt

        def _on_prompt_editor_change() -> None:
            current = st.session_state.prompt_editor_text.strip()
            auto_val = st.session_state.last_auto_prompt.strip()
            st.session_state.prompt_manually_edited = bool(current and current != auto_val)

        with p_top_col2:
            if st.session_state.prompt_manually_edited:
                st.warning("수동 편집 모드 활성 — 수정된 프롬프트가 우선 적용됩니다.")
            else:
                st.caption("자동 동기화 활성 — 영문 또는 국문으로 자유롭게 수정할 수 있습니다.")
        with p_top_col3:
            if st.button("자동 프롬프트로 초기화", use_container_width=True):
                st.session_state.prompt_manually_edited = False
                st.session_state.prompt_editor_text = auto_preview_prompt
                st.rerun()

        st.text_area(
            "생성 모델에 전달될 최종 프롬프트",
            key="prompt_editor_text",
            height=260,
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
    base_labeled_imgs: list[tuple[str, str]] = (
        [("MODEL (Subject Identity Only - Replace Outfit)", str(p)) for p in selected_models]
        + [("TARGET PRODUCT (Must Be Worn / Rendered)", str(p)) for p in selected_products]
        + [("VISUAL STYLE / BACKGROUND & MOOD", str(p)) for p in selected_bgs]
    )

    if not (base_labeled_imgs or selected_poses):
        st.warning("최소 1장 이상의 레퍼런스 이미지를 업로드해 주세요.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uniq = uuid.uuid4().hex[:6]
        base_prefix = "_".join([
            selected_models[0].stem if selected_models else ("illus" if is_illus else "model"),
            selected_products[0].stem if selected_products else "sku",
        ])
        label_prefix = f"{ts}_{st.session_state.session_id}_{uniq}_{base_prefix}"

        api_key = resolve_api_key()
        analyzed_poses: list[dict] = []
        extended_suggestions: list[dict] = []

        if selected_poses:
            with st.spinner("레퍼런스 앵글과 구도를 분석하고 있습니다..."):
                try:
                    pose_analysis = analyze_pose_references(
                        pose_paths=[str(p) for p in selected_poses],
                        api_key=api_key,
                        vision_model_id=vision_model_id,
                    )
                    analyzed_poses = pose_analysis.get("poses", [])
                    extended_suggestions = pose_analysis.get("extended_suggestions", [])
                except Exception:
                    pass

        progress_bar = st.progress(0)
        status_box = st.empty()
        generated_batch = []
        last_used_prompt = ""

        for idx in range(1, num_images + 1):
            active_pose_paths: list[Path] = []
            assigned_spec: dict | None = None

            if selected_poses:
                if idx <= len(selected_poses):
                    p_idx = idx - 1
                    active_pose_paths = [selected_poses[p_idx]]
                    if p_idx < len(analyzed_poses):
                        assigned_spec = analyzed_poses[p_idx]
                else:
                    ext_idx = idx - len(selected_poses) - 1
                    if ext_idx < len(extended_suggestions):
                        ext_item = extended_suggestions[ext_idx]
                        assigned_spec = {
                            "file_name": "AI Extended Angle Proposal",
                            "camera_angle": ext_item.get("camera_angle", "Complementary high/low editorial angle"),
                            "framing_and_depth": "Dynamic multi-depth editorial framing distinct from previous cuts",
                            "group_formation_and_poses": ext_item.get("group_formation_and_poses", "Fresh crew formation matching uploaded energy"),
                            "creative_twist_for_target": "Combine the vibe of the uploaded references with this new camera angle",
                        }
                    else:
                        p_idx = (idx - 1) % len(selected_poses)
                        active_pose_paths = [selected_poses[p_idx]]
                        if p_idx < len(analyzed_poses):
                            base_spec = dict(analyzed_poses[p_idx])
                            base_spec["creative_twist_for_target"] = (
                                "Re-shoot this reference's energy from a noticeably higher or lower camera angle with new body interactions."
                            )
                            assigned_spec = base_spec

            status_box.info(f"{num_images}장 중 {idx}번째 이미지 생성 중...")

            step_labeled_imgs = base_labeled_imgs + [
                ("ASSIGNED POSE & ANGLE REFERENCE (Apply This Specific Angle & Vibe)", str(p))
                for p in active_pose_paths
            ]
            step_all_imgs = [p for _, p in step_labeled_imgs]

            if is_admin and st.session_state.prompt_manually_edited and st.session_state.prompt_editor_text.strip():
                prompt = st.session_state.prompt_editor_text.strip()
                if assigned_spec:
                    prompt += (
                        f"\n\n[컷 {idx}/{num_images} 배정된 레퍼런스 앵글: "
                        f"카메라 앵글={assigned_spec.get('camera_angle', '')}, "
                        f"구도/포징={assigned_spec.get('group_formation_and_poses', '')}]"
                    )
            else:
                prompt = build_campaign_prompt(
                    model_names=[p.stem for p in selected_models],
                    model_notes=model_notes,
                    model_img_count=len(selected_models),
                    product_names=[p.stem for p in selected_products],
                    product_notes=product_notes,
                    product_img_count=len(selected_products),
                    has_real_photo=has_real_photo,
                    bg_names=[p.stem for p in selected_bgs],
                    bg_notes=bg_notes,
                    bg_img_count=len(selected_bgs),
                    pose_names=[p.stem for p in active_pose_paths],
                    pose_notes=pose_notes,
                    pose_img_count=len(active_pose_paths),
                    aspect_ratio=aspect_ratio,
                    variation_index=idx,
                    total_variations=num_images,
                    extracted_elements=st.session_state.extracted_elements if is_admin else [],
                    work_mode=work_mode,
                    prompt_lang=prompt_lang,
                    assigned_pose_spec=assigned_spec,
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
                "model_notes": model_notes,
                "product_notes": product_notes,
                "bg_notes": bg_notes,
                "pose_notes": pose_notes,
                "ref_models": _snapshot_refs(selected_models, "models"),
                "ref_products": _snapshot_refs(selected_products, "products"),
                "ref_bgs": _snapshot_refs(selected_bgs, "backgrounds"),
                "ref_poses": _snapshot_refs(selected_poses, "poses"),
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
                    all_saved_refs = (
                        rec.get("ref_models", [])
                        + rec.get("ref_products", [])
                        + rec.get("ref_bgs", [])
                        + rec.get("ref_poses", [])
                    )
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
