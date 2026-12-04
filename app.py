import os

import re

import uuid

from datetime import datetime

from pathlib import Path

import streamlit as st

import streamlit.components.v1 as components

from prompt_builder import (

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



st.title("Umbro Campaign Studio")

st.caption("다중 레퍼런스와 개별 아트웍·디테일 추출을 결합해 실사 캠페인 화보 및 제품 일러스트를 생성합니다. (업로드 영역 위에서 Ctrl+V / Cmd+V 붙여넣기 지원)")



with st.sidebar:

    st.header("1. 작업 모드 및 엔진")



    work_mode_label = st.radio(

        "작업 목적 선택",

        options=["실사 캠페인 화보", "아트웍·일러스트 변환"],

        index=0,

        help="실사 화보는 모델·제품·배경·포즈를 합성한 사진 결과를, 일러스트 변환은 화풍 레퍼런스의 회화 기법을 제품에 입힌 아트워크를 생성합니다.",

    )

    work_mode = "illustration" if work_mode_label == "아트웍·일러스트 변환" else "editorial"



    default_preset_idx = 2 if work_mode == "illustration" else 1

    selected_preset = st.selectbox(

        "이미지 생성 엔진",

        options=list(IMAGE_MODEL_PRESETS.keys()),

        index=default_preset_idx,

        help="고정밀 화보는 Pro, 균형 잡힌 합성은 Nano Banana 2.1, 일러스트·화풍 변환은 3.1 Flash, 빠른 시안은 Lite를 권장합니다.",

    )



    if IMAGE_MODEL_PRESETS[selected_preset] == "custom":

        model_id = st.text_input("커스텀 이미지 모델 ID", value="gemini-nano-banana-2.1").strip()

    else:

        model_id = IMAGE_MODEL_PRESETS[selected_preset]

        st.caption(f"적용 모델 ID: `{model_id}`")



    vision_model_id = st.text_input("아트웍 분석 모델 ID", value="gemini-3.5-flash-lite")

    aspect_ratio = st.selectbox("비율", options=["4:5", "1:1", "3:4", "16:9", "9:16"], index=0)

    num_images = st.slider("한 번에 생성할 장수", min_value=1, max_value=6, value=2)



    st.divider()

    st.header("2. 접속 및 경로 설정")

    st.caption(f"세션 ID: `{st.session_state.session_id}`")



    has_server_key = bool(get_secret_or_env("GEMINI_API_KEY"))

    if has_server_key:

        st.success("서버 Secrets API 키 연결됨")

    else:

        st.session_state.user_api_key = st.text_input(

            "Gemini API Key",

            value=st.session_state.user_api_key,

            type="password",

            help="입력한 키는 현재 세션 메모리에만 유지되며 저장되지 않습니다.",

        )



    asset_root_str = st.text_input(

        "레퍼런스 기준 폴더 경로",

        value="./reference",

        help="클라우드/로컬 상대경로 기준입니다.",

    )

    output_dir_str = st.text_input(

        "결과물 저장 폴더 경로",

        value="./outputs",

        help="생성된 결과물이 저장되는 폴더입니다.",

    )



asset_root = Path(asset_root_str.strip() or "./reference")

models_dir = asset_root / "models"

products_dir = asset_root / "products"

bg_dir = asset_root / "backgrounds"

poses_dir = asset_root / "poses"

outputs_dir = Path(output_dir_str.strip() or "./outputs")

session_upload_root = outputs_dir / "_uploads" / st.session_state.session_id



for d in [models_dir, products_dir, bg_dir, poses_dir, outputs_dir, session_upload_root]:

    d.mkdir(parents=True, exist_ok=True)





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

if is_illus:

    st.info("🎨 **아트웍·일러스트 변환 모드** 활성화됨 — 모델 없이 제품만 단독으로 일러스트화할 수 있으며, 3번(화풍/매체)과 4번(구도/각도) 레퍼런스를 기준으로 제품 디테일을 보존해 렌더링합니다.")



col1, col2 = st.columns(2)



with col1:

    model_header = (

        "1. 모델 레퍼런스 (일러스트 변환 시 선택사항)"

        if is_illus

        else "1. 모델 레퍼런스 (선택 · 업로드 · Ctrl+V)"

    )

    st.subheader(model_header)

    selected_models_folder = st.multiselect(

        "폴더 내 모델 레퍼런스 선택",

        options=model_files,

        format_func=lambda p: format_rel(p, models_dir),

    )

    uploaded_models = st.file_uploader(

        "모델 이미지 업로드 (영역 위에서 Ctrl+V / Cmd+V 붙여넣기 가능)",

        type=["png", "jpg", "jpeg", "webp"],

        accept_multiple_files=True,

        key="upload_models",

    )

    selected_models = combine_sources(selected_models_folder, uploaded_models, "models")

    if selected_models:

        st.image([str(p) for p in selected_models], width=110)

    model_notes = st.text_area(

        "모델 특징/분위기 메모 (제품 단독 일러스트일 경우 비워두세요)",

        height=90,

        placeholder="예: 20대 후반 남성, 슬림 애슬레틱 체형, 차분한 무표정, 자연스러운 시선",

    )



    bg_header = (

        "3. 화풍·매체 스타일 레퍼런스 (수채화·유화·파스텔 등)"

        if is_illus

        else "3. 배경 컨셉 레퍼런스 (선택 · 업로드 · Ctrl+V)"

    )

    st.subheader(bg_header)

    selected_bgs_folder = st.multiselect(

        "폴더 내 배경/화풍 레퍼런스 선택",

        options=bg_files,

        format_func=lambda p: format_rel(p, bg_dir),

    )

    uploaded_bgs = st.file_uploader(

        "배경/화풍 이미지 업로드 (영역 위에서 Ctrl+V / Cmd+V 붙여넣기 가능)",

        type=["png", "jpg", "jpeg", "webp"],

        accept_multiple_files=True,

        key="upload_bgs",

    )

    selected_bgs = combine_sources(selected_bgs_folder, uploaded_bgs, "backgrounds")

    if selected_bgs:

        st.image([str(p) for p in selected_bgs], width=130)

    bg_notes = st.text_area(

        "화풍/매체 또는 배경/조명 메모",

        height=90,

        placeholder=(

            "예: 수채화 번짐 기법과 거친 수채화지 질감, 여백을 살린 핸드페인팅 터치"

            if is_illus

            else "예: 해 질 녘 도심 콘크리트 공간, 낮은 자연광과 긴 그림자, 필름 톤"

        ),

    )



with col2:

    st.subheader("2. 제품 레퍼런스 (선택 · 업로드 · Ctrl+V + 아트웍 추출)")

    selected_products_folder = st.multiselect(

        "폴더 내 제품 2D CAD·실사·디테일 컷 선택",

        options=product_files,

        format_func=lambda p: format_rel(p, products_dir),

    )

    uploaded_products = st.file_uploader(

        "제품 이미지 업로드 (영역 위에서 Ctrl+V / Cmd+V 붙여넣기 가능)",

        type=["png", "jpg", "jpeg", "webp"],

        accept_multiple_files=True,

        key="upload_products",

    )

    selected_products = combine_sources(selected_products_folder, uploaded_products, "products")

    if selected_products:

        st.image([str(p) for p in selected_products], width=120)



    has_real_photo = st.checkbox("실사 또는 디테일 컷 포함", value=True)



    if st.button("선택한 제품 이미지에서 개별 아트웍·디테일 추출"):

        if not selected_products:

            st.warning("먼저 제품 이미지를 1장 이상 선택하거나 업로드해 주세요.")

        else:

            with st.spinner("로고, 엠블럼, 패턴/무늬, 숫자, 텍스트, 패치/디테일을 개별로 선별 중입니다..."):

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

                    st.success(

                        f"개별 아트웍·디테일 {len(st.session_state.extracted_elements)}개 추출 완료! "

                        "아래 크롭 썸네일로 개별 항목을 확인해 주세요."

                    )

                except Exception as e:

                    st.error(f"아트웍 분석 오류: {e}")



    if st.session_state.extracted_elements:

        with st.container(border=True):

            st.markdown("**추출된 개별 아트웍·디테일 항목 검수 (크롭 썸네일)**")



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



                            if el.get("content"):

                                st.caption(f"내용/무늬: {el['content']}")

                            if el.get("location"):

                                st.caption(f"위치: {el['location']}")

                            if el.get("color_and_tone"):

                                st.caption(f"컬러/톤: {el['color_and_tone']}")



                            edited_content = st.text_input(

                                "내용/위치 보완",

                                value=el.get("content", ""),

                                key=f"txt_{el.get('id', idx)}",

                            )

                            el["content"] = edited_content



    elif st.session_state.analyzed_product_thumbs:

        with st.container(border=True):

            st.caption("원본 제품 레퍼런스 썸네일")

            thumb_cols = st.columns(min(len(st.session_state.analyzed_product_thumbs), 4))

            for idx, thumb_path in enumerate(st.session_state.analyzed_product_thumbs):

                with thumb_cols[idx % len(thumb_cols)]:

                    st.image(

                        thumb_path,

                        caption=Path(thumb_path).name,

                        use_container_width=True,

                    )



    product_notes = st.text_area(

        "추가 제품/원단/디테일 보존 메모",

        key="product_notes_input",

        height=110,

        placeholder="원단 감촉, 퀼팅/퍼/스웨이드 디테일, 톤온톤 로고 보존 지시사항을 적어주세요.",

    )



    pose_header = (

        "4. 구도·각도·배치 레퍼런스 (신발 배치/앵글 기준)"

        if is_illus

        else "4. 포즈 레퍼런스 (선택 · 업로드 · Ctrl+V)"

    )

    st.subheader(pose_header)

    selected_poses_folder = st.multiselect(

        "폴더 내 포즈/구도 레퍼런스 선택",

        options=pose_files,

        format_func=lambda p: format_rel(p, poses_dir),

    )

    uploaded_poses = st.file_uploader(

        "포즈/구도 이미지 업로드 (영역 위에서 Ctrl+V / Cmd+V 붙여넣기 가능)",

        type=["png", "jpg", "jpeg", "webp"],

        accept_multiple_files=True,

        key="upload_poses",

    )

    selected_poses = combine_sources(selected_poses_folder, uploaded_poses, "poses")

    if selected_poses:

        st.image([str(p) for p in selected_poses], width=110)

    pose_notes = st.text_area(

        "구도/각도 또는 포즈/프레이밍 메모",

        height=80,

        placeholder=(

            "예: 레퍼런스 이미지와 동일한 3/4 측면 신발 배치, 각도, 비율 및 구도를 그대로 유지"

            if is_illus

            else "예: 한쪽 발을 살짝 내디딘 자연스러운 스탠딩, 카메라를 응시하거나 살짝 비껴본 구도"

        ),

    )



st.divider()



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

            st.warning("수동 편집 모드 활성 — 입력하신 영문/국문 프롬프트가 우선 적용됩니다.")

        else:

            st.caption("자동 동기화 활성 — 영문 또는 국문으로 자유롭게 수정할 수 있습니다.")

    with p_top_col3:

        if st.button("자동 프롬프트로 초기화", use_container_width=True):

            st.session_state.prompt_manually_edited = False

            st.session_state.prompt_editor_text = auto_preview_prompt

            st.rerun()



    st.text_area(

        "생성 모델에 전달될 최종 프롬프트 (영문·국문·혼용 모두 자유롭게 입력/수정 가능)",

        key="prompt_editor_text",

        height=280,

        on_change=_on_prompt_editor_change,

    )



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
        st.warning("최소 1장 이상의 레퍼런스 이미지를 선택하거나 업로드해 주세요.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uniq = uuid.uuid4().hex[:6]
        base_prefix = "_".join([
            selected_models[0].stem if selected_models else ("illus" if is_illus else "model"),
            selected_products[0].stem if selected_products else "sku",
        ])
        label_prefix = f"{ts}_{st.session_state.session_id}_{uniq}_{base_prefix}"

        progress_bar = st.progress(0)
        status_box = st.empty()
        generated_batch = []

        for idx in range(1, num_images + 1):
            status_box.info(f"{num_images}장 중 {idx}번째 컷 생성 중... (엔진: {model_id})")

            # 컷마다 포즈 레퍼런스 고착을 막기 위해:
            # 홀수 컷(1,3,5)은 포즈 레퍼런스 중 1장만 순환 참고, 짝수 컷(2,4,6)은 이미지 없이 텍스트 앵글 디렉션만으로 자유 창작
            active_pose_paths: list[Path] = []
            if selected_poses:
                if idx % 2 == 1:
                    picked_pose = selected_poses[((idx - 1) // 2) % len(selected_poses)]
                    active_pose_paths = [picked_pose]

            step_labeled_imgs = base_labeled_imgs + [
                ("POSE & VIBE INSPIRATION (Mood Only - Vary Camera Angle & Formation)", str(p))
                for p in active_pose_paths
            ]
            step_all_imgs = [p for _, p in step_labeled_imgs]

            if st.session_state.prompt_manually_edited and st.session_state.prompt_editor_text.strip():
                prompt = st.session_state.prompt_editor_text.strip()
                angle_hints = [
                    "High-angle top-down bird's-eye camera perspective looking down at the group",
                    "Dramatic low-angle wide-angle shot looking upward from floor level",
                    "Dynamic walking/candid motion shot from a diagonal perspective",
                    "Tight layered medium-closeup group shot with foreground/background depth",
                    "Multi-level staggered heights (sitting, crouching, standing) with tilted framing",
                    "Wide-angle perspective with 1-2 models close to the lens and others spread behind",
                ]
                chosen_angle = angle_hints[(idx - 1) % len(angle_hints)]
                if num_images > 1:
                    prompt += f"\n\n[Cut {idx}/{num_images} Mandatory Camera & Pose Direction: {chosen_angle}. Do NOT repeat the same eye-level static layout.]"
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
                    extracted_elements=st.session_state.extracted_elements,
                    work_mode=work_mode,
                    prompt_lang=prompt_lang,
                )
            try:
                api_key = resolve_api_key()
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
                st.error(f"{idx}번째 컷 생성 중 오류: {e}")

            progress_bar.progress(idx / num_images)



        status_box.success(f"총 {len(generated_batch)}장 생성 완료! 저장 위치: {outputs_dir}")

        if generated_batch:

            st.subheader("이번 배치 생성 결과")

            cols = st.columns(min(len(generated_batch), 3))

            for i, img_path in enumerate(generated_batch):

                with cols[i % len(cols)]:

                    p_obj = Path(img_path)

                    st.image(img_path, caption=p_obj.name, use_container_width=True)

                    if p_obj.exists():

                        st.download_button(

                            label="다운로드",

                            data=p_obj.read_bytes(),

                            file_name=p_obj.name,

                            mime="image/png",

                            key=f"dl_{st.session_state.session_id}_{uniq}_{i}_{p_obj.name}",

                        )



st.divider()

st.subheader("이번 세션 생성 히스토리")

session_outputs = [Path(p) for p in st.session_state.history if Path(p).exists()]

if session_outputs:

    hist_cols = st.columns(4)

    for i, out_file in enumerate(session_outputs[:16]):

        with hist_cols[i % 4]:

            st.image(str(out_file), caption=out_file.name, use_container_width=True)

            st.download_button(

                label="저장",

                data=out_file.read_bytes(),

                file_name=out_file.name,

                mime="image/png",

                key=f"hist_dl_{st.session_state.session_id}_{i}_{out_file.name}",

            )

else:

    st.caption("아직 이번 세션에서 생성된 이미지가 없습니다.")
