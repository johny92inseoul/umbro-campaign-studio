import os
import re
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from PIL import Image
import streamlit as st
from streamlit_paste_button import paste_image_button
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

st.set_page_config(page_title="Umbro Campaign Studio", layout="wide")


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
if "pasted_files" not in st.session_state:
    st.session_state.pasted_files = {
        "models": [],
        "products": [],
        "backgrounds": [],
        "poses": [],
    }
if "pasted_hashes" not in st.session_state:
    st.session_state.pasted_hashes = {
        "models": set(),
        "products": set(),
        "backgrounds": set(),
        "poses": set(),
    }

st.title("Umbro Campaign Studio")
st.caption("다중 레퍼런스(모델·제품·배경·포즈)와 개별 아트웍·디테일 추출을 결합해 캠페인 컷을 생성합니다.")

with st.sidebar:
    st.header("접속 및 생성 설정")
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
        help="클라우드/로컬 상대경로 기준입니다. 레퍼런스는 아래 항목별 업로더/붙여넣기로도 바로 추가할 수 있습니다.",
    )
    output_dir_str = st.text_input(
        "결과물 저장 폴더 경로",
        value="./outputs",
        help="생성된 결과물이 저장되는 폴더입니다. 웹 화면에서 바로 다운로드하는 것을 권장합니다.",
    )
    model_id = st.text_input("이미지 생성 모델 ID", value="gemini-3.1-flash-image")
    vision_model_id = st.text_input("아트웍 분석 모델 ID", value="gemini-3.5-flash-lite")
    aspect_ratio = st.selectbox("비율", options=["4:5", "1:1", "3:4", "16:9", "9:16"], index=0)
    num_images = st.slider("한 번에 생성할 장수", min_value=1, max_value=6, value=2)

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


def register_pasted_image(paste_result, category_name: str) -> None:
    """클립보드로 붙여넣은 PIL 이미지를 중복 없이 PNG로 저장해 세션 목록에 추가"""
    if paste_result is None or paste_result.image_data is None:
        return

    buf = BytesIO()
    paste_result.image_data.convert("RGB").save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    img_hash = hash(raw_bytes)

    if img_hash in st.session_state.pasted_hashes[category_name]:
        return

    cat_dir = session_upload_root / category_name
    cat_dir.mkdir(parents=True, exist_ok=True)
    idx = len(st.session_state.pasted_files[category_name]) + 1
    dest = cat_dir / f"{st.session_state.session_id}_pasted_{category_name}_{idx:02d}.png"
    dest.write_bytes(raw_bytes)

    st.session_state.pasted_hashes[category_name].add(img_hash)
    st.session_state.pasted_files[category_name].append(str(dest))


def render_paste_controls(category_name: str, button_label: str) -> list[Path]:
    """붙여넣기 버튼 + 붙여넣은 이미지 초기화 버튼 렌더링"""
    p_col1, p_col2 = st.columns([3, 1])
    with p_col1:
        paste_res = paste_image_button(
            label=button_label,
            key=f"paste_btn_{category_name}",
            errors="ignore",
        )
        register_pasted_image(paste_res, category_name)
    with p_col2:
        pasted_list = st.session_state.pasted_files[category_name]
        if pasted_list and st.button("붙여넣기 비우기", key=f"clear_paste_{category_name}"):
            st.session_state.pasted_files[category_name] = []
            st.session_state.pasted_hashes[category_name] = set()
            st.rerun()

    return [Path(p) for p in st.session_state.pasted_files[category_name] if Path(p).exists()]


def combine_sources(
    folder_selected: list[Path],
    uploaded_files,
    pasted_paths: list[Path],
    category_name: str,
) -> list[Path]:
    combined: list[Path] = list(folder_selected)
    seen = {str(p.resolve()) if p.exists() else str(p) for p in combined}

    for up_path in save_uploaded_files(uploaded_files, category_name):
        key = str(up_path.resolve()) if up_path.exists() else str(up_path)
        if key not in seen:
            seen.add(key)
            combined.append(up_path)

    for p_path in pasted_paths:
        key = str(p_path.resolve()) if p_path.exists() else str(p_path)
        if key not in seen:
            seen.add(key)
            combined.append(p_path)

    return combined


model_files = list_all_images(models_dir)
product_files = list_all_images(products_dir)
bg_files = list_all_images(bg_dir)
pose_files = list_all_images(poses_dir)

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. 모델 레퍼런스 (선택 · 업로드 · 붙여넣기)")
    selected_models_folder = st.multiselect(
        "폴더 내 모델 레퍼런스 선택",
        options=model_files,
        format_func=lambda p: format_rel(p, models_dir),
    )
    uploaded_models = st.file_uploader(
        "모델 이미지 파일 업로드",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_models",
    )
    pasted_models = render_paste_controls("models", "📋 모델 이미지 클립보드 붙여넣기")
    selected_models = combine_sources(selected_models_folder, uploaded_models, pasted_models, "models")
    if selected_models:
        st.image([str(p) for p in selected_models], width=110)
    model_notes = st.text_area(
        "모델 고정 특징/분위기 메모",
        height=90,
        placeholder="예: 20대 후반 남성, 슬림 애슬레틱 체형, 차분한 무표정, 자연스러운 시선",
    )

    st.subheader("3. 배경 컨셉 레퍼런스 (선택 · 업로드 · 붙여넣기)")
    selected_bgs_folder = st.multiselect(
        "폴더 내 배경·조명·무드 레퍼런스 선택",
        options=bg_files,
        format_func=lambda p: format_rel(p, bg_dir),
    )
    uploaded_bgs = st.file_uploader(
        "배경/무드 이미지 파일 업로드",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_bgs",
    )
    pasted_bgs = render_paste_controls("backgrounds", "📋 배경/무드 이미지 클립보드 붙여넣기")
    selected_bgs = combine_sources(selected_bgs_folder, uploaded_bgs, pasted_bgs, "backgrounds")
    if selected_bgs:
        st.image([str(p) for p in selected_bgs], width=130)
    bg_notes = st.text_area(
        "배경/조명/무드 메모",
        height=90,
        placeholder="예: 해 질 녘 도심 콘크리트 공간, 낮은 자연광과 긴 그림자, 필름 톤",
    )

with col2:
    st.subheader("2. 제품 레퍼런스 (선택 · 업로드 · 붙여넣기 + 아트웍 추출)")
    selected_products_folder = st.multiselect(
        "폴더 내 제품 2D CAD·실사·디테일 컷 선택",
        options=product_files,
        format_func=lambda p: format_rel(p, products_dir),
    )
    uploaded_products = st.file_uploader(
        "제품 CAD·실사·디테일 이미지 파일 업로드",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_products",
    )
    pasted_products = render_paste_controls("products", "📋 제품 이미지 클립보드 붙여넣기")
    selected_products = combine_sources(selected_products_folder, uploaded_products, pasted_products, "products")
    if selected_products:
        st.image([str(p) for p in selected_products], width=120)

    has_real_photo = st.checkbox("실사 또는 디테일 컷 포함", value=True)

    if st.button("선택한 제품 이미지에서 개별 아트웍·디테일 추출"):
        if not selected_products:
            st.warning("먼저 제품 이미지를 1장 이상 선택하거나 업로드/붙여넣기 해주세요.")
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
        "추가 제품/원단/톤온톤 메모 (개별 항목 외 보충 설명)",
        key="product_notes_input",
        height=110,
        placeholder="원단 감촉, 톤온톤 대비 강조, 추가 지시사항을 적어주세요.",
    )

    st.subheader("4. 포즈 레퍼런스 (선택 · 업로드 · 붙여넣기)")
    selected_poses_folder = st.multiselect(
        "폴더 내 포즈·구도 레퍼런스 선택 (선택사항)",
        options=pose_files,
        format_func=lambda p: format_rel(p, poses_dir),
    )
    uploaded_poses = st.file_uploader(
        "포즈/구도 이미지 파일 업로드",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="upload_poses",
    )
    pasted_poses = render_paste_controls("poses", "📋 포즈/구도 이미지 클립보드 붙여넣기")
    selected_poses = combine_sources(selected_poses_folder, uploaded_poses, pasted_poses, "poses")
    if selected_poses:
        st.image([str(p) for p in selected_poses], width=110)
    pose_notes = st.text_area(
        "포즈/동작/프레이밍 메모",
        height=80,
        placeholder="예: 한쪽 발을 살짝 내디딘 자연스러운 스탠딩, 카메라를 응시하거나 살짝 비껴본 구도",
    )

st.divider()

if st.button(f"캠페인 이미지 {num_images}장 생성", type="primary"):
    all_imgs = [str(p) for p in (selected_models + selected_products + selected_bgs + selected_poses)]
    if not all_imgs:
        st.warning("최소 1장 이상의 레퍼런스 이미지를 선택하거나 업로드/붙여넣기 해주세요.")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uniq = uuid.uuid4().hex[:6]
        base_prefix = "_".join([
            selected_models[0].stem if selected_models else "model",
            selected_products[0].stem if selected_products else "sku",
        ])
        label_prefix = f"{ts}_{st.session_state.session_id}_{uniq}_{base_prefix}"

        progress_bar = st.progress(0)
        status_box = st.empty()
        generated_batch = []

        for idx in range(1, num_images + 1):
            status_box.info(f"{num_images}장 중 {idx}번째 컷 생성 중...")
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
                pose_names=[p.stem for p in selected_poses],
                pose_notes=pose_notes,
                pose_img_count=len(selected_poses),
                aspect_ratio=aspect_ratio,
                variation_index=idx,
                total_variations=num_images,
                extracted_elements=st.session_state.extracted_elements,
            )
            try:
                api_key = resolve_api_key()
                saved_path = generate_campaign_image(
                    prompt=prompt,
                    image_paths=all_imgs,
                    output_dir=str(outputs_dir),
                    model_id=model_id,
                    aspect_ratio=aspect_ratio,
                    label_prefix=label_prefix,
                    index=idx,
                    api_key=api_key,
                )
                generated_batch.append(saved_path)
                st.session_state.history.insert(0, saved_path)
            except TypeError:
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                saved_path = generate_campaign_image(
                    prompt=prompt,
                    image_paths=all_imgs,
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
