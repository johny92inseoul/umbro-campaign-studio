import json
import re
from pathlib import Path
from typing import Any
from PIL import Image
from google import genai
from google.genai import types


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {"summary": "", "elements": []}

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"summary": "", "elements": parsed}
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {"summary": text, "elements": []}


def crop_element_thumbnail(
    source_image_path: str,
    box_2d: list[int] | None,
    pad_ratio: float = 0.08,
) -> Image.Image | None:
    """[ymin, xmin, ymax, xmax] (0~1000 정규화 좌표) 기준으로 디테일 크롭 이미지 반환"""
    path = Path(source_image_path)
    if not path.exists():
        return None

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size

        if not box_2d or len(box_2d) != 4:
            return rgb.copy()

        ymin, xmin, ymax, xmax = box_2d
        if max(abs(v) for v in box_2d) <= 1.0:
            ymin, xmin, ymax, xmax = (
                int(ymin * 1000),
                int(xmin * 1000),
                int(ymax * 1000),
                int(xmax * 1000),
            )

        ymin = max(0, min(1000, int(ymin)))
        xmin = max(0, min(1000, int(xmin)))
        ymax = max(0, min(1000, int(ymax)))
        xmax = max(0, min(1000, int(xmax)))

        if xmax <= xmin or ymax <= ymin:
            return rgb.copy()

        box_w = xmax - xmin
        box_h = ymax - ymin
        px = int(box_w * pad_ratio)
        py = int(box_h * pad_ratio)

        left = max(0, int((max(0, xmin - px) / 1000.0) * w))
        top = max(0, int((max(0, ymin - py) / 1000.0) * h))
        right = min(w, int((min(1000, xmax + px) / 1000.0) * w))
        bottom = min(h, int((min(1000, ymax + py) / 1000.0) * h))

        if right <= left or bottom <= top:
            return rgb.copy()

        return rgb.crop((left, top, right, bottom))


def analyze_pose_references(
    pose_paths: list[str],
    api_key: str,
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """
    첨부된 각 포즈 레퍼런스 이미지의 고유한 카메라 앵글, 프레이밍, 인물 배치/대형,
    포즈 무드를 개별 분석하고, 레퍼런스 외에 확장 제안할 수 있는 대조 앵글까지 도출합니다.
    """
    valid_paths = [p for p in pose_paths if p and Path(p).exists()]
    if not valid_paths:
        return {"poses": [], "extended_suggestions": []}

    client = genai.Client(api_key=api_key)
    contents: list[Any] = []
    for idx, p in enumerate(valid_paths):
        contents.append(f"[Pose Reference {idx}: {Path(p).name}]")
        with Image.open(p) as im:
            contents.append(im.copy())

    instruction = """
You are an editorial fashion photographer and creative director analyzing pose & composition reference images.
Inspect EACH provided [Pose Reference k] individually and identify what makes its camera angle, framing, and group/subject posing distinct from the others.

Return STRICT JSON only:
{
  "poses": [
    {
      "image_index": 0,
      "camera_angle": "Exact camera angle & lens perspective (e.g., High-angle top-down 60-degree view / Low-angle wide upward shot / Eye-level medium group shot / Diagonal off-center full-body)",
      "framing_and_depth": "Shot scale & depth layering (e.g., Full-body staggered depth / Tight waist-up overlapping crew / Wide environmental framing)",
      "group_formation_and_poses": "Detailed description of how subjects are positioned, height levels (standing, crouching, sitting), body interactions, and energy",
      "creative_twist_for_target": "How to adapt this specific angle and formation for our target campaign while keeping it fresh and dynamic (not a stiff copy)"
    }
  ],
  "extended_suggestions": [
    {
      "camera_angle": "A complementary high-impact camera angle (e.g., Steep Top-Down Bird's-Eye View or Dramatic Floor-Level Low Angle) that expands upon the uploaded references' vibe",
      "group_formation_and_poses": "A fresh, dynamic group formation matching the exact energy and mood of the uploaded references"
    }
  ]
}
""".strip()

    contents.append(instruction)

    response = client.models.generate_content(
        model=vision_model_id,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )

    parsed = _extract_json_payload(response.text or "")
    raw_poses = parsed.get("poses") or []
    analyzed_list: list[dict[str, Any]] = []

    for idx, p in enumerate(valid_paths):
        matched = next(
            (item for item in raw_poses if isinstance(item, dict) and int(item.get("image_index", -1)) == idx),
            None,
        )
        if matched is None and idx < len(raw_poses) and isinstance(raw_poses[idx], dict):
            matched = raw_poses[idx]
        matched = matched or {}

        analyzed_list.append(
            {
                "image_index": idx,
                "image_path": p,
                "file_name": Path(p).name,
                "camera_angle": str(matched.get("camera_angle", "Distinct editorial camera angle from reference")).strip(),
                "framing_and_depth": str(matched.get("framing_and_depth", "Layered editorial framing")).strip(),
                "group_formation_and_poses": str(matched.get("group_formation_and_poses", "Dynamic natural poses matching reference")).strip(),
                "creative_twist_for_target": str(matched.get("creative_twist_for_target", "Adapt this angle dynamically with fresh posture variations")).strip(),
            }
        )

    raw_ext = parsed.get("extended_suggestions") or []
    ext_list = [item for item in raw_ext if isinstance(item, dict)]

    return {
        "poses": analyzed_list,
        "extended_suggestions": ext_list,
    }


def analyze_product_artwork_items(
    image_paths: list[str],
    api_key: str,
    product_name: str = "Product",
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    client = genai.Client(api_key=api_key)

    valid_paths: list[str] = []
    contents: list[Any] = []
    for idx, p in enumerate(image_paths):
        if p and Path(p).exists():
            valid_paths.append(p)
            contents.append(f"[Image {idx}: {Path(p).name}]")
            with Image.open(p) as im:
                contents.append(im.copy())

    instruction = f"""
You are a technical apparel and footwear art director analyzing product/CAD images for "{product_name}".
Carefully inspect every provided image and extract EACH individual graphic or product detail element separately so nothing is merged or missed.

Identify individual items across these categories:
- logo (brand wordmarks, diamond/icon marks, embossed/debossed sole or insole logos)
- emblem (crests, badges, team/club emblems)
- pattern (all-over graphics, quilted stitching patterns, jacquard/geometric/diamond/camo/stripe patterns, subtle tone-on-tone textures)
- number (jersey numbers, pant numbers, numerical badges)
- text (slogans, quotes, labels, callouts, alphanumeric codes)
- detail (collar/cuff trim, plush faux-fur lining, suede/nylon panels, laces/eyelets/straps, chunky lugged outsoles, woven labels, stitching details)

Pay EXTRA attention to:
1. Small logos, subtle tone-on-tone embossings, and material contrasts.
2. Exact placement on the product.
3. Accurate image_index (0-based index corresponding to [Image k]) and bounding box [ymin, xmin, ymax, xmax] on a 0 to 1000 scale tightly enclosing that specific element.

Return STRICT JSON only (no markdown outside JSON, no commentary):
{{
  "summary": "Brief 1-2 line overview of base colors, materials, fabric/tone-on-tone mood, and product structure.",
  "elements": [
    {{
      "category": "logo|emblem|pattern|number|text|detail",
      "name": "Short clear label in Korean/English",
      "content": "Exact text/number/symbol or visual/material motif description",
      "location": "Exact product/image placement",
      "color_and_tone": "Exact colors and whether tone-on-tone / tonal / contrasting",
      "image_index": 0,
      "box_2d": [ymin, xmin, ymax, xmax]
    }}
  ]
}}
""".strip()

    contents.append(instruction)

    response = client.models.generate_content(
        model=vision_model_id,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )

    parsed = _extract_json_payload(response.text or "")
    raw_elements = parsed.get("elements")
    normalized_elements: list[dict[str, Any]] = []

    if isinstance(raw_elements, list):
        for i, item in enumerate(raw_elements):
            if not isinstance(item, dict):
                continue
            try:
                img_idx = int(item.get("image_index", 0))
            except (TypeError, ValueError):
                img_idx = 0
            if img_idx < 0 or img_idx >= len(valid_paths):
                img_idx = 0

            box = item.get("box_2d")
            clean_box: list[int] | None = None
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    clean_box = [int(round(float(v))) for v in box]
                except (TypeError, ValueError):
                    clean_box = None

            cat = str(item.get("category", "detail")).strip().lower()
            if cat not in {"logo", "emblem", "pattern", "number", "text", "detail"}:
                cat = "detail"

            normalized_elements.append(
                {
                    "id": f"elem_{i}_{img_idx}",
                    "category": cat,
                    "name": str(item.get("name", f"디테일 {i + 1}")).strip(),
                    "content": str(item.get("content", "")).strip(),
                    "location": str(item.get("location", "")).strip(),
                    "color_and_tone": str(item.get("color_and_tone", "")).strip(),
                    "image_index": img_idx,
                    "image_path": valid_paths[img_idx] if valid_paths else "",
                    "box_2d": clean_box,
                    "enabled": True,
                }
            )

    return {
        "summary": str(parsed.get("summary", "")).strip(),
        "elements": normalized_elements,
        "valid_paths": valid_paths,
    }


def format_selected_elements_for_prompt(elements: list[dict[str, Any]]) -> str:
    active = [e for e in elements if e.get("enabled", True)]
    if not active:
        return ""
    lines = ["Individually verified graphic & product detail items (preserve every single item accurately):"]
    for idx, item in enumerate(active, start=1):
        lines.append(
            f"  {idx}. [{item.get('category', 'detail').upper()}] {item.get('name', 'Item')} "
            f"— content/motif: {item.get('content', 'N/A')} | "
            f"placement: {item.get('location', 'As shown in reference')} | "
            f"color/tone: {item.get('color_and_tone', 'Faithful to reference')}"
        )
    return "\n".join(lines)


def build_campaign_prompt(
    model_names: list[str],
    model_notes: str,
    model_img_count: int,
    product_names: list[str],
    product_notes: str,
    product_img_count: int,
    has_real_photo: bool,
    bg_names: list[str],
    bg_notes: str,
    bg_img_count: int,
    pose_names: list[str],
    pose_notes: str,
    pose_img_count: int,
    aspect_ratio: str = "4:5",
    variation_index: int = 1,
    total_variations: int = 1,
    extracted_elements: list[dict[str, Any]] | None = None,
    work_mode: str = "editorial",
    prompt_lang: str = "en",
    assigned_pose_spec: dict[str, Any] | None = None,
) -> str:
    active_elements = [e for e in (extracted_elements or []) if e.get("enabled", True)]

    if prompt_lang == "ko":
        elements_lines = []
        if active_elements:
            elements_lines.append("개별 검증된 그래픽 및 제품 디테일 항목 (누락 없이 정확히 보존):")
            for idx, item in enumerate(active_elements, start=1):
                elements_lines.append(
                    f"  {idx}. [{item.get('category', 'detail').upper()}] {item.get('name', '항목')} "
                    f"— 내용/무늬: {item.get('content', '참고 이미지 기준')} | "
                    f"위치: {item.get('location', '참고 이미지와 동일')} | "
                    f"컬러/톤: {item.get('color_and_tone', '원본과 동일')}"
                )
        elements_block_ko = "\n".join(elements_lines)
        combined_product_ko = "\n".join(
            part for part in [elements_block_ko, product_notes.strip()] if part
        )

        # 이번 컷에 배정된 개별 레퍼런스 앵글·구도 분석 명세 구성
        if assigned_pose_spec:
            pose_detail_ko = (
                f"   - [이 컷에 배정된 레퍼런스 앵글 분석 ({assigned_pose_spec.get('file_name', '선택 레퍼런스')})]\n"
                f"     · 카메라 앵글/시점: {assigned_pose_spec.get('camera_angle', '')}\n"
                f"     · 프레이밍 및 깊이감: {assigned_pose_spec.get('framing_and_depth', '')}\n"
                f"     · 대형 및 포즈 특징: {assigned_pose_spec.get('group_formation_and_poses', '')}\n"
                f"     · 연출 적용 방향: {assigned_pose_spec.get('creative_twist_for_target', '')}"
            )
        else:
            pose_detail_ko = f"   - 포즈/앵글 디렉션: {pose_notes or '레퍼런스 무드를 확장한 새로운 카메라 앵글과 역동적 포징'}"

        if work_mode == "illustration":
            model_sec_ko = (
                f"1. 인물/모델 레퍼런스 ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):\n"
                f"   - 모델이 대상 제품(의류/신발)을 직접 착용한 모습으로 그리되, 화풍 레퍼런스와 동일한 수작업 일러스트 기법으로 묘사하세요.\n"
                f"   - 인물 메모: {model_notes or '화풍 매체와 자연스럽게 어우러지도록 표현'}\n"
                if (model_img_count > 0 or model_notes.strip())
                else "1. 피사체 모드: 인물 없는 단독 제품 일러스트레이션 (대상 제품만 단독으로 렌더링).\n"
            )
            return f"""
[최우선 절대 규칙 - 원본 이미지 복사 금지 & 회화적 일러스트 변환]
- 입력된 레퍼런스 이미지 중 어느 하나라도 원본 사진 그대로 복사하여 출력하는 것을 엄격히 금지합니다.
- 반드시 '대상 제품 레퍼런스(TARGET PRODUCT)'의 형태와 디테일을 추출한 뒤, '화풍 레퍼런스(VISUAL STYLE)'의 회화적 붓터치·매체 질감으로 새롭게 그려낸 일러스트 작품을 생성하세요.
- 목표 화면 비율: {aspect_ratio} (총 {total_variations}장 중 {variation_index}번째 컷)

레퍼런스 역할 매핑:
{model_sec_ko}2. 대상 제품 레퍼런스 [Role: TARGET PRODUCT] ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):
   - 제품의 구조적·그래픽적 원본 디자인을 100% 보존하세요.
   - 제품 및 아트웍 상세 명세:
   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 소재 질감, 컬러웨이를 제품 레퍼런스와 100% 동일하게 유지하세요."}
3. 화풍·매체 스타일 레퍼런스 [Role: VISUAL STYLE] ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '화풍'}):
   - 이 이미지에 그려진 원래 사물은 지우고, 일러스트 기법과 종이/캔버스 질감만 가져와 대상 제품에 적용하세요.
   - 화풍 및 매체 메모: {bg_notes or "레퍼런스 매체와 종이 배경의 질감을 충실히 반영한 수작업 일러스트 느낌"}
4. 구도·각도·배치 레퍼런스 [Role: POSE & ANGLE REFERENCE] ({pose_img_count}장 - {', '.join(pose_names) if pose_names else '구도'}):
{pose_detail_ko}
   - 사용자 구도 메모: {pose_notes or '배정된 레퍼런스의 카메라 앵글과 배치 구도를 살리되 새로운 감각으로 재해석'}
""".strip()

        prod_rule_ko = (
            "2D CAD 레퍼런스는 정확한 절개선과 아트웍 위치 비율 기준으로 사용하고, 실사/디테일 컷은 원단 조직감, 주름, 빛 반사 및 자수·패치 디테일 기준으로 반영하세요."
            if has_real_photo
            else "2D CAD 레퍼런스의 절개선과 아트웍 위치를 정확히 따르면서, 실제 스포츠웨어·스트릿웨어 원단의 입체적인 주름과 질감을 사실적으로 구현하세요."
        )
        return f"""
[최우선 절대 규칙 - 가상 피팅 착용 강제 & 레퍼런스별 고유 앵글 변주]
1. 입력된 레퍼런스 이미지 중 어느 하나라도 원본 사진 그대로 출력하는 것을 엄격히 금지합니다.
2. '모델 레퍼런스(MODEL)'의 인물들이 반드시 '대상 제품 레퍼런스(TARGET PRODUCT)'의 의류/신발을 자신의 몸에 직접 착용(WEARING)한 새로운 캠페인 화보 사진을 생성하세요.
3. 레퍼런스 속 인물이 원래 입고 있던 옷이나 신발은 완전히 제거하고 오직 '대상 제품'으로 교체 착용시키세요.
- 목표 화면 비율: {aspect_ratio} (총 {total_variations}장 중 {variation_index}번째 컷)

레퍼런스 역할 매핑:
1. 모델 레퍼런스 [Role: MODEL] ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):
   - 인물의 얼굴 이목구비, 헤어스타일, 체형, 피부 톤만을 추출하여 피사체 모델로 사용하세요.
   - 모델 메모: {model_notes or "자연스러운 에디토리얼 표정과 분위기"}
2. 대상 제품 레퍼런스 [Role: TARGET PRODUCT] ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):
   - 모델이 실제로 착용해야 할 핵심 제품입니다. {prod_rule_ko}
   - 핵심 디테일 및 톤온톤 보존 규칙: 모든 개별 로고, 엠블럼, 패턴, 숫자, 텍스트, 패치, 미세한 톤온톤 디테일을 선명하게 보존하세요.
   - 제품 및 아트웍 상세 명세:
   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 숫자, 텍스트, 패치, 컬러웨이를 레퍼런스와 동일하게 유지하세요."}
3. 배경 및 무드 레퍼런스 [Role: BACKGROUND & MOOD] ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '배경'}):
   - 공간 분위기, 조명 방향, 그림자 깊이, 색감을 종합하여 모델과 자연스럽게 합성하세요.
   - 배경 및 조명 메모: {bg_notes or "자연스러운 깊이감이 느껴지는 시네마틱 캠페인 조명"}
4. 포즈 및 카메라 앵글 디렉션 [Role: ASSIGNED POSE & ANGLE] ({pose_img_count}장 - {', '.join(pose_names) if pose_names else 'AI 확장 제안'}):
{pose_detail_ko}
   - [중요 연출 지침] 배정된 레퍼런스의 카메라 앵글과 구도감을 정확히 살리되, 인물들의 세부 포즈와 인터랙션은 정적인 복제가 아닌 생동감 넘치는 새로운 화보 컷으로 재구성하세요.
   - 사용자 추가 메모: {pose_notes or '레퍼런스 무드와 어우러지는 다양한 앵글 및 포징 적용'}
""".strip()

    # 영문 프롬프트 ("en")
    elements_block = format_selected_elements_for_prompt(extracted_elements or [])
    combined_product_detail = "\n".join(
        part for part in [elements_block, product_notes.strip()] if part
    )

    if assigned_pose_spec:
        pose_detail_en = (
            f"   - [ASSIGNED REFERENCE ANGLE & COMPOSITION ANALYSIS ({assigned_pose_spec.get('file_name', 'Reference')})]\n"
            f"     * Camera Angle & Perspective: {assigned_pose_spec.get('camera_angle', '')}\n"
            f"     * Framing & Depth Layering: {assigned_pose_spec.get('framing_and_depth', '')}\n"
            f"     * Group Formation & Poses: {assigned_pose_spec.get('group_formation_and_poses', '')}\n"
            f"     * Creative Adaptation for This Cut: {assigned_pose_spec.get('creative_twist_for_target', '')}"
        )
    else:
        pose_detail_en = f"   - Pose & Camera Angle Direction: {pose_notes or 'Expand upon the uploaded references mood with a distinct high/low camera angle and fresh group formation.'}"

    if work_mode == "illustration":
        model_section = (
            f"1. Optional Character/Model references [Role: MODEL] ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):\n"
            f"   - Render the model wearing the TARGET PRODUCT on their body/feet, illustrated in the exact same hand-crafted technique as the style reference.\n"
            f"   - Character notes: {model_notes or 'Match the artistic medium consistently.'}\n"
            if (model_img_count > 0 or model_notes.strip())
            else "1. Subject Mode: Standalone product illustration (no human model; render the target product alone).\n"
        )
        return f"""
[CRITICAL ANTI-COPY & ILLUSTRATION DIRECTIVE - DO NOT OUTPUT RAW INPUT IMAGES]
- NEVER return or copy-paste any input reference image verbatim.
- Synthesize a brand-new artistic illustration rendering the exact design of [Role: TARGET PRODUCT] using the painting/drawing medium and surface texture of [Role: VISUAL STYLE].
- Target aspect ratio: {aspect_ratio} (Cut {variation_index} of {total_variations})

Reference role mapping:
{model_section}2. Target Product references [Role: TARGET PRODUCT] ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   - Preserve 100% of the original product's structural and graphic design without simplifying or redesigning any detail.
   - Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, materials, and colorways 100% faithful to the product references."}
3. Visual Style & Medium references [Role: VISUAL STYLE] ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Style'}):
   - Discard the original object in this style image; extract ONLY its illustration technique and paper/canvas texture, and apply it to the TARGET PRODUCT.
   - Style & medium notes: {bg_notes or "Faithful hand-painted/illustrated rendering matching the reference medium and paper backdrop."}
4. Composition, Angle & Positioning [Role: ASSIGNED POSE & ANGLE] ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Composition'}):
{pose_detail_en}
   - Additional composition notes: {pose_notes or 'Faithfully apply the assigned angle and framing while keeping the product artwork crisp.'}
""".strip()

    product_ref_rule = (
        "Use 2D CAD references for exact cutlines, panel seams, and placement geometry, "
        "and use real product/detail photos for fabric texture, drape, lighting response, and accurate artwork/patches."
        if has_real_photo
        else "Use 2D CAD references for exact cutlines, panel seams, and artwork placement geometry, "
        "and render realistic sportswear/streetwear fabric grain, natural folds, and 3D volume."
    )

    return f"""
[CRITICAL VIRTUAL TRY-ON & REFERENCE-DRIVEN ANGLE VARIATION DIRECTIVE]
1. NEVER output or copy-paste any input reference image verbatim.
2. MANDATORY WEARING RULE: The people from [Role: MODEL] MUST be physically wearing the apparel/footwear from [Role: TARGET PRODUCT] on their bodies/feet inside the environment of [Role: BACKGROUND & MOOD].
3. OUTFIT REPLACEMENT: Completely remove and replace whatever clothing or shoes the people were originally wearing in the Model or Pose reference images. Dress them strictly in the TARGET PRODUCT.
- Target aspect ratio: {aspect_ratio} (Cut {variation_index} of {total_variations})

Reference role mapping:
1. Model references [Role: MODEL] ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):
   - Extract ONLY these individuals' facial identities, hair, body builds, and skin tones. Ignore their original outfits.
   - Model notes: {model_notes or "Natural editorial expression and presence."}
2. Target Product references [Role: TARGET PRODUCT] ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   - This is the exact garment/footwear the models MUST wear. {product_ref_rule}
   - CRITICAL DETAIL & TONE-ON-TONE RULE: Preserve every individual logo, emblem, pattern, number, text, trim, patch, and subtle tone-on-tone detail clearly.
   - Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, numbers, texts, patches, trims, and colorways faithful to the references."}
3. Background & Mood references [Role: BACKGROUND & MOOD] ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Background'}):
   - Place the dressed models inside this environment, synthesizing lighting direction, shadows, depth, and color grading.
   - Background & lighting notes: {bg_notes or "Moody, cinematic campaign lighting with natural depth."}
4. Assigned Camera Angle & Pose Direction [Role: ASSIGNED POSE & ANGLE] ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Extended Proposal'}):
{pose_detail_en}
   - [CRITICAL COMPOSITION RULE] Adopt the distinct camera angle and spatial perspective analyzed from this assigned reference, while re-choreographing the models' specific poses and group interactions so it feels like a fresh, authentic campaign shot rather than a stiff duplicate.
   - Additional user notes: {pose_notes or 'Apply varied camera angles and dynamic crew posing matching the reference vibe.'}
""".strip()
