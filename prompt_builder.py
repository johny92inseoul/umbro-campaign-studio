import json
import re
from pathlib import Path
from typing import Any
from PIL import Image
from google import genai
from google.genai import types

BATCH_VARIATION_DIRECTIVES_EN = [
    "Cut 1 (Hero Editorial Frame): Balanced three-quarter body framing, confident natural stance, clear visibility of the worn product and branding details.",
    "Cut 2 (Dynamic Angle & Micro-Movement): Slightly angled camera perspective with subtle weight shift or natural walking motion, showcasing garment drape and silhouette.",
    "Cut 3 (Close-Up / Detail-Focused Composition): Tighter editorial framing emphasizing fabric texture, stitching, logos, and how the product fits on the body.",
    "Cut 4 (Low-Angle Campaign Perspective): Subtle low-angle camera viewpoint creating strong editorial presence while keeping full product details sharp and accurate.",
    "Cut 5 (Candid Off-Center Editorial): Relaxed, candid posture with natural head turn and environmental depth from the background reference.",
    "Cut 6 (Alternative Editorial Framing): Distinct camera distance and subtle posture shift from previous cuts while strictly locking model identity and worn product design.",
]

BATCH_VARIATION_DIRECTIVES_KO = [
    "컷 1 (메인 히어로 화보): 착용한 제품의 전체 실루엣과 로고·디테일이 가장 선명하게 드러나는 균형 잡힌 3/4 전신 구도.",
    "컷 2 (역동적 앵글 및 미세 움직임): 자연스럽게 걷거나 무게 중심을 이동한 자세와 약간 비튼 카메라 각도로 원단의 주름과 입체감을 강조.",
    "컷 3 (디테일 강조 미디엄/클로즈업 구도): 원단 조직감, 스티치, 로고, 착용 핏이 돋보이도록 피사체에 한 걸음 더 다가간 에디토리얼 프레이밍.",
    "컷 4 (로우 앵글 캠페인 시점): 살짝 아래에서 위로 바라보는 카메라 앵글로 역동적인 캠페인 무드를 연출하되 제품 디테일을 정확히 유지.",
    "컷 5 (자연스러운 시선 처리와 공간감): 카메라를 살짝 비껴본 자연스러운 시선과 배경 공간의 깊이감이 어우러진 캔디드 화보 컷.",
    "컷 6 (변주된 프레이밍 및 포즈): 앞선 컷들과 겹치지 않는 카메라 거리와 자연스러운 자세 변화를 주되 모델 얼굴과 착용 제품 디자인은 동일하게 고정.",
]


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


def _get_variation_directive(variation_index: int, total_variations: int, lang: str) -> str:
    if total_variations <= 1:
        return (
            "단일 히어로 컷: 모든 레퍼런스 지시사항을 100% 반영한 완성도 높은 결과물을 생성하세요."
            if lang == "ko"
            else "Single Hero Frame: Synthesize all reference roles into one cohesive, high-craft campaign frame."
        )
    idx = (variation_index - 1) % len(BATCH_VARIATION_DIRECTIVES_EN)
    if lang == "ko":
        return f"[배치 {variation_index}/{total_variations} 연출 디렉션] {BATCH_VARIATION_DIRECTIVES_KO[idx]}"
    return f"[Batch Variation {variation_index}/{total_variations} Direction] {BATCH_VARIATION_DIRECTIVES_EN[idx]}"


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
) -> str:
    active_elements = [e for e in (extracted_elements or []) if e.get("enabled", True)]
    var_directive = _get_variation_directive(variation_index, total_variations, prompt_lang)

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

        if work_mode == "illustration":
            model_sec_ko = (
                f"1. 인물/모델 레퍼런스 ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):\n"
                f"   - 모델이 대상 제품(의류/신발)을 직접 착용한 모습으로 그리되, 화풍 레퍼런스와 동일한 수작업 일러스트 기법으로 묘사하세요.\n"
                f"   - 인물 메모: {model_notes or '화풍 매체와 자연스럽게 어우러지도록 표현'}\n"
                if (model_img_count > 0 or model_notes.strip())
                else "1. 피사체 모드: 인물 없는 단독 제품 일러스트레이션 (대상 제품만 단독으로 렌더링).\n"
            )
            pose_sec_ko = (
                f"4. 구도·각도·배치 레퍼런스 ({pose_img_count}장 - {', '.join(pose_names) if pose_names else '구도'}):\n"
                f"   - 구도 레퍼런스에 나타난 피사체의 각도, 배치 방향, 비율, 프레이밍만 따르고, 피사체 자체는 반드시 대상 제품으로 완전히 교체하세요.\n"
                f"   - 구도 메모: {pose_notes or '레퍼런스의 각도와 배치 구도를 엄격히 유지'}"
                if (pose_img_count > 0 or pose_notes.strip())
                else "4. 구도 및 프레이밍: 화풍 레퍼런스와 어울리는 균형 잡힌 제품 구도."
            )
            return f"""
[최우선 절대 규칙 - 원본 이미지 복사 금지 & 회화적 일러스트 변환]
- 입력된 레퍼런스 이미지(제품 사진이나 스타일 이미지) 중 어느 하나라도 원본 사진 그대로 복사하여 출력하는 것을 엄격히 금지합니다.
- 반드시 '대상 제품 레퍼런스(TARGET PRODUCT)'의 형태와 디테일을 추출한 뒤, '화풍 레퍼런스(VISUAL STYLE)'의 회화적 붓터치·매체 질감으로 새롭게 그려낸 일러스트 작품을 생성하세요.
- 목표 화면 비율: {aspect_ratio}

레퍼런스 역할 매핑 (입력 이미지의 Role 태그 기준):
{model_sec_ko}2. 대상 제품 레퍼런스 [Role: TARGET PRODUCT] ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):
   - 제품의 구조적·그래픽적 원본 디자인을 단순화하거나 재디자인하지 말고 100% 보존하세요.
   - 실루엣, 비율, 절개선, 스티치, 소재 질감(퀼팅, 퍼, 스웨이드, 러버 아웃솔 등), 끈/스트랩, UMBRO 로고 및 컬러 배치를 정확히 재현하세요.
   - 제품 및 아트웍 상세 명세:
   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 소재 질감, 컬러웨이를 제품 레퍼런스와 100% 동일하게 유지하세요."}
3. 화풍·매체 스타일 레퍼런스 [Role: VISUAL STYLE] ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '화풍'}):
   - 이 이미지에 그려진 원래 신발/사물은 지우고, 오직 일러스트 기법(수채화 번짐, 유화/아크릴 임파스토 질감, 오일 파스텔 결 등)과 종이/캔버스 질감만 가져와 대상 제품에 적용하세요.
   - 화풍 및 매체 메모: {bg_notes or "레퍼런스 매체와 종이 배경의 질감을 충실히 반영한 수작업 일러스트 느낌"}
{pose_sec_ko}

연출 및 정밀도 규칙:
- {var_directive}
- 실사 사진으로 회귀하거나, 레퍼런스 이미지의 원래 신발/옷을 그대로 남겨두지 마세요.
- 텍스트 오버레이, 워터마크를 추가하지 마세요.
""".strip()

        prod_rule_ko = (
            "2D CAD 레퍼런스는 정확한 절개선과 아트웍 위치 비율 기준으로 사용하고, 실사/디테일 컷은 원단 조직감, 주름, 빛 반사 및 자수·패치 디테일 기준으로 반영하세요."
            if has_real_photo
            else "2D CAD 레퍼런스의 절개선과 아트웍 위치를 정확히 따르면서, 실제 스포츠웨어·스트릿웨어 원단의 입체적인 주름과 질감을 사실적으로 구현하세요."
        )
        pose_sec_ko = (
            f"4. 포즈 및 구도 레퍼런스 [Role: POSE & FRAMING] ({pose_img_count}장 - {', '.join(pose_names) if pose_names else '선택됨'}):\n"
            f"   - 포즈 레퍼런스에서 인물의 자세와 카메라 구도만 참고하되, 포즈 레퍼런스 속 인물이 입고 있던 기존 옷/신발은 절대 따라 그리지 말고 반드시 '대상 제품'으로 교체 착용시키세요.\n"
            f"   - 추가 포즈 메모: {pose_notes or '캠페인 무드에 어울리는 자연스러운 에디토리얼 포즈'}"
            if pose_img_count > 0 or pose_notes.strip()
            else f"4. 포즈 및 프레이밍: {pose_notes or '대상 제품이 가장 잘 보이도록 자연스럽고 자신감 있는 에디토리얼 자세로 촬영'}"
        )
        return f"""
[최우선 절대 규칙 - 가상 피팅 착용 강제 & 원본 이미지 복사 금지]
1. 입력된 레퍼런스 이미지 중 어느 하나라도 원본 사진 그대로 출력하는 것을 엄격히 금지합니다.
2. '모델 레퍼런스(MODEL)'의 인물이 반드시 '대상 제품 레퍼런스(TARGET PRODUCT)'의 의류/신발을 자신의 몸(또는 발)에 직접 착용(WEARING)한 새로운 캠페인 화보 사진을 생성하세요.
3. 모델 레퍼런스나 포즈 레퍼런스 속 인물이 원래 입고 있던 옷이나 신발은 완전히 벗기고 제거한 뒤, 오직 '대상 제품 레퍼런스'의 아이템으로 완전히 갈아입혀야 합니다. 제품을 바닥에 따로 두거나 인물이 착용하지 않은 상태로 생성하지 마세요.
- 목표 화면 비율: {aspect_ratio}

레퍼런스 역할 매핑 (입력 이미지의 Role 태그 기준):
1. 모델 레퍼런스 [Role: MODEL] ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):
   - 이 인물의 얼굴 이목구비, 헤어스타일, 체형, 피부 톤만을 추출하여 피사체 모델로 사용하세요. (이 사진 속 기존 착장은 무시하고 대상 제품으로 교체합니다.)
   - 모델 메모: {model_notes or "자연스러운 에디토리얼 표정과 분위기"}
2. 대상 제품 레퍼런스 [Role: TARGET PRODUCT] ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):
   - 모델이 실제로 착용해야 할 핵심 제품입니다. {prod_rule_ko}
   - 핵심 디테일 및 톤온톤 보존 규칙: 모든 개별 로고, 엠블럼, 전체 패턴/무늬, 숫자, 텍스트/슬로건, 트림, 패치, 그리고 미세한 톤온톤(tone-on-tone) 디테일을 선명하게 보존하세요.
   - 제품 및 아트웍 상세 명세:
   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 숫자, 텍스트, 패치, 컬러웨이를 레퍼런스와 동일하게 유지하세요."}
3. 배경 및 무드 레퍼런스 [Role: BACKGROUND & MOOD] ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '배경'}):
   - 모델이 서 있는 새로운 공간 배경으로 활용하세요. 공간의 분위기, 조명 방향, 그림자 깊이, 색감을 종합하여 모델과 자연스럽게 합성하세요.
   - 배경 및 조명 메모: {bg_notes or "자연스러운 깊이감이 느껴지는 시네마틱 캠페인 조명"}
{pose_sec_ko}

연출 및 품질 규칙:
- {var_directive}
- 의류/신발이 모델의 신체에 자연스러운 주름, 무게감, 그림자를 가지며 실제로 입혀진 것처럼 렌더링하세요.
- 텍스트 오버레이, 워터마크, 인위적인 누끼 합성 느낌을 배제하세요.
""".strip()

    # 기본 영문 프롬프트 ("en")
    elements_block = format_selected_elements_for_prompt(extracted_elements or [])
    combined_product_detail = "\n".join(
        part for part in [elements_block, product_notes.strip()] if part
    )

    if work_mode == "illustration":
        model_section = (
            f"1. Optional Character/Model references [Role: MODEL] ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):\n"
            f"   - Render the model wearing the TARGET PRODUCT on their body/feet, illustrated in the exact same hand-crafted technique as the style reference.\n"
            f"   - Character notes: {model_notes or 'Match the artistic medium consistently.'}\n"
            if (model_img_count > 0 or model_notes.strip())
            else "1. Subject Mode: Standalone product illustration (no human model; render the target product alone).\n"
        )

        pose_section = (
            f"4. Composition, Angle & Positioning references [Role: POSE & FRAMING] ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Composition'}):\n"
            f"   - Extract ONLY the object angle, pair arrangement, orientation, scale, and framing from this reference. Completely replace the original object with the TARGET PRODUCT.\n"
            f"   - Composition notes: {pose_notes or 'Strictly match the reference angle, tilt, and scale.'}"
            if (pose_img_count > 0 or pose_notes.strip())
            else "4. Composition & framing: Balanced, faithful product framing matching the style reference."
        )

        return f"""
[CRITICAL ANTI-COPY & ILLUSTRATION DIRECTIVE - DO NOT OUTPUT RAW INPUT IMAGES]
- NEVER return or copy-paste any input reference image verbatim.
- You MUST synthesize a brand-new artistic illustration that renders the exact design of the [Role: TARGET PRODUCT] using the exact painting/drawing medium, brushstroke texture, pigment bleed, and paper/canvas surface of the [Role: VISUAL STYLE] reference.
- Target aspect ratio: {aspect_ratio}.

Reference role mapping (follow the Role tags attached to each input image):
{model_section}2. Target Product references [Role: TARGET PRODUCT] ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   - Preserve 100% of the original product's structural and graphic design without modifying, simplifying, or redesigning any detail.
   - Accurately reproduce all original features: exact silhouette, proportions, panel seams, stitching lines, materials (quilted fabric, faux fur, suede, leather, rubber lugged sole), laces/eyelets/straps, UMBRO diamond logos/wordmarks, and exact color placement.
   - Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, materials, and colorways 100% faithful to the product references."}
3. Visual Style & Medium references [Role: VISUAL STYLE] ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Style'}):
   - Discard the original object depicted in this style image; extract ONLY its illustration technique (watercolor wash, thick oil/acrylic impasto, oil pastel grain, hand-drawn highlights) and paper/canvas texture, and apply it to the TARGET PRODUCT.
   - Style & medium notes: {bg_notes or "Faithful hand-painted/illustrated rendering matching the reference medium and paper backdrop."}
{pose_section}

Batch & fidelity rules:
- {var_directive}
- Do not revert to photographic realism, and do not leave the original shoe/garment from the style reference in the output.
- No text overlays, watermarks, or extra objects.
""".strip()

    product_ref_rule = (
        "Use 2D CAD references for exact cutlines, panel seams, and placement geometry, "
        "and use real product/detail photos for fabric texture, drape, lighting response, and accurate artwork/patches."
        if has_real_photo
        else "Use 2D CAD references for exact cutlines, panel seams, and artwork placement geometry, "
        "and render realistic sportswear/streetwear fabric grain, natural folds, and 3D volume."
    )

    pose_section = (
        f"4. Pose & Framing references [Role: POSE & FRAMING] ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Selected'}):\n"
        f"   - Extract ONLY the body stance, posture, and camera framing from this reference. Completely strip away any clothing or shoes worn in the pose reference and replace them with the TARGET PRODUCT.\n"
        f"   - Additional pose notes: {pose_notes or 'Natural editorial stance showcasing the worn product clearly.'}"
        if pose_img_count > 0 or pose_notes.strip()
        else f"4. Pose & framing: {pose_notes or 'Natural, confident editorial posture showcasing the worn product clearly.'}"
    )

    return f"""
[CRITICAL VIRTUAL TRY-ON & ANTI-COPY DIRECTIVE - READ FIRST]
1. NEVER output or copy-paste any input reference image verbatim (do not return the raw product flat-lay/packshot alone, and do not return the unmodified model/pose photo).
2. MANDATORY DRESSING / WEARING RULE: The person from [Role: MODEL] MUST be physically wearing the apparel/footwear from [Role: TARGET PRODUCT] on their body or feet inside the environment of [Role: BACKGROUND & MOOD].
3. OUTFIT REPLACEMENT: Completely remove and replace whatever clothing or shoes the person was originally wearing in the Model or Pose reference images. Dress the model strictly in the TARGET PRODUCT. Never place the product floating or un-worn beside the model.
- Target aspect ratio: {aspect_ratio}.

Reference role mapping (follow the Role tags attached to each input image):
1. Model references [Role: MODEL] ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):
   - Extract ONLY this person's facial identity, hair, body build, and skin tone. Ignore their original outfit in the reference photo.
   - Model notes: {model_notes or "Natural editorial expression and presence."}
2. Target Product references [Role: TARGET PRODUCT] ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   - This is the exact garment/footwear the model MUST wear. {product_ref_rule}
   - CRITICAL DETAIL & TONE-ON-TONE RULE: Preserve every individual logo, emblem, all-over pattern/motif, number, text/slogan, trim, patch, and tone-on-tone detail clearly. Do not merge or erase subtle tone-on-tone patterns or small marks into adjacent fabric.
   - Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, numbers, texts, patches, trims, and colorways faithful to the references."}
3. Background & Mood references [Role: BACKGROUND & MOOD] ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Background'}):
   - Place the dressed model inside this environment. Synthesize the location atmosphere, lighting direction, shadows, depth, and color grading from the background references.
   - Background & lighting notes: {bg_notes or "Moody, cinematic campaign lighting with natural depth."}
{pose_section}

Batch & quality rules:
- {var_directive}
- Integrate the worn garment/footwear naturally onto the model's body/feet with realistic fabric folds, weight, shadows, and tension.
- Do not invent random graphics or distort brand marks, numbers, text, or patches.
- No text overlays, watermarks, or artificial studio cutouts.
""".strip()
