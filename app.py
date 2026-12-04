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


def analyze_product_artwork_items(
    image_paths: list[str],
    api_key: str,
    product_name: str = "Product",
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """
    제품/CAD 이미지에서 로고, 엠블럼, 패턴/무늬, 숫자, 텍스트, 스트라이프/패치 등
    개별 그래픽·디테일 요소를 하나씩 분리 추출하고 위치(바운딩 박스)를 반환합니다.
    """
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
1. Small logos, subtle tone-on-tone embossings, and material contrasts (e.g., quilted nylon vs. faux fur, suede vs. rubber sole).
2. Exact placement on the product (e.g., front chest center, lateral midsole, insole heel patch, upper cuff, vamp stitching).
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


def analyze_product_artwork(
    image_paths: list[str],
    api_key: str,
    product_name: str = "Product",
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> str:
    """하위 호환용 텍스트 요약 함수"""
    result = analyze_product_artwork_items(
        image_paths=image_paths,
        api_key=api_key,
        product_name=product_name,
        vision_model_id=vision_model_id,
    )
    lines: list[str] = []
    if result.get("summary"):
        lines.append(f"- Overview: {result['summary']}")
    for el in result.get("elements", []):
        lines.append(
            f"- [{el['category'].upper()}] {el['name']} | content: {el['content']} "
            f"| location: {el['location']} | color/tone: {el['color_and_tone']}"
        )
    return "\n".join(lines)


def format_selected_elements_for_prompt(elements: list[dict[str, Any]]) -> str:
    """사용자가 선택한 개별 아트웍/디테일 항목들을 프롬프트용 명세로 변환"""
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
) -> str:
    elements_block = format_selected_elements_for_prompt(extracted_elements or [])
    combined_product_detail = "\n".join(
        part for part in [elements_block, product_notes.strip()] if part
    )

    # 모드 1: 아트웍·일러스트 변환 전용 프롬프트
    if work_mode == "illustration":
        model_section = (
            f"1. Optional Character/Model references ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):\n"
            f"   Render the character/model in the exact same hand-crafted illustration technique as the style reference.\n"
            f"   Character notes: {model_notes or 'Match the artistic medium consistently.'}\n"
            if (model_img_count > 0 or model_notes.strip())
            else "1. Subject Mode: Standalone product illustration (no human model; focus exclusively on the target product).\n"
        )

        pose_section = (
            f"4. Composition, Angle & Positioning references ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Composition'}):\n"
            f"   Keep the exact object angle, pair arrangement, orientation, scale, and framing composition shown in these references, replacing only the reference item itself with the target product.\n"
            f"   Composition notes: {pose_notes or 'Strictly match the reference angle, tilt, and scale.'}"
            if (pose_img_count > 0 or pose_notes.strip())
            else "4. Composition & framing: Balanced, faithful product framing matching the style reference."
        )

        variation_rule = (
            f"This is variation {variation_index} of {total_variations} in a batch: introduce subtle, organic brushwork or pigment variations while keeping the exact product design, angle, and composition locked."
            if total_variations > 1
            else "Deliver a cohesive, gallery-grade single product illustration."
        )

        return f"""
CRITICAL DIRECTIVE - ARTISTIC ILLUSTRATION RENDERING (NOT A PHOTOGRAPH):
Recreate the target product from the Product references using the exact visual style, artistic medium, illustration technique, brushstroke texture, pigment behavior, and rendering method shown in the Visual Style references.
Target aspect ratio: {aspect_ratio}.

Reference roles and priority:
{model_section}2. Target Product references ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   Preserve 100% of the original product's structural and graphic design without modifying, simplifying, or redesigning any detail.
   Accurately reproduce all original features: exact silhouette, proportions, panel seams, stitching lines, materials (quilted fabric, faux fur, suede, leather, rubber lugged sole), laces/eyelets/straps, UMBRO diamond logos/wordmarks, and exact color placement.
   Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, materials, and colorways 100% faithful to the product references."}
3. Visual Style & Medium references ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Style'}):
   Apply the exact illustration technique (e.g., watercolor wash, thick oil/acrylic impasto, oil pastel grain, hand-drawn ink highlights) and paper/canvas surface texture from these references to the target product.
   Style & medium notes: {bg_notes or "Faithful hand-painted/illustrated rendering matching the reference medium and paper backdrop."}
{pose_section}

Strict illustration & fidelity rules:
- {variation_rule}
- The final result must look as if the target product was originally illustrated in the exact artistic style and composition of the style/composition references.
- Do not create a new product design, do not add or remove design elements, and do not revert to photographic realism.
- No text overlays, watermarks, or extra objects.
""".strip()

    # 모드 2: 기본 실사 캠페인 화보 프롬프트
    product_ref_rule = (
        "Use 2D CAD references for exact cutlines, panel seams, and placement geometry, "
        "and use real product/detail photos for fabric texture, drape, lighting response, and accurate artwork/patches."
        if has_real_photo
        else "Use 2D CAD references for exact cutlines, panel seams, and artwork placement geometry, "
        "and render realistic sportswear/streetwear fabric grain, natural folds, and 3D volume."
    )

    pose_section = (
        f"4. Pose references ({pose_img_count} image(s) - {', '.join(pose_names) if pose_names else 'Selected'}): "
        f"Adopt the body stance, posture, movement, and camera framing from the pose references. "
        f"Additional pose notes: {pose_notes or 'Natural editorial stance matching the mood.'}"
        if pose_img_count > 0 or pose_notes.strip()
        else f"4. Pose & framing: {pose_notes or 'Natural, confident editorial posture that fits the campaign mood.'}"
    )

    variation_rule = (
        f"This is variation {variation_index} of {total_variations} in a batch: introduce subtle, natural differences in micro-pose, head angle, or framing while keeping identity, outfit details, and campaign mood consistent."
        if total_variations > 1
        else "Deliver a cohesive, high-craft single campaign frame."
    )

    return f"""
Create a moody, editorial sportswear and streetwear campaign photograph.
Target aspect ratio: {aspect_ratio}.

Reference roles (multiple images per category may be provided; synthesize them consistently):
1. Model references ({model_img_count} image(s) - {', '.join(model_names) if model_names else 'Model'}):
   Maintain consistent facial identity, hair, build, and skin tone across all model reference images.
   Model notes: {model_notes or "Natural editorial expression and presence."}
2. Product references ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   {product_ref_rule}
   CRITICAL DETAIL & TONE-ON-TONE RULE: Preserve every individual logo, emblem, all-over pattern/motif, number, text/slogan, trim, patch, and tone-on-tone detail clearly. Do not merge or erase subtle tone-on-tone patterns or small marks into adjacent fabric.
   Product & artwork details:
   {combined_product_detail or "Keep all logos, emblems, patterns, numbers, texts, patches, trims, and colorways faithful to the references."}
3. Background & mood references ({bg_img_count} image(s) - {', '.join(bg_names) if bg_names else 'Background'}):
   Synthesize the location atmosphere, lighting direction, shadows, depth, and color grading from the background references.
   Background & lighting notes: {bg_notes or "Moody, cinematic campaign lighting with natural depth."}
{pose_section}

Batch & quality rules:
- {variation_rule}
- Integrate the garment/footwear naturally onto the model with realistic fabric folds, shadows, and tension.
- Do not invent random graphics or distort brand marks, numbers, text, or patches.
- No text overlays, watermarks, or artificial studio cutouts.
""".strip()
