import json
import re
from pathlib import Path
from typing import Any
from PIL import Image, ImageFilter
from google import genai
from google.genai import types

ROLE_KEYS = ["model", "concept", "background", "tone", "pose"]


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {}

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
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

    return {"summary": text}


def enhance_low_res_product_image(image_path: str, min_dimension: int = 1200) -> Image.Image:
    """저해상도 제품 이미지를 Lanczos 업스케일링 및 UnsharpMask로 선명화 보정"""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        max_side = max(w, h)
        if max_side < min_dimension and max_side > 0:
            scale = min(3.0, min_dimension / float(max_side))
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
        else:
            rgb = rgb.copy()
        return rgb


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


def auto_classify_moodboard_images(
    image_paths: list[str],
    api_key: str,
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> list[dict[str, Any]]:
    """
    통합 무드보드에 업로드된 각 이미지를 분석하여
    가장 적합한 역할 태그(model, concept, background, tone, pose)를 자동 추천합니다.
    """
    valid_paths = [p for p in image_paths if p and Path(p).exists()]
    if not valid_paths:
        return []

    client = genai.Client(api_key=api_key)
    contents: list[Any] = []
    for idx, p in enumerate(valid_paths):
        contents.append(f"[Moodboard Image {idx}: {Path(p).name}]")
        with Image.open(p) as im:
            contents.append(im.copy())

    instruction = """
You are a senior creative director categorizing reference images into 5 distinct production attributes:
- "model": clear human subject(s) whose face, body build, hairstyle, or skin tone should be used as casting reference.
- "concept": strong aesthetic direction (streetwear, sci-fi/SF, minimal, maximal, preppy, K-pop idol mood, gorpcore, retro).
- "background": distinct architectural/outdoor/studio spatial environment or set design.
- "tone": distinctive color grading, film grain, vintage fade, negative/positive reversal, print halftones, high-contrast B&W, or vivid lighting palette.
- "pose": dynamic body posture, group formation, or distinctive camera angle (top-down, low-angle, wide perspective).

Analyze EACH [Moodboard Image k] and select 1 to 3 primary roles that this image best contributes.
Return STRICT JSON only:
{
  "classifications": [
    {
      "image_index": 0,
      "suggested_roles": ["model", "tone"],
      "quick_note": "Short 1-line Korean summary of what this image is good for"
    }
  ]
}
""".strip()

    contents.append(instruction)

    response = client.models.generate_content(
        model=vision_model_id,
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    parsed = _extract_json_payload(response.text or "")
    raw_list = parsed.get("classifications") or []

    results: list[dict[str, Any]] = []
    for idx, p in enumerate(valid_paths):
        matched = next(
            (item for item in raw_list if isinstance(item, dict) and int(item.get("image_index", -1)) == idx),
            None,
        )
        if matched is None and idx < len(raw_list) and isinstance(raw_list[idx], dict):
            matched = raw_list[idx]
        matched = matched or {}

        roles = [r for r in (matched.get("suggested_roles") or []) if r in ROLE_KEYS]
        if not roles:
            roles = ["concept", "tone"]

        results.append(
            {
                "image_path": p,
                "roles": {k: (k in roles) for k in ROLE_KEYS},
                "quick_note": str(matched.get("quick_note", "")).strip(),
            }
        )
    return results


def extract_disentangled_attributes(
    moodboard_items: list[dict[str, Any]],
    api_key: str,
    vision_model_id: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """
    각 이미지에서 사용자가 체크한 역할(모델/컨셉/배경/톤/포즈)의 순수 속성만 분리 추출(Disentanglement)하고,
    체크되지 않은 속성은 철저히 폐기하여 레퍼런스 간섭을 원천 차단합니다.
    """
    model_imgs = [m["path"] for m in moodboard_items if m["roles"].get("model") and Path(m["path"]).exists()]
    concept_imgs = [m["path"] for m in moodboard_items if m["roles"].get("concept") and Path(m["path"]).exists()]
    bg_imgs = [m["path"] for m in moodboard_items if m["roles"].get("background") and Path(m["path"]).exists()]
    tone_imgs = [m["path"] for m in moodboard_items if m["roles"].get("tone") and Path(m["path"]).exists()]
    pose_imgs = [m["path"] for m in moodboard_items if m["roles"].get("pose") and Path(m["path"]).exists()]

    if not any([model_imgs, concept_imgs, bg_imgs, tone_imgs, pose_imgs]):
        return {}

    client = genai.Client(api_key=api_key)
    contents: list[Any] = []

    def _attach_group(tag: str, paths: list[str]) -> None:
        for i, p in enumerate(paths):
            contents.append(f"[{tag} #{i} | File: {Path(p).name}]")
            with Image.open(p) as im:
                contents.append(im.copy())

    _attach_group("MODEL_ONLY", model_imgs)
    _attach_group("CONCEPT_ONLY", concept_imgs)
    _attach_group("BACKGROUND_ONLY", bg_imgs)
    _attach_group("TONE_ONLY", tone_imgs)
    _attach_group("POSE_ANGLE_ONLY", pose_imgs)

    instruction = """
You are an expert fashion campaign director performing STRICT FEATURE DISENTANGLEMENT.
Extract ONLY the designated attribute from each tagged image group, and COMPLETELY DISCARD all other attributes in that image (e.g., ignore outfits/backgrounds/poses in MODEL_ONLY; ignore people/objects in TONE_ONLY; ignore lighting color in BACKGROUND_ONLY).

Return STRICT JSON only:
{
  "model_biometrics": "Pure physical traits from MODEL_ONLY: facial structure, eye color, skin tone, hair color/texture/style, body build and proportions. Zero mention of clothes, background, or pose. (Empty string if none)",
  "concept_direction": "Pure aesthetic & cultural style from CONCEPT_ONLY: e.g., Streetwear, SF/Futuristic, Minimalist, Maximalist, Preppy, K-Pop Idol editorial, styling mood, prop attitude. (Empty string if none)",
  "background_architecture": "Pure spatial environment from BACKGROUND_ONLY: architectural structures, floor/wall textures, spatial depth, environmental elements. Zero mention of people or color filter. (Empty string if none)",
  "tone_and_color_grading": "Pure color & film texture from TONE_ONLY: color temperature, shadow/highlight tint, contrast curve, film grain, vintage fade, negative/positive reversal, print halftone texture, B&W monochrome grade. Zero mention of subjects or locations. (Empty string if none)",
  "pose_specs": [
    {
      "pose_index": 0,
      "camera_angle": "Exact camera pitch, roll, and lens focal length feel (e.g., 60-degree top-down high angle / 24mm floor-level low angle / eye-level medium)",
      "framing_and_depth": "Shot scale, subject-to-lens distance, foreground/background layering",
      "body_formation": "Exact posture, limb positions, head tilt, eye gaze, and group choreography (ignoring original clothes)"
    }
  ],
  "extended_pose_proposals": [
    {
      "camera_angle": "A complementary high-impact camera angle (e.g., Steep Top-Down Bird's-Eye or Dramatic Low Angle) extending the vibe of POSE_ANGLE_ONLY",
      "body_formation": "Fresh dynamic group/subject choreography matching the exact energy"
    }
  ]
}
""".strip()

    contents.append(instruction)

    response = client.models.generate_content(
        model=vision_model_id,
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    parsed = _extract_json_payload(response.text or "")

    # pose_specs와 실제 pose_imgs 매핑 보정
    raw_poses = parsed.get("pose_specs") or []
    normalized_poses: list[dict[str, Any]] = []
    for idx, p in enumerate(pose_imgs):
        matched = next(
            (item for item in raw_poses if isinstance(item, dict) and int(item.get("pose_index", -1)) == idx),
            None,
        )
        if matched is None and idx < len(raw_poses) and isinstance(raw_poses[idx], dict):
            matched = raw_poses[idx]
        matched = matched or {}
        normalized_poses.append(
            {
                "pose_index": idx,
                "image_path": p,
                "file_name": Path(p).name,
                "camera_angle": str(matched.get("camera_angle", "Distinct editorial angle from reference")).strip(),
                "framing_and_depth": str(matched.get("framing_and_depth", "Layered editorial framing")).strip(),
                "body_formation": str(matched.get("body_formation", "Dynamic posture matching reference")).strip(),
            }
        )

    parsed["pose_specs"] = normalized_poses
    parsed["pose_paths"] = pose_imgs
    parsed["model_paths"] = model_imgs
    parsed["background_paths"] = bg_imgs
    return parsed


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
            # 저해상도 보정 이미지를 Vision 분석에도 투입해 미세 로고/봉제선 인식률 향상
            contents.append(enhance_low_res_product_image(p, min_dimension=1400))

    instruction = f"""
You are a technical apparel and footwear art director analyzing product/CAD images for "{product_name}".
Even if the source image was low-resolution, carefully reconstruct and extract EACH individual graphic, logo, stitching line, material texture, and structural detail separately.

Identify individual items across these categories:
- logo (brand wordmarks, UMBRO diamond marks, embossed/debossed sole or insole logos)
- emblem (crests, badges, team/club emblems)
- pattern (all-over graphics, quilted stitching patterns, jacquard/geometric/diamond/camo/stripe patterns, subtle tone-on-tone textures)
- number (jersey numbers, pant numbers, numerical badges)
- text (slogans, quotes, labels, callouts, alphanumeric codes)
- detail (collar/cuff trim, plush faux-fur lining, suede/nylon panels, laces/eyelets/straps, chunky lugged outsoles, woven labels, stitching details)

Return STRICT JSON only:
{{
  "summary": "Detailed 2-3 line technical specification of base colors, fabric textures, silhouette, and structural details.",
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
        config=types.GenerateContentConfig(response_mime_type="application/json"),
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
    lines = ["Individually verified product graphics & structural details (reconstruct sharply even if source was low-res):"]
    for idx, item in enumerate(active, start=1):
        lines.append(
            f"  {idx}. [{item.get('category', 'detail').upper()}] {item.get('name', 'Item')} "
            f"— content/motif: {item.get('content', 'N/A')} | "
            f"placement: {item.get('location', 'As shown in reference')} | "
            f"color/tone: {item.get('color_and_tone', 'Faithful to reference')}"
        )
    return "\n".join(lines)


def build_disentangled_campaign_prompt(
    product_names: list[str],
    product_notes: str,
    product_img_count: int,
    has_real_photo: bool,
    concept_presets: list[str],
    tone_presets: list[str],
    creative_notes: str,
    disentangled_data: dict[str, Any],
    assigned_pose_spec: dict[str, Any] | None,
    aspect_ratio: str = "4:5",
    variation_index: int = 1,
    total_variations: int = 1,
    extracted_elements: list[dict[str, Any]] | None = None,
    work_mode: str = "editorial",
    prompt_lang: str = "en",
) -> str:
    active_elements = [e for e in (extracted_elements or []) if e.get("enabled", True)]

    model_bio = disentangled_data.get("model_biometrics", "").strip()
    concept_ai = disentangled_data.get("concept_direction", "").strip()
    bg_arch = disentangled_data.get("background_architecture", "").strip()
    tone_grade = disentangled_data.get("tone_and_color_grading", "").strip()

    concept_combined = ", ".join(concept_presets)
    if concept_ai:
        concept_combined = f"{concept_combined} | Extracted Moodboard Concept: {concept_ai}" if concept_combined else concept_ai

    tone_combined = ", ".join(tone_presets)
    if tone_grade:
        tone_combined = f"{tone_combined} | Extracted Color/Film Grade: {tone_grade}" if tone_combined else tone_grade

    if prompt_lang == "ko":
        el_lines = []
        if active_elements:
            el_lines.append("개별 검증된 제품 아트웍·디테일 명세 (저해상도 원본이더라도 선명하게 복원):")
            for idx, item in enumerate(active_elements, start=1):
                el_lines.append(
                    f"  {idx}. [{item.get('category', 'detail').upper()}] {item.get('name', '항목')} "
                    f"— 내용: {item.get('content', '')} | 위치: {item.get('location', '')} | 컬러/톤: {item.get('color_and_tone', '')}"
                )
        prod_detail_ko = "\n".join(p for p in ["\n".join(el_lines), product_notes.strip()] if p)

        pose_block_ko = (
            f"   - [이 컷에 배정된 카메라 앵글 & 포즈 ({assigned_pose_spec.get('file_name', '레퍼런스')})]\n"
            f"     · 카메라 앵글/화각: {assigned_pose_spec.get('camera_angle', '')}\n"
            f"     · 프레이밍 및 심도: {assigned_pose_spec.get('framing_and_depth', '')}\n"
            f"     · 신체 동세 및 대형: {assigned_pose_spec.get('body_formation', '')}\n"
            f"     · 연출 지침: 포즈 레퍼런스의 원래 옷과 배경은 버리고, 위 카메라 앵글과 동세 에너지만 가져와 새롭게 연출하세요."
            if assigned_pose_spec
            else "   - 포즈 및 카메라 앵글: 컨셉에 어울리는 역동적이고 감각적인 에디토리얼 포징 및 시점."
        )

        if work_mode == "illustration":
            return f"""
[최우선 절대 규칙 - 레퍼런스 간섭 차단 & 회화적 일러스트 렌더링]
- 입력 이미지를 원본 그대로 복사 출력하는 것을 엄격히 금지합니다.
- 오직 [TARGET PRODUCT]의 디자인과 디테일을 100% 보존한 채, 아래 분리 추출된 컨셉·톤·앵글 지시사항에 맞춰 수작업 일러스트 아트워크로 새롭게 렌더링하세요.
- 목표 화면 비율: {aspect_ratio} (총 {total_variations}장 중 {variation_index}번째 컷)

1. 대상 제품 [Role: TARGET PRODUCT] ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):
   - 실루엣, 절개선, 스티치, 소재 질감, UMBRO 로고, 패턴, 컬러 배치를 100% 선명하게 보존하세요.
   {prod_detail_ko}
2. 컨셉 & 스타일 방향 (사물 복사 없이 무드만 적용):
   - {concept_combined or '현대적이고 감각적인 스포츠웨어 아트웍 일러스트'}
3. 이미지 톤 · 색감 · 매체 질감 (피사체 간섭 배제, 순수 색채·질감만 적용):
   - {tone_combined or '수작업 회화 붓터치와 고급 지류/캔버스 질감'}
4. 모델 인물 특성 (착용 모델이 있는 경우 얼굴·체형·헤어만 반영):
   - {model_bio or '인물 레퍼런스가 없는 경우 제품 단독 일러스트로 렌더링'}
5. 구도 & 카메라 앵글:
{pose_block_ko}
6. 디렉터 추가 메모:
   - {creative_notes or '제품의 정교한 디테일과 예술적 화풍이 완벽히 조화를 이루도록 제작'}
""".strip()

        return f"""
[최우선 절대 규칙 - 레퍼런스 간섭 원천 차단 & 가상 피팅 착용 강제]
1. 입력 이미지 중 어느 하나라도 원본 그대로 복사 출력하지 마세요.
2. 각 레퍼런스 이미지는 오직 지정된 단일 속성(모델은 얼굴·체형만, 배경은 공간 구조만, 포즈는 카메라 앵글·동세만)만 추출하여 결합하며, 각 사진에 섞여 있던 다른 요소(모델 사진의 배경·옷, 포즈 사진의 옷·색감)는 100% 폐기합니다.
3. 모델은 반드시 [TARGET PRODUCT]의 의류/신발을 자신의 몸과 발에 직접 착용(WEARING)해야 합니다.
- 목표 화면 비율: {aspect_ratio} (총 {total_variations}장 중 {variation_index}번째 컷)

1. 모델 인물 생체 특성 [MODEL_ONLY — 얼굴·체형·헤어·피부/눈동자 색만 추출]:
   - {model_bio or '첨부된 모델 레퍼런스의 얼굴 이목구비, 헤어스타일, 체형, 피부 톤만 반영하고 기존 옷과 배경은 완전히 제거하세요.'}
2. 대상 제품 [TARGET PRODUCT — 저해상도 보정 및 디테일 100% 보존]:
   - 모델이 실제로 착용해야 할 핵심 아이템입니다. 흐릿하거나 작은 로고·패턴·봉제선도 선명하고 고해상도로 복원해 렌더링하세요.
   {prod_detail_ko}
3. 컨셉 및 스타일링 방향 [CONCEPT — 사물 복사 없이 스타일 무드만 적용]:
   - {concept_combined or '모던하고 감각적인 에디토리얼 스포츠웨어 캠페인 컨셉'}
4. 공간 및 배경 구조 [BACKGROUND_ONLY — 장소 구조만 반영]:
   - {bg_arch or '컨셉에 어울리는 깊이감 있는 에디토리얼 공간 배경'}
5. 이미지 톤 · 색보정 · 필름 질감 [TONE_ONLY — 피사체 없이 순수 색채/질감만 적용]:
   - {tone_combined or '자연스러운 깊이감과 필름 라이크 컬러 그레이딩'}
6. 카메라 앵글 및 포즈 디렉션 [POSE_ANGLE_ONLY — 앵글과 동세만 추출]:
{pose_block_ko}
7. 크리에이티브 디렉터 추가 메모:
   - {creative_notes or '모든 요소가 한 장소에서 실제 촬영된 것처럼 자연스러운 빛과 그림자로 어우러지게 연출하세요.'}
""".strip()

    # 영문 프롬프트 ("en")
    elements_block = format_selected_elements_for_prompt(extracted_elements or [])
    prod_detail_en = "\n".join(p for p in [elements_block, product_notes.strip()] if p)

    pose_block_en = (
        f"   - [ASSIGNED CAMERA ANGLE & POSE ({assigned_pose_spec.get('file_name', 'Reference')})]\n"
        f"     * Camera Angle & Lens Perspective: {assigned_pose_spec.get('camera_angle', '')}\n"
        f"     * Framing & Depth Layering: {assigned_pose_spec.get('framing_and_depth', '')}\n"
        f"     * Body Formation & Gaze: {assigned_pose_spec.get('body_formation', '')}\n"
        f"     * Disentanglement Rule: Discard original clothing and background from the pose reference; apply ONLY this camera angle and dynamic posture."
        if assigned_pose_spec
        else "   - Pose & Camera Angle: Dynamic, natural editorial posture and perspective fitting the concept."
    )

    if work_mode == "illustration":
        return f"""
[CRITICAL DIRECTIVE - ZERO CROSS-CONTAMINATION & ARTISTIC ILLUSTRATION]
- NEVER copy-paste any input image verbatim.
- Preserve 100% of [TARGET PRODUCT] structural and graphic details (reconstructing sharp logos, stitching, and textures even from low-resolution sources), and render it as a bespoke artistic illustration governed strictly by the disentangled Concept, Tone, and Angle attributes below.
- Target aspect ratio: {aspect_ratio} (Cut {variation_index} of {total_variations})

1. Target Product [Role: TARGET PRODUCT] ({product_img_count} image(s) - {', '.join(product_names) if product_names else 'Product'}):
   - Reproduce exact silhouette, panel seams, stitching, materials, UMBRO logos, patterns, and color blocking with razor-sharp clarity.
   {prod_detail_en}
2. Concept & Aesthetic Direction (Style mood only, no object copying):
   - {concept_combined or 'Contemporary editorial sportswear artwork illustration'}
3. Image Tone, Color Grading & Artistic Medium (Pure color & medium texture only):
   - {tone_combined or 'Hand-crafted illustration brushwork with rich paper/canvas texture'}
4. Model Biometrics (If model reference is provided, render model wearing the product in the same artistic medium; otherwise standalone product):
   - {model_bio or 'Standalone product illustration unless model reference is attached'}
5. Composition & Camera Angle:
{pose_block_en}
6. Additional Creative Notes:
   - {creative_notes or 'Harmonize exact product fidelity with expressive artistic medium.'}
""".strip()

    return f"""
[CRITICAL DIRECTIVE - STRICT FEATURE DISENTANGLEMENT & MANDATORY VIRTUAL TRY-ON]
1. NEVER copy-paste any input image verbatim.
2. ZERO CROSS-CONTAMINATION RULE: Each reference image contributes ONLY its designated attribute—Model contributes ONLY face/hair/body biometrics; Background contributes ONLY spatial architecture; Pose contributes ONLY camera angle & posture; Concept & Tone contribute ONLY style mood and color/film grading. Completely discard any other overlapping elements (such as original clothes, backgrounds, or unwanted color casts in model/pose photos).
3. MANDATORY WEARING RULE: The subject(s) from [MODEL_ONLY] MUST be physically wearing the apparel/footwear from [TARGET PRODUCT] on their body/feet.
- Target aspect ratio: {aspect_ratio} (Cut {variation_index} of {total_variations})

1. Model Biometric Identity [MODEL_ONLY — Face, Eyes, Skin, Hair, Build ONLY; Ignore Original Clothes & Background]:
   - {model_bio or 'Extract ONLY the facial features, eye color, skin tone, hair color/style, and body build from the model reference(s). Strip away all original clothing and background.'}
2. Target Product [TARGET PRODUCT — Upscaled & Sharp Detail Reconstruction]:
   - This is the exact garment/footwear the model MUST wear. Reconstruct all logos, emblems, patterns, stitching lines, and fabric textures sharply even if the source image was low-resolution.
   {prod_detail_en}
3. Concept & Styling Direction [CONCEPT — Cultural & Aesthetic Mood ONLY]:
   - {concept_combined or 'Modern, high-craft editorial sportswear campaign concept'}
4. Spatial Environment & Architecture [BACKGROUND_ONLY — Location Structure ONLY]:
   - {bg_arch or 'Cohesive architectural or outdoor campaign setting matching the concept'}
5. Image Tone, Color Grading & Film/Print Texture [TONE_ONLY — Pure Color & Surface Grade ONLY]:
   - {tone_combined or 'Cinematic editorial color grading with natural shadow depth'}
6. Camera Angle & Pose Direction [POSE_ANGLE_ONLY — Camera Pitch, Lens & Choreography ONLY]:
{pose_block_en}
7. Additional Director Notes:
   - {creative_notes or 'Unify lighting, shadows, and perspective so the dressed model naturally inhabits the space under the specified color grade.'}
""".strip()
