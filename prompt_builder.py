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

    prompt_lang: str = "en",

) -> str:

    active_elements = [e for e in (extracted_elements or []) if e.get("enabled", True)]



    if prompt_lang == "ko":

        elements_lines = []

        if active_elements:

            elements_lines.append("개별 검증된 그래픽 및 제품 디테일 항목 (모든 항목을 누락 없이 정확히 보존):")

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

                f"1. 선택 모델/인물 레퍼런스 ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):\n"

                f"   화풍 레퍼런스와 동일한 수작업 일러스트 기법으로 인물을 묘사하세요.\n"

                f"   인물 메모: {model_notes or '화풍 매체와 자연스럽게 어우러지도록 표현'}\n"

                if (model_img_count > 0 or model_notes.strip())

                else "1. 피사체 모드: 인물 없는 단독 제품 일러스트레이션 (대상 제품에만 집중).\n"

            )

            pose_sec_ko = (

                f"4. 구도·각도·배치 레퍼런스 ({pose_img_count}장 - {', '.join(pose_names) if pose_names else '구도'}):\n"

                f"   레퍼런스 이미지에 나타난 제품의 각도, 배치 방향, 비율, 프레이밍 구도를 그대로 유지하고, 피사체만 대상 제품으로 교체하세요.\n"

                f"   구도 메모: {pose_notes or '레퍼런스의 각도와 배치 구도를 엄격히 유지'}"

                if (pose_img_count > 0 or pose_notes.strip())

                else "4. 구도 및 프레이밍: 화풍 레퍼런스와 어울리는 균형 잡힌 제품 구도."

            )

            var_rule_ko = (

                f"총 {total_variations}장 중 {variation_index}번째 컷: 제품의 고유 디자인, 각도, 구도는 고정한 채 붓터치나 안료 번짐의 미세한 회화적 변주만 자연스럽게 적용하세요."

                if total_variations > 1

                else "완성도 높은 단일 제품 일러스트 아트워크로 제작하세요."

            )

            return f"""

핵심 지시사항 - 회화적 일러스트레이션 렌더링 (실사 사진 금지):

화풍 레퍼런스에 나타난 시각적 스타일, 미술 매체, 일러스트 기법, 붓터치 질감, 안료 표현 방식을 그대로 적용하여 대상 제품을 일러스트로 재현하세요.

목표 화면 비율: {aspect_ratio}



레퍼런스 역할 및 우선순위:

{model_sec_ko}2. 대상 제품 레퍼런스 ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):

   제품의 구조적·그래픽적 원본 디자인을 단순화하거나 재디자인하지 말고 100% 보존하세요.

   실루엣, 비율, 절개선, 스티치, 소재 질감(퀼팅, 퍼, 스웨이드, 러버 아웃솔 등), 끈/스트랩, UMBRO 다이아몬드 로고 및 워드마크, 컬러 배치를 정확히 재현하세요.

   제품 및 아트웍 상세 명세:

   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 소재 질감, 컬러웨이를 제품 레퍼런스와 100% 동일하게 유지하세요."}

3. 화풍·매체 스타일 레퍼런스 ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '화풍'}):

   레퍼런스의 일러스트 기법(수채화 번짐, 유화/아크릴 임파스토 질감, 오일 파스텔 결, 핸드드로잉 하이라이트 등)과 종이/캔버스 배경 질감을 대상 제품에 적용하세요.

   화풍 및 매체 메모: {bg_notes or "레퍼런스 매체와 종이 배경의 질감을 충실히 반영한 수작업 일러스트 느낌"}

{pose_sec_ko}



일러스트 정밀도 규칙:

- {var_rule_ko}

- 최종 결과물은 마치 대상 제품이 처음부터 화풍/구도 레퍼런스와 동일한 작가의 화풍으로 그려진 작품처럼 보여야 합니다.

- 새로운 디자인을 임의로 창작하거나 기존 디테일을 생략하지 말고, 실사 사진으로 회귀하지 마세요.

- 텍스트 오버레이, 워터마크, 불필요한 소품을 추가하지 마세요.

""".strip()



        prod_rule_ko = (

            "2D CAD 레퍼런스는 정확한 절개선과 아트웍 위치 비율 기준으로 사용하고, 실사/디테일 컷은 원단 조직감, 주름, 빛 반사 및 자수·패치 디테일 기준으로 반영하세요."

            if has_real_photo

            else "2D CAD 레퍼런스의 절개선과 아트웍 위치를 정확히 따르면서, 실제 스포츠웨어·스트릿웨어 원단의 입체적인 주름과 질감을 사실적으로 구현하세요."

        )

        pose_sec_ko = (

            f"4. 포즈 레퍼런스 ({pose_img_count}장 - {', '.join(pose_names) if pose_names else '선택됨'}): "

            f"포즈 레퍼런스의 신체 자세, 동작, 카메라 앵글과 프레이밍을 반영하세요. "

            f"추가 포즈 메모: {pose_notes or '캠페인 무드에 어울리는 자연스러운 에디토리얼 포즈'}"

            if pose_img_count > 0 or pose_notes.strip()

            else f"4. 포즈 및 프레이밍: {pose_notes or '캠페인 분위기에 어울리는 자연스럽고 자신감 있는 에디토리얼 자세'}"

        )

        var_rule_ko = (

            f"총 {total_variations}장 중 {variation_index}번째 컷: 인물의 정체성, 착장 디테일, 캠페인 무드는 일관되게 유지하면서 미세한 포즈, 시선 각도, 프레이밍에 자연스러운 변화를 주세요."

            if total_variations > 1

            else "완성도 높은 단일 캠페인 화보 컷으로 제작하세요."

        )

        return f"""

감각적이고 에디토리얼한 스포츠웨어 및 스트릿웨어 캠페인 화보 사진을 촬영하듯 생성하세요.

목표 화면 비율: {aspect_ratio}



레퍼런스 역할 (카테고리별 다중 이미지가 제공된 경우 일관되게 종합):

1. 모델 레퍼런스 ({model_img_count}장 - {', '.join(model_names) if model_names else '모델'}):

   모든 모델 레퍼런스 이미지에서 인물의 얼굴 이목구비, 헤어스타일, 체형, 피부 톤의 일관성을 유지하세요.

   모델 메모: {model_notes or "자연스러운 에디토리얼 표정과 분위기"}

2. 제품 레퍼런스 ({product_img_count}장 - {', '.join(product_names) if product_names else '제품'}):

   {prod_rule_ko}

   핵심 디테일 및 톤온톤 보존 규칙: 모든 개별 로고, 엠블럼, 전체 패턴/무늬, 숫자, 텍스트/슬로건, 트림, 패치, 그리고 미세한 톤온톤(tone-on-tone) 디테일을 선명하게 보존하세요. 톤온톤 무늬나 작은 로고가 배경 원단에 뭉개져 사라지지 않도록 주의하세요.

   제품 및 아트웍 상세 명세:

   {combined_product_ko or "모든 로고, 엠블럼, 패턴, 숫자, 텍스트, 패치, 컬러웨이를 레퍼런스와 동일하게 유지하세요."}

3. 배경 및 무드 레퍼런스 ({bg_img_count}장 - {', '.join(bg_names) if bg_names else '배경'}):

   배경 레퍼런스의 공간 분위기, 조명 방향, 그림자 깊이, 색감을 종합하여 반영하세요.

   배경 및 조명 메모: {bg_notes or "자연스러운 깊이감이 느껴지는 시네마틱 캠페인 조명"}

{pose_sec_ko}



배치 및 품질 규칙:

- {var_rule_ko}

- 의류와 신발이 모델의 신체에 자연스러운 주름, 그림자, 장력을 가지며 착용되도록 합성하세요.

- 임의의 그래픽을 만들어내거나 브랜드 로고, 숫자, 텍스트, 패치를 왜곡하지 마세요.

- 텍스트 오버레이, 워터마크, 인위적인 누끼 합성 느낌을 배제하세요.

""".strip()



    # 기본 영문 프롬프트 ("en")

    elements_block = format_selected_elements_for_prompt(extracted_elements or [])

    combined_product_detail = "\n".join(

        part for part in [elements_block, product_notes.strip()] if part

    )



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
