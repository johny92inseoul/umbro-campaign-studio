import os

import re

from datetime import datetime

from io import BytesIO

from pathlib import Path

from PIL import Image

from google import genai

from google.genai import types



try:

    import streamlit as st

except ImportError:

    st = None





def _slugify(text: str) -> str:

    cleaned = re.sub(r"[^\w\-가-힣]+", "_", text.strip())

    return cleaned.strip("_") or "item"





def get_api_key(override_key: str | None = None) -> str:

    if override_key and override_key.strip():

        return override_key.strip()



    if st is not None:

        try:

            if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():

                return str(st.secrets["GEMINI_API_KEY"]).strip()

        except Exception:

            pass



    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not api_key:

        raise ValueError("GEMINI_API_KEY가 설정되어 있지 않습니다.")

    return api_key





def generate_campaign_image(

    prompt: str,

    image_paths: list[str],

    output_dir: str = "outputs",

    model_id: str = "gemini-3.1-flash-image",

    aspect_ratio: str = "4:5",

    label_prefix: str = "campaign",

    index: int = 1,

    api_key: str | None = None,

) -> str:

    resolved_key = get_api_key(api_key)

    client = genai.Client(api_key=resolved_key)



    contents = []

    for p in image_paths:

        if p and Path(p).exists():

            with Image.open(p) as im:

                contents.append(im.copy())

    contents.append(prompt)



    response = client.models.generate_content(

        model=model_id,

        contents=contents,

        config=types.GenerateContentConfig(

            response_modalities=["IMAGE"],

            image_config=types.ImageConfig(

                aspect_ratio=aspect_ratio,

            ),

        ),

    )



    out_dir = Path(output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    safe_prefix = _slugify(label_prefix)

    out_path = out_dir / f"{timestamp}_{safe_prefix}_{index:02d}.png"



    candidates = getattr(response, "candidates", None) or []

    if candidates and candidates[0].content and candidates[0].content.parts:

        for part in candidates[0].content.parts:

            if part.inline_data is not None and part.inline_data.data is not None:

                raw = part.inline_data.data

                img = raw if isinstance(raw, Image.Image) else Image.open(BytesIO(raw))

                with img:

                    img.convert("RGB").save(out_path, format="PNG")

                return str(out_path)



    raise RuntimeError("응답에서 생성된 이미지를 찾지 못했습니다.")
