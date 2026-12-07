"""Load SimpleRL-Zoo prompt templates (EN) and their Turkish versions (TR)."""

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_FILES = {
    "en": ROOT / "configs" / "prompt_templates.yaml",
    "tr": ROOT / "configs" / "prompt_templates_tr.yaml",
}


@lru_cache(maxsize=None)
def load_templates(lang: str) -> dict:
    return yaml.safe_load(TEMPLATE_FILES[lang].read_text(encoding="utf-8"))["templates"]


def build_prompt(template: str, lang: str, question: str) -> str:
    # str.replace, not str.format: templates contain literal braces (\boxed{}).
    return load_templates(lang)[template]["text"].replace("{question}", question)


def stop_sequences(template: str) -> list[str]:
    """Stop strings of the template in both languages (same list for every condition)."""
    stops = []
    for lang in TEMPLATE_FILES:
        for s in load_templates(lang)[template].get("stop", []):
            if s not in stops:
                stops.append(s)
    return stops
