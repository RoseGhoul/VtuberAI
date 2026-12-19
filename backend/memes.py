from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import ROOT_DIR

MEMES_JSON_PATH = ROOT_DIR / "memes.json"
ASSETS_MEMES_DIR = ROOT_DIR / "assets" / "memes"


@dataclass
class MemeSpec:
    id: str
    label: str
    emotion: str
    effect: str
    hold_seconds: float
    triggers: List[str]
    semantic_hint: str

    def has_custom_image(self) -> bool:
        return (ASSETS_MEMES_DIR / f"{self.id}.png").exists()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "emotion": self.emotion,
            "effect": self.effect,
            "hold_seconds": self.hold_seconds,
            "triggers": self.triggers,
            "semantic_hint": self.semantic_hint,
            "has_custom_image": self.has_custom_image(),
            "image_url": f"/memes/{self.id}.png",
        }


class MemeCatalog:
    """
    Loads the 22 custom VTuber memes from memes.json and provides:
    1) Ultra-fast (<1 ms) exact + fuzzy phrase matching to bypass Ollama completely!
    2) Compact prompt table so fast Ollama can semantically match correlated paraphrases!
    """

    def __init__(self) -> None:
        self.memes: Dict[str, MemeSpec] = {}
        self.order: List[str] = []
        self._compiled: List[Tuple[re.Pattern[str], MemeSpec, int]] = []
        self.reload()

    def reload(self) -> None:
        self.memes.clear()
        self.order.clear()
        self._compiled.clear()
        if not MEMES_JSON_PATH.exists():
            return
        raw = json.loads(MEMES_JSON_PATH.read_text(encoding="utf-8"))
        for item in raw:
            spec = MemeSpec(
                id=str(item["id"]),
                label=str(item["label"]),
                emotion=str(item.get("emotion", "neutral")),
                effect=str(item.get("effect", "pop")),
                hold_seconds=float(item.get("hold_seconds", 3.2)),
                triggers=[str(t).lower().strip() for t in item.get("triggers", [])],
                semantic_hint=str(item.get("semantic_hint", "")),
            )
            self.memes[spec.id] = spec
            self.order.append(spec.id)
            for phrase in spec.triggers:
                clean = phrase.strip()
                if not clean:
                    continue
                # Support stretched vowels like "huuuh", "nahhhh", "goooo", "whyyyy"
                escaped = re.escape(clean).replace(r"\?", r"\??").replace(r"\!", r"\!?")
                # Allow repeated final letter for hype/meme drawls ("gooo", "nahhh", "huuh")
                if len(clean) >= 3 and clean[-1].isalpha():
                    escaped = escaped + "+"
                pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
                # Prefer longer/more specific phrases first
                self._compiled.append((pat, spec, len(clean)))

        self._compiled.sort(key=lambda x: x[2], reverse=True)

    def match_fast(self, transcript: str, prosody: Optional[Dict[str, Any]] = None) -> Optional[Tuple[MemeSpec, str]]:
        """
        0 ms direct/alias matcher. Avoids false-firing short 1-word triggers like 'bro' or 'why'
        when buried in long calm narration unless spoken emphatically or as a short reaction.
        """
        text = transcript.strip()
        if not text:
            return None
        words = re.findall(r"[a-zA-Z0-9']+", text.lower())
        n_words = len(words)
        vol = str((prosody or {}).get("volume_level", "normal"))
        pitch = str((prosody or {}).get("pitch_level", "normal"))
        contour = str((prosody or {}).get("pitch_contour", "steady"))

        for pat, spec, phrase_len in self._compiled:
            m = pat.search(text)
            if not m:
                continue
            matched = m.group(0).strip()
            # Guard ultra-short common single words ("bro", "why", "what", "huh", "nah", "please")
            # so they trigger cleanly on punchy reactions (<= 5 words) or emphatic tone, not buried mid-essay!
            if " " not in matched and len(matched) <= 6 and n_words > 6:
                emphatic = (
                    vol in {"loud/shouting", "elevated/energetic"}
                    or "rising" in contour
                    or "high" in pitch
                    or "?" in text
                    or "!" in text
                )
                if not emphatic:
                    continue
            return spec, matched
        return None

    def get(self, meme_id: Optional[str]) -> Optional[MemeSpec]:
        if not meme_id:
            return None
        return self.memes.get(str(meme_id).strip().lower())

    def compact_ollama_list(self) -> str:
        """Ultra-compact meme list for fast ~180ms Ollama semantic correlation."""
        lines = [f"{mid}: {self.memes[mid].semantic_hint}" for mid in self.order]
        return "\n".join(lines)

    def list_dicts(self) -> List[Dict[str, Any]]:
        return [self.memes[mid].to_dict() for mid in self.order]
