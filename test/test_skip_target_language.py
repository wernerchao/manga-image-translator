"""A text already in the target language is not translated. The language check is often wrong
about text in capitals, so its answer alone must not be enough to skip a text."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from manga_translator import manga_translator as mt
from manga_translator.config import Config
from manga_translator.utils import Context, TextBlock

BOX = [[[10, 10], [200, 10], [200, 40], [10, 40]]]
CAFE = "SHES THE TYPE OF GIRL WHOD READ IN A QUIET CAFE."
FRENCH = "JE NE SAIS PAS DE QUOI TU PARLES, MAIS..."


def skipped(text, target, page=None):
    return mt.is_already_in(TextBlock(BOX, [text]), target, page or text)


@pytest.mark.parametrize("text, target", [(CAFE, "FRA"), (FRENCH, "ENG"), ("DE FOURMI.", "ENG")])
def test_foreign_text_in_capitals_is_translated(text, target):
    assert not skipped(text, target)


def test_text_in_the_target_language_is_skipped():
    assert skipped("I will see you at school tomorrow.", "ENG")
    assert skipped("明日学校で会いましょう", "JPN")


def test_the_page_decides_when_the_text_is_unclear():
    page = "HUH? I THOUGHT YOU WERE GOING HOME WITH YOUR SISTER AFTER SCHOOL TODAY."
    assert not skipped("HUH?", "ENG")
    assert skipped("HUH?", "ENG", page)


def test_merge_keeps_foreign_text_and_drops_the_target_language(monkeypatch):
    texts = [FRENCH, "I will see you at school tomorrow."]

    async def merged(*_args, **_kwargs):
        return [TextBlock(BOX, [text]) for text in texts]

    monkeypatch.setattr(mt, "dispatch_textline_merge", merged)
    ctx = Context()
    ctx.textlines, ctx.img_rgb = [], np.zeros((100, 300, 3), np.uint8)
    owner = SimpleNamespace(_model_usage_timestamps={}, verbose=False)
    config = Config(translator={"translator": "none", "target_lang": "ENG"})
    regions = asyncio.run(mt.MangaTranslator._run_textline_merge(owner, config, ctx))
    assert [region.text for region in regions] == [FRENCH]
