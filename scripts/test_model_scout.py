"""Self-check minimo: logica de filtrado/ranking de model_scout.py, sin red real."""
import model_scout as scout


def _item(id_, total_params, likes=10, downloads=100, trending=5, tags=None, gated=False, license_="apache-2.0", base_model=None):
    return {
        "id": id_,
        "gguf": {"total": total_params, "architecture": "qwenX"} if total_params is not None else {},
        "likes": likes,
        "downloads": downloads,
        "trendingScore": trending,
        "tags": tags or [],
        "gated": gated,
        "private": False,
        "cardData": {"license": license_, "base_model": base_model or [id_]},
    }


def test_fits_hardware_excludes_oversized_model():
    # 200B params no cabe ni a 4-bit en 96GB utiles
    fits, min_bits, _, _ = scout.fits_hardware(200e9, vram_gb=96)
    assert fits is False
    assert min_bits is None


def test_fits_hardware_accepts_qwen4_35b_a3b_like_model():
    # 56.4B params (el real de Qwen4-35B-A3B) debe caber a 4-bit en 96GB utiles
    fits, min_bits, gb6, gb4 = scout.fits_hardware(56.4e9, vram_gb=96)
    assert fits is True
    assert min_bits == 4
    assert round(gb4, 1) == 26.3


def test_rank_candidates_excludes_uncensored_by_default():
    items = [_item("foo/bar-Uncensored-GGUF", 10e9, tags=["uncensored"])]
    ranked, excluded = scout.rank_candidates(items, vram_gb=96, objective_keywords=[], exclude_uncensored=True)
    assert ranked == []
    assert excluded[0]["id"] == "foo/bar-Uncensored-GGUF"
    assert "uncensored" in excluded[0]["reason"]


def test_rank_candidates_excludes_oversized_with_reason():
    items = [_item("foo/too-big-GGUF", 1_000e9)]
    ranked, excluded = scout.rank_candidates(items, vram_gb=96, objective_keywords=[], exclude_uncensored=True)
    assert ranked == []
    assert "no cabe" in excluded[0]["reason"]


def test_rank_candidates_excludes_missing_size_metadata():
    items = [_item("foo/no-size-GGUF", None)]
    ranked, excluded = scout.rank_candidates(items, vram_gb=96, objective_keywords=[], exclude_uncensored=True)
    assert ranked == []
    assert "gguf.total" in excluded[0]["reason"]


def test_rank_candidates_orders_by_community_score():
    popular = _item("popular/model-GGUF", 10e9, likes=1000, downloads=100000, trending=500)
    obscure = _item("obscure/model-GGUF", 10e9, likes=1, downloads=10, trending=0)
    ranked, _ = scout.rank_candidates([obscure, popular], vram_gb=96, objective_keywords=[], exclude_uncensored=True)
    assert [c["id"] for c in ranked] == ["popular/model-GGUF", "obscure/model-GGUF"]


def test_dedupe_by_base_model_keeps_highest_score():
    weak = _item("quantizer-a/model-GGUF", 10e9, likes=1, base_model=["Org/Base"])
    strong = _item("quantizer-b/model-GGUF", 10e9, likes=1000, base_model=["Org/Base"])
    deduped = scout.dedupe_by_base_model([weak, strong])
    assert len(deduped) == 1
    assert deduped[0]["id"] == "quantizer-b/model-GGUF"


def test_objective_relevance_counts_keyword_matches():
    item = _item("foo/qwen-coder-agent-GGUF", 10e9, tags=["code", "agent"])
    assert scout.objective_relevance(item, ["coding", "agent"]) >= 1
    assert scout.objective_relevance(item, []) == 0


if __name__ == "__main__":
    test_fits_hardware_excludes_oversized_model()
    test_fits_hardware_accepts_qwen4_35b_a3b_like_model()
    test_rank_candidates_excludes_uncensored_by_default()
    test_rank_candidates_excludes_oversized_with_reason()
    test_rank_candidates_excludes_missing_size_metadata()
    test_rank_candidates_orders_by_community_score()
    test_dedupe_by_base_model_keeps_highest_score()
    test_objective_relevance_counts_keyword_matches()
    print("OK")
