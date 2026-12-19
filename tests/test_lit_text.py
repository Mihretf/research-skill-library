from research_skills.lit.text import (family_from_display, normalize, resolve_first_author,
                                      same_family, title_similarity)


def test_normalize_strips_case_accents_tags_punctuation():
    assert normalize("  Ríos, <i>C.</i>: Phase-Change! ") == "rios c phase change"
    assert normalize(None) == ""


def test_title_similarity():
    assert title_similarity("Deep Learning, with coherent circuits", "deep learning with coherent circuits") == 1.0
    assert title_similarity("abc", "xyz") == 0.0
    assert 0.5 < title_similarity("optical neural network", "optical neural networks") < 1.0


def test_family_from_display():
    assert family_from_display("Yichen Shen") == "Shen"
    assert family_from_display("Bhavin J. Shastri") == "Shastri"
    assert family_from_display("") == ""


def test_resolve_first_author_prefers_full_crossref_family():
    assert resolve_first_author("Lima", "Ferreira de Lima") == "Ferreira de Lima"
    assert resolve_first_author("Marinis", "De Marinis") == "De Marinis"
    assert resolve_first_author("Shen", "Shen") == "Shen"
    assert resolve_first_author("Rios", "Ríos") == "Ríos"


def test_resolve_first_author_conflicts_return_none():
    assert resolve_first_author("Zheng", "Huang") is None          # different person
    assert resolve_first_author("Chen", "Chen Bei") is None        # mixed given/family
    assert resolve_first_author("Belkin", "MIREA University, Moscow, 119454") is None


def test_resolve_first_author_without_crossref():
    assert resolve_first_author("Shen", None) == "Shen"


def test_same_family():
    assert same_family("Ríos", "rios")
    assert not same_family("Shen", "Harris")
    assert not same_family("", "")
