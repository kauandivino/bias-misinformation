from provbias.text.lexicons import count_matches
from provbias.text.normalize import dedup_normalize, light_normalize, strip_accents


def test_strip_accents():
    assert strip_accents("ação é útil") == "acao e util"


def test_dedup_normalize_removes_urls_emojis_punct_and_case():
    a = "URGENTE!!! Veja: https://bit.ly/abc 😱😱 Ação do STF."
    b = "urgente veja acao do stf"
    assert dedup_normalize(a) == b


def test_dedup_normalize_keeps_numbers_not_urls():
    # "50.000" não é URL; a pontuação vira espaço, os dígitos ficam
    assert dedup_normalize("Foram 50.000 votos") == "foram 50 000 votos"


def test_bare_domain_removed():
    assert dedup_normalize("veja em boatos.org/post/1 agora") == "veja em agora"


def test_light_normalize_keeps_punctuation_and_hash():
    assert light_normalize("  É #FAKE  que...  ") == "e #fake que..."


def test_empty_inputs():
    assert dedup_normalize(None) == ""
    assert dedup_normalize("") == ""
    assert light_normalize(None) == ""


def test_verdict_lexicon_hits_and_misses():
    assert count_matches("É #FAKE que o governo vai indenizar", "factcheck_verdict") >= 1
    assert count_matches("Publicação recebe a falsa informação de que", "factcheck_verdict") >= 1
    assert count_matches("O governo anunciou hoje um novo programa", "factcheck_verdict") == 0


def test_quote_editing_lexicon():
    assert count_matches("A reposição [nos salários] (...) ficou defasada", "quote_editing") == 2
