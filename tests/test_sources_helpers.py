import pytest

from provbias.data.sources import domain_of, parse_date


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2017-11-30", ("2017-11-30", "iso")),
        ("2022-12-21T11:32:50Z", ("2022-12-21", "iso_ts")),
        ("13/12/2017", ("2017-12-13", "dmy")),
        ("3/9/2017", ("2017-09-03", "dmy")),
        (" 22/08/2017 18h18 ", ("2017-08-22", "dmy_time")),
        ("28/2/18", ("2018-02-28", "dmy_short")),
        (" 24 de março de 2010 ", ("2010-03-24", "pt_long")),
        ("03/09/201", (None, "implausible")),
        ("31/02/2017", (None, "invalid")),
        ("ontem", (None, "unparsed")),
        ("None", (None, None)),
        (None, (None, None)),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_domain_of():
    assert domain_of("https://www.diariodobrasil.org/x/y") == "diariodobrasil.org"
    assert domain_of("g1.globo.com/politica") == "g1.globo.com"
    assert domain_of("None") is None
    assert domain_of(None) is None
