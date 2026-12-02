from clausesight.labels import section_ref, type_label
from clausesight.models.clause import ClauseType


def test_type_labels_are_readable_and_keys_untouched():
    assert type_label("ip_ownership") == "IP ownership"
    assert type_label("governing_law") == "Governing law"
    assert type_label("force_majeure") == "Force majeure"
    assert all("_" not in type_label(t.value) for t in ClauseType)   # every key gets a label


def test_section_ref_drops_redundant_parents():
    assert section_ref(("15", "15.3")) == "15.3"
    assert section_ref(("13", "13.2", "a")) == "13.2(a)"
    assert section_ref(("1", "a", "iv")) == "1(a)(iv)"
    assert section_ref(("16",)) == "16"
    assert section_ref(("1", "Affiliate")) == "1 › Affiliate"
