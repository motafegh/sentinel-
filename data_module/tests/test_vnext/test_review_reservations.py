import pytest
from sentinel_data.vnext.review_reservations import preflight_review_reservations

def row(c, g, role="TRAIN_UNLABELED"):
    return {"contract_id": c, "group_id": g, "role": role}

BASE = [row("a", "old"), row("b", "old"), row("c", "train", "TRAIN_STRONG")]

def check(proposed, optimizer=("c",), reserved=("old",)):
    return preflight_review_reservations(BASE, reserved, proposed, optimizer_contract_ids=optimizer)

def test_renames_and_splits_preserve_all_members():
    assert check([row("a","new1"),row("b","new2"),BASE[2]])["projected_reserved_groups"] == 2

def test_merge_nontraining_allowed():
    assert check([row("a","new"),row("b","new"),BASE[2],row("d","new")])["projected_reserved_groups"] == 1

@pytest.mark.parametrize("proposed,optimizer", [
    ([row("a","merged","TRAIN_STRONG"),row("b","other"),row("c","merged","TRAIN_STRONG")], ("c",)),
    ([row("a","new","TRAIN_WEAK"),row("b","other"),BASE[2]], ("c",)),
    ([row("a","new"),row("b","other"),BASE[2]], ("a",)),
    ([row("a","new"),BASE[2]], ("c",)),
    ([row("a","new"),row("a","other"),row("b","other"),BASE[2]], ("c",)),
    ([row("a","new"),row("b","new","TRAIN_WEAK"),BASE[2]], ("c",)),
    ([row("a","new","FUTURE_UNKNOWN"),row("b","other"),BASE[2]], ("c",)),
    (BASE, ("absent",)),
])
def test_fail_closed(proposed, optimizer):
    with pytest.raises(ValueError):
        check(proposed, optimizer)

@pytest.mark.parametrize("reserved", [(), ("missing",)])
def test_missing_reservation_authority(reserved):
    with pytest.raises(ValueError):
        check(BASE, reserved=reserved)
