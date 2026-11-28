"""Prospective reservation preflight; no authority to change accepted V3 roles."""
from collections.abc import Iterable, Mapping

from sentinel_data.vnext.dive_observations import assert_optimizer_reservations

# Existing V3 roles only. A successor with new roles requires explicit policy.
ROLES = frozenset({"TRAIN_STRONG", "TRAIN_WEAK", "TRAIN_UNLABELED",
                   "MODEL_SELECTION", "INTERNAL_AUDIT", "EXCLUDED"})
OPTIMIZER_ROLES = frozenset({"TRAIN_STRONG", "TRAIN_WEAK"})


def _identity(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing or invalid identity")
    return value


def _index(rows: Iterable[Mapping]):
    by_contract = {}
    by_group = {}
    for row in rows:
        cid = _identity(row["contract_id"])
        gid = _identity(row["group_id"])
        role = row["role"]
        if role not in ROLES:
            raise ValueError("unknown role")
        if cid in by_contract:
            raise ValueError("duplicate contract membership")
        if gid in by_group and by_group[gid] != role:
            raise ValueError("inconsistent group roles")
        by_contract[cid] = (gid, role)
        by_group[gid] = role
    if not by_contract:
        raise ValueError("empty role population")
    return by_contract, by_group


def preflight_review_reservations(
    accepted_rows: Iterable[Mapping],
    reserved_group_ids: Iterable[str],
    proposed_rows: Iterable[Mapping],
    *,
    optimizer_contract_ids: Iterable[str],
) -> dict:
    """Project reserved members across regrouping and fail closed on overlap.

    Caller must bind accepted membership, reservation list and complete proposed
    partition to their manifests, and derive optimizer IDs from actual effective
    loss masks. Exact contract identities are required; transformed sources
    need an independently governed identity crosswalk before calling.
    """
    accepted, groups = _index(accepted_rows)
    proposed, proposed_groups = _index(proposed_rows)
    reserved = set(map(_identity, reserved_group_ids))
    if not reserved or not reserved <= groups.keys():
        raise ValueError("empty or unresolved accepted reservations")
    members = {cid for cid, (gid, _) in accepted.items() if gid in reserved}
    if not members <= proposed.keys():
        raise ValueError("reserved contract missing from proposed partition")
    projected = {proposed[cid][0] for cid in members}
    optimizer = set(map(_identity, optimizer_contract_ids))
    if not optimizer <= proposed.keys():
        raise ValueError("optimizer contract absent from proposed partition")
    if any(proposed[cid][1] not in OPTIMIZER_ROLES for cid in optimizer):
        raise ValueError("optimizer contract has non-optimizer role")
    # Guard both declared training groups and actual optimizer membership.
    assert_optimizer_reservations(
        {gid for gid, role in proposed_groups.items() if role in OPTIMIZER_ROLES}
        | {proposed[cid][0] for cid in optimizer},
        projected,
    )
    return {"accepted_reserved_groups": len(reserved),
            "reserved_contracts": len(members),
            "projected_reserved_groups": len(projected),
            "proposed_groups": len(proposed_groups),
            "optimizer_contracts": len(optimizer)}
