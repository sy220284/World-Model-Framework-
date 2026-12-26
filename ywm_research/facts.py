"""Logical observation identity shared by discovery and execution."""


def _merge_observed_fact(
    facts, aliases, owner, time, name, unit, value, alias_group=None, *, kind="number"
):
    """Require equal known facts sharing a logical identity and declared alias.

    Shared observations may appear in multiple contracts in the same role;
    an unknown does not assert a value. Identity includes episode/entity in
    owner, actual observation time, and the field or declared quantity alias.
    """
    if kind == "unknown":
        return
    datum = (kind, unit, value)
    key = (*owner, time, name)
    if facts.setdefault(key, datum) != datum:
        raise ValueError("inconsistent observed field for one episode/entity/time")
    if alias_group is not None:
        key = (*owner, time, alias_group)
        if aliases.setdefault(key, datum) != datum:
            raise ValueError("inconsistent declared alias observations")


def check_facts(query, outcomes, fields=None):
    """Compare all shared facts, including unused fields and offset windows."""
    facts, aliases = {}, {}
    for world in (query, outcomes):
        for row in world.observations:
            for name, value in row.attributes.items():
                field = fields.get(name) if fields else None
                if (
                    field is not None
                    and value.kind != "unknown"
                    and (value.kind != "number" or value.unit != field.unit)
                ):
                    raise ValueError(
                        "fresh admission fact contradicts declared field kind or unit"
                    )
                _merge_observed_fact(
                    facts,
                    aliases,
                    (world.domain, row.episode, row.entity),
                    row.time,
                    name,
                    value.unit,
                    value.value,
                    field.alias_group if field is not None else None,
                    kind=value.kind,
                )
