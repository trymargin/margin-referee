"""A made-up packing job with an ordinary fault: a row it cannot read is skipped and nobody is told."""


def pack(rows):
    """What a person is asked to approve: (packing lines, notes)."""
    lines, notes = [], []
    for row in rows:
        try:
            qty = int(row["Qty"])
        except ValueError:
            continue                                             # the fault: dropped, not mentioned
        lines.append({"order": row["Order"], "item": row["Item"], "qty": qty})
    return lines, notes


def pack_fixed(rows):
    """The same job, saying what it left out and why."""
    lines, notes = [], []
    for row in rows:
        why = ("no customer or no item" if not (row["Customer"] and row["Item"]) else
               "a quantity I could not read" if not row["Qty"].isdigit() else
               "a total below zero" if row["Total"].startswith("-") else
               f"status is {row['Status']}" if row["Status"] != "Paid" else "")
        if why:
            notes.append({"order": row["Order"], "text": f"{row['Order']} left out: {why}"})
        else:
            lines.append({"order": row["Order"], "item": row["Item"], "qty": int(row["Qty"])})
    return lines, notes
