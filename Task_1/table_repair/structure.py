"""Structural rules for exported financial statements. All indices are zero based."""
import re

YEAR = r"(?:19|20)\d{2}"
DATE = r"(?:0?[1-9]|[12]\d|3[01])(?:[. /-](?:0?[1-9]|1[0-2])[. /-]|[ -]?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ -]?)(?:(?:19|20)?\d{2})"
PERIOD = re.compile(rf"{YEAR}(?:\s*1\))?|{YEAR}[-/]{YEAR}|{DATE}(?:-{DATE})?", re.I)
META = re.compile(
    r"particulars|description|notes?|note \(s\)|nate|(?:amount |in |amount in )?(?:thousands? (?:of )?)?(?:taka|bdt)(?: in ?000| \(000\))?"
    r"|(?:january-december, )?sek ?million|\(cny +[mi]*llion\)|[Â£&E]+m"
    r"|(?:31 ?december|december 31[.,]?)|for the year ended(?: 31 ?[a-z]+(?: ?\d{4})?)?"
    r"|as at ?31 ?december ?\d{4}|consolidated (?:income statement|statement of (?:cash flows|financial position))", re.I)


def header(row):
    return any(row) and all(not c or META.fullmatch(c) or PERIOD.fullmatch(c) for c in row)


def periods(row):
    return {c for c in row if PERIOD.fullmatch(c)}


def structure(rows, aligns, cfg, audit):
    width = len(rows[0])
    if (width < 2 or len(rows) < 3 or any(len(r) != width for r in rows)
            or rows[0] != list(map(str, range(width))) or not header(rows[1])):
        return rows, aligns

    # Only consume a contiguous metadata prefix. Never skip over an unknown row.
    end = 1
    while end < len(rows) and end <= 7 and header(rows[end]):
        end += 1
    if end == len(rows) or header(rows[end]):
        return rows, aligns
    block = rows[1:end]
    best = max(range(1,end), key=lambda i: (len(periods(rows[i])),sum(bool(c) for c in rows[i]),i))
    dates = set().union(*(periods(r) for r in block))
    complete = len(dates) >= 2 and dates == periods(rows[best])
    if not (complete or any(META.fullmatch(c) for r in block for c in r)):
        return rows, aligns
    if cfg.consolidate_header and complete and len(block) > 1:
        for i in range(end):
            if i != best:
                audit.add("consolidate_header","B","removed",f"row {i}",before=str(rows[i]),
                          note=f"Kept source row {best} with all distinct periods. Units may be omitted.")
        rows = [rows[best]] + rows[end:]
    elif cfg.promote_header:
        audit.add("promote_header","B","removed","row 0",before=str(rows[0]), after=str(rows[1]))
        rows = rows[1:]
    else:
        return rows, aligns

    if not complete or (not cfg.consolidate_header and len(block) > 1):
        return rows, aligns
    if cfg.merge_columns:
        for j in range(len(rows[0])-1, 0, -1):
            left,right = rows[0][j-1:j+1]
            if not PERIOD.fullmatch(left) or right not in ("",left):
                continue
            if any(r[j] and r[j] != r[j-1] and not (not r[j-1] and re.fullmatch(r"amount in taka|in thousands of BDT", r[j],re.I)) for r in block):
                continue
            if any(r[j] != r[j-1] for r in rows[1:]):
                continue
            if len({r[j] for r in rows[1:] if re.search(r"\d",r[j])}) < 3:
                continue
            audit.add("merge_columns","B","removed",f"column {j}",note=f"Body identical to column {j-1}, compatible headers.")
            rows = [r[:j]+r[j+1:] for r in rows]
            aligns = aligns[:j]+aligns[j+1:]
    if cfg.collapse_rows:
        kept = [rows[0]]
        for i,r in enumerate(rows[1:],1):
            if i>1 and r == kept[-1] and any(r) and not any(re.search(r"\d",c) for c in r):
                audit.add("collapse_rows","B","removed",f"body row {i}",before=str(r),note="Adjacent identical text row.")
            else:
                kept.append(r)
        rows = kept
    return rows, aligns
