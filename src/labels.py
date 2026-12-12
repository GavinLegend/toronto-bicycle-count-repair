import hashlib
import json
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

ID, NAME, DIRECTION = "location_dir_id", "location_name", "direction"
FIELDS = [ID, NAME, DIRECTION]
METHODS = ["normalize_and_validate", "fuzzy_domain_lookup", "trusted_id_lookup"]
ABBREVIATIONS = {
    "st": "street", "rd": "road", "ave": "avenue", "blvd": "boulevard",
    "pkwy": "parkway", "trl": "trail", "dr": "drive", "cres": "crescent",
}
OPPOSITE = {
    "Eastbound": "Westbound", "Westbound": "Eastbound",
    "Northbound": "Southbound", "Southbound": "Northbound",
}


def normalize(text):
    words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
    for i, word in enumerate(words):
        if word == "st" and words[i+1:i+2] == ["clair"]:
            continue
        words[i] = ABBREVIATIONS.get(word, word)
    return " ".join(words)


def street(name):
    return normalize(re.sub(r"\([^)]*\)", "", name))


def similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def cases(row, directory):
    sensor, name, direction = (row[key] for key in FIELDS)
    yield "clean", row.copy()
    expanded = re.sub(r"\bSt\b(?!\s+Clair)", "Street", name)
    yield "format_only", row | {
        NAME: "  " + expanded.upper().replace(" ", "  ") + " ",
        DIRECTION: " " + direction.upper() + " ",
    }
    word = next(w for w in name.split() if len(w) >= 5)
    yield "location_typo", row | {NAME: name.replace(word, word[:2] + word[3:], 1)}

    alternatives = {r[NAME] for r in directory.values() if street(r[NAME]) != street(name)}
    other = max(alternatives, key=lambda x: (similarity(normalize(name), normalize(x)), x))
    yield "wrong_valid_location", row | {NAME: other}
    yield "wrong_valid_direction", row | {DIRECTION: OPPOSITE[direction]}
    yield "stress_unknown_id", row | {ID: 999999 + sensor}

    # Prefer a sensor at the same location in the other direction.
    others = [key for key in directory if key != sensor]
    swap = next((k for k in others if directory[k][NAME] == name
                 and directory[k][DIRECTION] != direction), others[0])
    yield "stress_swapped_id", row | {ID: swap}


def repair(row, method, directory, values):
    result = row.copy()
    flags, scores = set(), {}
    abstain = False
    if method == "trusted_id_lookup":
        entry = directory.get(row[ID])
        if entry is None:
            return result, {ID}, True, scores
        for field in (NAME, DIRECTION):
            if normalize(row[field]) != normalize(entry[field]):
                flags.add(field)
                result[field] = entry[field]
        return result, flags, abstain, scores

    for field in (NAME, DIRECTION):
        value = normalize(row[field])
        result[field] = value
        if value in values[field]:
            continue
        flags.add(field)
        if method == "fuzzy_domain_lookup":
            ranked = sorted(values[field], key=lambda x: similarity(value, x), reverse=True)
            best = similarity(value, ranked[0])
            gap = best - similarity(value, ranked[1]) if len(ranked) > 1 else best
            scores[field] = {"best": best, "gap": gap}
            if best >= 0.85 and gap >= 0.03:
                result[field] = ranked[0]
            else:
                abstain = True
    return result, flags, abstain, scores


def errors(row, original):
    mismatches = {f for f in (NAME, DIRECTION) if normalize(row[f]) != normalize(original[f])}
    if row[ID] != original[ID]:
        mismatches.add(ID)
    return mismatches


def summarize(trials):
    def rate(n, d):
        return n / d if d else float("nan")

    rows = []
    keys = ["cohort", "scenario", "method"]
    for key, group in trials.groupby(keys):
        dirty, flag = group.has_error, group.flagged
        hits = (dirty & flag).sum()
        found = group.true_positive_fields.sum()
        total = group.error_fields_before.sum()
        rows.append(dict(
            zip(keys, key), rows=len(group), error_rows=dirty.sum(), flagged_rows=flag.sum(),
            row_recall=rate(hits, dirty.sum()), row_precision=rate(hits, flag.sum()),
            control_false_alarm_rate=rate((~dirty & flag).sum(), (~dirty).sum()),
            recovered_rows=group.full_recovery.sum(), full_recovery_rate=group.full_recovery.mean(),
            field_recall=rate(found, total),
            field_precision=rate(found, found + group.false_positive_fields.sum()),
            error_fields_before=total, error_fields_after=group.error_fields_after.sum(),
            collateral_fields=group.collateral_fields.sum(), abstained_rows=group.abstained.sum(),
        ))
    return pd.DataFrame(rows)


def run(data, out):
    frame = pd.read_csv(data / "locations.csv", usecols=FIELDS).sort_values(ID)
    assert frame[ID].is_unique and not frame.isna().any().any()
    directory = {row[ID]: row for row in frame.to_dict("records")}
    values = {f: sorted({normalize(v) for v in frame[f]}) for f in (NAME, DIRECTION)}
    rows = []
    for sensor, original in directory.items():
        for scenario, observed in cases(original, directory):
            key = f"metadata/7642026101705/{sensor}/{scenario}"
            case_id = hashlib.sha256(key.encode()).hexdigest()[:16]
            before = errors(observed, original)
            for method in METHODS:
                result, flags, abstain, scores = repair(observed, method, directory, values)
                after = errors(result, original)
                rows.append(dict(
                    cohort="stress" if scenario.startswith("stress") else "main",
                    case_id=case_id, original_id=sensor, observed_id=observed[ID],
                    scenario=scenario, method=method, has_error=bool(before), flagged=bool(flags),
                    true_positive_fields=len(flags & before), false_positive_fields=len(flags - before),
                    error_fields_before=len(before), error_fields_after=len(after),
                    full_recovery=not after, collateral_fields=len(after - before), abstained=abstain,
                    observed_name=observed[NAME], observed_direction=observed[DIRECTION],
                    repaired_name=result[NAME], repaired_direction=result[DIRECTION],
                    source_name=original[NAME], source_direction=original[DIRECTION],
                    flagged_fields="|".join(sorted(flags)), similarity_details=json.dumps(scores),
                ))
    trials = pd.DataFrame(rows)
    summary = summarize(trials)
    trials.to_csv(out / "metadata_trials.csv", index=False)
    summary.to_csv(out / "metadata_summary.csv", index=False)
    return summary
