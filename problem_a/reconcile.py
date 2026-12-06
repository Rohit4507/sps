#!/usr/bin/env python3
"""Offline company-record reconciliation using only Python's standard library."""
from __future__ import annotations

import csv
import datetime as dt
import difflib
import heapq
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Expand common abbreviations before comparison, while preserving all useful
# business words (e.g. Holdings and Trading remain distinct).
ALIASES = {
    "intl": "international", "ind": "industries", "inds": "industries",
    "bros": "brothers", "bro": "brothers", "tech": "technologies",
    "techs": "technologies", "pharma": "pharmaceuticals", "pharm": "pharmaceuticals",
    "sys": "systems", "sol": "solutions", "mfg": "manufacturing",
    "mgmt": "management", "grp": "group", "co": "company",
    "corp": "corporation", "inc": "incorporated", "ltd": "limited",
    "pvt": "private", "plc": "publiclimitedcompany", "nv": "n v", "bv": "b v",
}
CITY_ALIASES = {
    "sin": "singapore", "sgp": "singapore", "bom": "mumbai", "mum": "mumbai",
    "blr": "bengaluru", "ban": "bengaluru", "che": "chennai", "mad": "chennai",
    "del": "delhi", "kol": "kolkata", "hyd": "hyderabad", "ahm": "ahmedabad",
    "cur": "curitiba", "sao paulo": "saopaulo", "sao": "saopaulo",
    "dub": "dubai", "dxb": "dubai", "abu": "abudhabi", "edi": "edinburgh",
    "bir": "birmingham", "gla": "glasgow", "man": "manchester", "tou": "toulouse",
    "nan": "nantes", "ams": "amsterdam", "rot": "rotterdam", "dus": "dusseldorf",
    "munchen": "munich", "koln": "cologne",
}
GENERIC_NAME_TOKENS = set(
    "company incorporated limited private publiclimitedcompany corporation international group "
    "holdings sons brothers and co technologies solutions industries trading exports imports "
    "global united national overseas finance capital manufacturing foods textiles cement glass "
    "steel power systems logistics rubber shipping electronics engineering enterprise enterprises".split()
)


def ascii_fold(value: str) -> str:
    value = unicodedata.normalize("NFKD", value or "")
    return "".join(c for c in value if not unicodedata.combining(c)).lower()


@lru_cache(maxsize=500_000)
def tokens(value: str) -> tuple[str, ...]:
    raw = TOKEN_RE.findall(ascii_fold(value))
    out = []
    for token in raw:
        if token in ALIASES:
            out.extend(TOKEN_RE.findall(ALIASES[token]))
        else:
            out.append(token)
    return tuple(out)


def norm_name(value: str) -> str:
    return " ".join(tokens(value or ""))


def norm_city(value: str) -> str:
    v = " ".join(TOKEN_RE.findall(ascii_fold(value or "")))
    return CITY_ALIASES.get(v, v.replace(" ", ""))


def norm_address(value: str) -> str:
    return " ".join(TOKEN_RE.findall(ascii_fold(value or "")))


MONTHS = {name[:3]: number for number, name in enumerate(
    ("", "January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December")) if name}


@lru_cache(maxsize=100_000)
def parse_date(value: str):
    """Parse common numeric, ISO, and English month formats without slow strptime loops."""
    value = (value or "").strip()
    if not value:
        return None
    if re.fullmatch(r"\d{4}", value):
        return int(value)
    match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", value)
    if match:
        year, month, day = map(int, match.groups())
        try:
            return dt.date(year, month, day)
        except ValueError:
            return None
    match = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", value)
    if match:
        first, second, year = map(int, match.groups())
        # Day-first is preferred, matching the original parser; if invalid,
        # retry month-first for US-style dates.
        try:
            return dt.date(year, second, first)
        except ValueError:
            try:
                return dt.date(year, first, second)
            except ValueError:
                return None
    cleaned = value.replace(",", " ")
    match = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", cleaned)
    if match:
        day, month, year = match.groups()
        try:
            return dt.date(int(year), MONTHS[month[:3].lower()], int(day))
        except (ValueError, KeyError):
            return None
    match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})\s+(\d{4})", cleaned)
    if match:
        month, day, year = match.groups()
        try:
            return dt.date(int(year), MONTHS[month[:3].lower()], int(day))
        except (ValueError, KeyError):
            return None
    return None


def read_rows(path: str):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_candidate_index(b_rows):
    """Use inverted indexes to avoid comparing every A row with all 50k B rows."""
    name_tokens, prefixes = defaultdict(list), defaultdict(list)
    address_idx, address_tokens, exact_date = defaultdict(list), defaultdict(list), defaultdict(list)
    for j, row in enumerate(b_rows):
        nt = set(tokens(row.get("name", "")))
        for t in nt:
            if len(t) >= 3 and t not in GENERIC_NAME_TOKENS:
                name_tokens[t].append(j)
            if len(t) >= 5 and t not in GENERIC_NAME_TOKENS:
                prefixes[t[:5]].append(j)
        addr = norm_address(row.get("address_line", ""))
        if len(addr) >= 7:
            address_idx[addr].append(j)
            for t in set(tokens(row.get("address_line", ""))):
                if len(t) >= 3 and any(ch.isdigit() for ch in t):
                    address_tokens[t].append(j)
        date = parse_date(row.get("incorporated", ""))
        if isinstance(date, dt.date):
            exact_date[date].append(j)
    # Very common blocks add many weak pairs and little useful discrimination.
    name_tokens = {k: v for k, v in name_tokens.items() if len(v) <= 140}
    prefixes = {k: v for k, v in prefixes.items() if len(v) <= 60}
    address_tokens = {k: v for k, v in address_tokens.items() if len(v) <= 100}
    address_idx = {k: v for k, v in address_idx.items() if len(v) <= 500}
    return name_tokens, prefixes, address_idx, address_tokens, exact_date


def candidate_routes(row, index):
    """Return each candidate's retrieval-route bitmask for pairwise learning."""
    name_tokens, prefixes, address_idx, address_tokens, exact_date = index
    routes = defaultdict(int)

    def mark(ids, route):
        bit = 1 << route
        for j in ids:
            routes[j] |= bit

    for token in set(tokens(row.get("name", ""))):
        if len(token) >= 3 and token not in GENERIC_NAME_TOKENS:
            mark(name_tokens.get(token, ()), 0)  # rare exact name token
        if len(token) >= 5 and token not in GENERIC_NAME_TOKENS:
            mark(prefixes.get(token[:5], ()), 1)  # five-character name prefix

    address = norm_address(row.get("address_line", ""))
    if address:
        mark(address_idx.get(address, ()), 2)  # exact normalized address
        for token in set(tokens(row.get("address_line", ""))):
            if len(token) >= 3 and any(ch.isdigit() for ch in token):
                mark(address_tokens.get(token, ()), 3)  # shared address number

    date = parse_date(row.get("incorporated", ""))
    if isinstance(date, dt.date):
        mark(exact_date.get(date, ()), 4)  # exact incorporation date
    return dict(routes)


def candidate_ids(row, index):
    """Compatibility helper returning just candidate record indices."""
    return set(candidate_routes(row, index))


def char_grams(value: str) -> set[str]:
    padded = "  " + (value or "") + "  "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def prepare(row):
    name_tokens = set(tokens(row.get("name", "")))
    useful = name_tokens - GENERIC_NAME_TOKENS
    date = parse_date(row.get("incorporated", ""))
    return {
        "name": norm_name(row.get("name", "")),
        "name_grams": char_grams(norm_name(row.get("name", ""))),
        "tokens": name_tokens,
        "useful": useful,
        "prefixes": {t[:5] for t in useful if len(t) >= 5},
        "jur": row.get("jurisdiction", "").strip().upper(),
        "city": norm_city(row.get("city", "")),
        "address": norm_address(row.get("address_line", "")),
        "address_tokens": set(tokens(row.get("address_line", ""))),
        "address_numbers": {t for t in tokens(row.get("address_line", "")) if any(c.isdigit() for c in t)},
        "date": date,
    }


def quick_score(a, b):
    """Fast retrieval ranker; the best few candidates get the detailed scorer."""
    common = a["useful"] & b["useful"]
    n_common = len(common)
    name_coverage = n_common / max(1, max(len(a["useful"]), len(b["useful"])))
    min_coverage = n_common / max(1, min(len(a["useful"]), len(b["useful"])))
    prefix_overlap = len(a["prefixes"] & b["prefixes"])
    address_exact = bool(a["address"] and a["address"] == b["address"])
    shared_number = bool(a["address_numbers"] & b["address_numbers"])
    same_jur = bool(a["jur"] and a["jur"] == b["jur"])
    same_city = bool(a["city"] and a["city"] == b["city"])
    same_date = bool(a["date"] is not None and b["date"] is not None and a["date"] == b["date"])
    jur_conflict = bool(a["jur"] and b["jur"] and a["jur"] != b["jur"])
    return (6.0 * name_coverage + 1.3 * min_coverage + 0.7 * prefix_overlap
            + 2.6 * address_exact + 0.7 * shared_number + 0.6 * same_jur
            + 0.5 * same_city + 0.65 * same_date - 0.7 * jur_conflict)


def build_tfidf_profile(prepared_a, prepared_b):
    """Build compact word/character IDF norms for sparse cosine comparisons."""
    n_docs = len(prepared_b)
    name_df = Counter(t for row in prepared_b for t in row["useful"])
    address_df = Counter(t for row in prepared_b for t in row["address_tokens"])
    char_df = Counter(t for row in prepared_b for t in row["name_grams"])
    name_idf = {t: math.log(1.0 + n_docs / (1 + count)) for t, count in name_df.items()}
    address_idf = {t: math.log(1.0 + n_docs / (1 + count)) for t, count in address_df.items()}
    char_idf = {t: math.log(1.0 + n_docs / (1 + count)) for t, count in char_df.items()}

    def norm(values, weights):
        return math.sqrt(sum(weights.get(t, 12.0) ** 2 for t in values))

    for row in prepared_a:
        row["name_norm"] = norm(row["useful"], name_idf)
        row["address_norm"] = norm(row["address_tokens"], address_idf)
        row["char_norm"] = norm(row["name_grams"], char_idf)
    for row in prepared_b:
        row["name_norm"] = norm(row["useful"], name_idf)
        row["address_norm"] = norm(row["address_tokens"], address_idf)
        row["char_norm"] = norm(row["name_grams"], char_idf)
    return {"name_idf": name_idf, "address_idf": address_idf, "char_idf": char_idf}


def sparse_cosine(left, right, left_norm, right_norm, weights):
    if not left or not right or not left_norm or not right_norm:
        return 0.0
    shared = left & right
    if not shared:
        return 0.0
    dot = sum(weights.get(token, 12.0) ** 2 for token in shared)
    return dot / (left_norm * right_norm)


def tfidf_similarities(a, b, profile):
    name_word = sparse_cosine(a["useful"], b["useful"], a["name_norm"], b["name_norm"], profile["name_idf"])
    name_char = sparse_cosine(a["name_grams"], b["name_grams"], a["char_norm"], b["char_norm"], profile["char_idf"])
    address_word = sparse_cosine(a["address_tokens"], b["address_tokens"], a["address_norm"], b["address_norm"], profile["address_idf"])
    address_exact = float(bool(a["address"] and a["address"] == b["address"]))
    return name_word, name_char, address_word, address_exact


def rank_candidates(row, a, prepared_b, index, profile, prefilter_top_k, top_k):
    """Block, rerank by IDF cosine, and retain within-shortlist channel context."""
    candidates = candidate_routes(row, index)
    if not candidates:
        return []
    shortlist = heapq.nlargest(
        prefilter_top_k,
        ((quick_score(a, prepared_b[j]), j, route_mask)
         for j, route_mask in candidates.items()),
    )
    reranked = []
    for baseline_score, j, route_mask in shortlist:
        similarities = tfidf_similarities(a, prepared_b[j], profile)
        score = (2.0 * similarities[0] + 4.0 * similarities[1]
                 + 2.0 * similarities[2] + 3.0 * similarities[3])
        reranked.append((score, j, similarities, baseline_score, route_mask))

    # EMM-style rank evidence per indexer: a strong candidate should be
    # compared to its peers within this A record, not judged by its score alone.
    channel_context = {}
    for channel in range(2):  # word-name and char-name cosine
        ordered = sorted(reranked, key=lambda item: (-item[2][channel], item[1]))
        best = ordered[0][2][channel]
        for channel_rank, item in enumerate(ordered, start=1):
            channel_context[item[1], channel] = (channel_rank, best - item[2][channel])

    selected = heapq.nlargest(top_k, reranked, key=lambda item: (item[0], item[1]))
    if not selected:
        return []
    best_score = selected[0][0]
    output = []
    for rank, (score, j, similarities, baseline_score, route_mask) in enumerate(selected, start=1):
        context = [value for channel in range(2) for value in channel_context[j, channel]]
        output.append((j, baseline_score, rank, best_score - score,
                       similarities, context, route_mask))
    return output


def ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def pair_features(pa, pb, quick, rank, gap, similarities, context, route_mask):
    """Compact feature vector used by the exported offline classifier."""
    at, bt = pa["tokens"], pb["tokens"]
    shared, union = at & bt, at | bt
    useful_shared = pa["useful"] & pb["useful"]
    useful_union = pa["useful"] | pb["useful"]
    address_shared = pa["address_tokens"] & pb["address_tokens"]
    address_union = pa["address_tokens"] | pb["address_tokens"]
    number_shared = pa["address_numbers"] & pb["address_numbers"]
    number_union = pa["address_numbers"] | pb["address_numbers"]
    address_exact = bool(pa["address"] and pb["address"] and pa["address"] == pb["address"])
    first_a = next((t for t in tokens(pa["name"]) if t not in GENERIC_NAME_TOKENS), "")
    first_b = next((t for t in tokens(pb["name"]) if t not in GENERIC_NAME_TOKENS), "")
    adate, bdate = pa["date"], pb["date"]
    date_equal = bool(adate is not None and bdate is not None and adate == bdate)
    year_equal = bool(adate is not None and bdate is not None
                      and hasattr(adate, "year") and hasattr(bdate, "year")
                      and adate.year == bdate.year)
    date_conflict = bool(adate is not None and bdate is not None
                         and hasattr(adate, "year") and hasattr(bdate, "year")
                         and adate.year != bdate.year)
    jurisdiction_equal = bool(pa["jur"] and pa["jur"] == pb["jur"])
    jurisdiction_conflict = bool(pa["jur"] and pb["jur"] and pa["jur"] != pb["jur"])
    return [
        ratio(pa["name"], pb["name"]), 0.0,
        len(shared), len(shared) / max(1, min(len(at), len(bt))),
        len(shared) / max(1, len(union)),
        len(useful_shared), len(useful_shared) / max(1, min(len(pa["useful"]), len(pb["useful"]))),
        len(useful_shared) / max(1, len(useful_union)),
        float(bool(pa["name"] and pa["name"] == pb["name"])),
        float(bool(first_a and first_a == first_b)),
        float(bool(len(first_a) >= 4 and len(first_b) >= 4 and first_a[:4] == first_b[:4])),
        len(at), len(bt), abs(len(at) - len(bt)),
        float(address_exact), 0.0,
        len(address_shared), len(address_shared) / max(1, min(len(pa["address_tokens"]), len(pb["address_tokens"]))),
        len(address_shared) / max(1, len(address_union)),
        float(bool(number_shared)), len(number_shared), len(number_shared) / max(1, len(number_union)),
        float(jurisdiction_equal), float(jurisdiction_conflict),
        float(bool(pa["city"] and pa["city"] == pb["city"])),
        float(date_equal), float(year_equal), float(date_conflict),
        quick, rank, gap,
        float(not bool(pa["name"])), float(not bool(pb["name"])),
        float(not bool(pa["address"])), float(not bool(pb["address"])),
        *similarities,
        *context,
        float(sum(bool(route_mask & (1 << route)) for route in range(5))),
    ]


def predict_probability(features, model):
    """Evaluate a compact exported histogram-gradient-boosting ensemble."""
    raw = model["base_score"]
    for tree in model["trees"]:
        node_index = 0
        while True:
            node = tree[node_index]
            if node["leaf"]:
                raw += node["value"]
                break
            node_index = node["left"] if features[node["feature"]] <= node["threshold"] else node["right"]
    if raw >= 0:
        z = math.exp(-raw)
        return 1.0 / (1.0 + z)
    z = math.exp(raw)
    return z / (1.0 + z)


def reconcile(a_path: str, b_path: str, output_path: str):
    a_rows, b_rows = read_rows(a_path), read_rows(b_path)
    prepared_a = [prepare(row) for row in a_rows]
    prepared_b = [prepare(row) for row in b_rows]
    index = build_candidate_index(b_rows)
    profile = build_tfidf_profile(prepared_a, prepared_b)
    with Path(__file__).with_name("matcher.json").open(encoding="utf-8") as f:
        model = json.load(f)
    top_k, threshold = model["top_k"], model["threshold"]
    prefilter_top_k = model["prefilter_top_k"]
    result = []
    for i, arow in enumerate(a_rows):
        ranked = rank_candidates(arow, prepared_a[i], prepared_b, index, profile,
                                 prefilter_top_k, top_k)
        for j, quick, rank, gap, similarities, context, route_mask in ranked:
            features = pair_features(prepared_a[i], prepared_b[j], quick, rank, gap,
                                    similarities, context, route_mask)
            if predict_probability(features, model) >= threshold:
                result.append((arow["record_id"], b_rows[j]["record_id"]))
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(result)
    return len(result), len(a_rows), len(b_rows)


def main(argv):
    if len(argv) != 4:
        print("Usage: ./run.sh register_a.csv register_b.csv matches.csv", file=sys.stderr)
        return 2
    count, na, nb = reconcile(argv[1], argv[2], argv[3])
    print(f"Wrote {count:,} candidate matches from {na:,} A and {nb:,} B records to {argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
