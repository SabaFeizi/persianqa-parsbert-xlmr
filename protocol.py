"""PersianQA dataset, scoring and reproducible split."""
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

REV = "ba4806eb7894b1e78e214e16e7e717840c129450"
BASE = f"https://raw.githubusercontent.com/sajjjadayobi/PersianQA/{REV}/dataset"


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load(path):
    rows = []
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        for passage in article["paragraphs"]:
            context = passage["context"]
            for question in passage["qas"]:
                answers = [] if question["is_impossible"] else question["answers"]
                if not question["is_impossible"] and not answers:
                    raise ValueError(f"Missing answers for {question['id']}")
                rows.append(dict(id=str(question["id"]), title=article["title"],
                                 question=question["question"], context=context, answers=answers))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def clean_pool(pool, test):
    test_titles = {normalize(row["title"]) for row in test}
    test_contexts = {normalize(row["context"]) for row in test}
    cleaned, seen = [], set()
    removed = {"blank_after_normalization": [], "official_test_overlap": [],
               "identical_qa_duplicate": []}
    for row in pool:
        question = normalize(row["question"])
        context = normalize(row["context"])
        key = (row["context"], row["question"], tuple(
            (answer["text"], answer["answer_start"]) for answer in row["answers"]))
        if not question or not context:
            removed["blank_after_normalization"].append(row["id"])
        elif normalize(row["title"]) in test_titles or context in test_contexts:
            removed["official_test_overlap"].append(row["id"])
        elif key in seen:
            removed["identical_qa_duplicate"].append(row["id"])
        else:
            seen.add(key)
            cleaned.append(row)
    return cleaned, removed


def splits(directory, seed=42):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"pqa_{name}.json" for name in ("train", "test")]
    for path in paths:
        if not path.exists():
            temp = path.with_suffix(".part")
            urlretrieve(f"{BASE}/{path.name}", temp)
            temp.replace(path)
    pool, test = map(load, paths)
    raw_count = len(pool)
    pool, removed = clean_pool(pool, test)
    titles = sorted({normalize(r["title"]) for r in pool})
    random.Random(seed).shuffle(titles)
    held_out = set(titles[:max(1, round(len(titles) * 0.1))])
    validation = [r for r in pool if normalize(r["title"]) in held_out]
    train = [r for r in pool if normalize(r["title"]) not in held_out]
    if {normalize(r["context"]) for r in train} & {normalize(r["context"]) for r in validation}:
        raise ValueError("Normalized context overlap between training and validation")
    return (train, validation, test), {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }, {"raw_training_pool": raw_count, "cleaned_training_pool": len(pool),
        "removed_ids": removed}


def audit(parts):
    names = ("train", "validation", "test")
    result = {}
    for name, rows in zip(names, parts):
        answers = [(r["context"], a) for r in rows for a in r["answers"]]
        result[name] = dict(questions=len(rows), titles=len({r["title"] for r in rows}),
                            unanswerable=sum(not r["answers"] for r in rows),
                            mismatched_offsets=sum(c[a["answer_start"]:a["answer_start"] + len(a["text"])]
                                                   != a["text"] for c, a in answers),
                            whitespace_padded_answers=sum(a["text"] != a["text"].strip()
                                                          for _, a in answers))
    for i, first in enumerate(parts):
        for j in range(i + 1, len(parts)):
            result[f"{names[i]}_{names[j]}_overlap"] = {
                k: len({r[k] for r in first} & {r[k] for r in parts[j]})
                for k in ("title", "context")
            }
            result[f"{names[i]}_{names[j]}_normalized_overlap"] = {
                k: len({normalize(r[k]) for r in first} & {normalize(r[k]) for r in parts[j]})
                for k in ("title", "context")
            }
    return result


TRANSLATION = str.maketrans("يك۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩\u200c", "یک01234567890123456789 ")


def normalize(value):
    value = unicodedata.normalize("NFC", value).translate(TRANSLATION).casefold()
    return " ".join("".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in value if unicodedata.category(char) not in {"Mn", "Cf"}
    ).split())


def scores(prediction, answers):
    pred = normalize(prediction).split()
    em, f1 = 0, 0
    for answer in answers or [""]:
        gold = normalize(answer).split()
        match = int(pred == gold)
        overlap = sum((Counter(pred) & Counter(gold)).values())
        em = max(em, match)
        f1 = max(f1, 2 * overlap / (len(pred) + len(gold)) if pred and gold else match)
    return em, f1


def calibrate(rows, candidates):
    # Score each breakpoint in O(n log n); ties retain greater abstention.
    ranked = sorted(zip(rows, candidates), key=lambda pair: pair[1][1])
    threshold = ranked[0][1][1] - 1
    total = sum(scores("", [a["text"] for a in r["answers"]])[1] for r in rows)
    best = total
    index = 0
    while index < len(ranked):
        boundary = ranked[index][1][1]
        while index < len(ranked) and ranked[index][1][1] == boundary:
            row, (answer, _) = ranked[index]
            gold = [a["text"] for a in row["answers"]]
            total += scores(answer, gold)[1] - scores("", gold)[1]
            index += 1
        if total > best + 1e-10:
            best, threshold = total, boundary
    return threshold


def evaluate(rows, candidates, threshold):
    records = []
    for row, (candidate, margin) in zip(rows, candidates, strict=True):
        gold = [a["text"] for a in row["answers"]]
        prediction = candidate if margin <= threshold else ""
        em, f1 = scores(prediction, gold)
        records.append(dict(id=row["id"], title=row["title"], question=row["question"],
                            answers=gold, prediction=prediction, candidate=candidate,
                            null_margin=margin, exact_match=em, f1=f1))
    groups = {"overall": records, "answerable": [r for r in records if r["answers"]],
              "unanswerable": [r for r in records if not r["answers"]]}
    metrics = {group: dict(n=len(items), **{
        k: 100 * sum(r[k] for r in items) / len(items) if items else None
        for k in ("exact_match", "f1")
    }) for group, items in groups.items()}
    return metrics, records
