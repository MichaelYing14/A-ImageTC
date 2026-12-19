"""Karpathy test captions. Compute CIDEr with the COCO PTB tokenizer."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess

from .common import Sample

PROMPT = """Write one MS-COCO style caption in 12–16 words.
Describe the main objects and the main action.
Use a simple sentence structure common in MS-COCO captions.
If a place is mentioned, express it as a short prepositional phrase (e.g., on a street, at a table).
Avoid extra clauses and long descriptions.
Return one sentence only.
"""


def samples(root):
    folder = root / "COCO"
    ann = json.loads((folder / "annotations/captions_val2014.json").read_text(encoding="utf-8"))
    id_file = folder / "karpathy_test_ids.txt"
    if id_file.exists():
        ids = [int(i) for i in id_file.read_text().split()]
    else:
        split = json.loads((folder / "dataset_coco.json").read_text(encoding="utf-8"))
        ids = [im["cocoid"] for im in split["images"] if im["split"] == "test"]
    names = {im["id"]: im["file_name"] for im in ann["images"]}
    references = defaultdict(list)
    for ref in ann["annotations"]:
        references[ref["image_id"]].append(ref["caption"])
    for image_id in ids:
        if not references[image_id]:
            raise ValueError(f"No captions for image {image_id}")
        yield Sample(
            str(image_id), folder / "val2014" / names[image_id], PROMPT, tuple(references[image_id])
        )


def tokenize(captions):
    # Use stdin so that a read-only pycocoevalcap installation also works.
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb

    jar = Path(ptb.__file__).with_name(ptb.STANFORD_CORENLP_3_4_1_JAR)
    command = [
        "java",
        "-cp",
        str(jar),
        "edu.stanford.nlp.process.PTBTokenizer",
        "-preserveLines",
        "-lowerCase",
    ]
    data = "".join(s.replace("\n", " ").replace("\r", " ") + "\n" for s in captions)
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE, encoding="utf-8", check=True)
    return [
        " ".join(w for w in line.split() if w not in ptb.PUNCTUATIONS)
        for line in result.stdout.splitlines()
    ]


def score(items, predictions):
    from pycocoevalcap.cider.cider import Cider

    texts = [caption for item in items for caption in item.target]
    tokens = tokenize(texts + predictions)
    if len(tokens) != len(texts) + len(items):
        raise ValueError("PTB tokenizer returned a different number of captions")
    refs, hyps = {}, {}
    offset = 0
    for i, item in enumerate(items):
        refs[item.key] = tokens[offset : offset + len(item.target)]
        hyps[item.key] = [tokens[len(texts) + i]]
        offset += len(item.target)
    return {"CIDEr": float(Cider().compute_score(refs, hyps)[0])}
