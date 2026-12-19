"""Find Normandy sources with Exa and export selected cached documents."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/candidates"
DOCS = ROOT / "data/documents"
QUERIES = {
    "command": "Normandy June 1944 Allied chain of command army corps divisions commanding generals order of battle",
    "caen": "Battle of Caen July 1944 Canadian British divisions commanders Operation Charnwood military history",
    "cobra": "Operation Cobra Normandy July 1944 US First Army corps division commanders breakout Saint Lo military history",
    "german": "German command Normandy 1944 Army Group B Seventh Army commanders divisions Caen June July",
    "falaise": "Falaise pocket August 1944 Polish Canadian divisions commanders battle Normandy museum",
    "dday": "D-Day Normandy 6 June 1944 Utah Omaha beach landings combat military units objectives and battle advance museum history",
    "cherbourg": "Battle of Cherbourg June 1944 VII Corps Collins infantry divisions assault on Cherbourg military history short article",
    "goodwood": "Operation Goodwood July 1944 British VIII Corps armoured divisions German defenders battle course military museum history",
    "mortain": "Battle of Mortain Operation Luttich August 1944 German counterattack US 30th Infantry Division Hill 314 battle history museum",
}


def api_key():
    key = os.getenv("EXA_API_KEY", "").strip()
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "EXA_API_KEY":
                key = value.strip().strip("\"'")
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Check EXA_API_KEY")
    return key


def search(query):
    body = {"query": query, "type": "auto", "numResults": 8,
            "contents": {"text": True}}
    req = Request("https://api.exa.ai/search", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "x-api-key": api_key()})
    with urlopen(req, timeout=40) as response:
        return json.load(response)["results"]


def documents(results, date):
    docs = {}
    for item in results:
        url, title, text = (item.get(k) for k in ("url", "title", "text"))
        if not all(isinstance(v, str) and v.strip() for v in (url, title, text)):
            continue
        doc_id = "doc_" + hashlib.sha256(url.encode()).hexdigest()[:12]
        docs.setdefault(doc_id, dict(document_id=doc_id, title=title, source_url=url,
                                     retrieved_at=date, text=text))
    return docs


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def collect(name):
    path = CACHE / f"{name}.json"
    query = QUERIES[name]
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["query"] != query:
            raise ValueError("Query changed, use a new cache name")
        docs = cached["documents"]
        logging.info("Using cached search")
    else:
        logging.info("Requesting up to 8 Exa results")
        results = search(query)
        docs = documents(results, datetime.now(timezone.utc).date().isoformat())
        if not docs:
            raise ValueError("No usable documents")
        save(path, {"query": query, "documents": docs})
    for key, doc in docs.items():
        logging.info("%s %d words %s", key, len(doc["text"].split()), doc["source_url"])


def select(ids):
    docs = {}
    for path in sorted(CACHE.glob("*.json")):
        docs.update(json.loads(path.read_text())["documents"])
    if not 8 <= len(set(ids)) == len(ids) <= 12 or not set(ids) <= docs.keys():
        raise ValueError("Choose 8-12 distinct cached IDs")
    if list(DOCS.glob("*.json")):
        raise ValueError("Collection already exists")
    for key in ids:
        save(DOCS / f"{key}.json", docs[key])
    logging.info("Saved %d selected documents", len(ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--search", choices=QUERIES)
    mode.add_argument("--select", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start = time.monotonic()
    try:
        logging.info("Starting %s", args.search or "selection")
        if args.search:
            collect(args.search)
        else:
            select(args.select)
    except HTTPError as exc:
        logging.error("Exa HTTP %s", exc.code)
        raise SystemExit(1)
    except (OSError, ValueError, KeyError) as exc:
        logging.error("Collection failed: %s", type(exc).__name__)
        raise SystemExit(1)
    finally:
        logging.info("Elapsed %.2fs", time.monotonic() - start)
