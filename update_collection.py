"""Add the films that joined the Criterion Collection since the last update. Run from the repo root:

    python update_collection.py                 # fetch Wikipedia's list again and update everything
    python update_collection.py --no-refresh    # keep the cached list, e.g. after editing data/manual_additions.csv
    python update_collection.py --upload        # also upload the app's files to the Hugging Face dataset

1. Fetches the "List of films in the Criterion Collection" again and adds data/manual_additions.csv,
   for films Criterion has announced but Wikipedia does not list yet.
2. Runs the download stages. Each one only downloads what is new: articles, TMDB data, links and covers.
3. Rebuilds the chunks and updates the Chroma index in place: only new or changed chunks are embedded.
4. With --upload, sends the index and tables to the private dataset named by HF_DATASET (or --dataset),
   using HF_WRITE_TOKEN. Restart the deployed app afterwards so it downloads them.

It needs TMDB_TOKEN and OPENAI_API_KEY in .env. The evaluation runs in the notebooks are not repeated.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.append("src")                     # the data modules import each other by bare name
import download_data as dd                 # noqa: E402
from src.functions import ROOT, update_index, upload_app_files   # noqa: E402
from src.first_look import load_tables     # noqa: E402
from src.prepare_documents import build_chunks, save_chunks      # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"


def film_keys(path) -> set[tuple]:
    if not os.path.exists(path):
        return set()
    films = pd.read_csv(path)
    return set(zip(films["title"], films["year"].astype("Int64").astype(str)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-refresh", action="store_true", help="keep the cached Wikipedia list")
    parser.add_argument("--upload", action="store_true", help="upload the app's files to the Hugging Face dataset")
    parser.add_argument("--dataset", default=os.environ.get("HF_DATASET"), help="Hugging Face dataset, user/name")
    args = parser.parse_args()
    if args.upload and not (args.dataset and os.environ.get("HF_WRITE_TOKEN")):
        raise SystemExit("--upload needs HF_WRITE_TOKEN in .env and the dataset (HF_DATASET or --dataset).")

    before = film_keys(dd.FILMS_CSV)
    dd.stage_list(refresh=not args.no_refresh)
    dd.stage_articles()
    dd.stage_tmdb()
    dd.stage_criterion()
    after = film_keys(dd.FILMS_CSV)

    print("== chunks and index ==")
    films, manifest = load_tables()
    chunks, excluded = build_chunks(films, manifest)
    save_chunks(chunks, CHUNKS)
    excluded.to_csv(CHUNKS.with_name("chunks_excluded.csv"), index=False)
    counts = update_index(chunks)
    print(f"{len(chunks):,} chunks: {counts['embedded']} embedded, {counts['relabelled']} with new metadata, "
          f"{counts['deleted']} deleted; {counts['total']:,} in the index")

    added, removed = sorted(after - before), sorted(before - after)
    print(f"\n{len(after):,} films. Added ({len(added)}): " + ("; ".join(f"{t} ({y})" for t, y in added) or "none"))
    if removed:
        print(f"No longer on the list ({len(removed)}): " + "; ".join(f"{t} ({y})" for t, y in removed))

    if args.upload:
        upload_app_files(args.dataset, os.environ["HF_WRITE_TOKEN"])
        print(f"uploaded to {args.dataset}. Restart the deployed app so it downloads the new files.")


if __name__ == "__main__":
    main()
