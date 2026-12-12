"""Download the data behind the Criterion film guide. Run from the repo root:  python download_data.py

  list      Wikipedia's "List of films in the Criterion Collection" -> one row per distinct film
              data/processed/criterion_films.csv
  articles  every Wikipedia article linked from that list, plus the page about the Collection itself
              data/raw/wikipedia/articles/*.html + *.json, articles_manifest.csv
  tmdb      genres, runtime, countries, languages, overview, keywords, directors, cast, poster URL
              data/processed/criterion_films_enriched.csv   <- the table the pipeline reads
  links     each film's page on criterion.com and Metacritic (their IDs, from Wikidata), IMDb and Letterboxd
              (from its TMDB record) and, when TMDB has one, the Criterion cover among the film's TMDB posters,
              picked by a vision model. Adds criterion_id, criterion_url, criterion_poster_url, imdb_url,
              letterboxd_url and metacritic_url to the same table

To add the films that joined the Collection since the last run, use update_collection.py: it fetches the
list again, runs every stage (each one only downloads what is new) and updates the search index.
Films that Criterion has announced but Wikipedia does not list yet go in data/manual_additions.csv.

Everything is cached under data/raw/, so you can stop at any time and rerun to continue.

Setup
  pip install requests beautifulsoup4 pandas python-dotenv
  put TMDB_TOKEN=<your TMDB read access token> in .env, and OPENAI_API_KEY for the criterion stage
  (one vision request per film, about $1.20 for the whole catalog, cached)

Films are matched to TMDB by their Wikidata item (TMDb ID, then IMDb ID), then by title search with
the director confirmed. To fix a wrong match, add "Title|year" to MANUAL_TMDB_IDS and rerun.

Licences and attribution
  Wikipedia text: CC BY-SA. Credit Wikipedia and keep each article's title + revision id.
  TMDB: non-commercial use; "This product uses the TMDB API but is not endorsed or certified by TMDB."
  Poster images are not downloaded, only their URLs on TMDB's image server. A Criterion cover is used only
  when it is one of the film's posters on TMDB; nothing is taken from criterion.com, which is only linked to.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------ configuration

CONTACT = "https://github.com/gabriel-gomes-da-silva/criterion-guide/"
USER_AGENT = f"CriterionCineclubGuide/0.1 (personal project; {CONTACT})"

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
TMDB_API = "https://api.themoviedb.org/3"
POSTER_BASE = "https://image.tmdb.org/t/p/w780"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
CRITERION_FILM_URL = "https://www.criterion.com/films/{}"   # Wikidata's link format for P9584
IMDB_URL = "https://www.imdb.com/title/{}/"
LETTERBOXD_URL = "https://letterboxd.com/tmdb/{}/"           # Letterboxd redirects a TMDB id to the film's page
METACRITIC_URL = "https://www.metacritic.com/{}"            # Wikidata's link format for P1712, e.g. movie/seven-samurai
MANUAL_ADDITIONS = Path("data/manual_additions.csv")        # films not on the Wikipedia list yet, one row each
LIST_PAGE = "List_of_films_in_the_Criterion_Collection"
COLLECTION_PAGE = "The Criterion Collection"
PAUSE = 0.05     # seconds between requests

RAW_WIKI = Path("data/raw/wikipedia")
LIST_CACHE = RAW_WIKI / "criterion_list.json"
ARTICLES = RAW_WIKI / "articles"
MANIFEST = RAW_WIKI / "articles_manifest.csv"
RAW_TMDB = Path("data/raw/tmdb")
OUT = Path("data/processed")
FILMS_CSV = OUT / "criterion_films.csv"

COUNTRY_FIXES = {"Austrailia": "Australia", "United Kindom": "United Kingdom",
                 "United States": "United States of America"}      # the list's names, written as TMDB writes them
ORIGIN_COUNTRY_NAMES = {"US": "United States of America", "FR": "France"}   # TMDB country codes used when it has no production country
DIRECTOR_FIXES = {"Stan Brakage": "Stan Brakhage"}
SET_DIRECTORS = {           # box sets whose tables have no director column, all by one director
    "AK 100: 25 Films by Akira Kurosawa": "Akira Kurosawa",
    "The First Films of Akira Kurosawa": "Akira Kurosawa",
    "Postwar Kurosawa": "Akira Kurosawa",
}
WIKI_LINK_FIXES = {"Les Vacances de Monsieur Hulot": "Monsieur Hulot's Holiday"}    # a redirect that hid a duplicate film
# "Title|year" (as in the catalogue) -> English Wikipedia article, for films the list links no article for (found
# through Wikidata by their TMDB or IMDb ID, or by title with the director confirmed), and for Contempt, whose link
# is the emotion's article. Not Saute ma ville or Tribute to Teachers: Wikidata links them to redirects to their
# directors' articles.
WIKI_ARTICLES = {
    "Cat's Cradle|1959": "Cat's Cradle (film)", "Colors|1976": "Rang-ha", "Experience|1973": "The Experience (film)",
    "Extreme Private Eros: Love Song 1974|1974": "Extreme Private Eros: Love Song 1974", "The Joke|1969": "The Joke (film)",
    "Party and Guests|1966": "A Report on the Party and the Guests", "Poto and Cabengo|1980": "Poto and Cabengo",
    "Shake! Otis at Monterey|1986": "Shake! Otis at Monterey", "Jimi Plays Monterey|1986": "Jimi Plays Monterey",
    "23rd Psalm Branch|1967": "Songs (Stan Brakhage cycle)",          # the cycle it belongs to
    "Contempt|1963": "Contempt (film)",
}
FINAL_STATUSES = {"ok", "disambiguation", "missing"}   # articles not downloaded again on a rerun
EXCLUDED_BOX_SETS = ("Beastie Boys Video Anthology", "100 Years of Olympic Films: 1912-2012")
SPLIT_LIST_ENTRIES = {       # one row on the page -> several films
    "che": [("Che: Part One", 2008), ("Che: Part Two", 2008)],
    "0 4": [(f"Pan {n}", 1969) for n in range(5)],
    "697 700": [(f"Pan {n}", 1974) for n in range(697, 701)],
    "jimi plays monterey shake otis at monterey": [
        ("Jimi Plays Monterey", None),
        ("Shake! Otis at Monterey", None),
    ],
    "persian series 1 3": [
        ("Persian Series #1", 1999),
        ("Persian Series #2", 1999),
        ("Persian Series #3", 1999),
    ],
    "human condition": [
        ("The Human Condition I: No Greater Love", 1959),
        ("The Human Condition II: Road to Eternity", 1959),
        ("The Human Condition III: A Soldier's Prayer", 1961),
    ],
}
SPLIT_FILM_TITLES = {title for parts in SPLIT_LIST_ENTRIES.values() for title, _ in parts}
TITLE_RENAMES = {
    "sea urchiins": "Sea Urchins",
    "untitled for marilyn": "For Marilyn",
    "arabic": "Arabic Numeral Series",
    "critical mass": "Hapax Legomena III: Critical Mass",
    "l15 8 last": "Le 15/8",
    "report on the party and guests": "Party and Guests",
    "living magoroku the living magoroku": "The Living Magoroku",
    "i ll got to santiago": "I'm Going to Santiago",
    "visions in medication 4 d h lawrence": "Visions in Meditation #4 (D.H. Lawrence)",
    "gap toothed woman": "Gap-Toothed Women",
}
MANUAL_TMDB_IDS = {          # "Title|year", spelled exactly as in the catalogue
    # Split listings
    "The Human Condition I: No Greater Love|1959": 31217,
    "The Human Condition II: Road to Eternity|1959": 34528,
    "The Human Condition III: A Soldier's Prayer|1961": 34530,
    "Persian Series #1|1999": 385623,
    # Hollis Frampton
    "Hapax Legomena II: Poetic Justice|1972": 145497,
    "Hapax Legomena III: Critical Mass|1971": 151002,
    "Gloria!|1979": 147168,
    # Stan Brakhage
    "By Brakhage: An Anthology, Volume One|2003": 469501,
    "By Brakhage: An Anthology, Volume Two|2010": 469502,
    "The Dead|1960": 145033,
    "Desert|1976": 164590,
    "Visions in Meditation #4 (D.H. Lawrence)|1990": 164601,
    "“...” Reel Five|1998": 163360,
    # Jean Painlevé
    "Bluebeard|1938": 148243,
    "The Vampire|1945": 144694,
    # Films that picked up the record of a related film
    "Sea Urchins|1954": 117593,
    "Ivan the Terrible, Part II|1958": 43118,
    "Fårö Document 1979|1979": 119421,
    # Others
    "Martha Graham: Dance on Film|1959": 1404798,
    "Colors|1976": 201650,
    "Treasure Island|1969": 470474,
    "Gap-Toothed Women|1987": 154032,
    "Adventures on the New Frontier|1961": 379895,
    # Wrong matches, corrected by hand
    "The Ballad of Narayama|1958": 116690,
    "Jubal|1956": 43260,
    # Right matches that failed the automatic check: the list's year or director differs from TMDB's
    # (re-release years, typos, a producer credited as director, a box set with no director column)
    "F for Fake|1975": 43003,
    "Diva|1961": 4485,
    "Supercop|1992": 11134,
    "Mala Noche|1985": 383,
    "The Gold Rush|1942": 962,
    "A Day in the Country|1936": 43878,
    "Blind Chance|1981": 127,
    "Female Trouble|1974": 14267,
    "The Flight of the Phoenix|1965": 10243,
    "Rouge|1987": 68883,
    "Take Out|2004": 37736,
    "Eastern Condors|1987": 68942,
    "Prince of Broadway|2008": 87081,
    "Compensation|1999": 365501,
    "Fresh Kill|1994": 375914,
    "Days and Nights in the Forest|1995": 35867,
    "The Blood of a Poet|1930": 36877,
    "Dog Star Man|1961": 420240,
    "The Making of Fanny and Alexander|1982": 114034,
    "Hyas and Stenorhynchus|1927": 117588,
    "The Sea Horse|1933": 117592,
    "\"Marty\"|1953": 409952,
    "Pan 0|1969": 163225,
    "Pan 1|1969": 154614,
    "Pan 2|1969": 154616,
    "Pan 3|1969": 154518,
    "Pan 4|1969": 163227,
    "Zatoichi Meets the One-Armed Swordsman|1971": 24444,
    "Marius|1931": 42818,
    "César|1936": 43873,
    "Soleil Ô|1970": 195841,
    "Anthem|1991": 281178,
    "My Lucky Stars|1985": 10044,
    "Hotel Monterey|1972": 108831,
    "A Tale of Winter|1990": 10241,
    "A Tale of Spring|1992": 28213,
    "Emitaï|1971": 128395,
    "The Woman with the Knife|1969": 611775,
    "The Stranger and the Fog|1974": 266230,
    "The Love Goddess|1962": 67363,
    "Daguerréotypes|1975": 49650,
    "Black Panthers|1970": 144597,
    "Sanshiro Sugata|1943": 35022,
    "The Most Beautiful|1944": 17988,
    "Sanshiro Sugata, Part Two|1945": 45965,
    "The Men Who Tread on the Tiger's Tail|1945": 36916,
    "No Regrets for Our Youth|1946": 43487,
    "One Wonderful Sunday|1947": 45967,
    "Scandal|1950": 32690,
    "The Idiot|1951": 24774,
    "I Live in Fear|1955": 21490,
    "Madadayo|1993": 13889,
    "The Private Life of Catherine the Great|1934": 43687,
    "Goke, Body Snatcher from Hell|1968": 42628,
    "The American Soldier|1970": 48267,
}
MANUAL_TMDB_TV_IDS = {
    "Dekalog|1988": 42699,
    "Cartesius|1974": 239616,
    # All five Small Axe films are episodes of one TMDB series.
    "Mangrove|2020": 90705,
    "Lovers Rock|2020": 90705,
    "Red, White and Blue|2020": 90705,
    "Alex Wheatle|2020": 90705,
    "Education|2020": 90705,
}


def manual_additions() -> pd.DataFrame:
    """The rows of data/manual_additions.csv (title, year, director, country, film_spine, wiki_title, tmdb_id),
    or an empty table. A TMDB id given there is used as a manual match."""
    if not MANUAL_ADDITIONS.exists():
        return pd.DataFrame(columns=["title", "year", "director", "country", "film_spine", "wiki_title", "tmdb_id"])
    rows = pd.read_csv(MANUAL_ADDITIONS, comment="#", dtype={"title": str, "director": str, "country": str, "wiki_title": str})
    return rows[rows["title"].notna() & rows["title"].str.strip().ne("")]


for _, _row in manual_additions().iterrows():
    if pd.notna(_row.get("tmdb_id")):
        MANUAL_TMDB_IDS.setdefault(f"{_row['title']}|{int(_row['year']) if pd.notna(_row['year']) else ''}", int(_row["tmdb_id"]))


# ------------------------------------------------------------------ shared helpers

def norm(s) -> str:
    """Lowercase, strip accents and punctuation, drop a leading article."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def get_json(session: requests.Session, url: str, params: dict | None = None, retries: int = 5):
    """GET -> JSON, with back-off on network errors, 429, 5xx and Wikimedia maxlag.
    Returns None on 404; raises RuntimeError after `retries` failed attempts."""
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 2 ** attempt * 5)))
            continue
        r.raise_for_status()
        data = r.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict) and err.get("code") == "maxlag":
            time.sleep(float(r.headers.get("Retry-After", 5)))
            continue
        return data
    raise RuntimeError(f"gave up on {url}")


def load_cache(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def wiki_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def surnames(names) -> set[str]:
    """Last words of a comma- or 'and'-separated list of people."""
    return {norm(p).split()[-1] for p in re.split(r",| and ", str(names or "")) if norm(p)}


# ==================================================================== STAGE 1: list

def fetch_list_html(session: requests.Session, refresh: bool = False) -> tuple[str, int]:
    """(html, revision id) of the list page. One API request, cached to disk; `refresh` fetches it again."""
    if LIST_CACHE.exists() and not refresh:
        d = load_cache(LIST_CACHE)
        return d["html"], d["revid"]
    data = get_json(session, WIKI_API, {
        "action": "parse", "page": LIST_PAGE, "prop": "text|revid", "redirects": 1,
        "format": "json", "formatversion": 2, "maxlag": 5})
    if not data or "parse" not in data:
        raise SystemExit(f"Could not fetch the list page: {data}")
    p = data["parse"]
    LIST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    save_cache(LIST_CACHE, {"revid": p["revid"], "html": p["text"]})
    return p["text"], p["revid"]


def expand_table(table) -> list[list]:
    """Rows of cells with rowspan/colspan expanded (same cell object repeated)."""
    rows, spans = [], {}          # spans: column -> [cell, rows still to cover]
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"], recursive=False)
        out, col, ci = [], 0, 0
        while ci < len(cells) or (spans and col <= max(spans)):
            if col in spans:
                cell, left = spans[col]
                out.append(cell)
                if left <= 1:
                    del spans[col]
                else:
                    spans[col][1] = left - 1
                col += 1
            elif ci < len(cells):
                c = cells[ci]
                ci += 1
                rs = int(re.sub(r"\D", "", c.get("rowspan", "1")) or 1)
                cs = int(re.sub(r"\D", "", c.get("colspan", "1")) or 1)
                for _ in range(cs):
                    out.append(c)
                    if rs > 1:
                        spans[col] = [c, rs - 1]
                    col += 1
            else:                  # gap before a later spanned column
                out.append(None)
                col += 1
        rows.append(out)
    return rows


def clean_text(cell) -> str:
    if cell is None:
        return ""
    for junk in cell.select("sup.reference, span.mw-editsection, style"):
        junk.extract()
    text = cell.get_text(" ", strip=True)
    text = re.sub(r"\s+,", ",", text)
    return re.sub(r"\s+", " ", text).strip()


# Wikipedia namespaces whose links are not film articles (File:, Category:, Help:...).
# A plain ":" must NOT be treated as a namespace: "Twin Peaks: Fire Walk with Me" is an article.
NAMESPACES = re.compile(
    r"^(file|image|media|category|help|wikipedia|wp|project|template|portal|special|talk|"
    r"user|draft|module|mediawiki|timedtext|book|topic)(_talk)?:", re.I)


def first_film_link(cell) -> str | None:
    """Wikipedia title of the first article link in a cell (None if there is no article)."""
    if cell is None:
        return None
    for a in cell.find_all("a", href=True):
        href = a["href"]
        if "redlink=1" in href or "new" in (a.get("class") or []):
            return None                        # red link: no article yet
        if not href.startswith("/wiki/"):
            continue                           # external or /w/index.php links
        title = unquote(href[len("/wiki/"):].split("#")[0]).replace("_", " ")
        if NAMESPACES.match(title.replace(" ", "_")):
            continue                           # File:, Category:, Help:... not a film
        return a.get("title") or title
    return None


def canon_header(h: str) -> str:
    h = re.sub(r"\[.*?\]", "", h.lower())
    h = re.sub(r"\s+", " ", h).strip()
    if h == "spine":
        return "spine"
    if "spine number" in h:
        return "film_spine"
    if "name of box set" in h or "eclipse" in h:
        return "set_name"
    if h == "series":
        return "set_number"
    if "film" in h and "year" in h:
        return "year"
    if "film" in h:                       # "Film", "Included films"
        return "title"
    if "year" in h:
        return "year"
    if "director" in h:
        return "director"
    if "country" in h:
        return "country"
    return h


def to_int(raw: str):
    m = re.search(r"\d+", raw or "")
    return int(m.group()) if m else None


def parse_tables(html: str) -> pd.DataFrame:
    """One row per film row of each table on the list page."""
    soup = BeautifulSoup(html, "html.parser")
    records, t_index = [], 0
    for el in soup.find_all("table"):
        if "wikitable" not in (el.get("class") or []):
            continue
        t_index += 1
        grid = expand_table(el)
        if not grid:
            continue
        headers = [canon_header(clean_text(c)) for c in grid[0]]
        if "title" not in headers:
            continue                       # not a film table
        if "set_name" in headers and "spine" in headers:
            kind = "box_set"               # box set with its own spine number
        elif "set_name" in headers and "film_spine" in headers:
            kind = "director_set"
        elif "set_name" in headers or "set_number" in headers:
            kind = "eclipse"
        else:
            kind = "main"
        for row in grid[1:]:
            if all(c is not None and c.name == "th" for c in row if c is not None) and row:
                continue                   # repeated header row
            cells = dict(zip(headers, row))
            title_cell = cells.get("title")
            raw_title = clean_text(title_cell)
            if not raw_title:
                continue
            m_year = re.search(r"\d{4}", clean_text(cells.get("year")))
            country = clean_text(cells.get("country"))
            director = clean_text(cells.get("director"))
            records.append({
                "table_index": t_index,
                "kind": kind,
                "film_spine": to_int(clean_text(cells.get("spine" if kind == "main" else "film_spine"))),
                "set_spine": None if kind == "main" else to_int(clean_text(cells.get("spine"))),
                "set_name": clean_text(cells.get("set_name")),
                "title": re.sub(r"\s*[†‡*]+", "", raw_title).strip(),
                "year": int(m_year.group()) if m_year else None,
                "director": DIRECTOR_FIXES.get(director, director),
                "country": COUNTRY_FIXES.get(country, country),
                "laserdisc_only": "*" in raw_title,
                "wiki_title": WIKI_LINK_FIXES.get(first_film_link(title_cell), first_film_link(title_cell)),
            })
    return pd.DataFrame(records)


def corrected_title(row: pd.Series) -> str:
    key = norm(row["title"])
    title = TITLE_RENAMES.get(key, row["title"])
    if key == "poetic justice" and row["year"] == 1972:
        title = "Hapax Legomena II: Poetic Justice"
    return re.sub(r"\.\s+\.\s+\.", "...", str(title))


def split_combined_entries(app: pd.DataFrame) -> pd.DataFrame:
    """Expand combined listings into their individual films, then correct the titles."""
    combined = app["title"].map(lambda title: norm(title) in SPLIT_LIST_ENTRIES)
    additions = []
    for _, row in app[combined].iterrows():
        for title, year in SPLIT_LIST_ENTRIES[norm(row["title"])]:
            part = row.copy()
            part["title"] = title
            if year is not None:
                part["year"] = year
            additions.append(part)
    app = pd.concat([app[~combined], pd.DataFrame(additions)], ignore_index=True)
    app["title"] = app.apply(corrected_title, axis=1)
    return app


def build_films(app: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct film. Main-table rows win for spine, country and title."""
    app = app.copy()

    def make_key(r) -> str:
        wt = r["wiki_title"]
        if r["title"] in SPLIT_FILM_TITLES:
            return f"{norm(r['title'])}|{r['year']}"
        return wt if isinstance(wt, str) and wt else f"{norm(r['title'])}|{r['year']}"

    app["key"] = app.apply(make_key, axis=1)
    order = {"main": 0, "box_set": 1, "director_set": 2, "eclipse": 3}
    app["_rank"] = app["kind"].map(order)
    app = app.sort_values(["_rank", "table_index"], kind="stable").reset_index(drop=True)

    rows = []
    for _, g in app.groupby("key", sort=False):
        best = g.iloc[0]
        # A film with no spine of its own takes the spine of its box set.
        spines = pd.concat([g["film_spine"].dropna(), g["set_spine"].dropna()]).astype(int)
        rows.append({
            "title": best["title"], "year": best["year"],
            "director": next((d for d in g["director"] if isinstance(d, str) and d), None)
                        or next((SET_DIRECTORS[n] for n in g["set_name"] if n in SET_DIRECTORS), None),
            "country": next((c for c in g["country"] if isinstance(c, str) and c), ""),
            "film_spine": int(spines.iloc[0]) if len(spines) else None,
            "in_main_table": bool((g["kind"] == "main").any()),
            "laserdisc_only": bool(g["laserdisc_only"].all()),
            "wiki_title": best["wiki_title"],
            "sets": " | ".join(sorted({s for s in g["set_name"] if isinstance(s, str) and s})),
        })
    films = pd.DataFrame(rows)
    films["film_spine"] = films["film_spine"].astype("Int64")
    films["year"] = films["year"].astype("Int64")
    return films.sort_values(["in_main_table", "film_spine"], ascending=[False, True],
                             kind="stable").reset_index(drop=True)


def add_manual_films(films: pd.DataFrame) -> pd.DataFrame:
    """The list's films plus each row of data/manual_additions.csv that the list does not have yet
    (same title and year), so a film drops out of that file's effect once Wikipedia lists it."""
    extra = manual_additions()
    if extra.empty:
        return films
    listed = set(zip(films["title"].map(norm), films["year"].astype("Int64")))
    extra = extra.assign(year=extra["year"].astype("Int64"), film_spine=extra["film_spine"].astype("Int64"))
    new = extra[[(norm(t), y) not in listed for t, y in zip(extra["title"], extra["year"])]]
    if new.empty:
        return films
    new = new.assign(in_main_table=True, laserdisc_only=False, sets="", country=new["country"].fillna(""),
                     wiki_title=new["wiki_title"].where(new["wiki_title"].notna(), None))
    print(f"{len(new)} films added from {MANUAL_ADDITIONS}: {', '.join(new['title'])}")
    return pd.concat([films, new[films.columns.intersection(new.columns)]], ignore_index=True)


def stage_list(refresh: bool = False) -> None:
    print("== stage 1/4: Criterion film list ==")
    html, revid = fetch_list_html(wiki_session(), refresh)
    app = parse_tables(html)
    # Drop these box sets before deduplication: a film also listed elsewhere keeps that appearance.
    excluded = app["set_name"].map(lambda value: any(norm(name) in norm(value) for name in EXCLUDED_BOX_SETS))
    app = split_combined_entries(app[~excluded].reset_index(drop=True))
    for col in ("film_spine", "set_spine", "year"):
        app[col] = app[col].astype("Int64")
    films = add_manual_films(build_films(app))
    films["wiki_title"] = [WIKI_ARTICLES.get(film_key(f), f["wiki_title"]) for _, f in films.iterrows()]
    films["revid"] = revid
    OUT.mkdir(parents=True, exist_ok=True)
    films.to_csv(FILMS_CSV, index=False)
    print(f"{len(films)} distinct films (list revision {revid})")


# ==================================================================== STAGE 2: articles

def safe_name(title: str) -> str:
    """Filesystem-safe, collision-proof file stem for any article title."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")[:80]
    return f"{slug}_{hashlib.sha1(title.encode('utf-8')).hexdigest()[:8]}"


def page_props(parse: dict) -> dict:
    raw = parse.get("properties", [])
    if isinstance(raw, dict):
        return dict(raw)
    return {d["name"]: d.get("value", d.get("*", "")) for d in raw}


def sanity_checks(html: str, year, director) -> dict:
    """Cheap heuristics to catch links that landed on the wrong article."""
    head = html[:60000].lower()
    out = {"year_in_page": None, "director_in_page": None}
    if pd.notna(year):
        out["year_in_page"] = str(int(year)) in head
    if isinstance(director, str) and director.strip():
        first = director.split(",")[0].strip()
        if first:
            out["director_in_page"] = first.split()[-1].lower() in head
    return out


def fetch_article(session, title: str, year, director) -> dict:
    """Fetch one article; return its metadata (and write the HTML if it exists)."""
    meta = {"requested_title": title}
    try:
        data = get_json(session, WIKI_API, {
            "action": "parse", "page": title, "prop": "text|revid|properties",
            "redirects": 1, "format": "json", "formatversion": 2, "maxlag": 5})
    except (RuntimeError, requests.HTTPError) as e:
        return {**meta, "status": "error", "detail": str(e)[:200]}
    if data is None:
        return {**meta, "status": "error", "detail": "HTTP 404"}
    if "error" in data:
        code = data["error"].get("code", "")
        status = "missing" if code in ("missingtitle", "invalidtitle") else "error"
        return {**meta, "status": status, "detail": code}
    p = data["parse"]
    props = page_props(p)
    html = p["text"]
    (ARTICLES / f"{safe_name(title)}.html").write_text(html, encoding="utf-8")
    return {
        **meta,
        "status": "disambiguation" if "disambiguation" in props else "ok",
        "title": p["title"], "pageid": p.get("pageid"), "revid": p["revid"],
        "wikibase_item": props.get("wikibase_item"),
        **sanity_checks(html, year, director),
    }


def download_article(session, title: str, year=None, director=None) -> dict:
    """Metadata of one article, downloading it unless it is already on disk."""
    path = ARTICLES / f"{safe_name(title)}.json"
    meta = load_cache(path)
    if meta.get("status") not in FINAL_STATUSES:
        meta = fetch_article(session, title, year, director)
        save_cache(path, meta)
        time.sleep(PAUSE)
        if meta["status"] != "ok":
            print(f"  [{meta['status']}] {title} {meta.get('detail', '')}")
    return meta


def stage_articles() -> None:
    print("== stage 2/4: Wikipedia articles ==")
    ARTICLES.mkdir(parents=True, exist_ok=True)
    films = pd.read_csv(FILMS_CSV)
    films = films[films["wiki_title"].notna()].drop_duplicates("wiki_title")

    session = wiki_session()
    download_article(session, COLLECTION_PAGE)    # not a film, so it stays out of the manifest
    rows = []
    for i, (_, f) in enumerate(films.iterrows(), 1):
        rows.append(download_article(session, f["wiki_title"], f["year"], f["director"]))
        if i % 50 == 0:
            print(f"{i}/{len(films)} articles")
    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST, index=False)
    print("status counts:\n", manifest["status"].value_counts().to_string())


# ==================================================================== STAGE 3: TMDB

def claim_value(entity: dict, prop: str):
    """First non-deprecated value of a Wikidata external-identifier claim."""
    for st in entity.get("claims", {}).get(prop, []):
        if st.get("rank") == "deprecated":
            continue
        v = st.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(v, str) and v:
            return v
    return None


def wikidata_ids(session, qids: list[str], cache: dict) -> dict:
    """qid -> {"tmdb_id": str|None, "imdb_id": str|None}; 50 items per request.
    P4947 = TMDb movie ID, P345 = IMDb ID."""
    todo = [q for q in qids if q not in cache]
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        data = get_json(session, WIKIDATA_API, {
            "action": "wbgetentities", "ids": "|".join(batch), "props": "claims",
            "format": "json", "maxlag": 5})
        for q in batch:
            ent = (data or {}).get("entities", {}).get(q, {})
            cache[q] = {"tmdb_id": claim_value(ent, "P4947"), "imdb_id": claim_value(ent, "P345")}
        time.sleep(PAUSE)
    return cache


def title_variants(title: str) -> list[str]:
    """Full title first, then versions without a subtitle ("X: Y", "X, or Y", "X - Y")."""
    out = [title]
    for sep in (r",\s*or\b", r":", r"\s+-\s+"):
        head = re.split(sep, title, maxsplit=1)[0].strip(" ,")
        if head:
            out.append(head)
    return list(dict.fromkeys(out))


def search_tmdb(session, title, director):
    """(tmdb_id, kind) of the closest title whose director or creator matches, else None."""
    crit_dirs = surnames(director)
    wanted_numbers = set(re.findall(r"\d+", norm(title)))
    for q in title_variants(title):
        params = {"query": q, "include_adult": "false", "language": "en-US"}
        for kind in ("movie", "tv"):
            data = get_json(session, f"{TMDB_API}/search/{kind}", params)
            time.sleep(PAUSE)
            candidates = []
            for c in (data or {}).get("results", []):
                names = (c.get("title"), c.get("original_title"), c.get("name"), c.get("original_name"))
                ratio = max(difflib.SequenceMatcher(None, norm(title), norm(n or "")).ratio() for n in names)
                candidate_numbers = set(re.findall(r"\d+", norm(" ".join(n or "" for n in names))))
                if wanted_numbers and candidate_numbers and wanted_numbers != candidate_numbers:
                    continue
                if ratio >= 0.7:
                    candidates.append((ratio, c["id"]))
            for ratio, tmdb_id in sorted(candidates, reverse=True):
                if kind == "movie":
                    credits = get_json(session, f"{TMDB_API}/movie/{tmdb_id}/credits") or {}
                    people = [c.get("name", "") for c in credits.get("crew", []) if c.get("job") == "Director"]
                else:
                    show = get_json(session, f"{TMDB_API}/tv/{tmdb_id}") or {}
                    people = [c.get("name", "") for c in show.get("created_by", [])]
                time.sleep(PAUSE)
                if crit_dirs & {norm(n).split()[-1] for n in people if norm(n)}:
                    return tmdb_id, kind
    return None


def film_key(row) -> str:
    return f"{row['title']}|{int(row['year']) if pd.notna(row['year']) else ''}"


def resolve_id(session, row, wd: dict):
    """(tmdb_id, method, kind) of a film or series; tmdb_id is None when nothing matches."""
    key = film_key(row)
    if key in MANUAL_TMDB_TV_IDS:
        return MANUAL_TMDB_TV_IDS[key], "manual", "tv"
    if key in MANUAL_TMDB_IDS:
        return MANUAL_TMDB_IDS[key], "manual", "movie"
    qid = row["wikibase_item"]
    # An article covering several parts may expose one shared ID, so each part is matched by title.
    shared_article = row["title"] in SPLIT_FILM_TITLES
    ids = wd.get(qid) if isinstance(qid, str) and not shared_article else None
    if ids and ids["tmdb_id"]:
        return int(ids["tmdb_id"]), "wikidata", "movie"
    if ids and ids["imdb_id"]:
        results = get_json(session, f"{TMDB_API}/find/{ids['imdb_id']}", {"external_source": "imdb_id"}) or {}
        time.sleep(PAUSE)
        found = results.get("movie_results", []) or results.get("tv_results", [])
        if found:
            kind = "tv" if results.get("tv_results") and not results.get("movie_results") else "movie"
            return found[0]["id"], "imdb_find", kind
    match = search_tmdb(session, row["title"], row["director"])
    if match:
        return match[0], f"search_{match[1]}", match[1]
    return None, None, "movie"


def fetch_details(session, tmdb_id: int, kind: str):
    path = RAW_TMDB / f"{kind}_{tmdb_id}.json"
    if path.exists():
        return load_cache(path)
    data = get_json(session, f"{TMDB_API}/{kind}/{tmdb_id}",
                    {"append_to_response": "credits,keywords", "language": "en-US"})
    time.sleep(PAUSE)
    if data is not None:
        save_cache(path, data)
    return data


def flatten(d: dict) -> dict:
    crew = d.get("credits", {}).get("crew", [])
    cast = d.get("credits", {}).get("cast", [])
    # TV series list `created_by` instead of a crew member whose job is Director.
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    directors.extend(c["name"] for c in d.get("created_by", []) if c.get("name"))
    directors = list(dict.fromkeys(directors))
    is_tv = "name" in d and "title" not in d
    m = re.match(r"\d{4}", d.get("first_air_date" if is_tv else "release_date") or "")
    poster = d.get("poster_path")
    keywords = d.get("keywords", {})
    return {
        "tmdb_id": d["id"],
        "tmdb_original_title": d.get("original_name" if is_tv else "original_title"),
        "tmdb_year": int(m.group()) if m else None,
        "runtime": d.get("runtime") or (d.get("episode_run_time") or [None])[0],
        "genres": "|".join(g["name"] for g in d.get("genres", [])),
        "countries": "|".join(c.get("name", c.get("iso_3166_1", "")) for c in d.get("production_countries", []))
                     or "|".join(ORIGIN_COUNTRY_NAMES.get(c, c) for c in d.get("origin_country", [])),
        "languages": "|".join(l.get("english_name") or l["name"] for l in d.get("spoken_languages", [])),
        "original_language": d.get("original_language"),
        "tagline": d.get("tagline") or None,
        "overview": d.get("overview") or None,
        "keywords": "|".join(k["name"] for k in keywords.get("keywords", keywords.get("results", []))),
        "tmdb_directors": "|".join(directors),
        "top_cast": "|".join(c["name"] for c in cast[:8]),
        "poster_url": f"{POSTER_BASE}{poster}" if poster else None,
        "tmdb_url": f"https://www.themoviedb.org/{'tv' if is_tv else 'movie'}/{d['id']}",
    }


def confidence(row: dict, method: str, tmdb: dict) -> str:
    """'high' or 'low': compares year and director with the Criterion list."""
    if method == "manual":
        return "high"
    tmdb_year, year = tmdb["tmdb_year"], row["year"]
    if tmdb_year is None or pd.isna(year) or abs(tmdb_year - year) > 1:
        return "low"
    crit_dirs = surnames(row["director"])
    tmdb_dirs = {norm(p).split()[-1] for p in tmdb["tmdb_directors"].split("|") if norm(p)}
    return "low" if crit_dirs and tmdb_dirs and not crit_dirs & tmdb_dirs else "high"


def stage_tmdb() -> None:
    print("== stage 3/4: TMDB metadata ==")
    token = os.environ.get("TMDB_TOKEN")
    if not token:
        raise SystemExit("Set TMDB_TOKEN (your TMDB read access token) in .env or the environment.")
    RAW_TMDB.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(MANIFEST)[["requested_title", "wikibase_item"]].drop_duplicates("requested_title")
    films = pd.read_csv(FILMS_CSV).merge(man, left_on="wiki_title", right_on="requested_title", how="left")
    films = films.drop(columns="requested_title")

    wd_path = RAW_TMDB / "wikidata_ids.json"
    wd = wikidata_ids(wiki_session(), list(films["wikibase_item"].dropna().unique()), load_cache(wd_path))
    save_cache(wd_path, wd)

    tm = requests.Session()
    tm.headers.update({"Authorization": f"Bearer {token}", "accept": "application/json",
                       "User-Agent": USER_AGENT})

    map_path = RAW_TMDB / "id_map.json"
    id_map = load_cache(map_path)
    rows = []
    for i, (_, f) in enumerate(films.iterrows(), 1):
        key = film_key(f)
        if key not in id_map or key in MANUAL_TMDB_IDS or key in MANUAL_TMDB_TV_IDS:      # manual IDs beat the cache
            tid, method, kind = resolve_id(tm, f, wd)
            id_map[key] = {"tmdb_id": tid, "method": method, "kind": kind}
            save_cache(map_path, id_map)
        match = id_map[key]
        rec = f.to_dict()
        details = fetch_details(tm, match["tmdb_id"], match["kind"]) if match["tmdb_id"] else None
        if details:
            flat = flatten(details)
            rec.update(flat, match_confidence=confidence(rec, match["method"], flat))
        else:
            rec.update(match_confidence="none")
        rows.append(rec)
        if i % 50 == 0:
            print(f"{i}/{len(films)} films")

    out = pd.DataFrame(rows)
    # TMDB's countries are not trusted on a doubtful match, so those films keep the Criterion list's country.
    doubtful = out["match_confidence"].ne("high")
    out.loc[doubtful, "countries"] = out.loc[doubtful, "country"]
    out = out.drop(columns=["wikibase_item", "tmdb_year", "country"])
    for col in ("tmdb_id", "runtime"):
        out[col] = out[col].astype("Int64")
    out.to_csv(OUT / "criterion_films_enriched.csv", index=False)
    print("match confidence:\n", out["match_confidence"].value_counts().to_string())


# ==================================================================== STAGE 4: Criterion links and covers

MANUAL_COVERS = {           # "kind/TMDB id" -> TMDB poster path (or None), Criterion covers picked by eye where the vision check errs
    "movie/16093": "/yclNMUfuuhAce9NFvuQVG23lNxE.jpg",    # Carnival of Souls: logo and spine bar
    "movie/21135": "/kAclu6qIyyqmwhRUFD2Bt7Fpwuy.jpg",    # L'eclisse: Criterion's art, without the logo
    "movie/29369": "/c4SDhdZlKA03flhd4ssO3Opm8Xa.jpg",    # Made in U.S.A.: Criterion's art, without the logo
    "movie/62": "/6g4BEFLhw9ljZQyfosoAR2tEqvM.jpg",       # 2001: A Space Odyssey: the Complete Kubrick edition
    # The vision check's pick was wrong: a fan poster, another film's image, a still. None keeps the TMDB poster.
    "movie/762": "/4yEd8mBLH2rc21GWYdL0FxOYQUT.jpg",    # Monty Python and the Holy Grail
    "movie/23516": "/27sDPjqe0mOIwoSa0caTE0lZp66.jpg",    # Frownland
    "movie/87208": None,                                   # Ådalen 31
    # Chosen by hand from TMDB posters without the logo
    "movie/42691": "/nsiMn34lwFaeBveglJ6gLvswunL.jpg",    # Oedipus Rex: the boy in a flower crown, handwritten title
    "movie/661914": "/kU0fzhFv87oYcxWAyYHJkRbkPC0.jpg",    # One Night in Miami...: illustration of the four men
    "movie/43739": "/uIsz7lwQ5zQmaYKtfd7JlX56vhH.jpg",    # Love Affair: Dunne and Boyer, Empire State Building
    "movie/25625": "/pro4OiTibouFxb6O5GhddSUImI7.jpg",    # Multiple Maniacs: Divine's grin, red title
    "movie/43798": "/rwAdJa2xQgk8lTkzJDcJaMbS5ex.jpg",    # That Hamilton Woman: Leigh reclining, cursive title
    "movie/32317": "/vgZFmi6Mnqp3kYIGCwcQFP254XW.jpg",    # Le Million: the couple among flowers
    "movie/4595": "/x1wwNdrBywcmZSfIsO8qcaZxYWR.jpg",    # Jour de fête: the postman and his bicycle
}
POSTER_BATCH = 20       # posters per vision request
MAX_POSTERS = 100       # English or textless posters sent to the vision model per film, most-voted first: new covers have few votes
VISION_WORKERS = 8
COVER_PROMPT = ("These are numbered posters of one film. Which of them are covers of a Criterion Collection release? "
                "Criterion covers carry the Criterion logo, a 'C' in a circle or square, with the words THE CRITERION "
                "COLLECTION, often on the spine with a spine number. Covers of Eclipse, Criterion's budget line, count too: they "
                "carry a lowercase 'e' logo and an Eclipse series number. List every poster that shows either logo, or none. "
                "For each, say whether it shows a spine bar: a narrow vertical strip along one edge with THE CRITERION "
                "COLLECTION and the spine number, as on the side of the box. Also say which edition it is the cover of, from "
                "the design and any format marks: '4K UHD' (a 4K UHD band or logo), 'Blu-ray' (a Blu-ray mark, or the modern "
                "design with a spine bar), 'DVD' (an older design without a spine bar), 'LaserDisc', or 'unknown'. And say "
                "whether it has margins: blank strips above or below the cover, or a border around it, as in a scan or "
                "photo of the box on a background. A frame that is part of the cover's own design is not a margin.")
COVER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["criterion_posters"],
                "properties": {"criterion_posters": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["number", "spine_bar", "edition", "margins"],
                    "properties": {"number": {"type": "integer"}, "spine_bar": {"type": "boolean"}, "margins": {"type": "boolean"},
                                   "edition": {"type": "string", "enum": ["4K UHD", "Blu-ray", "DVD", "LaserDisc", "unknown"]}}}}}}
POSTER_RATIO = 2 / 3      # the app's poster frame; between otherwise equal Criterion covers, the closest to it is kept


def wikidata_film_ids(session, prop: str, prefix: str = "") -> tuple[dict, dict]:
    """({Wikidata item: value}, {TMDB movie id: value}) for every item with property `prop`, such as the
    Criterion film ID (P9584) or the Metacritic ID (P1712). `prefix` keeps only values that start with it."""
    keep = f'FILTER(STRSTARTS(?cid, "{prefix}"))' if prefix else ""
    query = f"SELECT ?item ?cid ?tmdb WHERE {{ ?item wdt:{prop} ?cid . OPTIONAL {{ ?item wdt:P4947 ?tmdb }} {keep} }}"
    data = get_json(session, WIKIDATA_SPARQL, {"query": query, "format": "json"})
    by_item, by_tmdb = {}, {}
    for row in data["results"]["bindings"]:
        cid = row["cid"]["value"]
        by_item[row["item"]["value"].rsplit("/", 1)[-1]] = cid
        if "tmdb" in row and row["tmdb"]["value"].isdigit():
            by_tmdb[int(row["tmdb"]["value"])] = cid
    return by_item, by_tmdb


def criterion_cover(tm, client, model: str, tmdb_id: int, kind: str) -> str | None:
    """The file path of the film's Criterion cover among its TMDB posters, or None. When several posters are
    Criterion covers, one without margins wins (no blank strips or border around the cover), then one with a spine
    bar, then one the model reads as a 4K UHD edition, then the one with the fewest TMDB votes: posters gather votes
    over the years, so the newest cover has the fewest."""
    path = RAW_TMDB / f"images_{kind}_{tmdb_id}.json"
    images = load_cache(path) if path.exists() else None
    if images is None:
        images = get_json(tm, f"{TMDB_API}/{kind}/{tmdb_id}/images", {"include_image_language": "en,null"}) or {}
        save_cache(path, images)
    posters = sorted(images.get("posters", []), key=lambda p: -p["vote_count"])[:MAX_POSTERS]
    found = []                                                    # (poster, spine bar, edition, margins)
    for start in range(0, len(posters), POSTER_BATCH):           # small batches: the model misses covers among many posters
        batch = posters[start:start + POSTER_BATCH]
        content = [{"type": "input_text", "text": COVER_PROMPT}]
        for n, poster in enumerate(batch, 1):
            content += [{"type": "input_text", "text": f"Poster {n}"},
                        {"type": "input_image", "image_url": f"https://image.tmdb.org/t/p/w342{poster['file_path']}", "detail": "low"}]
        response = client.responses.create(model=model, input=[{"role": "user", "content": content}],
                                           text={"format": {"type": "json_schema", "name": "cover", "strict": True, "schema": COVER_SCHEMA}})
        found += [(batch[c["number"] - 1], c["spine_bar"], c["edition"], c["margins"])
                  for c in json.loads(response.output_text)["criterion_posters"] if 1 <= c["number"] <= len(batch)]
    if not found:
        return None
    best = min(found, key=lambda f: (f[3], not f[1], f[2] != "4K UHD", f[0]["vote_count"], abs(f[0]["aspect_ratio"] - POSTER_RATIO)))
    return best[0]["file_path"]


def stage_criterion() -> None:
    print("== stage 4/4: links to Criterion.com, Metacritic, IMDb and Letterboxd, Criterion covers ==")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from openai import OpenAI
    from src.functions import LLM_MODEL
    token = os.environ.get("TMDB_TOKEN")
    if not token or not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set TMDB_TOKEN and OPENAI_API_KEY in .env or the environment.")
    enriched = OUT / "criterion_films_enriched.csv"
    films = pd.read_csv(enriched).drop(columns=["criterion_id", "criterion_url", "criterion_poster_url", "imdb_url",
                                                "letterboxd_url", "metacritic_url"], errors="ignore")
    man = pd.read_csv(MANIFEST)[["requested_title", "wikibase_item"]].drop_duplicates("requested_title")
    items = films["wiki_title"].map(man.set_index("requested_title")["wikibase_item"])
    shared = films["wiki_title"].duplicated(keep=False)          # an article about a box set is no film's own item
    high = films["match_confidence"].eq("high")

    def film_ids(prop: str, prefix: str = "") -> list:
        """Each film's value of a Wikidata property: through its TMDB match, else through its own article's item."""
        by_item, by_tmdb = wikidata_film_ids(wiki_session(), prop, prefix)
        ids = [by_tmdb.get(int(t)) if confident and pd.notna(t) else None for t, confident in zip(films["tmdb_id"], high)]
        return [found or (by_item.get(item) if isinstance(item, str) and not is_shared else None)
                for found, item, is_shared in zip(ids, items, shared)]

    ids = film_ids("P9584")
    films["criterion_id"] = pd.array([int(c) if c else None for c in ids], dtype="Int64")
    films["criterion_url"] = [CRITERION_FILM_URL.format(c) if c else None for c in ids]
    films["metacritic_url"] = [METACRITIC_URL.format(m) if m else None for m in film_ids("P1712", "movie/")]
    print(f"criterion.com links: {films['criterion_url'].notna().sum()}/{len(films)} films, "
          f"Metacritic links: {films['metacritic_url'].notna().sum()}")

    kinds = {v["tmdb_id"]: v["kind"] for v in load_cache(RAW_TMDB / "id_map.json").values() if v["tmdb_id"]}
    imdb_ids = [load_cache(RAW_TMDB / f"movie_{int(t)}.json").get("imdb_id") if confident and pd.notna(t)
                and kinds.get(int(t), "movie") == "movie" else None for t, confident in zip(films["tmdb_id"], high)]
    films["imdb_url"] = [IMDB_URL.format(i) if i else None for i in imdb_ids]
    films["letterboxd_url"] = [LETTERBOXD_URL.format(int(t)) if confident and pd.notna(t) and kinds.get(int(t), "movie") == "movie"
                               else None for t, confident in zip(films["tmdb_id"], high)]   # Letterboxd lists films, not series
    print(f"IMDb links: {films['imdb_url'].notna().sum()}, Letterboxd links: {films['letterboxd_url'].notna().sum()}")
    tm = requests.Session()
    tm.headers.update({"Authorization": f"Bearer {token}", "accept": "application/json", "User-Agent": USER_AGENT})
    client, lock = OpenAI(), Lock()
    covers_path = RAW_TMDB / "criterion_covers.json"
    covers = load_cache(covers_path)                              # "kind/id" -> file path or None, so a rerun resumes
    covers.update(MANUAL_COVERS)                                  # picked by eye: never sent to the vision check
    todo = sorted({f"{kinds.get(int(t), 'movie')}/{int(t)}" for t, confident in zip(films["tmdb_id"], high)
                   if confident and pd.notna(t)} - covers.keys())

    def check(key: str) -> None:
        kind, tmdb_id = key.split("/")
        try:
            found = criterion_cover(tm, client, LLM_MODEL, int(tmdb_id), kind)
        except Exception as error:                                # left out of the cache, so a rerun tries again
            print(f"  {key}: {error}")
            return
        with lock:
            covers[key] = found
            if len(covers) % 50 == 0:
                save_cache(covers_path, covers)
                print(f"{len(covers)} films checked")

    with ThreadPoolExecutor(VISION_WORKERS) as pool:
        list(pool.map(check, todo))
    save_cache(covers_path, covers)

    films["criterion_poster_url"] = [
        f"{POSTER_BASE}{covers[key]}" if confident and pd.notna(t) and covers.get(key := f"{kinds.get(int(t), 'movie')}/{int(t)}")
        else None for t, confident in zip(films["tmdb_id"], high)]
    films.to_csv(enriched, index=False)
    print(f"Criterion covers: {films['criterion_poster_url'].notna().sum()}/{len(films)} films")


if __name__ == "__main__":
    stage_list()
    stage_articles()
    stage_tmdb()
    stage_criterion()
    print("\ndone.")
