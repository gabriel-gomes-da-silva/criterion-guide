"""Criterion Guide: film recommendations from the Criterion Collection, with sources.
Run it from the repo root:

    streamlit run app/streamlit_app.py

Pages (in the top bar): the guide (a chatbot), the catalog, and search. Each film has its own page,
reached from the links in answers, in the catalog and in search results.
The OpenAI key is read from .env, or from .streamlit/secrets.toml, never from the code.
"""

import calendar
import datetime
import html
import os
import random
import re
import sys
import threading
import time
import urllib.parse

import streamlit as st

sys.path.append(".")                       # so `src` is importable when you run from the repo root
from src.functions import *                # noqa: E402,F401  the same functions as the notebooks
from src.functions import _embed, _keyword_search  # noqa: E402  used once to warm up the pipeline

PRODUCT = "Criterion Guide"
EXAMPLES = ["Suggest a gentle Japanese drama from the 1950s, under two hours.",
            "What are some German Expressionism films in the Collection?",
            "Recommend a 1970s American horror film.",
            "Name a few films whose plot involves a train.",
            "I loved The Godfather. What else should I watch?",
            "What was the production of Boyhood like?",
            ]
GRID_PAGE, LIST_PAGE = 50, 100
SESSION_LIMIT = 20       # questions per visit
DAILY_LIMIT = 500        # questions per day for the whole server, about $0.50 at $0.001 a question
TMDB_NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."

st.set_page_config(page_title=PRODUCT, page_icon="🎞️", layout="wide")

# Colors and the body font are set in .streamlit/config.toml. These styles add the title font and the gold labels.
# Each licensed font comes first; until its file is in app/static/fonts/, a free Google font stands in.
st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@800&family=Archivo+Narrow:wght@600&family=Bebas+Neue&display=swap');
@font-face { font-family: 'Extenda 30 Deca'; src: url('app/static/fonts/Extenda30Deca.ttf'); }
button, button p { font-family: 'ITC Franklin Gothic LT Condensed', 'Archivo Narrow', sans-serif; }   /* body text is Book Compressed */
/* Page titles (CATALOG, SEARCH...) in Bebas Neue, a free all-caps display face; not the app's name (Extenda, below)
   nor a film's title on its page. */
[data-testid="stHeadingWithActionElements"] h1:not(.brand):not(.st-key-film *) { font-family: 'Bebas Neue', sans-serif !important;
  font-weight: normal !important; letter-spacing: 0;
  font-size: min(4.125rem, 14vw) !important; }   /* 1.5 times Streamlit's 2.75rem; smaller on a phone so it fits */
h1.brand { font-family: 'Extenda 30 Deca', 'Big Shoulders Display', sans-serif !important; font-weight: normal !important; font-size: min(12.5rem, 22vw) !important;
         line-height: 1; letter-spacing: -0.005em; text-transform: uppercase; color: #ffffff; margin: 0 0 0.5rem; }
p.eyebrow { font-family: 'ITC Franklin Gothic LT Condensed', 'Archivo Narrow', sans-serif; font-weight: 600;
           color: #b4841e; text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.95rem !important; margin: 0.75rem 0 0.25rem; }
[data-testid="stPageLink"] p { white-space: normal; }     /* long titles wrap instead of being cut off */
[data-testid="stImage"] img { aspect-ratio: 2 / 3; object-fit: fill; border-radius: 4px; }   /* every poster the same size: a cover that isn't quite 2:3 is scaled to the frame, not cut */
/* Body text scale: change the "* 1" factors below. Headings, the title, the tagline and the gold labels keep their own sizes. */
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { font-size: calc(1rem * 1.05); }
[data-testid="stTopNavLink"] p, [data-testid="stPageLink"] p, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: calc(0.875rem * 1.1); }
/* Placeholders in italic. A multiselect draws its placeholder as a plain div, the only one in the box with no children. */
[data-testid="stTextInput"] input::placeholder, [data-testid="stChatInput"] textarea::placeholder { font-style: italic; }
[data-testid="stMultiSelect"] [data-baseweb="select"] div:not(:has(*)):not([data-baseweb="tag"] *) { font-style: italic; }
[class*="st-key-filter_"] [data-testid="stWidgetLabel"] p { font-size: calc(0.875rem * 1.5) !important; }   /* 1.5 times the usual label */
a:hover, a:hover p, a:hover span { color: #b4841e !important; }     /* clickable text turns gold on hover */
p.row-number { width: 2.5em; margin: 0; text-align: right; font-variant-numeric: tabular-nums;   /* list view: the film's number */
               color: rgba(255, 255, 255, 0.5); font-size: calc(0.875rem * 1) !important; }
.stElementContainer:has(p.row-number) * { margin-bottom: 0 !important; }   /* so the number centers on its title */
/* Example questions: the two buttons in a row share one height, even when one wraps. */
.st-key-examples [data-testid="stHorizontalBlock"] { align-items: stretch; }
.st-key-examples [data-testid="stColumn"] { align-self: stretch !important; margin: 0 !important; }
.st-key-examples [data-testid="stColumn"] > div, .st-key-examples [data-testid="stColumn"] .stElementContainer,
.st-key-examples .stButton, .st-key-examples .stButton button { height: 100% !important; }
.st-key-examples button:not(:hover) p { color: rgba(255, 255, 255, 0.6); }   /* the tagline's gray, until hovered */
p.notice { background-color: rgba(180, 132, 30, 0.15); border: 1px solid rgba(180, 132, 30, 0.45);   /* a message box in shades of the gold */
           color: #e0b65a; border-radius: 8px; padding: 0.9rem 1rem; }
p.pick-reason { margin: -0.6rem 0 0.6rem 0.75rem; color: rgba(255, 255, 255, 0.7); font-size: calc(0.875rem * 1.1) !important; }
p.tagline { font-size: 22px !important; line-height: 1.3; color: rgba(255, 255, 255, 0.6); }
/* Catalog grid: each poster and title is one card. The film link is stretched over the whole card, so a click anywhere
   opens the film page in the same session, and the card lifts on hover. */
[class*="st-key-card_"] { position: relative; padding: 6px 6px 14px; border-radius: 8px;
                          transition: transform 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease; }
[class*="st-key-card_"]:hover { transform: translateY(-8px) scale(1.03); background-color: #1f262d;
                                box-shadow: 0 14px 28px rgba(0, 0, 0, 0.55); }
[class*="st-key-card_"] .stElementContainer, [class*="st-key-card_"] [data-testid="stPageLink"],
[class*="st-key-card_"] [data-testid="stPageLink"] * { position: static !important; }
[class*="st-key-card_"] [data-testid="stPageLink"] a::after { content: ""; position: absolute; inset: 0; z-index: 2; }
[class*="st-key-card_"] [data-testid="stPageLink"] p { line-height: 1; }      /* half the default spacing between lines */
[class*="st-key-card_"] [data-testid="stPageLink"] a { background: transparent !important; }   /* the card lifts instead */
[class*="st-key-card_"] [data-testid="stElementToolbar"] { display: none; }
/* Watchlist page: a card's Remove button sits above the stretched film link, so it can be clicked. */
[class*="st-key-card_"] .stButton { position: relative; z-index: 3; }
[class*="st-key-unwatch_"] button { min-height: 0; padding: 0.15rem 0; }
[class*="st-key-unwatch_"] button p { font-size: 0.85rem !important; color: rgba(255, 255, 255, 0.6); }
html[data-cg-theme="light"] [class*="st-key-unwatch_"] button p { color: rgba(20, 24, 28, 0.65); }
[class*="st-key-unwatch_"] button:hover p, [class*="st-key-unwatch_"] button:hover span { color: #b4841e !important; }
/* Watchlist page: room above the grid, so a card lifted on hover clears the film count. */
.st-key-watchlist_films { margin-top: 1rem; }
/* Film page: once the film is in the watchlist, its button turns gold. */
.st-key-watch_saved button { border-color: #b4841e; color: #b4841e; }
.st-key-watch_saved button p, .st-key-watch_saved button span { color: #b4841e; }
html[data-cg-theme="light"] .st-key-watch_saved button { border-color: #8a6410; color: #8a6410; }
html[data-cg-theme="light"] .st-key-watch_saved button p,
html[data-cg-theme="light"] .st-key-watch_saved button span { color: #8a6410; }
/* Light theme. The rules above are for the dark theme; the script below marks the page light or dark. */
html[data-cg-theme="light"] h1.brand { color: #14181c; }
html[data-cg-theme="light"] p.eyebrow, html[data-cg-theme="light"] a:hover,
html[data-cg-theme="light"] a:hover p, html[data-cg-theme="light"] a:hover span { color: #8a6410 !important; }
html[data-cg-theme="light"] p.row-number { color: rgba(20, 24, 28, 0.5); }
html[data-cg-theme="light"] .st-key-examples button:not(:hover) p { color: rgba(20, 24, 28, 0.6); }
html[data-cg-theme="light"] p.notice { color: #7a5a10; background-color: rgba(180, 132, 30, 0.12); }
html[data-cg-theme="light"] p.pick-reason { color: rgba(20, 24, 28, 0.7); }
html[data-cg-theme="light"] p.tagline { color: rgba(20, 24, 28, 0.65); }
html[data-cg-theme="light"] [class*="st-key-card_"]:hover { background-color: #ebe6dc; box-shadow: 0 14px 28px rgba(0, 0, 0, 0.18); }
html[data-cg-theme="light"] .st-key-phone_nav [data-testid="stPageLink"] a { border-color: rgba(20, 24, 28, 0.18); }
/* The grid is one wrapping row of cards: five across on a wide screen, two on a phone. */
.st-key-grid { flex-wrap: wrap !important; gap: 0.5rem !important; }
.st-key-grid > * { flex: 0 0 calc((100% - 4 * 0.5rem) / 5) !important; min-width: 0 !important; }
[class*="st-key-row_"] [data-testid="stPageLink"] p { line-height: 1.3; }
/* List view: the number and the title stay on one row, and a long title wraps beside its number. */
[class*="st-key-row_"] { flex-wrap: nowrap !important; }
[class*="st-key-row_"] > *:last-child { flex: 0 1 auto !important; min-width: 0 !important; }   /* as wide as its text, so the hover ends there */
/* List view: the A-Z bar on the right stays in view while the list scrolls. Its 27 lines share 80% of the
   window's height (at most 1.4rem each), so the whole bar fits on screen. The chosen letter is gold. */
[data-testid="stColumn"]:has(.st-key-az) { position: sticky; top: 4rem; align-self: flex-start; }
.st-key-az { gap: 0 !important; align-items: center; }
.st-key-az .stElementContainer:not(:has(.stButton)) { display: none; }   /* the chosen letter's style takes no room */
.st-key-az .stElementContainer:has(.stButton), .st-key-az .stButton { height: min(calc(80vh / 27), 1.4rem); }
.st-key-az .stButton button { height: 100%; min-height: 0; padding: 0 0.3rem; border: none; background: transparent !important; }
.st-key-az .stButton button p { font-size: min(calc(80vh / 27 * 0.7), 0.8rem); font-weight: 600; line-height: 1; }
.st-key-az .stButton button:hover p { color: #b4841e; }
html[data-cg-theme="light"] .st-key-az .stButton button:hover p { color: #8a6410; }
/* Editor's Picks: the theme selector takes 30% of the width on a wide screen (all of it on a phone, below). */
.st-key-picks_month { max-width: 30%; min-width: 18rem; }
/* Editor's Picks: the paragraph that introduces a theme, at a comfortable reading width. */
p.theme-intro { max-width: 46rem; line-height: 1.6; margin-bottom: 1.5rem; }
/* Guide: this month's Editor's Picks theme, a gold line under the tagline, flush with it. */
.st-key-month_pick [data-testid="stPageLink"] a { padding-left: 0; background: transparent !important; }
.st-key-month_pick [data-testid="stPageLink"] p { color: #b4841e; }
html[data-cg-theme="light"] .st-key-month_pick [data-testid="stPageLink"] p { color: #8a6410; }
/* Random pick: room between the dice button and the film it draws. */
.st-key-roll { margin-bottom: 2.5rem; }
/* Film page: room between the "More like this" label and its posters. */
.st-key-more_like p.eyebrow { margin-bottom: 1rem; }
/* Film page: the title starts at the top of its column, level with the top of the poster. */
.st-key-film [data-testid="stHeadingWithActionElements"] h1 { padding-top: 0 !important; margin-top: -0.22em; }
.st-key-film [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { justify-content: flex-start; }
/* Catalog page buttons: small and square, so ten numbers and the first and last buttons fit on one row. */
.st-key-pager { margin-top: 1.5rem; }
.st-key-pager .stButton button { min-width: 2.4rem; min-height: 2.4rem; padding: 0.2rem 0.5rem; }
.st-key-phone_nav { display: none !important; }     /* the page links row, shown only on a phone */
@media (max-width: 640px) {
  [data-testid="stHeadingWithActionElements"]:has(> h1.brand) { container-type: inline-size; }
  h1.brand { font-size: calc(100cqw / 2.93) !important; white-space: nowrap; }   /* as wide as the column, on one line */
  h1.brand [data-testid="stHeaderActionElements"] { display: none; }   /* the heading's link icon would push it over */
  .st-key-picks_month { max-width: none; min-width: 0; }
  [data-testid="stColumn"]:has(.st-key-az) { display: none; }   /* no room beside the list on a phone */
  .st-key-pager { gap: 2px !important; flex-wrap: nowrap !important; }
  .st-key-pager .stButton button { min-width: 0; width: 24px; min-height: 32px; padding: 0; }   /* twelve buttons fit a 360 px screen */
  .st-key-pager .stButton button p { font-size: 0.85rem !important; }
  .st-key-phone_nav { display: flex !important; flex-wrap: nowrap; justify-content: space-between; margin-top: -2.5rem; }
  .st-key-phone_nav { gap: 0.4rem !important; }
  .st-key-phone_nav > * { flex: 1 1 0 !important; min-width: 0 !important; }     /* the links share the width */
  .st-key-phone_nav [data-testid="stPageLink"] a { justify-content: center; gap: 0; padding: 0.25rem 0.2rem;
                                                   border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 6px; }
  .st-key-phone_nav a > span:has([data-testid="stIconMaterial"]) { margin: 0; }      /* icons only, centred */
  .st-key-phone_nav [data-testid="stPageLink"] [data-testid="stMarkdownContainer"] {   /* the name, kept for screen readers */
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  .st-key-grid > * { flex-basis: calc((100% - 0.5rem) / 2) !important; }
  [class*="st-key-filter_"] [data-testid="stWidgetLabel"] p { font-size: calc(0.875rem * 1.1) !important; }
  [class*="st-key-filters"] [data-testid="stColumn"] { min-width: 0 !important; }
  [class*="st-key-filters"] [data-testid="stHorizontalBlock"] { gap: 0.25rem !important; }
  .st-key-film [data-testid="stColumn"]:empty, .st-key-film [data-testid="stColumn"]:not(:has(*:not(div))) { display: none; }
  .st-key-poster { max-width: 65%; margin: 0 auto; }
  p.row-number { width: 2em; }
}
</style>""")

# The theme follows the visitor's system setting until they choose Light or Dark in the menu (⋮). Streamlit keeps
# that choice in the browser only under the address the visit started on, so this script remembers the latest
# choice for every page and visit. It also marks the page light or dark, for the light-theme styles above.
st.html(r"""<script>
(() => {
  const ours = "criterionGuideTheme";
  window.cgLanding ??= window.location.pathname;              // Streamlit's key uses the address the visit started on
  const key = `stActiveTheme-${window.cgLanding}-v2`;
  const read = k => { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } };
  const isDark = () => {
    const rgb = (getComputedStyle(document.querySelector('[data-testid="stApp"]') || document.body).backgroundColor.match(/\d+/g) || [0, 0, 0]).map(Number);
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 128;
  };
  if (!window.cgThemeSet) {                                   // once per page load
    window.cgThemeSet = true;
    const chosen = read(key);
    const want = localStorage.getItem(ours);                  // the latest choice, from any page; none means System
    if (want && chosen !== want) {
      localStorage.setItem(key, JSON.stringify(want));
      const darkWanted = want === "Dark" || (want === "System" && window.matchMedia("(prefers-color-scheme: dark)").matches);
      const once = `cgReloaded-${window.cgLanding}`;
      if (darkWanted !== isDark() && Date.now() - Number(sessionStorage.getItem(once) || 0) > 10000) {
        sessionStorage.setItem(once, String(Date.now()));     // at most one reload every 10 seconds, so it can never loop
        window.location.reload();
      }
    }
  }
  window.cgLastChoice ??= read(key);
  clearInterval(window.cgThemeTimer);
  window.cgThemeTimer = setInterval(() => {                   // follows a switch in the menu, which needs no reload
    document.documentElement.dataset.cgTheme = isDark() ? "dark" : "light";
    const chosen = read(key);
    if (chosen !== window.cgLastChoice) {                     // a switch made in this tab, so other open tabs do not undo it
      window.cgLastChoice = chosen;
      if (["System", "Light", "Dark"].includes(chosen)) localStorage.setItem(ours, chosen);
    }
  }, 400);
})();
</script>""", unsafe_allow_javascript=True)


def secret(name: str) -> str | None:
    """A value from .streamlit/secrets.toml (or the Cloud app's secrets), else from the environment or .env."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:                      # no secrets file is fine
        pass
    return os.environ.get(name)


if secret("OPENAI_API_KEY"):               # a key in the secrets wins over .env
    os.environ["OPENAI_API_KEY"] = secret("OPENAI_API_KEY")


DATASET_REVISION = ROOT / "models" / "dataset_revision.txt"     # the dataset version last downloaded (gitignored)


def dataset_revision() -> str | None:
    """The current version (commit id) of the Hugging Face dataset, or None if it cannot be reached."""
    try:
        from huggingface_hub import HfApi
        return HfApi(token=secret("HF_TOKEN")).dataset_info(secret("HF_DATASET")).sha
    except Exception:                      # offline or no access: keep the files already here
        return None


@st.cache_resource(show_spinner="Downloading the film index (a minute or two, only when it has changed)...")
def app_files() -> tuple[list[str], dict]:
    """Make sure the gitignored files the app reads are here and current. On a fresh clone or a Cloud server
    they are downloaded from the private Hugging Face dataset named in the secrets, with the licensed fonts,
    and downloaded again whenever the dataset has a newer version (after update_collection.py --upload),
    checked each time the server starts. Returns any required file still missing, and a flag that is set when
    new files arrived, so the loaded index and catalog are refreshed once. The fonts are optional."""
    def missing():
        return [path for path in ("models/chroma/chroma.sqlite3", "models/config.json",
                                  "data/processed/criterion_films_enriched.csv",
                                  "data/raw/wikipedia/articles_manifest.csv") if not (ROOT / path).exists()]
    no_fonts = not (ROOT / "app" / "static" / "fonts" / "Extenda30Deca.ttf").exists()
    refreshed = {"pending": False}
    if secret("HF_DATASET"):
        latest = dataset_revision()
        here = DATASET_REVISION.read_text().strip() if DATASET_REVISION.exists() else None
        if missing() or no_fonts or (latest and latest != here):
            download_app_files(secret("HF_DATASET"), secret("HF_TOKEN"))
            if latest:
                DATASET_REVISION.write_text(latest)
            refreshed["pending"] = True
    return missing(), refreshed


missing_files, files_refreshed = app_files()
if missing_files:
    app_files.clear()                      # check again on the next visit, for example once the secrets are saved
    found = "found" if secret("HF_DATASET") else "not found"
    st.error(f"The film index is missing ({', '.join(missing_files)}). Build it with the notebooks (see the README), "
             f"or set HF_DATASET and HF_TOKEN in the secrets so the app can download it. HF_DATASET: {found}.")
    st.stop()


@st.cache_resource
def daily_usage() -> dict:
    """Questions asked today on this server, shared by every visitor, so a public app has a ceiling on its cost."""
    return {"day": None, "count": 0, "lock": threading.Lock()}


def limit_reached() -> str | None:
    """Count one question, or return why it cannot be asked: the session or the server has used up its share."""
    if st.session_state.get("asked", 0) >= SESSION_LIMIT:
        return f"You have asked {SESSION_LIMIT} questions, the limit for one visit. Thank you for trying the guide!"
    usage = daily_usage()
    with usage["lock"]:
        today = datetime.date.today()
        if usage["day"] != today:
            usage.update(day=today, count=0)
        if usage["count"] >= DAILY_LIMIT:
            return "The guide has answered all the questions it can today. Please come back tomorrow."
        usage["count"] += 1
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    return None


@st.cache_resource(show_spinner="Loading the film index (about 30 seconds, once)...")
def load_core():
    """The Chroma index, the catalog titles and the saved settings, loaded once per server.
    The embedding model and the keyword index are built now, so the first question is not slow."""
    collection, titles, settings = load_pipeline()
    _embed(["warm up"])
    _keyword_search("warm up", collection, 1, None)
    return collection, titles, settings


@st.cache_resource(show_spinner="Finding similar films...")
def similarity():
    """What "More like this" compares (see similar_films), from the index alone: no embedding model to load."""
    import chromadb
    return similarity_index(catalog(), chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME))


if files_refreshed["pending"]:            # new files arrived while this server was running: load them, once
    files_refreshed["pending"] = False
    from chromadb.api.client import SharedSystemClient
    SharedSystemClient.clear_system_cache()                     # Chroma keeps the old index open otherwise
    load_core.clear()
    similarity.clear()
    st.cache_data.clear()                                       # the catalog


@st.cache_data(show_spinner="Loading the catalog...")
def catalog():
    return load_catalog()


@st.cache_resource
def poster_placeholder():
    """A gray card with the shape of a TMDB poster (2:3), for films without one, so the grid stays aligned."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (342, 513), "#2c3440")
    draw = ImageDraw.Draw(image)
    draw.rectangle([12, 12, 329, 500], outline="#445566", width=2)
    font = ImageFont.load_default(size=30)
    draw.text((171, 256), "No poster", fill="#9ab", font=font, anchor="mm")
    return image


def eyebrow(text: str) -> None:
    """A subtitle or highlight: gold, in capitals."""
    st.markdown(f'<p class="eyebrow">{html.escape(text)}</p>', unsafe_allow_html=True)


def year_text(year) -> str:
    return "" if pd.isna(year) else str(int(year))


def poster(film: pd.Series, size: str = "w780"):
    """The film's Criterion cover when TMDB has one, else its main TMDB poster, else a placeholder."""
    for column in ("criterion_poster_url", "poster_url"):
        url = film.get(column)
        if isinstance(url, str):
            return url.replace("/w780/", f"/{size}/")
    return poster_placeholder()


def film_link(key: str, label: str | None = None) -> None:
    """A link to one film's page."""
    film = catalog().loc[key]
    st.page_link(FILM_PAGE, label=label or f"{film['title']} ({year_text(film['year'])})", query_params={"id": key})


# ------------------------------------------------------------------ the watchlist

# A visitor's saved films live in their own browser, as cookies, so no account is needed. The app reads them
# once per visit (st.context.cookies) and writes them back with a short script after each change. A cookie holds
# at most 4 KB, about 150 films, so the list is split across numbered cookies: cg_watchlist_0, cg_watchlist_1...
WATCHLIST_COOKIE = "cg_watchlist"
WATCHLIST_COOKIE_SIZE = 3500        # characters per cookie, under the 4 KB browsers allow
WATCHLIST_COOKIE_MAX = 20           # cookies read and cleared: room for about 2,500 films
WATCHLIST_DAYS = 400                # how long the browser keeps them, renewed at each change (400 is Chrome's cap)


def watchlist() -> list[str]:
    """The keys of the films this visitor saved, newest first, read from the browser's cookies once per visit.
    A film the catalog no longer has is dropped."""
    if "watchlist" not in st.session_state:
        parts = [st.context.cookies.get(f"{WATCHLIST_COOKIE}_{i}") for i in range(WATCHLIST_COOKIE_MAX)]
        text = "".join(part for part in parts if isinstance(part, str))     # a test run has no real cookies
        films = catalog()
        st.session_state["watchlist"] = [key for key in dict.fromkeys(text.split(".")) if key in films.index]
    return st.session_state["watchlist"]


def toggle_watchlist(key: str) -> None:
    """Save a film, or take it off the list if it is there already."""
    saved = watchlist()
    if key in saved:
        saved.remove(key)
    else:
        saved.insert(0, key)
    st.session_state["watchlist_changed"] = True


def save_watchlist() -> None:
    """After a change, write the watchlist to the browser's cookies, and clear the numbered ones it no longer fills.
    Film keys use only letters, digits and hyphens, so they need no escaping in a cookie."""
    if not st.session_state.pop("watchlist_changed", False):
        return
    text = ".".join(watchlist())
    parts = [text[start:start + WATCHLIST_COOKIE_SIZE] for start in range(0, len(text), WATCHLIST_COOKIE_SIZE)]
    lines = [f'document.cookie = "{WATCHLIST_COOKIE}_{i}={parts[i] if i < len(parts) else ""}; path=/; SameSite=Lax; '
             f'max-age={WATCHLIST_DAYS * 86400 if i < len(parts) else 0}";' for i in range(WATCHLIST_COOKIE_MAX)]
    st.html(f"<script>/* {time.time()} */\n" + "\n".join(lines) + "\n</script>", unsafe_allow_javascript=True)


def watchlist_button(key: str) -> None:
    """Add a film to the watchlist, or remove it."""
    saved = key in watchlist()
    st.container(key="watch_saved" if saved else "watch_unsaved").button("In your watchlist" if saved else "Add to watchlist", key=f"watch_{key}",
              icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
              help="Remove it from your watchlist" if saved else "Save it to your watchlist, in this browser",
              on_click=toggle_watchlist, args=(key,))


def watchlist_page() -> None:
    st.title("WATCHLIST")
    st.markdown('<p class="tagline">The films you save, newest first. Add one with the button on its page. '
                "The list stays in this browser: no account needed.</p>", unsafe_allow_html=True)
    saved = watchlist()
    if not saved:
        st.markdown('<p class="notice">Nothing saved yet. Open any film and choose "Add to watchlist".</p>',
                    unsafe_allow_html=True)
        st.page_link(CATALOG_PAGE, label="Browse the catalog", icon=":material/grid_view:")
        return
    eyebrow(f"{len(saved):,} film{'s' if len(saved) != 1 else ''}")
    with st.container(key="watchlist_films"):
        film_grid(catalog().loc[saved], removable=True)


# ------------------------------------------------------------------ the guide (chatbot)

def show_reply(message: dict) -> None:
    """One answer: the text, a tip when rephrasing would help, links to the films it names, its sources, and its time."""
    st.markdown(message["answer"])
    if message.get("tip"):
        st.markdown(f'<p class="notice">{html.escape(message["tip"])}</p>', unsafe_allow_html=True)
    if message["films"]:
        eyebrow("Films in this answer")
        reasons = message.get("reasons", {})
        for key in message["films"]:
            film_link(key)
            if reasons.get(key):
                st.markdown(f'<p class="pick-reason">{html.escape(reasons[key])}</p>', unsafe_allow_html=True)
    if message["sources"]:
        with st.expander(f"Sources ({len(message['sources'])})"):
            for source in message["sources"]:
                st.markdown(f"- [{source['title']}, {source['section']}]({source['url']}) · {source['source']}")
    searched = f"Searched for: {message['searched']} · " if message["searched"] else ""
    st.caption(f"{searched}{message['seconds']:.1f} s")


SIMILAR_CUES = r"\b(like|similar|vein|fans?|loved?|liked|enjoyed|adored|resembles?|reminds?)\b"
RECOMMEND_CUES = r"\b(recommend|suggest|what else|watch next|more films|other films|films? such as)\b"

def rephrase_tip(question: str, reply: dict) -> str | None:
    """A tip for a question the guide could not answer because it names a film: the search then finds mostly that
    film's own pages, with no other film to suggest. Describing what the visitor liked about it works better."""
    titles = [chunk["metadata"].get("title", "") for chunk in reply.get("retrieved", [])]
    if not reply["refused"] or not titles:
        return None
    named = max(set(titles), key=titles.count)                # the film most of the sources are about
    asked, film = norm(question), norm(named)
    if titles.count(named) < len(titles) / 2 or film not in asked:
        return None
    before = asked[:asked.index(film)]                        # "films like X", "I loved X": the cue comes before the title
    if not (re.search(SIMILAR_CUES, before) or re.search(RECOMMEND_CUES, asked)):
        return None                                           # a question about the film itself, which naming it suits
    return (f"Tip: the guide finds films by what they are about, so naming {named} mostly brings up {named} itself. "
            "Try describing what you liked about it, such as its mood, themes, setting, era, country or director. "
            "For example: \"a slow, dreamlike film about longing, set in a city at night\".")


def ask(question: str, history: list[dict]) -> dict:
    """Answer the latest message in the light of the conversation so far: a follow-up is first rewritten
    into a question that stands on its own, then goes through the same pipeline as the evaluation.
    Answers default to three picks, and a request for more films leaves out every film already suggested."""
    collection, titles, settings = load_core()
    turns = [{"role": m["role"], "text": m["text"] if m["role"] == "user" else m["answer"]} for m in history]
    start = time.time()
    standalone, new_films, _, _ = standalone_question(question, turns)
    suggested = [catalog().loc[key, "title"] for m in history if m["role"] == "assistant" for key in m["films"]]
    avoid = list(dict.fromkeys(suggested)) if new_films else None     # every film suggested so far, once
    reply = answer_question(standalone, collection, catalog=titles, avoid=avoid, **settings)
    reasons = reasons_by_film(reply, catalog())
    return {"role": "assistant", "answer": reply["answer"], "refused": reply["refused"],
            "tip": rephrase_tip(standalone, reply), "films": list(reasons), "reasons": reasons, "sources": sources_in_reply(reply),
            "searched": standalone if norm(standalone) != norm(question) else None,
            "seconds": time.time() - start}


def guide_page() -> None:
    st.markdown(f'<h1 class="brand">{PRODUCT}</h1>', unsafe_allow_html=True)
    st.markdown('<p class="tagline">Ask for a film from the Criterion Collection by mood, plot or vibe; '
                "or get recommendations by decade, country, genre or director.<br>"
                "Every answer comes from Wikipedia and TMDB, with its sources, and it says when it doesn't know.</p>",
                unsafe_allow_html=True)
    load_core()
    messages = st.session_state.setdefault("messages", [])
    if not messages and (theme := PICK_THEMES.get(datetime.date.today().month)):    # points to Editor's Picks
        st.container(key="month_pick").page_link(PICKS_PAGE, label=f"This month: {theme['title']} →")

    question = st.chat_input("What would you like to watch?", disabled=st.session_state.get("asked", 0) >= SESSION_LIMIT)
    examples = st.empty()
    if not messages and not question:
        with examples.container(key="examples"):
            eyebrow("Try one of these")
            for start in range(0, len(EXAMPLES), 2):          # two per row, each filling its column edge to edge
                for column, example in zip(st.columns(2), EXAMPLES[start:start + 2]):
                    if column.button(example, width="stretch"):
                        question = example
    if question:
        examples.empty()

    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                show_reply(message)
            else:
                st.markdown(message["text"])

    if question and (reason := limit_reached()):
        st.markdown(f'<p class="notice">{html.escape(reason)}</p>', unsafe_allow_html=True)
        question = None

    if question:
        history = list(messages)
        messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the Collection..."):
                    message = ask(question, history)
            except Exception as error:     # a missing key or an API error should not crash the page
                messages.pop()
                st.error(f"The guide could not answer: {error}")
                return
            messages.append(message)
            show_reply(message)

    if messages and st.button("Start a new conversation"):
        st.session_state["messages"] = []
        st.rerun()


# ------------------------------------------------------------------ one film

FILM_LINKS = [("Criterion", "criterion_url"), ("TMDB", "tmdb_url"), ("Wikipedia", "wikipedia_url"), ("IMDb", "imdb_url"),
              ("Letterboxd", "letterboxd_url"), ("Metacritic", "metacritic_url"), ("JustWatch", "justwatch_url")]
JUSTWATCH_SEARCH = "https://www.justwatch.com/us/search?q={}&content_type={}"    # JustWatch has no open ID to link a film page by, so search its title and year, filtered to movies or TV shows

def film_page() -> None:
    films = catalog()
    key = st.query_params.get("id")
    if key not in films.index:
        st.warning("That film is not in the catalog.")
        st.page_link(CATALOG_PAGE, label="Browse the catalog", icon=":material/grid_view:")
        return
    film_details(films.loc[key])
    if st.session_state.get("film_shown") != key:      # a new film (from "More like this", say): start at its top
        st.session_state["film_shown"] = key
        st.html(f"""<script>/* {time.time()} */
          document.querySelector('[data-testid="stMain"]')?.scrollTo({{top: 0}}); window.scrollTo({{top: 0}});
        </script>""", unsafe_allow_javascript=True)


def film_details(film: pd.Series) -> None:
    """A film's poster, title, director, year, overview, facts and links."""
    with st.container(key="film"):
        _, poster_col, details, _ = st.columns([0.35, 1.25, 1.0, 0.3], gap="large")    # empty side columns center the content
    with poster_col.container(key="poster"):
        st.image(poster(film), width="stretch")
    with details:
        st.title(film["title"])
        director = film["director"] if isinstance(film["director"], str) else "Director unknown"
        eyebrow(f"{director} · {year_text(film['year'])}")
        st.write(film["overview"] if isinstance(film["overview"], str) else "No overview available.")
        others = [name for name in film["countries"] if name != film["main_country"]]
        country = film["main_country"] + (f" (co-produced with {', '.join(others)})" if others else "")
        facts = [f"{int(film['runtime'])} min" if pd.notna(film["runtime"]) else None,
                 country if isinstance(film["main_country"], str) else None, ", ".join(film["genres"]) or None]
        st.caption(" · ".join(fact for fact in facts if fact))
        film = film.copy()
        is_tv = "themoviedb.org/tv/" in str(film.get("tmdb_url"))    # TMDB files series under /tv/
        episode = is_tv and (catalog()["tmdb_url"] == film["tmdb_url"]).sum() > 1    # one of several titles from a series (Small Axe)
        title = film["tmdb_original_title"] if episode else film["title"]    # JustWatch lists the series, not its parts
        query = f"{title} {year_text(film['year'])}".strip()      # the year tells remakes and namesakes apart
        film["justwatch_url"] = JUSTWATCH_SEARCH.format(urllib.parse.quote(query, safe=""), "show" if is_tv else "movie")
        links = [f"[{name}]({film.get(column)})" for name, column in FILM_LINKS if isinstance(film.get(column), str)]
        if links:
            st.markdown(" · ".join(links))
        if film["laserdisc_only"] and not isinstance(film["criterion_url"], str):    # criterion.com has no page for these
            st.caption("No Criterion page: released only on laserdisc, now out of print.")
        watchlist_button(film.name)
    if similar := similar_films(similarity(), film.name):
        _, more, _ = st.columns([0.35, 2.25, 0.3], gap="large")     # lined up with the poster and the details above
        with more.container(key="more_like"):
            eyebrow("More like this")
            film_grid(catalog().loc[similar])


# ------------------------------------------------------------------ the catalog

def decade_label(decade: int) -> str:
    return f"{decade}s"


COUNTRY_LABELS = {      # how the country filter shows a name: the years of a country that no longer exists
    "United States of America": "United States",
    "Soviet Union": "Soviet Union (until 1991)",
    "Czechoslovakia": "Czechoslovakia (until 1992)",
    "Yugoslavia": "Yugoslavia (until 1992)",
}

def filtered_films(films: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """The country, decade and genre filters in one row, and the films that pass them. Each page gives its
    own `prefix`, so it keeps its own choices."""
    country_col, decade_col, genre_col = st.container(key=f"filters{prefix}").columns(3)
    countries = country_col.multiselect("Country", key=f"filter_{prefix}country", placeholder="All",
                                        format_func=lambda name: COUNTRY_LABELS.get(name, name),
                                        options=sorted(set(films["main_country"].dropna()),
                                                       key=lambda name: COUNTRY_LABELS.get(name, name)))
    decades = decade_col.multiselect("Decade", key=f"filter_{prefix}decade", placeholder="All", format_func=decade_label,
                                     options=sorted(films["decade"].dropna().astype(int).unique()))
    genres = genre_col.multiselect("Genre", key=f"filter_{prefix}genre", placeholder="All",
                                   options=sorted({g for values in films["genres"] for g in values}))
    return filter_catalog(films, countries, decades, genres)


def film_grid(rows: pd.DataFrame, removable: bool = False) -> None:
    """Films as poster cards, five across (two on a phone), each a link to the film's page. With `removable`
    (the watchlist), each card has a button that takes the film off the watchlist."""
    with st.container(horizontal=True, gap="small", key="grid"):        # cards per row are set in the styles above
        for key, film in rows.iterrows():
            with st.container(key=f"card_{key}"):      # styled as one clickable card (see the styles above)
                st.image(poster(film, "w342"), width="stretch")
                film_link(key)
                if removable:
                    st.button("Remove", key=f"unwatch_{key}", icon=":material/close:", type="tertiary",
                              help="Remove it from your watchlist", on_click=toggle_watchlist, args=(key,))


def catalog_page() -> None:
    films = catalog()
    st.title("CATALOG")
    st.markdown('<p class="tagline">Browse the whole Collection. Narrow it by country, decade or genre.</p>',
                unsafe_allow_html=True)
    shown = filtered_films(films)

    count_col, view_col = st.columns([3, 1])
    with view_col.container(horizontal_alignment="right"):
        view = st.segmented_control("View", ["Grid", "List"], default="Grid", required=True, label_visibility="collapsed")
    initials = shown["sort_title"].str[:1].str.upper().where(lambda s: ~s.str.isdigit(), "#")
    letter = st.session_state.get("catalog_letter") if view == "List" else None
    if letter and not initials.eq(letter).any():            # the filters left no film under this letter
        st.session_state.pop("catalog_letter", None)
        letter = None
    if letter:
        shown = shown[initials.eq(letter)]
    with count_col:
        eyebrow(f"{len(shown):,} of {len(films):,} films")
    if shown.empty:
        st.markdown('<p class="notice">No film matches these filters.</p>', unsafe_allow_html=True)
        return

    per_page = GRID_PAGE if view == "Grid" else LIST_PAGE
    pages = (len(shown) - 1) // per_page + 1
    if st.session_state.get("catalog_page", 1) > pages:     # the filters changed and the page no longer exists
        st.session_state["catalog_page"] = 1
    page = st.session_state.get("catalog_page", 1)
    rows = shown.iloc[(page - 1) * per_page: page * per_page]

    if view == "Grid":
        film_grid(rows)
    else:
        list_col, letters_col = st.columns([24, 1], gap="small")
        with letters_col.container(key="az"):
            alphabet_bar(initials, letter)
        first = (page - 1) * per_page + 1                    # numbering continues across pages
        with list_col:
            for number, (key, film) in enumerate(rows.iterrows(), first):
                director = film["director"] if isinstance(film["director"], str) else ""
                with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"row_{key}"):
                    st.markdown(f'<p class="row-number">{number}</p>', unsafe_allow_html=True, width="content")
                    film_link(key, f"{film['title']} ({year_text(film['year'])}) · {director}".rstrip(" ·"))
    if pages > 1:
        pager(page, pages)
    if st.session_state.pop("catalog_scroll", False):       # the page or the letter changed: back to the top, where the new films start
        st.html(f"""<script>/* {time.time()} */
          document.querySelector('[data-testid="stMain"]')?.scrollTo({{top: 0}}); window.scrollTo({{top: 0}});
        </script>""", unsafe_allow_javascript=True)


ALPHABET = ["#"] + [chr(code) for code in range(ord("A"), ord("Z") + 1)]   # '#' gathers titles that start with a digit

def alphabet_bar(initials: pd.Series, selected: str | None) -> None:
    """The A-Z bar beside the list, a filter like the others: a letter shows only the films whose title starts with
    it (A, An and The ignored, as in the sort), and clicking it again shows them all. `initials` holds each film's
    letter under the other filters; letters no film there starts with are grayed out."""
    def choose(letter: str) -> None:
        st.session_state["catalog_letter"] = None if letter == selected else letter
        st.session_state["catalog_page"] = 1
        st.session_state["catalog_scroll"] = True

    def key(letter: str) -> str:
        return "az_num" if letter == "#" else f"az_{letter}"     # '#' would need escaping in the class name

    if selected:    # the chosen letter turns gold; a primary button would have its own spacing and sit higher
        st.html(f"""<style>.st-key-{key(selected)} p {{ color: #b4841e !important; }}
          html[data-cg-theme="light"] .st-key-{key(selected)} p {{ color: #8a6410 !important; }}</style>""")
    present = set(initials)
    for letter in ALPHABET:
        st.button(letter, key=key(letter), on_click=choose, args=(letter,), disabled=letter not in present)
        # no tooltip on the chosen letter: Streamlit wraps a button that has one, which moved it up


PAGER_NUMBERS = 10      # page numbers shown at once, around the current page

def pager(page: int, pages: int) -> None:
    """The page buttons under the catalog, centered: first page, up to ten page numbers around this one, last page.
    A click shows the new page from its top."""
    def go(number: int) -> None:
        st.session_state["catalog_page"] = number
        st.session_state["catalog_scroll"] = True

    start = max(1, min(page - PAGER_NUMBERS // 2 + 1, pages - PAGER_NUMBERS + 1))
    with st.container(horizontal=True, horizontal_alignment="center", gap="small", key="pager"):
        st.button(":material/first_page:", key="pager_first", help="First page", on_click=go, args=(1,), disabled=page == 1)
        for number in range(start, min(pages, start + PAGER_NUMBERS - 1) + 1):
            st.button(str(number), key=f"pager_{number}", on_click=go, args=(number,),
                      type="primary" if number == page else "secondary")
        st.button(":material/last_page:", key="pager_last", help="Last page", on_click=go, args=(pages,), disabled=page == pages)


# ------------------------------------------------------------------ a random pick

def random_page() -> None:
    """One film drawn at random from the films that pass the filters, shown only once the dice are rolled.
    A film is not drawn twice in a visit until every film in the selection has been."""
    films = catalog()
    st.title("RANDOM PICK")
    st.markdown('<p class="tagline">Draw a film at random from the Collection, or narrow the draw by country, '
                "decade or genre.</p>", unsafe_allow_html=True)
    pool = filtered_films(films, "random_")
    if pool.empty:
        st.markdown('<p class="notice">No film matches these filters.</p>', unsafe_allow_html=True)
        return
    eyebrow(f"Drawing from {len(pool):,} films")
    seen = st.session_state.setdefault("random_seen", set())
    current = st.session_state.get("random_pick")
    tagline = st.empty()                                    # filled below only while nothing is drawn, so it sits above the button
    rolled = st.button("Roll the dice", icon=":material/casino:", type="primary", key="roll")
    if rolled:
        fresh = pool.index.difference(sorted(seen))
        if fresh.empty:                                     # every film here has been drawn: start over
            seen.clear()
            fresh = pool.index
        current = random.choice(list(fresh))
        seen.add(current)
        st.session_state["random_pick"] = current
    elif current not in pool.index:                         # nothing drawn yet, or the filters left the last pick out
        st.session_state.pop("random_pick", None)
        tagline.markdown('<p class="tagline">Roll the dice to draw a film.</p>', unsafe_allow_html=True)
        return
    film_details(films.loc[current])


# ------------------------------------------------------------------ editor's picks

SHOW_THEME_INTROS = False   # True shows each theme's introductory paragraph (PICK_THEMES "intro") under its blurb


def picks_page() -> None:
    """A monthly theme (see PICK_THEMES; some months have none yet), opening on this month's or the next one's,
    with the films it picks as a grid."""
    films = catalog()
    st.title("EDITOR'S PICKS")
    st.markdown('<p class="tagline">Each month, a selection of films from the Collection around a theme '
                'of the season.</p>', unsafe_allow_html=True)
    this_month = datetime.date.today().month
    months = [month for step in range(12) if (month := (this_month - 1 + step) % 12 + 1) in PICK_THEMES]
    # this month first, then the year ahead; only months that have a theme so far
    month = st.selectbox("Theme", months, key="picks_month", label_visibility="collapsed",
                         format_func=lambda m: f"{calendar.month_name[m]} · {PICK_THEMES[m]['title']}"
                                               + (" (this month)" if m == this_month else ""))
    theme = PICK_THEMES[month]
    picks = theme_films(films, month)
    st.header(theme["title"])
    st.markdown(f'<p class="tagline">{html.escape(theme["blurb"])}</p>', unsafe_allow_html=True)
    if SHOW_THEME_INTROS and theme.get("intro"):
        st.markdown(f'<p class="theme-intro">{html.escape(theme["intro"])}</p>', unsafe_allow_html=True)
    eyebrow(f"{len(picks):,} films")
    film_grid(picks)


# ------------------------------------------------------------------ search

def search_page() -> None:
    films = catalog()
    st.title("SEARCH")
    st.markdown('<p class="tagline">Find a film by its title, its original title or its director.</p>',
                unsafe_allow_html=True)
    query = st.text_input("Search", placeholder="e.g. Kurosawa, or The Seventh Seal", label_visibility="collapsed")
    if not query.strip():
        return
    found = search_films(films, query)
    close = found.empty                     # nothing spelled that way: try close spellings ("Kurosowa")
    if close:
        found = fuzzy_search_films(films, query)
    count = f"{len(found):,} film{'s' if len(found) != 1 else ''}"
    eyebrow((f"No exact match. {count} with a similar spelling" if close and len(found) else f"{count} found")
            + (", showing the first 100" if len(found) > 100 else ""))
    for key, film in found.head(100).iterrows():
        director = film["director"] if isinstance(film["director"], str) else ""
        film_link(key, f"{film['title']} ({year_text(film['year'])}) · {director}".rstrip(" ·"))


# ------------------------------------------------------------------ navigation

GUIDE_PAGE = st.Page(guide_page, title="Guide", icon=":material/chat:", url_path="guide", default=True)
CATALOG_PAGE = st.Page(catalog_page, title="Catalog", icon=":material/grid_view:", url_path="catalog")
PICKS_PAGE = st.Page(picks_page, title="Editor's Picks", icon=":material/star:", url_path="picks")
SEARCH_PAGE = st.Page(search_page, title="Search", icon=":material/search:", url_path="search")
RANDOM_PAGE = st.Page(random_page, title="Random", icon=":material/casino:", url_path="random")
WATCHLIST_PAGE = st.Page(watchlist_page, title="Watchlist", icon=":material/bookmarks:", url_path="watchlist")
FILM_PAGE = st.Page(film_page, title="Film", url_path="film", visibility="hidden")

with st.sidebar:
    eyebrow("About")
    st.write(f"A guide to the {len(catalog()):,} films of the Criterion Collection. Answers come only from Wikipedia "
             "(the Criterion list and each film's article) and TMDB, retrieved and cited for every answer.")
    st.write("Follow-up questions build on the conversation, which lasts until you start a new one or close the page.")
    st.write("Dark or light mode: it follows your system setting, or choose in the menu (⋮) at the top right.")
    st.write("It has a knowledge base up to December 2026 and no live information. "
             "How well a pick fits a mood, a plot or a vibe is subjective: it is matched on TMDB keywords and "
             "Wikipedia plot descriptions, so take a pick as a starting point, not a verdict.")
    st.caption(f" Developed by Gabriel Gomes da Silva, 2026. \n Wikipedia text: CC BY-SA 4.0. {TMDB_NOTICE}")

page = st.navigation([GUIDE_PAGE, CATALOG_PAGE, SEARCH_PAGE, PICKS_PAGE, RANDOM_PAGE, WATCHLIST_PAGE, FILM_PAGE],
                     position="top")
with st.container(horizontal=True, gap="small", key="phone_nav"):     # on a phone the top bar is hidden, so these stand in
    for nav_page in (GUIDE_PAGE, CATALOG_PAGE, SEARCH_PAGE, PICKS_PAGE, RANDOM_PAGE, WATCHLIST_PAGE):
        st.page_link(nav_page, help=nav_page.title, width="content")     # icon only: the CSS hides the name
page.run()
save_watchlist()
