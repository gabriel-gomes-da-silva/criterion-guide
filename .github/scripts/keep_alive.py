"""Visit the deployed app in a real browser so Streamlit Community Cloud counts it as used and does not put it
to sleep. If it is asleep already, click the button that wakes it. Exits with an error if the app does not
come up, so the workflow run fails and GitHub sends a notice. Run by .github/workflows/keep-alive.yml.
    python .github/scripts/keep_alive.py [url]
"""
import re
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://criterion-guide.streamlit.app/"
WAKE_BUTTON = re.compile(r"get this app back up", re.I)
START_TIMEOUT = 5 * 60 * 1000        # ms: a sleeping app downloads its dataset and loads its model before it shows


def app_is_up(page) -> bool:
    """True once the app's own page (in Community Cloud's frame, or at the top) has drawn its content."""
    for frame in page.frames:
        try:
            if frame.locator('[data-testid="stApp"] [data-testid="stMainBlockContainer"]').count():
                return True
        except Exception:                # a frame that navigated away while being checked
            pass
    return False


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(10_000)                         # the sleep page or the app, whichever it is
        wake = page.get_by_role("button", name=WAKE_BUTTON)
        if wake.count():
            print("The app was asleep: waking it.")
            wake.first.click()
        else:
            print("The app was awake.")
        try:
            waited = 0
            while not app_is_up(page):
                if waited >= START_TIMEOUT:
                    raise PlaywrightTimeout("the app did not come up")
                page.wait_for_timeout(5_000)
                waited += 5_000
        except PlaywrightTimeout as error:
            page.screenshot(path="keep-alive-failure.png", full_page=True)
            browser.close()
            sys.exit(f"Failed: {error}. See the screenshot in the run's artifacts.")
        page.wait_for_timeout(15_000)                         # stay a little, like a visitor would
        print("The app is up.")
        browser.close()


if __name__ == "__main__":
    main()
