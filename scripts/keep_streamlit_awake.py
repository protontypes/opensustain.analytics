"""Keep the Streamlit Community Cloud app awake.

Opens the app in a headless browser, because a plain HTTP request does not count
as a visit. If the app is asleep, presses the wake-up button. Exits with an
error unless the app itself has rendered, so a green run means it is up.
"""

import sys
import time

from playwright.sync_api import Error, sync_playwright

APP_URL = "https://opensustain-analytics.streamlit.app/"
WAKE_BUTTON = "get this app back up"
ATTEMPTS = 3
ATTEMPT_TIMEOUT = 150  # seconds; a cold start reinstalls the dependencies
VISIT_SECONDS = 20  # keep the session open so it registers as a visit


def app_rendered(page):
    """Community Cloud serves the app in an iframe, so look in every frame."""
    return any(
        frame.get_by_role("tab").count() > 0
        and frame.get_by_test_id("stException").count() == 0
        for frame in page.frames
    )


def visit(browser):
    """Return True once the app has rendered, waking it first if needed."""
    page = browser.new_page()
    try:
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        wake_button = page.get_by_role("button", name=WAKE_BUTTON)
        clicked = False
        deadline = time.monotonic() + ATTEMPT_TIMEOUT
        while time.monotonic() < deadline:
            if app_rendered(page):
                print("App is up" + (" after waking it." if clicked else "."))
                page.wait_for_timeout(VISIT_SECONDS * 1000)
                return True
            if not clicked and wake_button.count() > 0:
                print("App is asleep, pressing the wake-up button.")
                wake_button.first.click(timeout=10_000)
                clicked = True
            page.wait_for_timeout(2000)
        print(f"App did not render within {ATTEMPT_TIMEOUT} seconds.")
        return False
    finally:
        page.close()


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for attempt in range(1, ATTEMPTS + 1):
            print(f"Attempt {attempt} of {ATTEMPTS}", flush=True)
            try:
                if visit(browser):
                    return 0
            except Error as error:
                # Includes frames that reload while the app is starting.
                print(f"Browser error: {error}")
    print("::error::The analytics app is not up.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
