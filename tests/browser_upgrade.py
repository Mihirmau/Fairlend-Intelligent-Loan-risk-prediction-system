"""Run against a local production build with Playwright Chromium installed."""
import os
from playwright.sync_api import sync_playwright


def check(browser, width):
    page = browser.new_page(viewport={"width": width, "height": 915})
    page.set_default_timeout(25000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    def click(name):
        page.get_by_role("button", name=name, exact=True).first.click()

    def navigate(name):
        if width <= 980:
            click("Open menu")
        page.locator("nav").get_by_role("button", name=name, exact=True).click()

    def verify(label):
        page.get_by_text(label, exact=False).first.wait_for()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), label
        print(width, label, flush=True)

    def complete():
        page.locator(".progress").wait_for(state="hidden")

    page.goto("http://127.0.0.1:8000/")
    verify("Evaluation snapshot")
    click("Next")
    verify("Compare applicants")
    page.get_by_role("button", name="Load and analyze").nth(1).click()
    complete()
    verify("Default means")
    click("Next")
    click("Next")
    verify("Pair interactions")
    page.locator(".heat i").first.click()
    click("Next")
    verify("What-if simulator")
    click("Finish")
    start = page.locator(".live").inner_text()
    click("Apply scenario")
    page.wait_for_function(
        """before => {const text = document.querySelector('.live').innerText;
           return text.includes('EBM') && text !== before}""", arg=start
    )
    click("Reset to original")
    page.wait_for_function("before => document.querySelector('.live').innerText === before", arg=start)
    navigate("Results")
    click("Edit inputs")
    age = page.locator("[name=Age]")
    age.fill("12")
    assert page.get_by_role("button", name="Continue").is_disabled()
    age.fill("26")
    click("Continue")
    page.locator("[name=Income]").fill("48000")
    click("Continue")
    click("Run what-if")
    complete()
    verify("Unsaved what-if")
    click("Explore Alternative Scenarios")
    verify("What-if simulator")
    navigate("Results")
    click("Restore original")
    complete()
    verify("Saved assessment")
    click("Compare Models")
    verify("18 evaluated candidates")
    page.locator("tbody button").last.click()
    verify("Original vs selected")
    click("Switch theme")
    navigate("Fairness")
    verify("Algorithmic recourse")
    page.locator("input[type=range]").first.press("ArrowLeft")
    verify("Gap of 19")
    navigate("Learning Centre")
    page.get_by_label("Search glossary").fill("calibration")
    page.locator("summary").first.click()
    navigate("Assistant")
    verify("FairLend assistant")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        chromium = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        for viewport in (390, 1440, 820):
            check(chromium, viewport)
        chromium.close()
