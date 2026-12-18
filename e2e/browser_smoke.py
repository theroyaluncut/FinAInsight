import sys, re
from playwright.sync_api import sync_playwright
B = "http://127.0.0.1:8000"
OUT = sys.argv[1]
errors = []
with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True)
    pg = br.new_page(viewport={"width": 1400, "height": 900})
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(B)
    pg.screenshot(path=f"{OUT}/1_login.png")
    pg.get_by_label("Email").fill("analyst@finainsight.local")
    pg.get_by_label("Password").fill("Analyst!2026demo")
    pg.get_by_role("button", name=re.compile("sign in", re.I)).click()
    pg.wait_for_selector("table")
    pg.screenshot(path=f"{OUT}/2_library.png")
    pg.locator("tbody tr", has_text="transcript").locator("a").first.click()
    pg.wait_for_selector(".metric")
    pg.screenshot(path=f"{OUT}/3_document.png", full_page=True)
    # feedback: thumbs up on summary
    pg.get_by_role("button", name="Helpful").first.click()
    pg.wait_for_selector("text=saved")
    # metric correction
    pg.locator(".metric").first.get_by_role("button", name="Rate / correct").click()
    pg.screenshot(path=f"{OUT}/4_correct.png")
    pg.goto(B + "/dashboard"); pg.wait_for_selector(".stat"); pg.wait_for_timeout(800)
    pg.screenshot(path=f"{OUT}/5_dashboard.png", full_page=True)
    pg.goto(B + "/assistant"); pg.wait_for_selector("textarea")
    pg.locator("textarea").fill("What was the revenue guidance and key risks across Technology companies?")
    pg.get_by_role("button", name=re.compile("send|ask", re.I)).click()
    pg.wait_for_selector(".msg-ai .bubble", timeout=30000); pg.wait_for_timeout(2500)
    pg.screenshot(path=f"{OUT}/6_chat.png")
    pg.goto(B + "/market"); pg.wait_for_timeout(2500)
    pg.screenshot(path=f"{OUT}/7_market.png")
    br.close()
print("console errors:", errors)
