import sys, re
from playwright.sync_api import sync_playwright
B = "http://127.0.0.1:8000"; OUT = sys.argv[1]
errors = []
SAMPLE = """Acme Test Corp (Ticker: NMBZ) Q4 2026 Earnings Call Transcript
Operator: Welcome.
CFO: Revenue for the quarter was $1,250.0 million, up 8.5% year over year. Gross margin was 52.1%. Diluted EPS was $2.10.
We expect next quarter revenue between $1,300.0 million and $1,350.0 million. A key risk is supply chain delays.
"""
def login(pg, email, pw):
    pg.goto(B); pg.get_by_label("Email").fill(email); pg.get_by_label("Password").fill(pw)
    pg.get_by_role("button", name=re.compile("sign in", re.I)).click(); pg.wait_for_selector("nav")
with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True)
    ctx = br.new_context(viewport={"width": 1400, "height": 900}); pg = ctx.new_page()
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    login(pg, "analyst@finainsight.local", "Analyst!2026demo")
    pg.set_input_files("input[type=file]", files=[{"name": "nmbz_q4_transcript.txt", "mimeType": "text/plain", "buffer": (SAMPLE + "Run id " + str(__import__("time").time())).encode()}])
    pg.wait_for_url(re.compile(r"/documents/\d+"), timeout=20000)
    pg.wait_for_selector(".metric", timeout=20000)
    pg.screenshot(path=f"{OUT}/8_upload.png", full_page=True)
    # metric correction
    m = pg.locator(".metric").first
    m.get_by_role("button", name="Rate / correct").click()
    inp = m.locator("input[type=number], input").first
    inp.fill("1111"); m.get_by_role("button", name=re.compile("save", re.I)).click()
    pg.wait_for_selector(".metric-corrected", timeout=10000)
    pg.screenshot(path=f"{OUT}/9_corrected.png")
    ctx.clear_cookies(); pg.evaluate("sessionStorage.clear()")
    login(pg, "admin@finainsight.local", "Admin!2026demo")
    pg.goto(B + "/admin"); pg.wait_for_timeout(2500)
    pg.screenshot(path=f"{OUT}/10_admin.png", full_page=True)
    pg.evaluate("sessionStorage.clear()")
    login(pg, "tech.analyst@finainsight.local", "Analyst!2026demo")
    pg.wait_for_selector("table"); pg.wait_for_timeout(800)
    sectors = set(pg.locator("tbody tr td:nth-child(3)").all_inner_texts())
    print("tech analyst sees sectors:", sectors)
    br.close()
print("console errors:", errors)
