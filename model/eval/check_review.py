"""Exercise an offline copy of the report in a headless browser on Windows."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
labels=json.loads((here/"review.json").read_text(encoding="utf-8"))
doc=(here/"results"/labels["filename"]).read_text(encoding="utf-8")
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True,args=["--disable-gpu","--mute-audio"])
    page=browser.new_page(viewport={"width":1390,"height":1150})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.set_content(doc)
    page.wait_for_function("document.querySelector('#where').innerText.includes('/')")
    assert page.locator("#level option").count()==177
    assert page.locator("canvas").count()==3
    page.screenshot(path=str(here/"artifacts"/"review.png"))
    page.locator("#next").click()
    assert page.locator("#range").input_value()=="1"
    page.locator("#source").select_option("official")
    assert page.locator("#level option").count()==87
    page.locator("#level").select_option("lp85-official-l07")
    page.wait_for_function("document.querySelector('#where').innerText.includes('/')")
    page.locator("#zero").click()
    assert page.locator("#range").input_value()=="0"
    assert page.locator("#comparison .effect").count()==2
    groups=page.locator("#scale option").evaluate_all("(x)=>x.map(o=>o.value)")
    for group in groups:
        page.locator("#scale").select_option(group)
        names=page.locator(".label select").evaluate_all("(x)=>x.map(o=>o.value)")
        assert names==[group+"-base",group+"-sft","main9-sft" if group=="main4" else "main4-sft"]
        for src in ("all","official","custom"):
            page.locator("#source").select_option(src)
            for idx,mode in enumerate(("sft","sftloss")):
                n=int(page.locator(".effect button").nth(idx+2*groups.index(group)).inner_text().split()[-1])
                page.locator("#filter").select_option(mode)
                assert page.locator("#level option").count()==n
                assert page.locator("#viewer").is_visible()==bool(n)
                if n:
                    page.wait_for_function("document.querySelector('#where').innerText.includes('/')")
            page.locator("#restore").click()
    page.locator("#source").select_option("all")
    page.locator(".effect button").nth(0).click()
    assert page.locator("#scale").input_value()=="main4"
    assert page.locator("#level option").count()==3
    page.locator(".effect button").nth(3).click()
    assert page.locator("#scale").input_value()=="main9"
    assert page.locator("#level option").count()==2
    page.locator("#scale").select_option("main4")
    page.locator("#source").select_option("custom")
    assert page.locator("#level option").count()==90
    for mode in ["sft","sftloss","any","none","all"]:
        page.locator("#filter").select_option(mode)
        page.wait_for_function("document.querySelector('#viewer').hidden || document.querySelector('#where').innerText.includes('/')")
    page.locator("#level").select_option("sp80-c-01")
    page.wait_for_function("document.querySelector('#where').innerText.includes('/')")
    page.locator("#next").click()
    page.locator("#next").click()
    assert page.locator("#range").input_value()=="2"
    page.locator("#viewer").screenshot(path=str(here/"artifacts"/"case.png"))
    page.set_viewport_size({"width":390,"height":844})
    assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    page.screenshot(path=str(here/"artifacts"/"mobile.png"))
    assert not errors,errors
    print("Browser checks passed",page.locator("#body tr").count())
    browser.close()
