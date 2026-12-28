"""Run against a local Studio server. Optional SCREENSHOTS must be a directory."""
import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(browser, width, height):
    page = browser.new_page(viewport=dict(width=width, height=height))
    page.set_default_timeout(15000)
    errors, runs = [], []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: runs.append(r.url) if r.url.endswith('/api/run') else None)
    page.goto('http://127.0.0.1:' + os.getenv('VML_PORT', '8765'))
    loc = page.locator
    loc('[data-example=iris]').click()
    loc('[data-tab=lab]').click()
    expect(loc('#recommendation')).to_have_count(0)
    loc('#rankby').select_option('Macro recall')
    expect(loc('#metricGoal')).to_contain_text('actual cases')
    loc('#compare').press('Enter')
    card = loc('#recommendation')
    expect(card).to_be_focused()
    expect(card).to_contain_text('Macro recall')
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    if os.getenv('SCREENSHOTS'):
        page.evaluate("""()=>window.scrollBy(0,document.querySelector('#recommendation')
            .getBoundingClientRect().top - (innerWidth < 600 ? 116 : 145))""")
        page.wait_for_timeout(350)
        page.screenshot(path=Path(os.environ['SCREENSHOTS']) / f'lab-{width}.png')
    with page.expect_download() as dl:
        loc('#summary').click()
    export = json.loads(dl.value.path().read_bytes())
    rec = export['recommendation']
    expect(card).to_contain_text(rec['winner']['summary'])
    assert not runs and rec['winner']['mean'] == export['candidates'][0]['mean'][0]
    loc('#rankby').select_option('Weighted F1')
    expect(card).to_have_count(0)
    loc('#choices input').nth(1).uncheck()
    loc('#choices input').nth(2).uncheck()
    loc('#compare').click()
    expect(card).to_contain_text('Only one')
    loc('[data-apply="0"]').press('Enter')
    expect(card).to_have_count(0)
    assert not runs
    expect(loc('#setting-algorithm')).to_have_value('logistic')
    loc('#run').click()
    expect(loc('#reportBtn')).to_be_enabled()
    assert len(runs) == 1
    page.on('dialog', lambda d: d.accept())
    loc('#sample').select_option('diabetes')
    expect(loc('#dataset-name')).to_have_text('diabetes.csv')
    loc('[data-tab=lab]').click()
    loc('#rankby').select_option('MAE')
    loc('#compare').click()
    expect(card).to_contain_text('Lowest mean MAE')
    assert len(runs) == 1 and not errors, errors
    page.close()
    print(width, 'passed')


if __name__ == '__main__':
    with sync_playwright() as p:
        with p.chromium.launch(executable_path=os.getenv('CHROMIUM')) as b:
            check(b, 1440, 900)
            check(b, 390, 844)
