"""Stage walkthrough against run.py with a synthetic CSV. Set SCREENSHOTS for captures."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

SOURCE = ('region,visits,noise,renewed\n' + ''.join(
    f' {"east" if i%3 else "west"} ,{i%17},{i%13},{"yes" if i%2 else "no"}\n'
    for i in range(120))).encode()


def walk(browser, width, height):
    phone = width <= 550
    page = browser.new_page(viewport=dict(width=width, height=height), has_touch=width <= 850,
                            is_mobile=phone)
    page.set_default_timeout(10000)
    loc = page.locator
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto('http://127.0.0.1:' + os.getenv('VML_PORT', '8765'), wait_until='networkidle')

    def capture(name):
        if os.getenv('SCREENSHOTS'):
            page.wait_for_timeout(250)
            page.screenshot(path=Path(os.environ['SCREENSHOTS']) / f'{width}-{name}.png')
        assert page.evaluate('scrollY===0 && document.documentElement.scrollWidth<=innerWidth'), name
        expect(loc('#run')).to_be_in_viewport(ratio=1)

    def click(selector):
        el = loc(selector)
        if width <= 850:
            el.tap()
        else:
            el.click()

    def download(selector):
        with page.expect_download() as item:
            click(selector)
        return item.value.path().read_bytes()

    expect(loc('#welcome')).to_be_visible()
    loc('#file').set_input_files(dict(name='visits.csv', mimeType='text/csv', buffer=SOURCE))
    expect(loc('#dataset-name')).to_have_text('visits.csv')
    click('#run')
    expect(loc('#setting-target')).to_be_focused()
    expect(loc('.targetError')).to_be_visible()
    capture('error')
    loc('#setting-target').select_option('renewed')
    click('[data-stage=load]')
    click('#prepareNext')
    capture('prepare')
    click('#use-select_features')
    click('[data-col=noise]')
    loc('#inspect button:has-text("Feature Review")').scroll_into_view_if_needed()
    offset = loc('.main').evaluate('el=>el.scrollTop')
    click('#inspect button:has-text("Feature Review")')
    expect(loc('#returnFlow')).to_be_visible()
    click('#returnFlow')
    expect(loc('#edit-select_features')).to_be_focused()
    expect(loc('[data-col=noise]')).not_to_be_checked()
    assert abs(loc('.main').evaluate('el=>el.scrollTop') - offset) <= 1
    click('#use-cleaner')
    capture('cleaning')
    expect(loc('#preview')).to_be_in_viewport(ratio=1)
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    expect(loc('#changes .metric').first).to_be_in_viewport(ratio=1)
    capture('preview')
    click('#applyClean')
    expect(loc('#summary-cleaner')).to_contain_text('1 applied')
    click('[data-stage=model]')
    loc('#setting-algorithm').select_option('logistic')
    click('[data-stage=split]')
    expect(loc('#partitionCounts')).to_have_text('96 training rows · 24 held out')
    capture('split')
    click('#showSplit')
    expect(loc('#splitDetails')).to_contain_text('96 rows')
    capture('preview-split')
    click('[data-stage=model]')
    expect(loc('#setting-algorithm')).to_have_value('logistic')
    expect(loc('#setting-algorithm')).to_be_in_viewport(ratio=1)
    loc('#setting-weight').select_option('balanced')
    expect(loc('#balancePreview')).to_contain_text('weight')
    capture('model')
    click('#run')
    expect(loc('#reportBtn')).to_be_enabled()
    capture('evaluate')
    assert json.loads(download('#export'))['cells']
    assert len(download('#aiExport')) > 100
    click('#reportBtn')
    assert b'html' in download('dialog[open] a')
    click('dialog[open] button')
    click('[data-tab=predict]')
    click('#predict details summary')
    loc('#batchFile').set_input_files(dict(name='batch.csv', mimeType='text/csv',
                                          buffer=b'region,visits\n east ,4\nwest,8\n'))
    expect(loc('#saveScores')).to_be_visible()
    assert len(download('#saveScores').splitlines()) == 3
    click('[data-stage=prepare]')
    loc('#edit-cleaner').press('Enter')
    loc('#addRule').press('Enter')
    expect(loc('[data-rule=column]').last).to_be_focused()
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    loc('[data-rule=op]').last.select_option('lower')
    expect(loc('#applyClean')).to_be_disabled()
    click('[data-stage=model]')
    click('[data-stage=load]')
    click('#run')
    expect(loc('.rule')).to_have_count(2)
    expect(loc('#draftState')).to_contain_text('cancel')
    assert page.evaluate('!!result && !!predictionHandle && !!reportId')
    click('#cancelClean')
    expect(loc('.rule')).to_have_count(1)
    assert page.evaluate('!!result && !!predictionHandle && !!reportId')
    click('#addRule')
    loc('[data-rule=op]').last.select_option('upper')
    click('[aria-label="Move rule 2 up"]')
    expect(loc('[data-rule=op]').first).to_have_value('upper')
    click('[aria-label="Move rule 2 up"]')
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    click('#applyClean')
    assert page.evaluate('!result && !predictionHandle && !reportId')
    expect(loc('#reportBtn')).to_have_count(0)
    click('#edit-select_features')
    click('#inspect button:has-text("Feature Review")')
    click('#review input[aria-label="Use noise"]')
    page.once('dialog', lambda dialog: dialog.dismiss())
    click('#returnFlow')
    expect(loc('#review')).to_be_visible()
    page.once('dialog', lambda dialog: dialog.accept())
    click('#useCols')
    expect(loc('[data-col=noise]')).to_be_checked()
    loc('#use-drop_duplicates').press('Space')
    expect(loc('#use-drop_duplicates')).to_be_checked()
    loc('#use-drop_duplicates').press('Space')
    expect(loc('#use-drop_duplicates')).not_to_be_checked()
    click('#edit-scale')
    loc('#setting-method').select_option('robust')
    click('#use-scale')
    click('#use-scale')
    expect(loc('#setting-method')).to_have_value('robust')
    click('#guide')
    expect(loc('dialog[open]')).to_be_visible()
    page.keyboard.press('Escape')
    page.once("dialog", lambda d: d.accept())
    click("#resetSettings")
    expect(loc("#use-cleaner")).not_to_be_checked()
    expect(loc("#use-impute")).to_be_checked()
    expect(loc("#dataset-name")).to_have_text("visits.csv")
    assert not errors, errors
    print(width, 'passed')
    page.close()


if __name__ == '__main__':
    with sync_playwright() as p:
        with p.chromium.launch(executable_path=os.getenv('CHROMIUM')) as browser:
            for size in ((390, 844), (820, 900), (1440, 900)):
                walk(browser, *size)
