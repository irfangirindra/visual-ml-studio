"""Node walkthrough against run.py with a synthetic CSV. Set SCREENSHOTS for captures."""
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

    def node(label):
        return f'.node:has-text("{label}")'

    def add(key, label):
        if phone:
            click('#addNode')
            click(f'#pickerList button:has-text("{label}")')
        else:
            click(f'[data-type={key}]')
        expect(loc('.node.selected')).to_contain_text(label)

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
    click(node('Dataset'))
    expect(loc('#setting-target')).to_be_in_viewport(ratio=1)
    capture('dataset')
    loc('#setting-target').select_option('renewed')
    click('#view-data')
    click('[data-tab=workflow]')
    add('select_features', 'Select features')
    click('[data-col=noise]')
    offset = loc('.main').evaluate('el=>el.scrollTop')
    click('#inspect button:has-text("Feature Review")')
    expect(loc('#returnFlow')).to_be_visible()
    click('#returnFlow')
    expect(loc('.node.selected')).to_be_focused()
    expect(loc('[data-col=noise]')).not_to_be_checked()
    assert abs(loc('.main').evaluate('el=>el.scrollTop') - offset) <= 1
    add('cleaner', 'Data Cleaning')
    capture('cleaning')
    expect(loc('#preview')).to_be_in_viewport(ratio=1)
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    expect(loc('#changes .metric').first).to_be_in_viewport(ratio=1)
    capture('preview')
    click('#applyClean')
    expect(loc('.node.selected')).to_contain_text('1 rule')
    click(node('ML model'))
    loc('#setting-algorithm').select_option('logistic')
    click(node('Train / test split'))
    expect(loc('#partitionCounts')).to_have_text('96 training rows · 24 held out')
    capture('split')
    click('#showSplit')
    expect(loc('#splitDetails')).to_contain_text('96 rows')
    click('#splitView button:has-text("Back to workflow")')
    expect(loc('.node.selected')).to_be_focused()
    click(node('Dataset'))
    click(node('ML model'))
    expect(loc('#setting-algorithm')).to_have_value('logistic')
    expect(loc('#setting-algorithm')).to_be_in_viewport(ratio=1)
    expect(loc('.node.selected')).to_be_in_viewport()
    capture('model')
    click('#run')
    expect(loc('#reportBtn')).to_be_enabled()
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
    click('[data-tab=workflow]')
    loc(node('Data Cleaning')).press('Enter')
    expect(loc('[data-rule=column]').first).to_be_focused()
    loc('#addRule').press('Enter')
    expect(loc('[data-rule=column]').last).to_be_focused()
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    loc('[data-rule=op]').last.select_option('lower')
    expect(loc('#applyClean')).to_be_disabled()
    page.keyboard.press('Escape')
    expect(loc('.node.selected')).to_be_focused()
    click(node('ML model'))
    click('[data-tab=data]')
    click('[data-tab=workflow]')
    click('#run')
    expect(loc('.rule')).to_have_count(2)
    expect(loc('#draftState')).to_contain_text('cancel')
    assert page.evaluate('!!result && !!predictionHandle && !!reportId')
    click('#cancelClean')
    expect(loc('.rule')).to_have_count(1)
    assert page.evaluate('!!result && !!predictionHandle && !!reportId')
    click('#addRule')
    loc('[data-rule=op]').last.select_option('upper')
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    click('#applyClean')
    assert page.evaluate('!result && !predictionHandle && !reportId')
    expect(loc('#reportBtn')).to_have_count(0)
    click(node('Select features'))
    click('#inspect button:has-text("Feature Review")')
    click('#review input[aria-label="Use noise"]')
    page.once('dialog', lambda dialog: dialog.dismiss())
    click('#returnFlow')
    expect(loc('#review')).to_be_visible()
    page.once('dialog', lambda dialog: dialog.accept())
    click('#useCols')
    expect(loc('[data-col=noise]')).to_be_checked()
    if width == 1440:
        loc('[data-type=drop_duplicates]').drag_to(loc('.connector[data-index="4"]'))
        expect(loc('.node').nth(4)).to_contain_text('Remove duplicates')
        click('#delete-node')
        click('#addNode')
        loc('#pickerSearch').fill('clean')
        loc('#pickerList button').press('Enter')
        expect(loc('[data-rule=column]').first).to_be_focused()
        for size in (851, 850, 761, 760, 550, 540):
            page.set_viewport_size(dict(width=size, height=900))
            click(node('Dataset'))
            expect(loc('#setting-target')).to_be_in_viewport(ratio=1)
            loc(node('ML model')).press('Space')
            expect(loc('#setting-algorithm')).to_be_focused()
            page.keyboard.press('Escape')
            expect(loc('.node.selected')).to_be_focused()
    assert not errors, errors
    print(width, 'passed')
    page.close()


if __name__ == '__main__':
    with sync_playwright() as p:
        with p.chromium.launch(executable_path=os.getenv('CHROMIUM')) as browser:
            for size in ((1440, 900), (820, 900), (390, 844)):
                walk(browser, *size)
