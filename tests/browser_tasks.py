"""Fixed stages on generated data. Optional pair of genuine v0.13.9 fixtures."""
import os
from datetime import date, timedelta
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

URL = 'http://127.0.0.1:' + os.getenv('VML_PORT', '8765')
CSV = ('day,group,x,amount\n' + ''.join(
    f'{date(2025, 1, 1)+timedelta(days=i)},{i//4},{i%17},{(i%17)*5+i%3}\n'
    for i in range(120))).encode()


def walk(browser):
    page = browser.new_page(viewport=dict(width=1440, height=900))
    page.set_default_timeout(12000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(URL, wait_until='networkidle')
    loc = page.locator
    page.on('dialog', lambda d: d.accept())

    def stage(key):
        loc(f'[data-stage={key}]').press('Enter')

    def setting(key, value):
        loc(f'#setting-{key}').select_option(value)

    def run(task):
        loc('#run').click()
        expect(loc('#reportBtn')).to_be_enabled()
        assert page.evaluate('result.task') == task
        print(task, 'passed')
        if os.getenv('SCREENSHOTS'):
            page.screenshot(path=Path(os.environ['SCREENSHOTS']) / f'{task}.png')

    loc('#file').set_input_files(dict(name='sales.csv', mimeType='text/csv', buffer=CSV))
    expect(loc('#dataset-name')).to_have_text('sales.csv')
    stage('model')
    setting('task', 'regression')
    setting('algorithm', 'ridge')
    setting('target', 'amount')
    stage('split')
    for mode, key, phrase in [('time', 'day', 'Last training day'), ('group', 'group', '0 shared groups')]:
        setting('strategy', mode)
        setting('key', key)
        loc('#showSplit').click()
        expect(loc('#splitDetails')).to_contain_text(phrase)
    run('regression')
    assert 'group' not in page.evaluate('result.features')
    loc('#stabilityBtn').click()
    loc('#recent').set_input_files(dict(name='recent.csv', mimeType='text/csv', buffer=CSV))
    expect(loc('#findings')).to_contain_text('recent rows after cleaning')
    page.keyboard.press('Escape')
    stage('model')
    setting('task', 'clustering')
    expect(loc('[data-stage=split]')).to_be_disabled()
    expect(loc('#reportBtn')).to_have_count(0)
    run('clustering')
    assert page.evaluate('!result.split && !predictionHandle')
    stage('model')
    setting('task', 'regression')
    stage('split')
    expect(loc('#setting-strategy')).to_have_value('group')
    expect(loc('#setting-key')).to_have_value('group')
    if os.getenv('LEGACY_PROJECT'):
        loc('#file').set_input_files(os.environ['LEGACY_CSV'])
        expect(loc('#dataset-name')).to_have_text(Path(os.environ['LEGACY_CSV']).name)
        loc('[data-tab=project]').click()
        loc('#projectFile').set_input_files(os.environ['LEGACY_PROJECT'])
        loc('#pending button').click()
        expect(loc('#projectStatus')).to_contain_text('Restored')
        stage('model')
        expect(loc('#setting-algorithm')).to_have_value('logistic')
        expect(loc('#setting-target')).to_have_value('y')
        stage('evaluate')
        loc('#policy').click()
        loc('#pos').select_option('0')
        loc('#applyPolicy').click()
        expect(loc('#clearPolicy')).to_be_visible()
        run('classification')
        assert page.evaluate('!!result.decision')
        print('Legacy restore and threshold passed')
    assert not errors, errors
    page.close()


if __name__ == '__main__':
    with sync_playwright() as pw:
        with pw.chromium.launch(executable_path=os.getenv('CHROMIUM')) as browser:
            walk(browser)
