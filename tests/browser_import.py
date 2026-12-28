"""Optional browser smoke test. Start run.py in a separate terminal first."""
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:' + os.getenv('VML_PORT', '8765')
CSV = 'visits,segment,renewed\n' + ''.join(
    f'{i%19},{i%3},{"yes" if i%2 else "no"}\n' for i in range(120)
)


def smoke(browser, width, height):
    page = browser.new_page(viewport={'width': width, 'height': height})
    page.set_default_timeout(6000)
    errors, posts = [], []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    loc = page.locator

    def capture(state):
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        if os.getenv('SCREENSHOTS'):
            page.screenshot(path=Path(os.environ['SCREENSHOTS']) / f'{state}-{width}.png')

    def pick(selector, name, content):
        with page.expect_file_chooser() as chooser:
            loc(selector).press('Enter')
        chooser.value.set_files(dict(name=name, mimeType='text/csv', buffer=content.encode()))

    def drop(selector, name, content):
        transfer = page.evaluate_handle("""([name,content])=>{
          const dt=new DataTransfer();
          dt.items.add(new File([content],name,{type:'text/csv'}));
          return dt;
        }""", [name, content])
        for event in ['dragover', 'drop']:
            loc(selector).dispatch_event(event, {'dataTransfer': transfer})
        transfer.dispose()

    page.goto(URL, wait_until='networkidle')
    assert not posts
    expect(loc('#welcome')).to_be_visible()
    expect(loc('#run')).to_be_disabled()
    capture('start')
    page.keyboard.press('Tab')
    expect(loc('#browse')).to_be_focused()
    drop('#dropzone', 'bad.csv', 'x,x\n1,2\n')
    expect(loc('#notice.error')).to_be_focused()
    expect(loc('#welcome')).to_be_visible()
    assert all('/sample/' not in url for url in posts)
    pick('#browse', 'subscriptions.csv', CSV)
    expect(loc('#dataset-name')).to_have_text('subscriptions.csv')
    expect(loc('#dataset-name')).to_be_focused()
    capture('workflow')
    loc('#setting-target').select_option('renewed')
    loc('#run').click()
    expect(loc('#reportBtn')).to_be_enabled()
    prior = page.evaluate('[dataset.id,reportId,predictionHandle,result,runLog]')
    page.once('dialog', lambda d: d.dismiss())
    pick('#replace', 'cancel.csv', CSV)
    page.on('dialog', lambda d: d.accept())
    pick('#replace', 'broken.csv', 'a,b\n1,2,3\n')
    expect(loc('#notice.error')).to_be_focused()
    assert prior == page.evaluate('[dataset.id,reportId,predictionHandle,result,runLog]')
    expect(loc('#reportBtn')).to_be_enabled()
    loc('#reportBtn').click()
    loc('dialog[open] button').first.click()
    loc('[data-tab=project]').click()
    with page.expect_download() as saved:
        loc('#saveProject').click()
    loc('#projectFile').set_input_files(saved.value.path())
    loc('#pending button').click()
    expect(loc('#projectStatus')).to_contain_text('Restored')
    loc('[data-tab=workflow]').click()
    drop('#canvas', 'second.csv', 'x,y\n1,2\n2,3\n')
    expect(loc('#dataset-name')).to_have_text('second.csv')
    assert page.evaluate('!result && !reportId && !predictionHandle && !runLog.length && !target')
    loc('#flow .node').first.press('Enter')
    pick('#pick-csv', 'subscriptions.csv', CSV)
    expect(loc('#dataset-name')).to_have_text('subscriptions.csv')
    old = page.evaluate('dataset.id')
    pick('#replace', 'subscriptions.csv', CSV)
    page.wait_for_function('id => dataset.id !== id', arg=old)
    loc('#unload').click()
    expect(loc('#browse')).to_be_focused()
    assert page.evaluate('!dataset && !nodes.length && !result')
    drop('#dropzone', 'diabetes.csv', CSV)
    expect(loc('#dataset-name')).to_have_text('diabetes.csv')
    assert page.evaluate("nodes.find(n=>n.type==='model').params.algorithm === 'rf_classifier'")
    loc('#unload').click()
    loc('[data-example=iris]').press('Enter')
    expect(loc('#dataset-name')).to_have_text('iris.csv')
    loc('#sample').select_option('wine')
    expect(loc('#dataset-name')).to_have_text('wine.csv')
    loc('#sample').select_option('diabetes')
    expect(loc('#dataset-name')).to_have_text('diabetes.csv')
    assert page.evaluate("nodes.find(n=>n.type==='model').params.algorithm === 'rf_regressor'")
    before = len(posts)
    page.reload(wait_until='networkidle')
    assert len(posts) == before and not errors, errors
    expect(loc('#welcome')).to_be_visible()
    page.close()
    print(width, 'passed')


if __name__ == '__main__':
    with sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=os.getenv('CHROMIUM')) as browser:
            smoke(browser, 1440, 900)
            smoke(browser, 390, 844)
