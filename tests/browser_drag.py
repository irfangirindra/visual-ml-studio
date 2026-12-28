"""Exercise the browser's native drag path through run.py, using actual mouse input."""
import os
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:' + os.getenv('VML_PORT', '8765')


def load_synthetic(loc):
    data = 'visits,tenure,renewed\n' + ''.join(
        f'{i%19},{i%13},{"yes" if i%2 else "no"}\n' for i in range(120))
    loc('#file').set_input_files(dict(name='visits.csv', mimeType='text/csv', buffer=data.encode()))
    loc('#setting-target').select_option('renewed')


def walk(browser):
    page = browser.new_page(viewport=dict(width=1440, height=900))
    page.set_default_timeout(8000)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(URL, wait_until='networkidle')
    loc = page.locator
    mouse = page.mouse
    tile = lambda key: f'#library [data-type="{key}"]'
    gap = lambda i: f'.connector[data-index="{i}"]'
    node = lambda i: f'.node[data-index="{i}"]'

    def order():
        return loc('.node strong').all_text_contents()

    def shot(name):
        if os.getenv('SCREENSHOTS'):
            page.screenshot(path=Path(os.environ['SCREENSHOTS']) / f'{name}.png')

    def drag(source, dest, label, screenshot='', cancel=False, x=.5, y=.5):
        a, b = loc(source), loc(dest)
        a.scroll_into_view_if_needed()
        a.hover()
        mouse.down()
        box = b.bounding_box()
        dx, dy = box['x'] + x*box['width'], box['y'] + y*box['height']
        mouse.move(dx, dy, steps=15)
        mouse.move(dx+1, dy)
        expect(loc('#dropHint')).to_contain_text(label)
        expect(loc('.stepGhost')).to_have_count(1)
        if screenshot:
            shot(screenshot)
        if cancel:
            page.keyboard.press('Escape')
        mouse.up()
        expect(loc('.stepGhost,.available,.blocked,.dropover,.lifting')).to_have_count(0)

    load_synthetic(loc)
    expect(loc('.node')).to_have_count(8)
    for key in ['split', 'model', 'evaluate']:
        expect(loc(tile(key))).to_be_in_viewport(ratio=1)
    before = order()
    drag(tile('split'), '.drop-add', 'already on the canvas')
    assert order() == before
    loc('#reset').click()
    drag(tile('evaluate'), '.drop-add', 'Add ML model')
    assert order() == ['Dataset']
    drag(tile('split'), node(0), 'Dataset must stay first', x=.18)
    assert order() == ['Dataset']
    drag(tile('split'), '#canvas', 'After Dataset', '01-drop-on-canvas', x=.77, y=.76)
    assert order() == ['Dataset', 'Train / test split']
    drag(tile('model'), gap(1), 'after Train / test split')
    assert len(order()) == 2
    drag(tile('model'), gap(2), 'After Train / test split', '02-model-gap')
    drag(tile('evaluate'), gap(1), 'after ML model', '03-invalid')
    assert len(order()) == 3
    drag(tile('evaluate'), node(2), 'After ML model', x=.82)
    assert order() == ['Dataset', 'Train / test split', 'ML model', 'Evaluate']
    shot('04-connected')
    drag(node(3), gap(1), 'after ML model')
    drag(node(1), gap(3), 'before ML model')
    drag(node(2), gap(4), 'before Evaluate')
    drag(tile('model'), gap(2), 'already on the canvas')
    drag(tile('impute'), gap(1), 'Before Train / test split', cancel=True)
    assert len(order()) == 4
    loc('#run').click()
    expect(loc('#reportBtn')).to_be_enabled()
    loc('[data-tab=workflow]').click()
    drag(tile('evaluate'), '.drop-add', 'already on the canvas')
    expect(loc('#result-tag')).to_have_text('READY')
    drag(tile('encode'), gap(1), 'Before Train / test split')
    expect(loc('#result-tag')).to_have_text('STALE')
    drag(tile('scale'), gap(2), 'Before Train / test split')
    drag(node(2), gap(1), 'Before One-hot encode', '05-reorder')
    assert order()[1:3] == ['Scale features', 'One-hot encode']
    loc('#node-next').press('Enter')
    assert order()[1:3] == ['One-hot encode', 'Scale features']
    drag(tile('cleaner'), gap(1), 'Before One-hot encode')
    loc('#addRule').click()
    drag(node(2), gap(1), 'after Data Cleaning')
    expect(loc('.rule')).to_have_count(2)
    drag(node(2), gap(4), 'Before Train / test split')
    loc(node(1)).press('Enter')
    expect(loc('.rule')).to_have_count(2)
    loc('#cancelClean').click()
    loc('#reset').click()
    for key in ['split', 'model', 'evaluate']:
        loc(tile(key)).press('Enter')
    assert order() == ['Dataset', 'Train / test split', 'ML model', 'Evaluate']
    # Hold the pointer at the lower edge of a short canvas, then cancel.
    loc('#starter').click()
    page.set_viewport_size(dict(width=960, height=520))
    loc(tile('cleaner')).hover()
    mouse.down()
    rect = loc('.main').bounding_box()
    x = rect['x'] + rect['width']/2
    y = rect['y'] + rect['height'] - 15
    mouse.move(x, y, steps=14)
    mouse.move(x+1, y)
    page.wait_for_function("document.querySelector('.main').scrollTop > 30", timeout=3000)
    page.keyboard.press('Escape')
    mouse.up()
    expect(loc('.stepGhost')).to_have_count(0)
    assert order() == before
    assert not errors, errors
    print('Desktop pointer, cancel, reorder, drafts and keyboard passed')
    page.close()


def touch(browser):
    page = browser.new_page(viewport=dict(width=390, height=844), has_touch=True, is_mobile=True)
    page.goto(URL, wait_until='networkidle')
    loc = page.locator
    load_synthetic(loc)
    loc('#reset').tap()
    for label in ['Train / test split', 'ML model', 'Evaluate']:
        loc('#addNode').tap()
        loc(f'#pickerList button:has-text("{label}")').tap()
        expect(loc('.node.selected')).to_contain_text(label)
    expect(loc('.node')).to_have_count(4)
    expect(loc('#run')).to_be_in_viewport(ratio=1)
    if os.getenv('SCREENSHOTS'):
        page.screenshot(path=Path(os.environ['SCREENSHOTS']) / '06-touch.png')
    print('390 px tap fallback passed')
    page.close()


if __name__ == '__main__':
    with sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=os.getenv('CHROMIUM')) as chromium:
            walk(chromium)
            touch(chromium)
