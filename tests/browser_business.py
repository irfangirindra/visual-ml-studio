"""Fictional subscriptions through the local UI, including a 10,000-row export."""
import csv
import io
import os
from pathlib import Path
from playwright.sync_api import expect, sync_playwright
from business_data import subscriptions, deliveries


def file(name, text):
    return dict(name=name, mimeType='text/csv', buffer=text.encode())


def walk(browser, width):
    page=browser.new_page(viewport=dict(width=width,height=844 if width==390 else 900),
                          has_touch=width<=820)
    page.set_default_timeout(30000)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('dialog',lambda dialog:dialog.accept())
    page.goto('http://127.0.0.1:'+os.getenv('VML_PORT','8765'),wait_until='networkidle')
    loc=page.locator

    def snap(name):
        assert page.evaluate("""()=>document.documentElement.scrollWidth<=innerWidth &&
            document.querySelector('.main').scrollWidth<=innerWidth"""),name
        if os.getenv('SCREENSHOTS'):
            page.screenshot(path=Path(os.environ['SCREENSHOTS'])/f'{width}-business-{name}.png')

    def click(selector):
        loc(selector).press('Enter')

    loc('#file').set_input_files(file('subscriptions.csv',subscriptions()))
    expect(loc('#dataset-name')).to_have_text('subscriptions.csv')
    click('#prepareNext')
    click('#continueStage')
    loc('#setting-target').select_option('churn')
    click('#continueStage')
    loc('#setting-algorithm').select_option('logistic')
    click('#run')
    expect(loc('#status')).to_contain_text('500 categories',timeout=30000)
    expect(loc('#edit-select_features')).to_be_focused()
    click('#edit-select_features')
    click('#inspect button:has-text("Feature Review")')
    expect(loc('#review')).to_contain_text('Exclude record IDs',timeout=20000)
    snap('review')
    loc('[aria-label="Use account_id"]').uncheck()
    click('#useCols')
    click('#edit-cleaner')
    loc('[data-rule=column]').select_option('active')
    loc('[data-rule=op]').select_option('gt')
    loc('[data-rule=value]').fill('0')
    click('#preview')
    expect(loc('#applyClean')).to_be_enabled()
    click('#applyClean')
    click('[data-stage=model]')
    click('#model-lab')
    loc('#rankby').select_option('Macro recall')
    click('#compare')
    expect(loc('#recommendation')).to_contain_text('precision',timeout=60000)
    expect(loc('#recommendation')).to_contain_text('recall')
    snap('comparison')
    click('[data-apply="0"]')
    click('#run')
    expect(loc('#classPerformance')).to_be_visible(timeout=30000)
    expect(loc('#result')).to_contain_text('missed cases')
    expect(loc('#importanceHeading')).to_be_visible()
    click('#importanceHeading button')
    expect(loc('dialog article')).to_contain_text('Permutation importance')
    page.keyboard.press('Escape')
    click('#stabilityBtn')
    loc('#recent').set_input_files(file('recent.csv',subscriptions(800,scoring=True,shift=True)))
    expect(loc('#findings')).to_contain_text('Unseen levels',timeout=20000)
    snap('drift')
    page.keyboard.press('Escape')
    click('[data-tab=predict]')
    click('#batchPanel summary')
    data=subscriptions(10000,scoring=True,shift=True)
    # Quote one category with embedded separators and a newline. Counts are logical records.
    data=data.replace('new plan','"new,\nplan"',1)
    loc('#batchFile').set_input_files(file('scoring.csv',data))
    expect(loc('#saveScores')).to_be_visible(timeout=60000)
    expect(loc('#batchResult')).to_contain_text('9565 scored · 435 excluded')
    loc('#batchPanel').evaluate("e=>e.scrollIntoView({block:'start'})")
    snap('batch')
    with page.expect_download() as download:
        click('#saveScores')
    records=list(csv.DictReader(io.StringIO(download.value.path().read_text())))
    assert len(records)==10000 and list(records[0])==['record','prediction','P(no)','P(yes)','notices','status']
    for i,row in enumerate(records):
        assert row['record']==str(i+1)
        if i%23==0:
            assert row['status']=='Excluded' and not any(row[k] for k in ('prediction','P(no)','P(yes)'))
        else:
            assert row['status']=='Scored' and row['prediction'] in ('yes','no')
            assert abs(float(row['P(no)'])+float(row['P(yes)'])-1)<1e-8
    assert 'unseen' in records[4]['notices'] and 'imputation' in records[17]['notices']
    loc('#batchFile').set_input_files(file('wrong.csv','churn,customer\nyes,test\n'))
    expect(loc('#batchResult')).to_contain_text('raw headers')
    expect(loc('#saveScores')).to_have_count(0)
    if width==1440:
        loc('#file').set_input_files(file('deliveries.csv',deliveries()))
        expect(loc('#dataset-name')).to_have_text('deliveries.csv')
        click('[data-stage=model]')
        loc('#setting-task').select_option('regression')
        loc('#setting-algorithm').select_option('ridge')
        loc('#setting-target').select_option('shipping_cost')
        click('#run')
        expect(loc('#result')).to_contain_text('RMSE',timeout=30000)
        click('[data-tab=predict]')
        click('#batchPanel summary')
        inbound='distance_km,kg,service,depot\n450,,express,new-depot\n'
        loc('#batchFile').set_input_files(file('estimate.csv',inbound))
        expect(loc('#batchResult')).to_contain_text('1 scored with notices')
        with page.expect_download() as estimate:
            click('#saveScores')
        cost=next(csv.DictReader(io.StringIO(estimate.value.path().read_text())))
        assert float(cost['prediction'])>0 and 'imputation' in cost['notices'] and 'unseen' in cost['notices']
        click('[data-stage=model]')
        loc('#setting-task').select_option('clustering')
        expect(loc('[data-stage=split]')).to_be_disabled()
        click('#run')
        expect(loc('#result')).to_contain_text('Silhouette',timeout=30000)
        expect(loc('[data-tab=predict]')).to_be_disabled()
        snap('delivery-clusters')
        print('Delivery regression, unseen-depot scoring and clustering passed')
    assert not errors,errors
    print(width,'business walkthrough passed')
    page.close()


if __name__=='__main__':
    with sync_playwright() as pw:
        with pw.chromium.launch(executable_path=os.getenv('CHROMIUM')) as browser:
            for width in (1440,820,390):
                walk(browser,width)
