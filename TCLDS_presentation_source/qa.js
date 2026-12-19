'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const root = __dirname;
const output = path.join(root, 'qa-artifacts');
fs.mkdirSync(output, { recursive: true });
const target = pathToFileURL(path.resolve(root, '..', 'TCLDS_Premium.html')).href;
(async () => {
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  const errors = [], external = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('request', request => { if (/^https?:/i.test(request.url())) external.push(request.url()); });
  try {
    await page.goto(target, { waitUntil: 'load' });
    await page.waitForFunction(() => window.document.querySelectorAll('.slides section').length === 43);
    assert.equal(await page.title(), 'T-CLDS thesis defense');
    assert.equal(await page.locator('#slide-picker option').count(), 43);
    assert.equal(await page.locator('.notes').count(), 43);
    assert.ok(await page.locator('.cover-art').evaluate(img => img.complete && img.naturalWidth === 1600));
    assert.ok(await page.locator('.katex').count() >= 6, 'KaTeX equations render');
    await page.screenshot({ path: path.join(output, 'cover-1600x900.png') });

    const slideErrors = [];
    for (let i = 0; i < 43; i++) {
      await page.locator('#slide-picker').selectOption(String(i));
      const title = await page.locator('#slide-picker option:checked').textContent();
      if (!title || !(await page.locator('#current-slide').textContent()).trim().startsWith(String(i + 1))) slideErrors.push(`slide ${i + 1} navigation`);
      if (i > 0 && i < 42) {
        const heading = await page.locator('.slides section.present h1').textContent().catch(() => '');
        if (!heading?.trim()) slideErrors.push(`slide ${i + 1} heading missing`);
      }
    }
    assert.deepEqual(slideErrors, [], slideErrors.join(', '));

    await page.locator('#slide-picker').selectOption('2');
    await page.evaluate(() => document.activeElement?.blur());
    const fragmentCount = await page.locator('.slides section.present .fragment').count();
    const before = await page.locator('.slides section.present .fragment.visible').count();
    await page.keyboard.press('Space');
    const after = await page.locator('.slides section.present .fragment.visible').count();
    assert.ok(after > before && after <= fragmentCount, 'Space reveals one animation fragment');
    await page.keyboard.press('ArrowLeft');
    assert.ok((await page.locator('.slides section.present .fragment.visible').count()) < after, 'Left Arrow reverses one fragment');
    await page.keyboard.press('Space');
    await page.keyboard.press('r');
    assert.equal(await page.locator('.slides section.present .fragment.visible').count(), 0, 'R replays and resets fragments');
    await page.locator('.reveal').click({ position: { x: 1200, y: 680 } });
    assert.equal(await page.locator('.slides section.present .fragment.visible').count(), 1, 'canvas click reveals one fragment');

    await page.locator('#slide-picker').selectOption('5');
    assert.ok(await page.locator('#social-graph line').count() >= 7, 'D3 social graph edges render');
    await page.locator('#social-cutoff').evaluate(el => { el.value = '3'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    assert.equal(await page.locator('#social-cutoff-value').textContent(), '3', 'social threshold responds');
    assert.equal(await page.locator('#current-slide').textContent(), '6', 'slider does not navigate slides');

    await page.locator('#slide-picker').selectOption('6');
    const originalEdges = await page.locator('#ui-graph line').count();
    await page.getByRole('button', { name: 'Add one illustrative interaction' }).click();
    assert.equal(await page.locator('#ui-graph line').count(), originalEdges + 1, 'button adds user-item edge');
    assert.equal(await page.locator('#current-slide').textContent(), '7', 'button does not navigate slides');

    await page.locator('#slide-picker').selectOption('22');
    assert.ok(await page.locator('#kernel-chart').evaluate(el => !!Chart.getChart(el)), 'Chart.js kernel chart initializes');
    await page.locator('#kernel-tau').evaluate(el => { el.value = '20'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    assert.equal(await page.locator('#kernel-tau-value').textContent(), '20 days', 'kernel control updates');
    await page.locator('#slide-picker').selectOption('25');
    assert.ok(await page.locator('#memory-chart').evaluate(el => !!Chart.getChart(el)), 'Chart.js MARS chart initializes');

    await page.locator('#slide-picker').selectOption('32');
    assert.equal(await page.locator('#precision-value').textContent(), '0.400');
    await page.locator('#metric-k').evaluate(el => { el.value = '3'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    assert.equal(await page.locator('#precision-value').textContent(), '0.667');
    assert.equal(await page.locator('#recall-value').textContent(), '0.667');
    await page.locator('#slide-picker').selectOption('33');
    assert.ok(await page.locator('#result-precision').evaluate(el => !!Chart.getChart(el)), 'measured precision chart initializes');
    assert.equal(await page.locator('.result-table tbody tr').count(), 3, 'exact metric table is visible in source DOM');
    await page.screenshot({ path: path.join(output, 'results-1600x900.png') });

    await page.keyboard.press('n');
    assert.equal(await page.locator('#speaker-notes').isVisible(), true, 'N opens speaker notes');
    await page.keyboard.press('n');
    assert.equal(await page.locator('#speaker-notes').isVisible(), false, 'N closes speaker notes');
    await page.keyboard.press('Home');
    assert.equal(await page.locator('#current-slide').textContent(), '1', 'Home returns to first slide');
    await page.keyboard.press('End');
    assert.equal(await page.locator('#current-slide').textContent(), '43', 'End moves to last slide');
    await page.locator('#slide-picker').selectOption('33');
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.screenshot({ path: path.join(output, 'results-1280x720.png') });
    const viewport = await page.evaluate(() => ({ width: innerWidth, height: innerHeight, docWidth: document.documentElement.scrollWidth, docHeight: document.documentElement.scrollHeight }));
    assert.ok(viewport.docWidth <= viewport.width, `no horizontal page overflow: ${JSON.stringify(viewport)}`);
    assert.ok(viewport.docHeight <= viewport.height, `no vertical page overflow: ${JSON.stringify(viewport)}`);
    assert.deepEqual(external, [], `no external network requests: ${external.join(', ')}`);
    assert.deepEqual(errors, [], `browser errors: ${errors.join(' | ')}`);
    console.log(JSON.stringify({ slides: 43, notes: 43, viewport, externalRequests: external.length, consoleErrors: errors.length, screenshots: output }, null, 2));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
