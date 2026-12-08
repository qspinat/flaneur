// The review page's keys checked in a browser: the browser's own shortcuts (⌘S, ⌘C, ⌘A, ⌘R,
// Ctrl…) are never a decision nor a tool, and Enter held records one decision, not one per
// repeat. Against `flaneur review` running (its decisions intercepted here: nothing is kept).
// Usage: node tests/visual/review_keys.mjs [url] [chromium|firefox]
import { check, failures, hold, open } from './keys_common.mjs';

const [url = 'http://127.0.0.1:8765/', engine = 'chromium'] = process.argv.slice(2);
const { browser, page, sent } = await open(engine, ['**/api/decision'], (b) => b.decision);
await page.goto(url);
await page.waitForFunction(() => document.getElementById('progress').textContent.includes('/'));
// a photo, whatever comes first, so that C and R apply
await page.evaluate(() => { index = Math.max(items.findIndex((i) => i.kind === 'photo'), 0); show(); });
const state = () => page.evaluate(() => ({
  index, cropping, crop: current.crop, aerial: map.getLayoutProperty?.('aerial', 'visibility') ?? null,
}));
const before = await state();
for (const mod of ['Meta', 'Control']) {
  for (const key of ['s', 'c', 'a', 'r', 'x', 'Enter']) {
    await page.keyboard.press(`${mod}+${key}`);
    if (await page.evaluate(() => cropping)) await page.evaluate(() => stopCropping(false));
  }
}
await page.waitForTimeout(300);
check(sent.length === 0, `no decision from the browser's shortcuts (sent: ${sent.join(', ') || 'none'})`);
check(JSON.stringify(await state()) === JSON.stringify(before), "no tool from the browser's shortcuts");
const at = await page.evaluate(() => index);
await hold(page, 'Enter');
check(sent.length === 1, `Enter held records one decision (sent ${sent.length})`);
check((await page.evaluate(() => index)) === at + 1, 'and moves on by one item');
await browser.close();
process.exit(failures() ? 1 : 0);
