// The confirmation page's keys checked in a browser: Enter held answers one photo, not one per
// repeat (each answer moves on: a held key would say yes to cameras and prints unseen).
// Against `flaneur confirmer` running (its answers intercepted here: nothing is kept).
// Usage: node tests/visual/confirming_keys.mjs [url] [chromium|firefox]
import { check, failures, hold, open } from './keys_common.mjs';

const [url = 'http://127.0.0.1:8768/', engine = 'chromium'] = process.argv.slice(2);
const { browser, page, sent } = await open(engine, ['**/api/verdict', '**/api/print']);
await page.goto(url);
await page.waitForFunction(() => photos.length > 2 && !saving, null, { timeout: 120000 });
await hold(page, 'Enter');
check(sent.length === 1, `Enter held answers once (sent ${sent.length})`);
// the photographer's view (E), where one is: held arrows turn it on and on
await page.waitForFunction(() => !saving);
await page.evaluate(() => open(photos.findIndex((p) => !isPrint(p))));  // a camera's, not a print's
await page.waitForTimeout(500);
await page.keyboard.press('e');
if (await page.waitForFunction(() => stoodShown, null, { timeout: 30000 }).then(() => true, () => false)) {
  const pitch = () => page.evaluate(() => stoodShown.v.getPosition().pitch * 180 / Math.PI);
  const before = await pitch();
  await hold(page, 'ArrowUp', 4);
  const turned = (await pitch()) - before;
  check(turned > 12, `ArrowUp held tilts the photographer's view on (${turned.toFixed(1)}°)`);
} else console.log('-- no photographer\'s view on this photo: not checked');
await browser.close();
process.exit(failures() ? 1 : 0);
