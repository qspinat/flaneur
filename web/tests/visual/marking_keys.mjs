// The landmark-marking page's keys checked in a browser: Enter or 0 held saves one photo, not
// one per repeat, the save button in focus included (each save moves on: a held key would
// answer the next photos unseen). Against `flaneur reperes` running (its saves intercepted
// here: nothing is kept). Usage: node tests/visual/marking_keys.mjs [url] [chromium|firefox]
import { check, failures, hold, open } from './keys_common.mjs';

const [url = 'http://127.0.0.1:8766/', engine = 'chromium'] = process.argv.slice(2);
const { browser, page, sent } = await open(engine, ['**/api/marks'], (b) => b.photo_id);
await page.goto(url);
await page.waitForFunction(() => shown.length > 1);
for (const [key, focus] of [['Enter', null], ['0', null], ['Enter', '#save']]) {
  // a photo that can be saved (each mark set), from the one shown on
  await page.evaluate(() => open(shown.findIndex((p, i) => i >= at && (p.marks ?? []).every((m) => m.column !== undefined))));
  if (focus) await page.focus(focus);
  sent.length = 0;
  await hold(page, key);
  check(sent.length === 1, `${key} held${focus ? ` on ${focus}` : ''} saves one photo (saved ${sent.length})`);
}
await browser.close();
process.exit(failures() ? 1 : 0);
