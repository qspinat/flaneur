// What the local pages' key checks share: a browser, a check counted, a page's writes held a
// moment then answered (nothing kept), and a key held down as a user holds it.
import { chromium, firefox } from 'playwright';

let failed = 0;
export const check = (ok, what) => {
  console.log(`${ok ? 'ok ' : 'NOT'} ${what}`);
  if (!ok) failed++;
};
export const failures = () => failed;

/** A page of `engine` (chromium, firefox) whose writes to `paths` are noted in the list
 *  returned (by `pick` of their body), answered after a moment as a write takes. */
export async function open(engine, paths, pick = (body) => body) {
  const browser = await (engine === 'firefox' ? firefox : chromium).launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const sent = [];
  for (const path of paths) {
    await page.route(path, async (route) => {
      sent.push(pick(route.request().postDataJSON()));
      await new Promise((r) => setTimeout(r, 50));
      return route.fulfill({ json: {} });
    });
  }
  return { browser, page, sent };
}

/** `key` held: pressed, repeated `times` (the browser's own repeats, a write apart), let go. */
export async function hold(page, key, times = 8) {
  for (let i = 0; i <= times; i++) {
    await page.keyboard.down(key);  // down again while down: a repeat
    await page.waitForTimeout(80);
  }
  await page.keyboard.up(key);
  await page.waitForTimeout(300);
}
