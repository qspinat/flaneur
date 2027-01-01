// The site while its data by area comes late, or not at all: what is there is shown at once, one
// is never taken where one no longer goes, nor to another street than asked, a failure is said,
// and a page left open while another version is put online starts again.
// Usage: node tests/visual/network.mjs <base-url>
import { chromium, firefox } from 'playwright';
import { cellOf as cellIn } from '../../src/data.ts';
import { format3d } from '../../src/walk.ts';
import { check, failures } from './keys_common.mjs';

const [base] = process.argv.slice(2);
const engine = process.env.BROWSER === 'firefox' ? firefox : chromium;
const browser = await engine.launch(engine === chromium ? { args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] } : {});
const get = async (name) => (await fetch(new URL(`data/${name}`, base))).json();
const [walk, scene, index] = [await get('walk.json'), await get('scene.json'), await get('index.json')];
const cellOf = (place) => cellIn(index.grid, place);
const byId = new Map(walk.photos.map((p) => [p.id, p]));
const cellOfPanorama = scene.panoramas.map(cellOf);

const errors = [];
const open = async (path) => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce', bypassCSP: true });
  page.on('pageerror', (e) => errors.push(e.message));
  return { page, go: () => page.goto(base + path) };
};
/** Holds the requests for a cell until let go (`stall`), or fails the first ones (`fail`). */
const hold = async (page, cell, { fail = 0, stall = false } = {}) => {
  let letGo;
  const free = new Promise((resolve) => (letGo = resolve));
  await page.route(`**/data/${cell}.*.json`, async (route) => {
    if (stall) await free;
    if (fail-- > 0) return route.abort();
    await route.continue().catch(() => {}); // the page closed meanwhile
  });
  return letGo;
};
/** Holds a panorama's picture until let go: `asked`, once the page wants it. */
const holdPicture = async (page, p) => {
  let letGo, wanted;
  const free = new Promise((resolve) => (letGo = resolve));
  const asked = new Promise((resolve) => (wanted = resolve));
  const name = p.image.split('/').slice(-3).join('/');
  await page.route((url) => url.href.includes(name), async (route) => {
    wanted();
    await free;
    await route.continue().catch(() => {});
  });
  return { asked, letGo };
};
const until = (page, what, arg) => page.waitForFunction(what, arg, { timeout: 20000 }).then(() => true, () => false);
const street = ({ lon, lat }, heading = 0) => format3d({ lon, lat, heading, range: [1850, 2026] });
const goTo = (page, place) => page.evaluate((hash) => (location.hash = hash), street(place));
const whereNow = (page) => page.evaluate(() => location.hash.slice(1).split(',').slice(0, 2).map(Number));
const near = ([lon, lat], p) => Math.hypot((lon - p.lon) * 73200, (lat - p.lat) * 111200);

// a panorama with a way into the next cell (its link, rounded, in its own)
const rounded = (p) => ({ lon: Number(p.lon.toFixed(5)), lat: Number(p.lat.toFixed(5)) });
const n = scene.panoramas.findIndex((p, i) => cellOf(rounded(p)) === cellOfPanorama[i] && p.links.some(([j]) => cellOfPanorama[j] !== cellOfPanorama[i]));
const [edge, across] = [scene.panoramas[n], scene.panoramas[n].links.find(([j]) => cellOfPanorama[j] !== cellOfPanorama[n])];
const far = scene.panoramas.find((p) => near([edge.lon, edge.lat], p) > 700);
const [own, next] = [cellOfPanorama[n], cellOfPanorama[across[0]]];

{
  const { page, go } = await open(`3d.html${street(edge, Math.round(across[1]))}`);
  const letGo = await hold(page, `scene/${next}`, { stall: true });
  await go();
  check(await until(page, (k) => document.querySelectorAll('#ways > *').length === k, edge.links.length), 'the street shows its ways while the cell beside is still to come');
  await page.keyboard.press('ArrowUp');
  await page.waitForTimeout(300);
  letGo();
  await until(page, () => window.ready);
  const there = scene.panoramas[across[0]];
  check(await until(page, ([lon, lat]) => location.hash.startsWith(`#${lon},${lat},`), [there.lon.toFixed(5), there.lat.toFixed(5)]), 'a step into it is taken once it is there');
  await page.close();
}
{
  const { page, go } = await open(`3d.html${street(edge)}`);
  await hold(page, `scene/${own}`, { fail: 1 });
  await go();
  await until(page, () => window.ready);
  await page.waitForTimeout(500);
  check(near(await whereNow(page), edge) < 1, "a street that failed once is asked for again, no other taken for it");
  await page.close();
}
{
  const { page, go } = await open(`3d.html${street(edge)}`);
  await hold(page, `scene/${own}`, { fail: 99 });
  await go();
  check(await until(page, () => document.getElementById('failed')), 'a street not to be had is said so');
  await page.close();
}
{
  const { page, go } = await open(`3d.html${street(edge)}`);
  await go();
  await until(page, () => window.ready);
  const letGo = await hold(page, `scene/${cellOf(far)}`, { stall: true });
  await goTo(page, far);
  await page.waitForTimeout(300);
  await goTo(page, scene.panoramas[edge.links[0][0]]); // elsewhere since
  await page.waitForTimeout(2500);
  letGo();
  await page.waitForTimeout(2500);
  check(near(await whereNow(page), edge) < 20, 'a place that comes late does not take one back to it');
  await page.close();
}
{
  // a place not known, asked for while the picture of the first is still to come: the first is
  // whole; and one that is known, asked for before its street came: gone to
  const { page, go } = await open(`3d.html${street(edge)}`);
  const picture = await holdPicture(page, edge);
  await go();
  await picture.asked;
  await page.evaluate(() => (location.hash = '#photo=unknown'));
  await page.waitForTimeout(300);
  picture.letGo();
  check(await until(page, () => document.querySelector('#ways > *')), 'a link that leads nowhere does not stop the street that comes');
  await page.close();
  const other = await open(`3d.html${street(edge)}`);
  const free = await hold(other.page, `scene/${own}`, { stall: true });
  await other.go();
  await other.page.waitForTimeout(500);
  await goTo(other.page, far);
  await until(other.page, () => window.ready);
  free();
  await other.page.waitForTimeout(1500);
  check(near(await whereNow(other.page), far) < 1 && (await other.page.evaluate(() => document.querySelector('#minimap canvas'))), 'another place asked for before the first came is the one gone to, its map there');
  await other.page.close();
}
{
  // a step while the picture of the last is still to come, into a street that cannot be had
  const lost = scene.panoramas.find((p, i) => cellOfPanorama[i] === next && cellOf(rounded(p)) === next && near([edge.lon, edge.lat], p) > 50);
  const beyond = edge.links.find(([j]) => j !== across[0] && cellOfPanorama[j] === own);
  const { page, go } = await open(`3d.html${street(scene.panoramas[beyond[0]], Math.round((beyond[1] + 180) % 360))}`);
  await hold(page, `scene/${next}`, { fail: 99 });
  await go();
  await until(page, () => window.ready);
  const picture = await holdPicture(page, edge);
  await goTo(page, edge);
  await picture.asked;
  await goTo(page, lost); // cannot be had
  const said = await until(page, () => !document.getElementById('notice').hidden);
  picture.letGo();
  check(said && (await until(page, (k) => document.querySelectorAll('#ways > *').length === k, edge.links.length)), 'a step that fails leaves the one before it whole');
  await page.close();
}
{
  // the photos of a place left, or never reached, do not take those of where one stands
  const by = walk.photos.find((p) => p.in_3d && p.heading != null && near([far.lon, far.lat], p) > 700 && scene.panoramas.some((q) => near([p.lon, p.lat], q) < 8));
  const { page, go } = await open(`3d.html${street(by, by.heading)}`);
  const plate = () => page.evaluate(() => { const at = document.getElementById('plate'); return at.hidden ? '' : at.textContent.trim(); });
  const turned = async () => {
    await page.keyboard.press('ArrowLeft');
    await page.waitForTimeout(400);
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(800);
    return plate();
  };
  await go();
  await until(page, () => window.ready);
  await page.waitForTimeout(500);
  const before = await turned();
  const letGo = await hold(page, `*/${cellOf(far)}`, { stall: true });
  await goTo(page, far);
  await page.waitForTimeout(300);
  await goTo(page, { ...by, lon: by.lon + 0.00001 });
  await page.evaluate((h) => (location.hash = h), street(by, by.heading));
  await page.waitForTimeout(2000);
  letGo();
  await page.waitForTimeout(1000);
  check(before && (await turned()) === before, 'photos that come late are not those of where one stands');
  const picture = far.image.split('/').slice(-3).join('/');
  await page.route((url) => url.href.includes(picture) || url.href.includes(far.id), (route) => route.abort());
  await goTo(page, far);
  await until(page, () => !document.getElementById('notice').hidden);
  await page.waitForTimeout(500);
  const [kept, ways] = [await plate(), await page.evaluate(() => document.querySelectorAll('#ways > *').length)];
  check(kept && ways, 'a picture that cannot be had leaves the photos of where one stands');
  await page.close();
}
{
  // the photo walk: a photo with a way into the next cell
  const from = walk.photos.find((p) => p.links.forward && cellOf(byId.get(p.links.forward.id)) !== cellOf(p));
  const { page, go } = await open(`#/${encodeURIComponent(from.id)}`);
  const letGo = await hold(page, `walk/${cellOf(byId.get(from.links.forward.id))}`, { stall: true });
  await go();
  await until(page, () => performance.getEntriesByName('first-photo').length);
  await page.keyboard.press('ArrowUp');
  await page.keyboard.press('m');
  letGo();
  await page.waitForTimeout(1500);
  check(await page.evaluate(() => !document.getElementById('home').hidden && location.hash === '#/'), 'a step that comes late does not leave the plan');
  await page.close();
}
{
  // a photo whose ways lie some here, some in the next cell
  const has = (p, there) => Object.values(p.links).some((l) => l && (cellOf(byId.get(l.id)) === cellOf(p)) === there);
  const from = walk.photos.find((p) => has(p, true) && has(p, false));
  const there = Object.values(from.links).find((l) => l && cellOf(byId.get(l.id)) !== cellOf(from));
  const { page, go } = await open(`#/${encodeURIComponent(from.id)}`);
  const letGo = await hold(page, `walk/${cellOf(byId.get(there.id))}`, { stall: true });
  await go();
  await page.waitForSelector('.onward');
  await page.focus('.onward');
  const [way, before] = await page.evaluate(() => [document.activeElement.dataset.way, document.querySelectorAll('.onward').length]);
  letGo();
  const more = await until(page, (k) => document.querySelectorAll('.onward').length > k, before);
  check(more && (await page.evaluate(() => document.activeElement.dataset.way)) === way, 'the way in focus stays so when the others come');
  await page.close();
}
{
  const start = index.start;
  const { page, go } = await open('');
  await hold(page, `walk/${cellOf(byId.get(start))}`, { fail: 1 });
  await go();
  await page.waitForSelector('#map canvas');
  await page.click('#start');
  await page.waitForTimeout(500);
  const said = await page.evaluate(() => [document.getElementById('welcome').hidden, document.getElementById('welcome-text').textContent]);
  check(!said[0] && said[1].includes("n'ont pas pu être chargées"), 'a walk that cannot begin says so, the welcome kept');
  await page.click('#start');
  check(await until(page, () => !document.getElementById('walk').hidden), 'and begins once it can');
  await page.close();
}
for (const [how, wait] of [['abort', 30], ['never answered', 60]]) {
  // our copy of a panorama not to be had: its original, at Panoramax, under the page's own policy
  const nearest = (at) => scene.panoramas.reduce((a, b) => (near([at.lon, at.lat], a) <= near([at.lon, at.lat], b) ? a : b));
  const copied = scene.panoramas.find((p) => !p.image.startsWith('https://') && nearest(rounded(p)) === p);
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' });
  page.on('pageerror', (e) => errors.push(e.message));
  let [asked, original] = [0, 0];
  page.on('response', (r) => r.ok() && r.request().redirectedFrom()?.url().endsWith(`/api/pictures/${copied.id}/sd.jpg`) && original++);
  await page.route(`**/panoramas/${copied.id}.jpg`, (route) => (asked++, how === 'abort' ? route.abort() : undefined));
  await page.goto(`${base}3d.html${street(copied)}`);
  for (let k = 0; k < wait * 10 && !(await page.evaluate(() => window.ready)); k++) await page.waitForTimeout(100);
  const shown = await page.evaluate(() => window.ready && document.getElementById('notice').hidden && !document.getElementById('failed'));
  check(asked && original && shown, `a panorama whose copy is not to be had (${how}) is shown from its original`);
  await page.close();
}
{
  // the site put online again: the file of where one goes has another name, the index says so
  const { page, go } = await open(`3d.html${street(edge)}`);
  let online = false;
  const cell = cellOf(far);
  await page.route('**/data/index.json', async (route) => {
    const found = await (await route.fetch()).json();
    if (!online) found.files.scene[cell] = 'before';
    await route.fulfill({ json: found });
  });
  await page.route(`**/data/scene/${cell}.before.json`, (route) => route.fulfill({ status: 404 }));
  await go();
  await until(page, () => window.ready);
  await page.evaluate(() => (window.opened = true));
  online = true;
  await goTo(page, far);
  check(await until(page, () => window.ready && !window.opened), 'a page of an older version starts again');
  await page.waitForTimeout(800);
  check(near(await whereNow(page), far) < 1, 'and where one was going');
  await page.close();
}
check(!errors.length, `no script error ${errors.slice(0, 3).join(' | ')}`);
await browser.close();
process.exit(failures() ? 1 : 0);
