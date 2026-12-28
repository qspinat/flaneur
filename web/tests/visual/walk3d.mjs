// The 3D walk checked in a browser, on the built site with its security policy: photos laid in
// a panorama where the pipeline puts them (a checkerboard registered on a leaning panorama, see
// alignment_fixture.py, or four of them over each other, a home and copies: prints_fixture.py;
// the page's view against the pipeline's drawing, each board within 2 px, in the same order,
// cut to its plate (its margin and label never drawn, a flipped one too), its edge soft as
// the pipeline's), no script
// error, nothing refused, the credits, a click on the photo opening its card (saying how sure its
// placement is), a step forward, a photo taken near that the street does not show among the
// photos here (a click shows it, the view turned its way).
// Usage: node tests/visual/walk3d.mjs <base-url> <fixture-folder> [screenshot-folder]
import { chromium, firefox } from 'playwright';
import { cellOf } from '../../src/data.ts';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const [base, fixtures, out = fixtures] = process.argv.slice(2);
const fixture = JSON.parse(readFileSync(`${fixtures}/fixture.json`, 'utf8'));
const engine = process.env.BROWSER === 'firefox' ? firefox : chromium;
const browser = await engine.launch(engine === chromium ? { args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] } : {});
const page = await browser.newPage({ viewport: { width: 640, height: 640 } });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.addInitScript(() => {
  window.__refused = [];
  document.addEventListener('securitypolicyviolation', (e) => window.__refused.push(`${e.violatedDirective} ${e.blockedURI}`));
});
// the test photos, laid in the scene as the export would (nothing written in the site's data):
// in the cell of the panorama they lie in; and in the index, which says which
const { grid } = await (await fetch(`${base}data/index.json`)).json();
const at = cellOf(grid, fixture);
const near = { id: 'test:strip', lon: fixture.lon, lat: fixture.lat, heading: 200, years: [1901, 1901] };
await page.route('**/data/index.json', async (route) => {
  const index = await (await route.fetch()).json();
  index.files.walk[at] ??= 'none'; // no photo of the walk there yet
  for (const { id } of fixture.photos) index.photos.push([id, fixture.lon, fixture.lat, 0, 1900, 1900, at]);
  index.photos.push([near.id, near.lon, near.lat, near.heading, ...near.years, null]);
  await route.fulfill({ json: index });
});
await page.route(`**/data/scene/${at}.*.json`, async (route) => {
  const scene = await (await route.fetch()).json();
  const home = scene.panoramas.find((p) => p.id === fixture.panorama);
  home.image = `panoramas/${fixture.panorama}.jpg`;
  for (const { id, image, shown, plate, label, flipped } of fixture.photos) {
    // one whose home is elsewhere (a copy): no such panorama, as when its cell is not loaded
    scene.photos.push({ id, title: 'Damier', years: [1900, 1900], credit: 'Essai', images: { 960: `photos/test-${image}` }, flipped, shown, plate, label, status: 'automatic', unchecked_area: true, proposed_marks: false });
  }
  await route.fulfill({ json: scene });
});
// a photo of the walk taken where the test photos are, that the street does not show
await page.route(`**/data/walk/${at}.*.json`, async (route) => {
  const found = await route.fetch();
  const walk = found.ok() ? await found.json() : { photos: [] };
  walk.photos.push({
    ...near, title: "Essai d'ici", caption: null, photographer: 'Essai', credit: 'Essai', record_url: null, street: null, arrondissement: null,
    images: { 960: 'photos/test-board.png' }, today: null, links: {}, eras: [], in_3d: false, no_3d: false, flipped: false, aspect: null,
  });
  await route.fulfill({ json: walk });
});
await page.route(`**/data/panoramas/${fixture.panorama}.jpg`, (route) => route.fulfill({ path: `${fixtures}/panorama.jpg` }));
await page.route('**/data/photos/test-*.png', (route) => route.fulfill({ path: `${fixtures}/${new URL(route.request().url()).pathname.split('/test-').pop()}` }));

let failed = 0;
const check = (ok, what) => {
  console.log(`${ok ? 'ok ' : 'NOT'} ${what}`);
  if (!ok) failed++;
};

await page.goto(`${base}3d.html#photo=${encodeURIComponent(fixture.photos[0].id)},1850-2026`); // as the photo walk's "En 3D" opens it
// the policy blocks waitForFunction's evaluation: evaluate is not, polled
const ready = async () => {
  for (let i = 0; i < 100 && !(await page.evaluate(() => window.ready)); i++) await page.waitForTimeout(100);
  await page.waitForLoadState('networkidle'); // the photo's image too
};
await ready();
await page.locator('#fade').fill('100'); // the photo at full strength, as the pipeline draws it
await page.evaluate(() => document.querySelectorAll('body > :not(#view)').forEach((e) => (e.style.visibility = 'hidden')));
await page.waitForTimeout(800);
await page.screenshot({ path: `${out}/walk3d-shown.png` });
const python = process.env.PYTHON ?? '../pipeline/.venv/bin/python'; // the pipeline's, with OpenCV
const measured = JSON.parse(execFileSync(python, ['-c', `
import cv2, json, numpy as np, sys
colours = {"red": (2, 0, 1), "green": (1, 0, 2), "blue": (0, 1, 2)}  # strong, and both weak
def mask(im, colour):
    im = im.astype(int)
    if colour == "yellow":
        return ((im[:,:,2] > 200) & (im[:,:,1] > 200) & (im[:,:,0] < 90)).astype(np.float32)
    strong, a, b = colours[colour]
    return ((im[:,:,strong] > 150) & (im[:,:,a] < 90) & (im[:,:,b] < 90)).astype(np.float32)
expected, hard, shown = (cv2.imread(f) for f in sys.argv[1:4])
found = {}
for colour in sys.argv[4].split(","):
    a, b = mask(expected, colour), mask(shown, colour)
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    both, either = ((a > 0) & (b > 0)).sum(), ((a > 0) | (b > 0)).sum()
    found[colour] = [round(float(both / max(1, either)), 3), round(abs(dx), 2), round(abs(dy), 2), int(b.sum())]
hidden = lambda im: int(((im[:,:,2] > 200) & (im[:,:,0] > 200) & (im[:,:,1] < 90)).sum())
found["hidden"] = [hidden(expected), hidden(shown)]  # a scan's margin, a label: magenta
band = np.abs(expected.astype(int) - hard.astype(int)).sum(axis=2) > 30  # where the edge is soft
off = lambda im: float(np.abs(shown.astype(int) - im.astype(int))[band].mean())
found["edge"] = [int(band.sum()), round(off(expected), 1), round(off(hard), 1)]
print(json.dumps(found))
`, `${fixtures}/expected.png`, `${fixtures}/expected_hard.png`, `${out}/walk3d-shown.png`, fixture.photos.map((p) => p.colour).join(',')]).toString());
for (const { colour } of fixture.photos) {
  const [overlap, dx, dy, pixels] = measured[colour];
  console.log(`${colour}: overlap ${overlap}, shift ${dx} px, ${dy} px (${pixels} pixels shown)`);
  // a shift means something only where the boards overlap; drawn in another order, the
  // boards under others show where they should not: the overlap falls
  check(pixels > 1000 && overlap >= 0.6 && Math.hypot(dx, dy) <= 2, `the ${colour} photo lies where the pipeline puts it, in its order (within 2 px)`);
}
const [hiddenThere, hiddenHere] = measured.hidden;
check(hiddenThere === 0 && hiddenHere < 20, `no margin nor label drawn (${hiddenHere} pixels shown)`);
const [band, soft, hard] = measured.edge;
console.log(`edge: ${band} pixels, off the soft drawing by ${soft}, off the hard one by ${hard}`);
check(band > 200 && soft < hard, 'the photos\' edges are soft as the pipeline draws them');

await page.evaluate(() => document.querySelectorAll('body > *').forEach((e) => (e.style.visibility = '')));
const credits = await page.locator('#credits-list').textContent(); // folded away: its text still
check(credits.includes("Rue d'aujourd'hui") && credits.includes('Essai'), 'today and the photo are credited');
await page.mouse.click(320, 300); // on the board
await page.waitForTimeout(500);
check(await page.locator('#card').isVisible(), 'a click on the photo opens its card');
const said = await page.locator('#card-status').textContent();
check(
  said === "Placement automatique, pas encore vérifié. La méthode n'est pas encore contrôlée dans ce quartier.",
  `its card says how sure its placement is (${said})`,
);
await page.screenshot({ path: `${out}/walk3d-card.png` });
const before = await page.evaluate(() => location.hash);
await page.keyboard.press('Escape');
await page.evaluate(() => (window.ready = false));
await page.keyboard.press('ArrowUp');
await ready();
await page.waitForTimeout(500); // the link is written once the view rests
check((await page.evaluate(() => location.hash)) !== before, 'a step forward goes to the next panorama');
const print = page.locator('#here-prints .here-print[aria-label^="Essai d\'ici, 1901"]');
check((await print.count()) === 1, 'a photo taken near that the street does not show is among the photos here');
await print.click();
const heading = async () => Number((await page.evaluate(() => location.hash)).split(',')[2]);
for (let i = 0; i < 50 && Math.abs((await heading()) - 200) > 2; i++) await page.waitForTimeout(100); // the view turned, then its link written
check(
  (await page.locator('#here-title').textContent()) === "Essai d'ici" && Math.abs((await heading()) - 200) <= 2,
  `a click on it shows it large, the view turned the way its camera looked (${await heading()}°)`,
);
await page.screenshot({ path: `${out}/walk3d-here.png` });
await page.keyboard.press('Escape');
check(!(await page.locator('#here-card').isVisible()), 'Escape puts it away');
// a panorama that cannot be loaded: one stays where one stood, told so
await page.route(/panoramax|\/data\/panoramas\//, (route) => route.abort());
await page.evaluate(() => (window.ready = false));
const stood = await page.evaluate(() => location.hash);
await page.evaluate((f) => (location.hash = `#${(f.lon + 0.002).toFixed(5)},${f.lat.toFixed(5)},0,1850-2026`), fixture); // a panorama 150 m east
await ready();
await page.waitForTimeout(500);
await page.waitForTimeout(500); // the link written again where one stood
check((await page.locator('#notice').isVisible()) && (await page.evaluate(() => location.hash)) === stood, 'a view that cannot be loaded leaves one where one stood, told so');
check(!(await page.evaluate(() => window.__refused)).length, `nothing refused by the policy ${JSON.stringify(await page.evaluate(() => window.__refused))}`);
check(!errors.length, `no script error ${errors.join(' | ')}`);
await browser.close();
process.exit(failed ? 1 : 0);
