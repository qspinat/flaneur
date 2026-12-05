// The placing page checked in a browser: with no proposal it opens on points without sending
// the user away from them, placing by points never saves the proposal the user set out to
// correct, and a photo said near opens with match's pairs laid. Against `flaneur placer --no-live --answers <trial file>` running (the proposal laid
// in by the check, the answers counted as they are sent).
// Usage: node tests/visual/placing.mjs [page-url] <folder>/fixture.json (alignment_fixture.py's)
import { chromium } from 'playwright';
import { readFileSync } from 'node:fs';

const [url = 'http://127.0.0.1:8772/', fixture] = process.argv.slice(2);
const registration = JSON.parse(readFileSync(fixture, 'utf8')).photos[0].shown[0].registration;
const browser = await chromium.launch();
/** A page whose queue's photo `edit` changes (by default, no pairs offered: a photo said near
 *  opens with them, checked last). */
const pageWith = async (edit = (head) => { delete head.offer; }) => {
  const opened = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await opened.route('**/api/queue', async (route) => {
    const queued = await (await route.fetch()).json();
    if (queued.photo) await edit(queued.photo, opened);
    return route.fulfill({ json: queued });
  });
  return opened;
};
const plainPage = () => pageWith();
const page = await plainPage();
const answers = [];
let failed = 0;
const check = (ok, what) => {
  console.log(`${ok ? 'ok ' : 'NOT'} ${what}`);
  if (!ok) failed++;
};
/** Until a picture of `on` is there: a click in it before then would land in nothing (the
 *  server cuts views on demand, slowly when its cache is cold). */
const loaded = (on, selector) => on.waitForFunction(
  (s) => { const image = document.querySelector(s); return image.complete && image.naturalWidth > 0; },
  selector, { timeout: 120000 }).then(() => true, () => false);
/** Until `condition` holds (what the page asked of the server): whether it did within `ms`. */
const until = async (condition, ms = 30000) => {
  const start = Date.now();
  while (!condition() && Date.now() - start < ms) await new Promise((r) => setTimeout(r, 100));
  return condition();
};
/** Until the page shows `selector` (`count` of them): whether it did, a check reporting it. */
const shows = (on, selector, count = 1) => on.waitForFunction(
  ([s, n]) => document.querySelectorAll(s).length >= n, [selector, count], { timeout: 30000 },
).then(() => true, () => false);
await page.route('**/api/answer', (route) => {
  answers.push(JSON.parse(route.request().postData()));
  return route.fulfill({ json: {} });
});
await page.route('**/api/composite', (route) => route.fulfill({ status: 204, body: '' }));

// no proposal: the page opens on points, and does not ask for the key that leaves them
await page.route('**/api/proposal/**', (route) => route.fulfill({ json: null }));
await page.goto(url);
check(await page.locator('#pair.on').waitFor({ timeout: 15000 }).then(() => true, () => false),
  'with no proposal, the page opens on points');
const told = await page.textContent('#message');
check(!told.includes('F pour'), `and does not send the user away from them (« ${told} »)`);
check(await page.locator('#fade').isDisabled(), 'and its slider says there is nothing to fade yet');
check((await page.textContent('#plaque-title')).includes('points'), 'the plaque says the photo is being placed by points');
const keepButton = page.locator('#actions button.main');
check(await keepButton.isDisabled() && (await keepButton.getAttribute('title')).includes('paires'),
  'the keep button waits for the pairs, and says so');
await page.unroute('**/api/proposal/**');

// every panorama offers a proposal (as matching would), on the photo shown
await page.route('**/api/proposal/**', (route) => {
  const panorama = decodeURIComponent(route.request().url().split('/').pop());
  return route.fulfill({ json: { registration: { ...registration, panorama }, carried_from: null } });
});
await page.goto(url);
await page.waitForFunction(() => typeof photo !== 'undefined' && photo && proposal, null, { timeout: 30000 });
await page.keyboard.press('f'); // the proposal looks wrong: place it by points
await page.locator('#pair.on').waitFor();
check(await loaded(page, '#photo') && await loaded(page, '#view'), 'on points, the photo and the view come');
const photo = await page.locator('#photo').boundingBox();
const view = await page.locator('#view').boundingBox();
const clickPairs = async (points) => {  // each point in the photo, then the same in the view
  for (const [x, y] of points) {
    await page.mouse.click(photo.x + x * photo.width, photo.y + y * photo.height);
    await page.mouse.click(view.x + x * view.width, view.y + y * view.height);
  }
};
await clickPairs([[0.1, 0.1]]);
await page.keyboard.press('Enter'); // one pair only
await page.waitForTimeout(800);
check(answers.length === 0, `one pair and Entrée save nothing (${answers.map((a) => a.answer)})`);
check((await page.textContent('#message')).includes('paires'), 'the page says pairs are missing');

// zoomed in, a pair's dots keep their size on screen
await page.mouse.move(photo.x + photo.width / 2, photo.y + photo.height / 2);
await page.mouse.wheel(0, -600);
await page.waitForTimeout(300);
const dot = await page.locator('#photo-stage .dot').first().boundingBox();
check(Math.abs(dot.width - 20) < 1, `zoomed in, a dot keeps its size (${dot.width.toFixed(1)} px)`);
await page.locator('#photo-box').dispatchEvent('dblclick'); // back to the whole photo, no click on it
await page.waitForTimeout(300);

// two more that the server will not fit: Entrée gives its reason, not a count already reached
await page.route('**/api/fit', (route) => route.fulfill({ status: 400, body: 'points trop groupés' }));
await clickPairs([[0.9, 0.1], [0.5, 0.8]]);
await page.waitForTimeout(800);
await page.locator('#message').evaluate((m) => { m.textContent = ''; }); // as if read and gone
await page.keyboard.press('Enter');
await page.waitForTimeout(800);
const reason = await page.textContent('#message');
check(answers.length === 0 && reason.includes('groupés'), `refused pairs and Entrée give the reason (« ${reason} »)`);

// one pair more that breaks the fit: the page says how to take it back
await clickPairs([[0.3, 0.6]]);
await page.waitForTimeout(800);
const back = await page.textContent('#message');
check(back.includes('⌫'), `a pair more refused says ⌫ takes it back (« ${back} »)`);

// parallax: the toggle refits the pairs by where the photographer stood
/** A page opened on points (no proposal), and a way to click pairs in it. */
async function onPoints(routes) {
  const opened = await plainPage();
  await opened.route('**/api/proposal/**', (route) => route.fulfill({ json: null }));
  for (const [path, handle] of Object.entries(routes)) await opened.route(path, handle);
  await opened.goto(url);
  await opened.locator('#pair.on').waitFor({ timeout: 15000 });
  check(await loaded(opened, '#photo') && await loaded(opened, '#view'), 'a page opened on points shows the photo and the view');
  const click = async (points) => {  // where the pictures stand now (a third one moves them)
    const shot = await opened.locator('#photo').boundingBox(), seen = await opened.locator('#view').boundingBox();
    for (const [x, y] of points) {
      await opened.mouse.click(shot.x + x * shot.width, shot.y + y * shot.height);
      await opened.mouse.click(seen.x + x * seen.width, seen.y + y * seen.height);
    }
  };
  return [opened, click];
}

const SIX = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7], [0.3, 0.5], [0.7, 0.6], [0.4, 0.3]];
const JPEG = { contentType: 'image/jpeg', body: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) };  // a picture
const CENTRE = [2.3459, 48.8518];  // the map's, when a test needs a spot
/** Walls around a spot, as /api/depth sends them: one fitted, one drawn here, BD TOPO's facade. */
const wallsAround = (lon, lat, panorama, neighbour, place) => {
  const at = (east, north) => [lon + east / (111320 * Math.cos(lat * Math.PI / 180)), lat + north / 111320];
  return { details: 900, ground: 0, neighbours: [neighbour], best: neighbour, why: '',
    candidates: [{ id: neighbour, metres: 4.2, fixed: true, at: place ?? at(4, 0) }],
    walls: [{ a: at(-6, 0), b: at(-6, 30), top: 12, made: 'fitted', at: '', mine: null },
            { a: at(6, 0), b: at(6, 30), top: 20, made: 'drawn', at: panorama, mine: 0 }],
    segments: [[at(-12, -5), at(-12, 35)]],
    mine: { drawn: [{ a: at(6, 0), b: at(6, 30), top: null }], removed: [] } };
};
const asked = { depth: [], parallax: [], flatLaid: 0, answer: null, epipolar: 0, second: null, walls: [], tint: 0 };
/** /api/parallax's answer to `body`: the photographer at `at`, every pair with a depth. */
const parallaxReply = (body, at, errors = Array(body.photo_px.length).fill(0.001)) => {
  const n = body.photo_px.length;
  return { json: {
    registration: { ...registration, panorama: body.panorama }, ...at, height_above_ground: 1.6, heading: 120,
    standing: { position: [0, 0, 0], turn: [0, 0, 0], focal: 500, shift: [0, 0], size: [600, 800] },
    used: Array(n).fill(true), metres: Array(n).fill(12), source: Array(n).fill('wall'),
    neighbours: [here?.neighbour ?? 'x'], chosen: null, errors,
    held_out: { flat: Array(n).fill(0.04), parallax: Array(n).fill(0.01) } } };
};
/** A wall as /api/wallsview draws it over the view. */
const wallsView = (route) => route.fulfill({ json: { walls: [
  { i: 0, made: 'fitted', foot: [[100, 900], [500, 800]], top: [[100, 300], [500, 400]] }] } });
/** How many lines are drawn over a page's view (the walls in it). */
const overView = (opened) => opened.locator('#view-stage .in-view polyline').count();
let stood = null, here = null;
let echo = false;  // the walls saved sent back as the panorama's own (for undo: each state its own)
const walls = (record) => (route) => {
  const body = route.request().postDataJSON();
  record.push(body);
  const json = wallsAround(here.lon, here.lat, body.panorama, here.neighbour, here.at);
  if (echo && body.drawn) json.mine = { drawn: body.drawn, removed: body.removed };  // as saved
  return route.fulfill({ json });
};
const [deep, pairsAt] = await onPoints({
  '**/api/depth': walls(asked.depth),
  '**/api/walls': walls(asked.walls),
  '**/api/parallax': (route) => {
    const body = route.request().postDataJSON();
    asked.parallax.push(body);
    stood = { lon: body.lon + 0.00004, lat: body.lat - 0.00002 };
    const n = body.photo_px.length;
    return route.fulfill(parallaxReply(body, stood, [0.005, 0.02, 0.05, ...Array(n).fill(0.001)].slice(0, n)));
  },
  '**/api/epipolar': (route) => { asked.epipolar++; return route.fulfill({ json: { line: [[100, 600], [700, 640], [1200, 700]] } }); },
  '**/api/second': (route) => { asked.second = route.request().postDataJSON(); return route.fulfill({ json: { metres: 14.2 } }); },
  '**/api/depthview': (route) => { asked.tint++; return route.fulfill(JPEG); },
  '**/api/wallsview': wallsView,
  '**/api/composite': (route) => {
    const body = route.request().postDataJSON();
    if (body.registration && !body.standing) asked.flatLaid++;  // as the walk draws it
    return route.fulfill(JPEG);
  },
  '**/api/answer': (route) => { asked.answer = route.request().postDataJSON(); return route.fulfill({ json: {} }); },
});
here = await deep.evaluate(() => ({ lon: near[at].lon, lat: near[at].lat, id: near[at].id,
                                     neighbour: (near[1] ?? near[0]).id, at: [(near[1] ?? near[0]).lon, (near[1] ?? near[0]).lat] }));
/** Where a point ([lon, lat]) of the map is on the screen. */
const onScreen = (point) => deep.evaluate((p) => {
  const at = map.project(p), box = map.getCanvas().getBoundingClientRect();
  return [box.left + at.x, box.top + at.y];
}, point);
const clickMap = async (point, key) => {
  const [x, y] = await onScreen(point);
  if (key) await deep.keyboard.down(key);
  await deep.mouse.click(x, y);
  if (key) await deep.keyboard.up(key);
  await deep.waitForTimeout(700);
};
await deep.keyboard.press('p');
await deep.waitForTimeout(800);
check(asked.depth.length === 1, `the toggle makes the panorama's walls ahead (${asked.depth.length})`);
const drawn = await deep.evaluate(() => [map.getSource('walls').serialize().data.features.length,
                                         map.getSource('segments').serialize().data.features.length]);
check(drawn[0] === 2 && drawn[1] === 1, `the walls and BD TOPO's facades are drawn on the map (${drawn})`);
await deep.waitForTimeout(300);
const overlaid = await overView(deep);
check(overlaid >= 3, `the walls are drawn over the view too: foot, top, ends (${overlaid})`);
check(!(await deep.locator('#third-box').isVisible()), 'pairing keeps two large pictures: the photo and the view');
asked.flatLaid = 0;  // those laid on opening aside: the fit's own
await pairsAt(SIX);
check(await until(() => asked.parallax.length > 0 && asked.flatLaid > 0), `six pairs refit by parallax, the photo laid flat as the walk draws it (${asked.parallax.length}, ${asked.flatLaid})`);
await shows(deep, '#strip button.wall', 6);  // the plates drawn from the answer
check((await deep.locator('#view-stage .dot.off').count()) >= 1, 'a pair far from the fit shows on its dot');
check((await deep.locator('#strip button.wall').count()) === 6, 'each pair\'s plate says its depth came from a wall');
await deep.locator('#strip button').nth(5).click();  // pair 6: its depth by the neighbour's view
await deep.locator('#third-box').waitFor();
check(await loaded(deep, '#third'), 'the neighbour\'s view comes');
check(await deep.locator('#third-box').isVisible() && !(await deep.locator('#photo-box').isVisible()),
  'a pair\'s plate shows the neighbour\'s view in the photo\'s place');
check(asked.epipolar > 0 && (await deep.locator('#line').getAttribute('points')).length > 0,
  `the pair's line is drawn in the neighbour's view (${asked.epipolar})`);
const third = await deep.locator('#third').boundingBox();
const refits = asked.parallax.length;
await deep.mouse.click(third.x + third.width * 0.5, third.y + third.height * 0.5);
await until(() => asked.second !== null && asked.parallax.length > refits);
await shows(deep, '#view-stage .dot.click');
check(asked.second?.neighbour === here.neighbour && asked.second?.neighbour_px?.length === 2,
  'a click in the neighbour\'s view asks the last pair\'s depth there');
check((await deep.locator('#view-stage .dot.click').count()) === 1, 'that pair\'s dot says its depth came from a second click');
check(await deep.locator('#photo-box').isVisible(), 'and the photo comes back');
check(asked.parallax.at(-1).second_clicks?.[5]?.neighbour === here.neighbour, 'the parallax fit is made again with the second click');
await deep.locator('#tab-neighbours').click();
check(await deep.locator(`#nb-${here.neighbour}`).isChecked(), 'the neighbour used is ticked in the list');
check((await deep.textContent('#mapmode')).includes('voisin'), 'the neighbours tool says a click on the map takes or leaves one');
await deep.locator('#neighbours li').first().hover();
check(await deep.evaluate(() => hovered) === here.neighbour && (await deep.locator('#neighbours li.hover').count()) === 1
  && (await deep.evaluate(() => map.queryRenderedFeatures({ layers: ['candidate-hover'] }).length)) === 1,
  'a neighbour pointed at in the list is haloed on the map');
const candidateAt = await deep.evaluate(() => scene.candidates[0].at);
await clickMap(candidateAt);
check(!(await deep.locator(`#nb-${here.neighbour}`).isChecked()) && !(await deep.locator('#apply-neighbours').isDisabled()),
  'a neighbour clicked on the map is left out of the draft, to apply');
await clickMap(candidateAt);  // taken again: as the walls stand
check(await deep.locator(`#nb-${here.neighbour}`).isChecked() && await deep.locator('#apply-neighbours').isDisabled(),
  'clicked again, it is taken back');
const pairsBefore = await deep.evaluate(() => pairs.length);
await clickMap([here.lon, here.lat]);  // the panorama shown itself: not a neighbour to take
check(await deep.evaluate(() => pairs.length) === pairsBefore && await deep.evaluate(() => near[at].id) === here.id,
  'with the neighbours tool, a click off the neighbours leaves the pairs and the panorama as they are');
const asking = asked.depth.length;
await deep.locator(`#nb-${here.neighbour}`).uncheck();
await deep.waitForTimeout(500);
check(asked.depth.length === asking, 'a neighbour unticked waits for the choice to be applied');
await deep.locator('#apply-neighbours').click();
await deep.waitForTimeout(700);
check(Array.isArray(asked.depth.at(-1).neighbours) && !asked.depth.at(-1).neighbours.includes(here.neighbour),
  `the choice applied leaves it out of the walls (${JSON.stringify(asked.depth.at(-1).neighbours)})`);
check(await deep.locator('#depth').isVisible(), 'and the panel stays, with no neighbour left');
// (the fixture offers one panorama only: taken again, as one just ticked would be)
await deep.locator(`#nb-${here.neighbour}`).check();
await Promise.all([deep.waitForResponse((r) => r.url().endsWith('/api/depth'), { timeout: 120000 }),
  deep.locator('#apply-neighbours').click()]);
await deep.waitForTimeout(300);
await deep.locator('#strip button').nth(0).click();
await deep.waitForTimeout(500);
check((await deep.locator('#third').getAttribute('src')).includes(`/view/${here.neighbour}?`),
  'the neighbour just taken is the one a plate opens');
await deep.keyboard.press('Escape');
await deep.locator('#automatic').click();
await deep.waitForTimeout(700);
check(asked.depth.at(-1).neighbours === undefined, 'the automatic choice comes back with its button');
const automatic = asked.depth.length;
await deep.locator(`#nb-${here.neighbour}`).uncheck();
await deep.locator('#automatic').click();
await deep.waitForTimeout(500);
check(asked.depth.length === automatic && await deep.locator(`#nb-${here.neighbour}`).isChecked()
  && await deep.locator('#apply-neighbours').isDisabled(), 'a draft dropped by the automatic choice asks nothing again');
await deep.locator('#tab-walls').click();
check((await deep.textContent('#mapmode')).includes('choisir'), 'the walls tool says a click chooses a wall');
await deep.locator('#draw-walls').click();
const metres = (east, north) => [here.lon + east / (111320 * Math.cos(here.lat * Math.PI / 180)), here.lat + north / 111320];
await clickMap(metres(-15, -10)); await clickMap(metres(-15, 10));
check(asked.walls.at(-1)?.drawn?.length === 2 && asked.walls.at(-1).removed.length === 0,
  `a wall drawn in two clicks on the map is saved with the panorama's own (${asked.walls.at(-1)?.drawn?.length})`);
await deep.locator('#draw-walls').click();  // drawing done: a click chooses again
const before = asked.walls.length;
await clickMap(metres(-12, 25));  // BD TOPO's facade, grey, away from the walls
check(asked.walls.length === before + 1 && asked.walls.at(-1).drawn.length === 2,
  'a BD TOPO facade clicked is saved as a wall drawn here');
await clickMap(metres(-6, 15));  // the fitted wall
check(await deep.locator('#chosen-wall').isVisible(), 'a wall chosen shows what it is and how to remove it');
await deep.locator('#remove-wall').click();
await deep.waitForTimeout(700);
check(asked.walls.at(-1)?.removed?.length === 1, `a fitted wall chosen and ⌫ is saved as removed here (${asked.walls.at(-1)?.removed?.length})`);
await clickMap(metres(6, 15));  // the wall drawn here
const end = await deep.locator('.wall-end').first().boundingBox();
await deep.mouse.move(end.x + end.width / 2, end.y + end.height / 2);
await deep.mouse.down(); await deep.mouse.move(end.x + 40, end.y + 10, { steps: 5 }); await deep.mouse.up();
await deep.waitForTimeout(700);
const moved = asked.walls.at(-1);
check(moved?.drawn?.length === 1 && moved.drawn[0].a[0] !== wallsAround(here.lon, here.lat, '', '').mine.drawn[0].a[0],
  'dragging an end of a wall drawn here moves it');
check(await deep.locator('.wall-end').count() === 2, 'and it stays chosen, its ends to drag again');
check(await deep.evaluate(() => document.body.classList.contains('room')) && (await deep.textContent('#plaque-title')).includes('mur'),
  'the walls tool opens the depth room, the plaque saying a wall is chosen');
/** Where a point of the view (its 1280-wide drawing) is on the screen. */
const inViewAt = async ([x, y]) => {
  const box = await deep.locator('#view-stage svg.in-view').boundingBox();
  return [box.x + x / 1280 * box.width, box.y + y / 1280 * box.height];
};
const [rx, ry] = await inViewAt([300, 350]);  // on the fitted wall's top, as the view draws it
await deep.mouse.click(rx, ry);
check(await deep.evaluate(() => selected) === 0, 'a wall clicked in the view is chosen');
const pairsBeforeRoof = await deep.evaluate(() => pairs.length), beforeRoof = asked.walls.at(-1);
const mineBefore = await deep.evaluate(() => JSON.stringify([scene.mine.drawn, scene.mine.removed]));
echo = true;
await deep.mouse.click(rx, ry);  // a click on its top, no drag: no height saved
await deep.waitForTimeout(400);
check(asked.walls.at(-1) === beforeRoof, 'a click on a wall\'s top, without dragging, saves nothing');
const [, upTo] = await inViewAt([300, 200]);
await deep.mouse.move(rx, ry); await deep.mouse.down(); await deep.mouse.move(rx, upTo, { steps: 6 }); await deep.mouse.up();
await deep.waitForTimeout(700);
const roofed = asked.walls.at(-1);
check(roofed?.drawn?.some((w) => Math.abs(w.top - 15) < 1e-6) && roofed.removed.length === 1
  && await deep.evaluate(() => pairs.length) === pairsBeforeRoof,
  `dragging its top in the view saves its height, as a wall drawn here (${JSON.stringify(roofed?.drawn?.map((w) => w.top))})`);
await deep.locator('#actions button', { hasText: 'Annuler' }).click();
await deep.waitForTimeout(700);
const undone = asked.walls.at(-1);
check(JSON.stringify([undone?.drawn, undone?.removed]) === mineBefore && undone.drawn.length !== roofed.drawn.length,
  'undo saves the walls exactly as they stood before the last change');
echo = false;
await deep.keyboard.press('Escape');
check(!(await deep.evaluate(() => document.body.classList.contains('room'))) && await deep.evaluate(() => tool) === null,
  'Échap leaves the depth room');
await deep.keyboard.press('w');  // the walls tool again, put away below
await deep.locator('#tab-walls').click();  // the tool put away
await deep.locator('#tint').check();
await deep.waitForTimeout(600);
check(asked.tint > 0, 'the tint box shows the view tinted by depth');
const plates = await deep.locator('#strip button').count();
check(plates === 6, `the strip shows the six pairs (${plates})`);
await deep.locator('#strip button').nth(2).click();
check((await deep.textContent('#third-label')).includes('Paire 3'), 'a plate clicked aims the next click beside at its pair');
await deep.keyboard.press('Escape');
check(await deep.locator('#photo-box').isVisible(), 'Échap brings the photo back');
await deep.locator('#tint').uncheck();
await deep.waitForTimeout(1500);  // the view itself again
await deep.screenshot({ path: 'screenshots/placing-walls.png' });
check(!(await deep.locator('#stood-ok').count()), 'no camera standing offered: the photo is laid flat, as the walk draws it');
await deep.keyboard.press('Enter');
await deep.waitForTimeout(800);
const sent = asked.answer || {};
check(sent.parallax && sent.parallax.lon !== stood.lon && sent.pairs?.photo_px?.length === 6
  && sent.pairs?.second_clicks?.[5]?.neighbour === here.neighbour,
  `Entrée keeps the pairs, their second clicks and the pin the parallax fit started from (${JSON.stringify(sent.parallax)})`);

// parallax refused (too few pairs with depth): the flat fit meanwhile, so the photo can be kept
const [flatPage, flatPairs] = await onPoints({
  '**/api/depth': (route) => route.fulfill({ json: { ...wallsAround(...CENTRE, 'x', 'y'), neighbours: [] } }),
  '**/api/parallax': (route) => route.fulfill({ status: 400, body: 'il faut au moins 6 paires avec une profondeur' }),
});
await flatPage.keyboard.press('p');
await flatPage.waitForTimeout(300);
await flatPairs(SIX);
await flatPage.waitForTimeout(1500);
const flatSaid = await flatPage.textContent('#message');
check(flatSaid.includes('à plat') && (await flatPage.evaluate(() => !!proposal)), `parallax refused falls back to the flat fit (« ${flatSaid} »)`);

// a panorama COLMAP did not place: the page says so, and offers the nearest one placed
const [unsure] = await onPoints({
  '**/api/near**': async (route) => {
    const found = await (await route.fetch()).json();
    return route.fulfill({ json: found.map((p, i) => ({ ...p, fixed: i > 0 })) });
  },
  '**/api/depth': (route) => route.fulfill({ json: wallsAround(...CENTRE, 'x', 'y') }),
});
await unsure.keyboard.press('p');
await unsure.waitForTimeout(600);
const doubt = await unsure.textContent('#message');
check(doubt.includes('COLMAP'), `a panorama COLMAP did not place says its depth is unsure (« ${doubt} »)`);

// walls asked at one panorama, coming after the page went to the next: not taken for its own
let slow = true;
const [late] = await onPoints({
  '**/api/depth': async (route) => {
    const first = slow;
    slow = false;
    if (first) await new Promise((done) => setTimeout(done, 2500));
    return route.fulfill({ json: { ...wallsAround(...CENTRE, 'x', 'y'), details: first ? 111 : 222 } });
  },
});
await late.keyboard.press('p');  // the walls asked here: slow
await late.waitForTimeout(300);
await late.keyboard.press('p');  // parallax off, and on to the next panorama while they come
await late.keyboard.press('.');
await late.waitForTimeout(3500);
const kept = await late.evaluate(() => scene?.details);
check(kept !== 111, `walls coming late from the panorama left are not taken for the one shown (${kept})`);

// a panorama left: its walls drawn over the view go with it, even those answered late
/** A page whose panoramas' walls are drawn over the view at a place of their own (x 100 for the
 *  first panorama, 300 for the others), the first's answered after `slowFirst` ms, the others'
 *  depth after `slowNext` ms. */
async function twoPanoramas(slowFirst, slowNext) {
  let first = null;
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  return (await onPoints({
    '**/api/depth': async (route) => {
      first ??= route.request().postDataJSON().panorama;
      if (route.request().postDataJSON().panorama !== first) await wait(slowNext);
      return route.fulfill({ json: wallsAround(...CENTRE, 'x', 'y') });
    },
    '**/api/wallsview': async (route) => {
      const mine = route.request().postDataJSON().panorama === first, x = mine ? 100 : 300;
      if (mine) await wait(slowFirst);
      return route.fulfill({ json: { walls: [
        { i: 0, made: 'fitted', foot: [[x, 900], [x + 400, 800]], top: [[x, 300], [x + 400, 400]] }] } });
    },
  }))[0];
}
/** Where the lines over a page's view start (a wall's foot at its place, see twoPanoramas, and
 *  its ends 400 further). */
const placesOver = (opened) => opened.evaluate(() => [...document.querySelectorAll('#view-stage .in-view polyline')]
  .map((l) => l.getAttribute('points').split(',')[0]));
/** Whether lines come over a page's view within 5 s. */
const wallsDrawn = (opened) => opened.waitForFunction(
  () => document.querySelectorAll('#view-stage .in-view polyline').length > 0, null, { timeout: 5000 })
  .then(() => true, () => false);
const moving = await twoPanoramas(0, 1000);
await moving.keyboard.press('p');
const firstDrawn = await wallsDrawn(moving), atFirst = await placesOver(moving);
await moving.keyboard.press('.');  // the next panorama, parallax still on, its walls slow to come
const meanwhile = await placesOver(moving);
const nextDrawn = await wallsDrawn(moving), atNext = await placesOver(moving);
const ofFirst = (x) => x === '100' || x === '500';  // its walls' feet and far ends
check(firstDrawn && atFirst.every(ofFirst) && meanwhile.length === 0 && nextDrawn && !atNext.some(ofFirst),
  `the walls of the panorama left are not drawn over the next one, whose own come (${atFirst}; ${meanwhile}; ${atNext})`);
const racing = await twoPanoramas(1500, 0);
await racing.keyboard.press('p');
await racing.waitForTimeout(300);  // its walls known, as the view shows them still on their way
await racing.keyboard.press('.');
await racing.waitForTimeout(2000);
const raced = await placesOver(racing);
check(raced.length > 0 && !raced.some(ofFirst), `the walls of the panorama left, answered late, are not drawn over the next one (${raced})`);

// no depth to be had: the toggle says why
const [none] = await onPoints({
  '**/api/depth': (route) => route.fulfill({ status: 400, body: 'pas de panorama voisin à 2–15 m' }),
});
await none.keyboard.press('p');
await none.waitForTimeout(500);
const button = none.locator('#parallax');
check(await button.isDisabled() && (await button.getAttribute('title')).includes('voisin'), 'without depth, the toggle says why');

// a view still coming in (another panorama's, say) keeps its place on screen but has no pixels yet:
// a click there is refused, not taken as a point at its corner
let held = false;
const [coming] = await onPoints({
  '**/view/**': async (route) => {
    while (held) await new Promise((r) => setTimeout(r, 100));
    return route.continue();
  },
});
held = true;
await coming.evaluate(() => { const view = document.getElementById('view'); view.src += '&again=1'; });
const box = await coming.locator('#view').boundingBox(), shot = await coming.locator('#photo').boundingBox();
await coming.mouse.click(shot.x + shot.width * 0.3, shot.y + shot.height * 0.3);
await coming.mouse.click(box.x + box.width * 0.3, box.y + box.height * 0.3);
const refused = await coming.evaluate(() => [pairs.length, document.getElementById('message').textContent]);
check(refused[0] === 0 && refused[1].includes('La vue se charge'), `a click in a view still coming in is refused, and said (${refused})`);
held = false;
check(await loaded(coming, '#view') && (await coming.textContent('#message')) === '', 'once the view comes, the message goes');
await coming.close();

// a photo said near opens on the panorama and view match found it in, its pairs laid, the
// parallax on and the photo fitted from them at once; flipped, the pairs go (they hold unflipped)
const offering = { depth: 0, parallax: [], proposals: 0 };
const EIGHT = [...Array(8)].map((_, i) => i);
const offer = { view: { heading: 137.5, pitch: 0, fov: 75 },
  pairs: { photo_px: EIGHT.map((i) => [40 + 60 * i, 50 + 40 * i]), view_px: EIGHT.map((i) => [100 + 120 * i, 200 + 60 * i]) } };
const nearby = await pageWith(async (head, opened) => {  // as the server sends it: at match's camera
  const { lon, lat } = head;
  const around = await (await opened.request.get(new URL(`/api/near?lon=${lon}&lat=${lat}`, url).href)).json();
  offer.panorama = (around[1] ?? around[0]).id;  // not the nearest: the page goes to it
  Object.assign(head, { offer, heading: 200, why: 'près' });
});
for (const [path, handle] of Object.entries({
  '**/api/proposal/**': (route) => { offering.proposals++; return route.fulfill({ json: null }); },
  '**/api/depth': (route) => {
    offering.depth++;
    return route.fulfill({ json: wallsAround(...CENTRE, route.request().postDataJSON().panorama, 'x') });
  },
  '**/api/parallax': (route) => {
    const body = route.request().postDataJSON();
    offering.parallax.push(body);
    return route.fulfill(parallaxReply(body, { lon: body.lon, lat: body.lat }));
  },
  '**/api/wallsview': wallsView,
  '**/api/composite': (route) => route.fulfill(JPEG),
})) await nearby.route(path, handle);
await nearby.goto(url);
check(await until(() => offering.parallax.length > 0, 60000), `the near photo is fitted in parallax at once (${offering.parallax.length})`);
const opened = await nearby.evaluate(() => ({ panorama: near[at].id, view, pairs: pairs.length, pairing, on: parallaxOn,
  heading: spot.heading, why: document.getElementById('progress').textContent,
  where: document.getElementById('where').textContent, wanted: parallaxWanted }));
check(opened.panorama === offer.panorama && opened.view.heading === 137.5 && opened.view.fov === 75,
  `it opens on match's panorama and view (${opened.panorama}, ${JSON.stringify(opened.view)})`);
check(opened.pairing && opened.pairs === 8 && opened.on && offering.depth > 0,
  `on points, its 8 pairs laid, the parallax on and its walls asked (${JSON.stringify(opened)}, ${offering.depth})`);
const fit = offering.parallax[0];
check(fit.photo_px.length === 8 && JSON.stringify(fit.view_px[7]) === '[940,620]' && fit.panorama === offer.panorama,
  'the fit is made from the pairs offered, in that panorama');
check(opened.where.includes('138°'), `the line under the view says where it looks (« ${opened.where} »)`);
check(!opened.wanted, 'the parallax turned on for this photo only: the next opens as the user left it');
check(opened.heading === 200 && opened.why.includes('près'), `the pin turned as the queue sends it, and why it comes first (« ${opened.why} »)`);
check(await loaded(nearby, '#photo') && await shows(nearby, '#photo-stage .dot', 8), 'the pairs are drawn on the photo');
check(offering.proposals === 0, `no proposal asked for the offered panorama (${offering.proposals})`);
await nearby.keyboard.press('r');
check(await nearby.evaluate(() => pairs.length) === 0, 'flipped, the pairs offered go');
await nearby.close();

// a photo placed by hand, with the print tirages fitted proposed beside it: taken, or the hand's kept
const printed = { ...registration, view: { ...registration.view, heading: registration.view.heading + 6 } };
const printPage = async (keys) => {
  const told = { choice: null, answer: null, laid: 0 };
  const opened = await pageWith((head) => {
    delete head.offer;
    Object.assign(head, { print: { registration: printed, made: 'm1' }, why: 'tirage', registration, answer: 'fits' });
  });
  await opened.route('**/api/proposal/**', (route) => route.fulfill({ json: null }));
  await opened.route('**/api/composite', (route) => {
    if (JSON.stringify(route.request().postDataJSON().registration) === JSON.stringify(printed)) told.laid++;
    return route.fulfill(JPEG);
  });
  await opened.route('**/api/print', (route) => { told.choice = route.request().postDataJSON(); return route.fulfill({ json: {} }); });
  await opened.route('**/api/answer', (route) => { told.answer = route.request().postDataJSON(); return route.fulfill({ json: {} }); });
  await opened.goto(url);
  await opened.locator('#print-box').waitFor({ timeout: 60000 }).catch(() => {});
  const seen = await opened.locator('#print-box').isVisible() && await until(() => told.laid > 0);
  const why = await opened.textContent('#progress');
  for (const key of keys) await opened.keyboard.press(key);
  await until(() => told.choice, keys.length > 1 ? 3000 : 30000);
  await opened.waitForTimeout(300);
  await opened.close();
  return { ...told, seen, why };
};
const taken = await printPage(['t']);
check(taken.seen && taken.why.includes('tirage ajusté'), `a photo placed by hand shows the print proposed beside it, drawn as the walk would (« ${taken.why} »)`);
check(taken.choice?.choice === 'print' && taken.choice.made === 'm1' && taken.answer === null,
  'T takes the print: the server saves it as the photo\'s answer, in the same request');
const turned = await printPage(['r', 't']);
check(turned.choice === null, 'once the photo is turned over, the print fitted the other way is not taken');
const mine = await printPage(['g']);
check(mine.choice?.choice === 'mine' && mine.answer === null, 'G keeps the hand\'s placement: the choice recorded, no answer changed');

await browser.close();
process.exit(failed ? 1 : 0);
