// The 3D walk: today's panoramas from Panoramax, walked one to the next with a fade, the old
// photos placed in them drawn where they line up, the years chosen on a slider.
// `#<lon>,<lat>,<heading>,<min>-<max>`.
import { SYSTEM, Viewer } from '@photo-sphere-viewer/core';
import '@photo-sphere-viewer/core/index.css';
import type { Maps } from '../map';
import { $, Years, button, drawPlate, outLinks, typing, wirePlan } from '../page';
import {
  DATA,
  FIRST_YEAR,
  LAST_YEAR,
  density,
  takenLabel,
  fitting,
  format3d,
  hashOf,
  photo3d,
  mapHash,
  setAddress,
  parse3d,
  parsePhoto3d,
  idsShownIn,
  shownIn,
  whenLabel,
  yearsLabel,
  yearsTaken,
  type Photo,
  type Place3d,
} from '../walk';
import { clipToPlate } from '../plate';
import { Album, Cells, cellsAround, loadIndex, nearestCell, type Index } from '../data';
import { PhotoLayer } from './photo';
import './walk3d.css';
import {
  bearingOf,
  correction,
  nearestTo,
  Street,
  photosNear,
  pinPlaces,
  pointers,
  shownHere,
  statusLabel,
  linkAhead,
  toward,
  turn,
  yawOf,
  type Link,
  type OldPhoto,
  type Panorama,
  type Scene,
} from './walk3d';

const URL_AFTER_MS = 300; // the link is written once the view rests
const LATE_MS = 1500; // a cell beside waited for so long before going without it
const FADE_MS = 700; // from one panorama to the next
const GROUND = -0.45; // radians below the horizon: where the ways on are shown
const HIDDEN_DEG = 70; // a way farther than this from the way one looks is hidden

/** The map's mark of a photo's viewpoint (map.ts viewpointIcon: half-angle 0.5 rad, foot 0.12),
 *  small: a wedge opening the way its camera looked. */
const WEDGE = '<svg class="wedge" viewBox="0 0 20 20" aria-hidden="true"><path d="M10 10 L5.2 1.2 A10 10 0 0 1 14.8 1.2 Z"/><circle cx="10" cy="10" r="2.4"/></svg>';

/** An old photo's pin, « Photo ancienne ici » or « … par là » (« ancienne » left out where the
 *  screen is narrow: see walk3d.css). */
function pin(where: string, act: () => void): HTMLButtonElement {
  const b = button('pointer', 'Photo', act);
  const old = Object.assign(document.createElement('span'), { className: 'long', textContent: ' ancienne' });
  b.append(old, ` ${where}`);
  return b;
}

const rad = (degrees: number) => (degrees * Math.PI) / 180;
const image = (p: Panorama) => (p.image.startsWith('https://') ? p.image : DATA + p.image);
const fadeOf = () => Number($<HTMLInputElement>('fade').value) / 100;

/** The viewer (none without WebGL: the page then says the street could not be shown). */
function newViewer(): Viewer {
  SYSTEM.load(); // the pixels drawn kept to twice the CSS pixels, as the rest of the site
  SYSTEM.pixelRatio = density();
  return new Viewer({ container: $('view'), navbar: false, keyboard: false, loadingTxt: '', defaultZoomLvl: 30 });
}

class Walk3d {
  private viewer: Viewer;
  private layer: PhotoLayer;
  private street = new Street(); // the panoramas loaded: the cells around where one stood
  private walk: Photo[] = []; // the photos of the walk there
  private index: Index;
  private scenes: Cells<Scene>;
  private album: Album;
  private years: Years;
  private here!: Panorama;
  private shown: Panorama | null = null; // the one whose picture the viewer has
  private trip = 0; // each time one sets off somewhere: what comes late for an earlier one is dropped
  private going: number | null = null; // the heading one will face, while the next panorama comes
  private facing = ''; // the photo of the walk one faces
  private maps: Maps | null = null;
  private restTimer = 0;
  private strip: [HTMLButtonElement, Photo][] = []; // the photos of here, each its print
  private planOpen: () => boolean;

  constructor(viewer: Viewer, index: Index) {
    this.index = index;
    this.scenes = new Cells('scene', index.version, new Set(index.streets));
    this.album = new Album(index);
    this.viewer = viewer;
    this.layer = new PhotoLayer(this.viewer, (photo) => this.imageOf(photo), fadeOf());
    this.years = new Years($('range'), FIRST_YEAR, LAST_YEAR, () => this.showYears());
    this.planOpen = wirePlan(
      () => this.openPlan(),
      () => this.closePlan(),
    );
    this.listen();
  }

  /** The way one looks, as a compass bearing (degrees); while the next panorama comes (the
   *  viewer still turned in the one before), the way one will look. */
  get heading(): number {
    return this.going ?? bearingOf(this.here, this.viewer.getPosition().yaw);
  }

  /** Where one stands and looks, for the maps. */
  get spot(): { lon: number; lat: number; heading: number } {
    return { lon: this.here.lon, lat: this.here.lat, heading: this.heading };
  }

  /** A photo's image as the walk has it, its size the screen's. */
  private imageOf(photo: OldPhoto): string {
    const sizes = photo.images;
    return DATA + (sizes ? fitting(sizes, this.viewer.container.clientWidth * density()) : photo.image);
  }

  /** Where the link says (a place, or a photo: where it was placed), else where a walk begins
   *  best. */
  async start(): Promise<void> {
    if (await this.followLink()) return;
    const start = this.album.listed.get(this.index.start ?? '') ?? this.index.photos[0];
    await this.goNear(start, start.heading ?? 0);
  }

  /** The panoramas of a cell, loaded. */
  private async load(cell: string): Promise<void> {
    const scene = await this.scenes.load(cell);
    if (scene) this.street.add(cell, scene);
  }

  /** The streets and the photos around a place, loaded: what shows there may lie in the next
   *  cell. One that cannot be is left out, and asked for again at the next step. */
  private async around(place: { lon: number; lat: number }): Promise<void> {
    await Promise.allSettled(cellsAround(place).flatMap((cell) => [this.load(cell), this.album.cell(cell)]));
    this.walk = this.album.all();
  }

  /** The panorama nearest a place, wherever the nearest street is; an error when the place's own
   *  street cannot be had (never another taken for it). */
  private async goNear(place: { lon: number; lat: number }, heading: number): Promise<void> {
    const mine = ++this.trip;
    const [own, ...beside] = cellsAround(place);
    const around = this.around(place);
    // the panorama nearest may stand just across the edge: the cells beside waited for, not long
    const late = new Promise((resolve) => window.setTimeout(resolve, LATE_MS));
    if (this.index.streets.includes(own)) {
      await this.load(own).catch(() => this.load(own)); // once more
      await Promise.race([around, late]);
    } else await around;
    if (!this.index.streets.includes(own) && !beside.some((cell) => this.street.has(cell))) await this.load(nearestCell(this.index.streets, place) ?? '');
    if (mine === this.trip) await this.go(nearestTo(this.street, place.lon, place.lat), heading);
  }

  /** The panorama a photo was placed in, facing it; false for one not in 3D. */
  private async goToPhoto(id: string): Promise<boolean> {
    const cell = this.album.listed.get(id)?.home;
    if (!cell) return false;
    const mine = ++this.trip;
    await this.load(cell);
    if (mine !== this.trip) return true; // gone elsewhere meanwhile
    const photo = this.street.photos.find((p) => p.id === id);
    const home = photo && this.street.homeOf(photo);
    if (!photo || !home) return false;
    await this.go(home, photo.shown[0].registration.view.heading);
    return true;
  }

  /** Go where the link says; false when it says nowhere this walk knows. */
  private async followLink(): Promise<boolean> {
    const place = parse3d(location.hash);
    if (place) {
      await this.goToPlace(place);
      return true;
    }
    const asked = parsePhoto3d(location.hash);
    if (!asked) return false;
    this.years.set(asked.range);
    return this.goToPhoto(asked.id);
  }

  private async goToPlace({ lon, lat, heading, range }: Place3d): Promise<void> {
    this.years.set(range);
    await this.goNear({ lon, lat }, heading);
  }

  /** Stand in panorama `p`, looking `heading` (degrees), faded in from where one stood; where
   *  one stood when it cannot be shown. */
  private async go(p: Panorama, heading = this.here ? this.heading : 0): Promise<void> {
    const mine = ++this.trip;
    const before = this.shown;
    this.layer.clear();
    this.here = p;
    this.going = heading;
    $('pointers').replaceChildren();
    $('ways').replaceChildren();
    this.showNear(null); // the photos of here: those of the next place, once there
    this.strip = [];
    $('here-prints').replaceChildren();
    $('here-strip').hidden = true;
    $('notice').hidden = true;
    let loaded = false;
    const around = this.around(p).then(() => (loaded = true)); // beside its picture
    try {
      await this.viewer.setPanorama(image(p), {
        sphereCorrection: correction(p),
        position: { yaw: yawOf(p, heading), pitch: 0 },
        transition: before ? { speed: FADE_MS, rotation: false, effect: 'fade' } : false,
        showLoader: !before,
      });
      if (mine !== this.trip) return; // gone elsewhere meanwhile
      this.shown = p;
    } catch (error) {
      if (mine !== this.trip) return;
      if (!before) throw error; // the first: the page says so
      this.here = before; // the viewer still shows it
      this.notLoaded();
    }
    this.going = null;
    this.buildWays();
    this.looked(true);
    const whole = loaded; // else drawn with what is there, and again once the cells near are
    this.drawPhotos();
    if (!whole) {
      await around;
      if (mine !== this.trip) return;
      this.drawPhotos();
      this.looked(true);
    }
    (window as unknown as { ready: boolean }).ready = true; // polled by tests/visual/walk3d.mjs
  }

  /** Along a link: its cell is loaded first if it could not be yet. */
  private async follow(link: Link): Promise<void> {
    const mine = ++this.trip;
    const from = this.here;
    if (!this.street.led(from, link) && link[3]) await this.load(link[3]);
    const there = this.street.led(from, link);
    if (there && mine === this.trip) await this.go(there);
  }

  /** Set off (`trip`), a street that cannot be had said, unless one set off again since. */
  private setOff(trip: () => Promise<unknown>): void {
    const after = this.trip + 1;
    trip().catch(() => this.trip <= after && this.notLoaded());
  }

  private notLoaded(): void {
    $('notice').hidden = false;
    $('notice').textContent = "Cette vue d'aujourd'hui n'a pas pu être chargée.";
  }

  private listen(): void {
    this.viewer.addEventListener('position-updated', () => {
      this.placeOnScreen();
      this.looked(false);
    });
    this.viewer.addEventListener('size-updated', () => this.placeOnScreen());
    this.viewer.addEventListener('zoom-updated', () => this.placeOnScreen());
    this.viewer.addEventListener('click', ({ data }) => {
      if (!this.here) return;
      const photo = this.layer.at(this.viewer.dataHelper.sphericalCoordsToVector3({ yaw: data.yaw, pitch: data.pitch }));
      if (photo) return this.showCard(photo);
      this.showCard(null);
      if (data.pitch < GROUND / 2) this.step(bearingOf(this.here, data.yaw)); // on the ground
    });
    document.addEventListener('keydown', (e) => {
      if (!this.here || this.planOpen() || typing(e)) return; // the first street still to come
      const { yaw, pitch } = this.viewer.getPosition();
      if (e.key === 'ArrowLeft') this.viewer.rotate({ yaw: yaw - Math.PI / 12, pitch });
      else if (e.key === 'ArrowRight') this.viewer.rotate({ yaw: yaw + Math.PI / 12, pitch });
      else if (e.key === 'ArrowUp') this.step(this.heading);
      else if (e.key === 'Escape') {
        this.showCard(null);
        this.showNear(null);
      }
      else if (e.key === 'm' || e.key === 'M') this.openPlan();
    });
    $<HTMLInputElement>('fade').addEventListener('input', () => this.layer.setFade(fadeOf()));
    $('card-close').addEventListener('click', () => this.showCard(null));
    $('here-close').addEventListener('click', () => this.showNear(null));
    window.addEventListener('hashchange', () => {
      if (location.hash !== this.hash()) this.setOff(() => this.followLink());
    });
  }

  private step(bearing: number): void {
    const link = linkAhead(this.here, bearing);
    if (link) this.setOff(() => this.follow(link));
  }

  private hash(): string {
    return format3d({ lon: this.here.lon, lat: this.here.lat, heading: this.heading, range: this.years.range });
  }

  /** The way one looks changed (`stepped`: or where one stands): the photo of the walk one
   *  faces, at once when it changes; the map and the link once the view rests. */
  private looked(stepped: boolean): void {
    if (!this.here) return;
    const facing = toward(this.walk, this.here, this.heading);
    if (stepped) $<HTMLAnchorElement>('back').href = `./${mapHash(this.here)}`; // the plan, where one stands
    if (stepped || (facing?.id ?? '') !== this.facing) {
      this.facing = facing?.id ?? '';
      drawPlate(facing);
    }
    window.clearTimeout(this.restTimer);
    this.restTimer = window.setTimeout(() => {
      this.maps?.show(this.spot);
      setAddress(this.hash(), false);
    }, URL_AFTER_MS);
  }

  /** The old photos shown here (all years: the years chosen only show or hide them), and the
   *  years of those here and near marked on the slider. */
  private drawPhotos(): void {
    if (!this.here) return;
    const all: [number, number] = [FIRST_YEAR, LAST_YEAR];
    const here = shownHere(this.street.photos, this.here.id, all, true);
    this.layer.stand(this.here, here);
    const near = pointers(this.street, this.here, all, true).map(({ photo }) => photo);
    this.years.mark(yearsTaken([...here.map(([photo]) => photo), ...near]));
    this.drawStrip(new Set([...here.map(([photo]) => photo.id), ...near.map((photo) => photo.id)]));
    this.showYears();
  }

  /** The photos of the years chosen, here and the way to those near shown elsewhere. */
  private showYears(): void {
    if (!this.here) return;
    const { range, whole } = this.years;
    this.layer.only((photo) => shownIn(photo.years, range, whole));
    $('pointers').replaceChildren(
      // those drawn here, out of sight: turned toward (none of them seen, nothing said)
      ...shownHere(this.street.photos, this.here.id, range, whole).map(([photo, shown]) => {
        const { heading, pitch } = shown.registration.view; // as its print was fitted, looking there
        const b = pin('ici', () => this.viewer.animate({ yaw: yawOf(this.here, heading), pitch: rad(pitch), speed: '20rpm' }));
        Object.assign(b.dataset, { bearing: String(heading), pitch: String(pitch), here: 'yes' });
        b.setAttribute('aria-label', `${photo.title} : se tourner vers elle`);
        return b;
      }),
      // those near, drawn elsewhere: gone to
      ...pointers(this.street, this.here, range, whole).map(({ photo, home, bearing }) => {
        const b = pin('par là', () => void this.go(home, photo.shown[0].registration.view.heading));
        b.dataset.bearing = String(bearing);
        b.setAttribute('aria-label', `${photo.title} : y aller`);
        return b;
      }),
    );
    this.ringYears();
    for (const [b, photo] of this.strip) b.hidden = !shownIn(photo.years, range, whole);
    $('here-strip').hidden = this.strip.every(([b]) => b.hidden);
    this.placeOnScreen();
    this.drawCredits();
  }

  /** The old photos of here that the street neither shows nor points to (`shownNear`), a strip
   *  of prints from the left of the view on arrival to its right (see photosNear), all years: the
   *  years chosen only show or hide them. */
  private drawStrip(shownNear: Set<string>): void {
    this.strip = photosNear(this.walk, this.here, shownNear, this.heading).map((near) => {
      const { photo, metres } = near;
      const b = button('here-print', '', () => this.showNear(near));
      const img = Object.assign(document.createElement('img'), { alt: '', loading: 'lazy' });
      img.src = DATA + fitting(photo.images, Math.min(100, 64 / (photo.aspect ?? 0.75)) * density());
      img.classList.toggle('mirrored', !!photo.flipped);
      clipToPlate(img, photo); // an Albert-Kahn plate: its frame left out
      const frame = Object.assign(document.createElement('span'), { className: 'print-frame here-thumb' });
      frame.append(img);
      const year = Object.assign(document.createElement('span'), { className: 'here-year', textContent: yearsLabel(photo.years) || 's. d.' });
      if (photo.heading != null) {
        year.insertAdjacentHTML('afterbegin', WEDGE);
        (year.firstElementChild as SVGElement).style.setProperty('--heading', `${photo.heading}deg`);
      }
      const taken = takenLabel(photo, metres);
      const far = Object.assign(document.createElement('span'), { className: 'here-far', textContent: taken.replace('à ', '') });
      b.append(frame, year, far);
      b.setAttribute('aria-label', `${photo.title}, ${whenLabel(photo.years)}, prise ${taken} : la voir`);
      return [b, photo];
    });
    $('here-prints').replaceChildren(...this.strip.map(([b]) => b));
  }

  /** An old photo of here, large beside the street, the view turned the way its camera looked;
   *  none: put away. */
  private showNear(near: { photo: Photo; metres: number } | null): void {
    $('here-card').hidden = !near;
    if (!near) return;
    this.showCard(null);
    const { photo, metres } = near;
    if (photo.heading != null) this.viewer.animate({ yaw: yawOf(this.here, photo.heading), pitch: 0, speed: '20rpm' });
    const phone = window.innerWidth <= 820; // as walk3d.css: a sheet the screen wide, else a card
    const wide = (phone ? window.innerWidth : 340) - 50; // less its padding and the print's
    const high = window.innerHeight * (phone ? 0.28 : 0.36);
    const img = $<HTMLImageElement>('here-img');
    img.src = DATA + fitting(photo.images, Math.min(wide, high / (photo.aspect ?? 0.75)) * density());
    img.alt = photo.title;
    img.classList.toggle('mirrored', !!photo.flipped);
    clipToPlate(img, photo);
    $('here-when').textContent = whenLabel(photo.years);
    $('here-title').textContent = photo.title;
    const taken = `${takenLabel(photo, metres)}${Math.round(metres) ? " d'ici" : ''}`;
    $('here-where').textContent = photo.approximate
      ? "Prise vers ici : l'endroit exact reste à trouver."
      : `Prise ${taken}${photo.heading != null ? ', dans la direction où vous regardez' : ''}.`;
    $('here-credit').textContent = `${photo.photographer}. ${photo.credit}.`;
    $<HTMLAnchorElement>('here-enter').href = `./${hashOf(photo.id)}`;
    const in3d = $<HTMLAnchorElement>('here-3d');
    in3d.hidden = !photo.in_3d; // drawn farther than the pins reach: gone to there
    in3d.href = photo3d(photo.id, this.years.range);
  }

  /** The ways on from this panorama, on the ground toward each. */
  private buildWays(): void {
    $('ways').replaceChildren(
      ...this.here.links.map((link) => {
        const b = button('way', '', () => this.setOff(() => this.follow(link)));
        b.dataset.bearing = String(link[1]);
        b.setAttribute('aria-label', 'Avancer par là');
        return b;
      }),
    );
  }

  /** The ways and the pointers where their bearing is on screen. */
  private placeOnScreen(): void {
    if (!this.here) return; // the viewer moves before the first panorama is known
    const looking = this.heading;
    for (const b of $('ways').children as HTMLCollectionOf<HTMLElement>) {
      const bearing = Number(b.dataset.bearing);
      b.hidden = Math.abs(turn(looking, bearing)) > HIDDEN_DEG;
      if (b.hidden) continue;
      const at = this.viewer.dataHelper.sphericalCoordsToViewerCoords({ yaw: yawOf(this.here, bearing), pitch: GROUND });
      Object.assign(b.style, { left: `${at.x}px`, top: `${at.y}px` });
    }
    $('here-prints').style.setProperty('--looking', `${looking}deg`); // the strip's wedges turned (walk3d.css)
    // the old photos' pins: where their photo is when in sight, else on the edge to turn toward
    const pins = [...$('pointers').children] as HTMLElement[];
    const places = pinPlaces(
      pins.map((b) => {
        const bearing = Number(b.dataset.bearing);
        const pitch = rad(Number(b.dataset.pitch ?? 0));
        const at = this.viewer.dataHelper.sphericalCoordsToViewerCoords({ yaw: yawOf(this.here, bearing), pitch });
        return { turned: turn(looking, bearing), at, here: !!b.dataset.here };
      }),
      { width: innerWidth, height: innerHeight }, // read once, not between the writes
    );
    pins.forEach((b, n) => {
      const place = places[n];
      b.hidden = place.hidden;
      b.dataset.side = place.side ?? '';
      Object.assign(b.style, { left: `${place.left}px`, top: `${place.top}px` });
    });
  }

  private drawCredits(): void {
    const today = document.createElement('p');
    const url = `https://api.panoramax.xyz/#focus=pic&pic=${this.here.id}`;
    today.append(`Rue d'aujourd'hui (${this.here.taken.slice(0, 4)}) : ${this.street.credits[this.here.credit]}. `, ...outLinks(url, 'Ouvrir dans Panoramax'));
    $('credits-list').replaceChildren(
      today,
      ...this.layer.photos.map((photo) =>
        Object.assign(document.createElement('p'), { textContent: `${yearsLabel(photo.years) || 's. d.'}, ${photo.title}. ${photo.credit}.` }),
      ),
    );
  }

  /** An old photo's card (null: closed): what it is, its credit, and where to see it. */
  private showCard(photo: OldPhoto | null): void {
    $('card').hidden = !photo;
    if (!photo) return;
    this.showNear(null); // one card at a time (on a phone, the sheet would hide it)
    $('card-when').textContent = whenLabel(photo.years);
    $('card-title').textContent = photo.title;
    $('card-credit').textContent = photo.credit;
    $('card-status').textContent = statusLabel(photo);
    $('card-links').replaceChildren(Object.assign(document.createElement('a'), { href: `./${hashOf(photo.id)}`, textContent: 'Voir dans la balade' }));
  }

  /** The maps, once the street is shown (they weigh more than the rest). */
  async loadMaps(maps: Promise<typeof import('../map')>): Promise<void> {
    const { Maps } = await maps;
    this.maps = new Maps($('minimap'), this.index.photos);
    this.maps.show(this.spot);
    this.ringYears();
  }

  /** The maps ring only the photos of the years chosen, as the street shows them. */
  private ringYears(): void {
    const { range, whole } = this.years;
    const ids = idsShownIn(this.index.photos, range, whole);
    this.maps?.only(ids, ids); // the rings among them
  }

  private openPlan(): void {
    if (!this.maps) return;
    $('plan').hidden = false;
    this.maps.openPlan($('plan-map'), this.spot, (id) => {
      this.closePlan();
      this.setOff(async () => {
        const spot = this.album.listed.get(id);
        if (!(await this.goToPhoto(id)) && spot) await this.goNear(spot, spot.heading ?? this.heading);
      });
    });
    $('plan-close').focus();
  }

  private closePlan(): void {
    $('plan').hidden = true;
    $('minimap').focus();
  }
}

loadIndex()
  .then(async (index) => {
    const maps = import('../map'); // fetched alongside the first panorama, built after it
    const walk3d = new Walk3d(newViewer(), index);
    await walk3d.start();
    await walk3d.loadMaps(maps);
  })
  .catch(() => {
    document.body.append(
      Object.assign(document.createElement('p'), { id: 'failed', textContent: "La rue n'a pas pu être chargée. Rechargez la page dans un instant." }),
    );
  });


