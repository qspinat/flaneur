import type { Maps, Plan } from './map';
import { clipToPlate } from './plate';
import { $, Years, drawPlate, outLinks, typing, button } from './page';
import { Album, loadIndex, type Index, type Listed } from './data';
import {
  DATA,
  density,
  FIRST_YEAR,
  LAST_YEAR,
  distanceLabel,
  erasOf,
  fitting,
  hashOf,
  setAddress,
  door3d,
  format3d,
  mapPlace,
  largest,
  photoIdFrom,
  placeNote,
  span,
  srcsetOf,
  idsShownIn,
  shownIn,
  yearsTaken,
  whenLabel,
  yearsLabel,
  type Direction,
  type Photo,
} from './walk';

const LINGER_MS = 1500; // looking at a photograph this long, one may turn: its other ways are fetched
const AROUND_YEARS = 5; // the 3D walk opens on the photo's years, and this many either side
const PLAN_LAST = 1950; // the plan's years end here, or at the last year a photograph has

/** The years the 3D walk opens on from a photo: its own, and this many either side. */
function around(photo: Pick<Photo, 'years'>): [number, number] {
  const years = span(photo.years);
  return years ? [years[0] - AROUND_YEARS, years[1] + AROUND_YEARS] : [FIRST_YEAR, LAST_YEAR];
}

/** The 3D walk's door from `photo`, around its years (see door3d). */
function door3dOf(photo: Parameters<typeof door3d>[0] & Pick<Photo, 'years'>): { href: string; label: string } | null {
  return door3d(photo, around(photo));
}

/** A link of the site's into the 3D walk from `photo`: shown with its words, or hidden where
 *  there is none; whether it is shown. */
function setDoor3d(link: HTMLAnchorElement, photo: Photo): boolean {
  const door = door3dOf(photo);
  link.hidden = !door;
  if (door) Object.assign(link, { href: door.href, textContent: door.label });
  return !!door;
}

const WAYS: { way: Direction; label: string; key: string; arrow: string }[] = [
  // chevrons drawn as on Street View's pavement: up, down, left, right
  { way: 'forward', label: 'Avancer', key: 'ArrowUp', arrow: 'M8 34 L27 16 L46 34' },
  { way: 'back', label: 'Reculer', key: 'ArrowDown', arrow: 'M8 20 L27 38 L46 20' },
  { way: 'left', label: 'Tourner à gauche', key: 'ArrowLeft', arrow: 'M34 8 L16 27 L34 46' },
  { way: 'right', label: 'Tourner à droite', key: 'ArrowRight', arrow: 'M20 8 L38 27 L20 46' },
];

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');



/** The plan's welcome is shown until the visitor sets it aside (remembered by this browser). */
const WELCOMED = 'flaneur.welcomed';
function welcomed(): boolean {
  try {
    return localStorage.getItem(WELCOMED) === '1';
  } catch {
    return false; // storage refused (private window…): welcome again
  }
}
function rememberWelcomed(): void {
  try {
    localStorage.setItem(WELCOMED, '1');
  } catch {
    // nothing to remember with
  }
}

/** A change of view that the browser animates when it can (the print growing into the
 *  photograph): the transition's name is given to `from` before the change, to `to` after. */
function morph(from: HTMLElement, to: HTMLElement, change: () => void): void {
  if (!document.startViewTransition || reducedMotion.matches) {
    change();
    return;
  }
  from.style.viewTransitionName = 'print';
  const transition = document.startViewTransition(() => {
    from.style.viewTransitionName = '';
    to.style.viewTransitionName = 'print';
    change();
  });
  void transition.finished.finally(() => (to.style.viewTransitionName = ''));
}

/** What lies over the plan, to keep clear around what it shows: what spans the width or is low
 *  (the plate, the years, a phone's sheets) clears the top or the bottom; a tall panel (the
 *  welcome, the print, on a laptop) clears its side. */
function overlaysPadding(): { top: number; bottom: number; left: number; right: number } {
  const gap = 16;
  const [w, h] = [window.innerWidth, window.innerHeight];
  const pad = { top: gap, bottom: gap, left: gap, right: gap };
  for (const id of OVERLAYS) {
    if ($(id).hidden) continue;
    const r = $(id).getBoundingClientRect();
    if (isSheet(r) || r.height < h * 0.2) {
      if (r.top + r.height / 2 < h / 2) pad.top = Math.max(pad.top, r.bottom + gap);
      else pad.bottom = Math.max(pad.bottom, h - r.top + gap);
    } else if (r.left + r.width / 2 < w / 2) pad.left = Math.max(pad.left, r.right + gap);
    else pad.right = Math.max(pad.right, w - r.left + gap);
  }
  return pad;
}

const OVERLAYS = ['brand', 'plan-years', 'welcome', 'print']; // what lies over the plan

/** An overlay spanning the plan's width (a phone's sheet, at the bottom; the years, at the top). */
function isSheet(r: DOMRect): boolean {
  return r.width > window.innerWidth * 0.6;
}

/** The plan's credit (its licence asks for it) kept above any sheet along the bottom: the
 *  sheets are watched, so that no change to them has to remember it. */
function keepCreditClear(): void {
  const place = () => {
    const h = window.innerHeight;
    const low = OVERLAYS.map((id) => $(id).getBoundingClientRect()).filter((r) => isSheet(r) && r.top > h / 2);
    $('home').style.setProperty('--sheet', `${h - Math.min(h, ...low.map((r) => r.top))}px`);
  };
  const watch = new ResizeObserver(place); // a hidden sheet shrinks to nothing: seen too
  for (const id of ['welcome', 'print']) watch.observe($(id));
  window.addEventListener('resize', place); // a sheet the same size, moved by the layout
}

// the home page is the plan: its code is fetched at once, beside the photographs' list
const planCode = photoIdFrom(location.hash) ? undefined : import('./map');

const NOT_LOADED = "Les photographies n'ont pas pu être chargées. Rechargez la page dans un instant.";

/** Redraw, the button in focus still so after: the same way or date (or, none in focus any
 *  more, `else_`: the way one came by). */
function keepingFocus(redraw: () => void, else_: string | null): void {
  const held = document.activeElement?.closest<HTMLElement>('.onward, .era');
  const again = held?.classList.contains('onward')
    ? () => $('onwards').querySelector<HTMLElement>(`[data-way="${held.dataset.way}"]`)
    : () => [...$('eras').querySelectorAll<HTMLElement>('.era')].find((b) => b.textContent === held?.textContent);
  const lost = !held && else_?.startsWith('.onward') && (document.activeElement === $('to-plan') || document.activeElement === document.body);
  redraw();
  const to = held ? again() : lost ? $('walk').querySelector<HTMLElement>(else_!) : null;
  to?.focus({ preventScroll: true });
}

class Walker {
  private album: Album; // the photos, whole once the cell they were taken in is loaded
  private photos: Listed[]; // all of them, as the plan draws them
  private here!: Photo;
  private showingToday = false;
  private maps: Maps | null = null;
  private plan: Plan | null = null;
  private chosen: Photo | null = null; // the photograph shown on the plan, if any
  private moving = false;
  private years: Years; // which photographs the plan shows
  private yearsFrame = 0;
  private box = { width: 0, height: 0 }; // the photograph's frame on the stage, as last drawn
  private lingered = 0; // the timer fetching the other ways ahead
  private seen: Promise<void>; // the first photograph on screen (or not to be had): it comes alone
  private trip = 0; // each time one goes somewhere: a photograph that comes late is dropped
  private refocus: string | null = null; // the way's selector to focus on the next photo (keyboard)

  constructor(index: Index) {
    const { photos } = index;
    this.photos = photos;
    this.album = new Album(index);
    keepCreditClear();
    // the photograph's frame: when it changes (a phone turned, a window resized), the size
    // fitting it is chosen again
    new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (!width) return; // the plan hides it: the last size kept
      this.box = { width, height };
      const img = $<HTMLImageElement>('photo');
      if (this.here && !this.showingToday && !img.src.endsWith(this.sizeFor(this.here))) img.src = DATA + this.sizeFor(this.here);
    }).observe($('photo'));
    const last = Math.max(PLAN_LAST, ...yearsTaken(photos).slice(-1));
    this.years = new Years($('plan-years'), FIRST_YEAR, last, () => this.showYears());
    // a mark at the year each photograph was taken (where it spans decades, its first)
    this.years.mark([...new Set(photos.flatMap((p) => span(p.years)?.[0] ?? []))]);
    // the address says what is shown: the plan (#/), or one photograph (#/<id>)
    window.addEventListener('hashchange', () => this.route());
    window.addEventListener('resize', () => !$('home').hidden && this.plan?.shown());
    for (const id of ['to-plan', 'plate', 'brand']) $(id).addEventListener('click', (e) => this.toPlan(e));
    $('minimap').addEventListener('click', () => this.toPlan());
    $('minimap').addEventListener('keydown', (e) => (e.key === 'Enter' || e.key === ' ') && this.toPlan());
    $('start').addEventListener('click', () => {
      this.wait(this.album.load(index.start), (photo) => {
        if (!photo) return void ($('welcome-text').textContent = NOT_LOADED);
        this.setWelcomeAside();
        this.enter(photo);
      });
    });
    $('welcome-close').addEventListener('click', () => this.setWelcomeAside());
    // the welcome's 3D door: on the photograph its picture shows (named on it), its words kept
    const shown = this.album.listed.get($('door-3d').dataset.photo ?? '');
    if (shown?.in_3d) $<HTMLAnchorElement>('door-3d').href = door3dOf({ ...shown, no_3d: false })!.href;
    $('door-3d').addEventListener('click', () => this.setWelcomeAside());
    // the plan's « En 3D »: where the plan is, the photograph chosen on it if any, its years
    const to3d = $<HTMLAnchorElement>('to-3d');
    for (const type of ['pointerdown', 'focus', 'click'] as const) to3d.addEventListener(type, () => (to3d.href = this.here3d()));
    $('print-close').addEventListener('click', () => this.choose(null));
    for (const id of ['enter', 'print-open']) {
      $(id).addEventListener('click', () => this.chosen && this.enter(this.chosen));
      // one means to enter (pointing, a finger down): the photograph is fetched
      for (const type of ['pointerover', 'pointerdown']) $(id).addEventListener(type, () => this.fetchAhead(this.chosen?.id));
    }
    const about = $<HTMLDialogElement>('about-site');
    $('about-open').addEventListener('click', () => about.showModal());
    $('about-close').addEventListener('click', () => about.close());
    about.addEventListener('click', (e) => e.target === about && about.close()); // outside its box
    document.addEventListener('keydown', (event) => this.onKey(event));
    const wayOf = (el: EventTarget | null) => (el as HTMLElement | null)?.closest?.<HTMLElement>('.step, .onward')?.dataset.way;
    for (const type of ['pointerover', 'focusin', 'pointerout', 'focusout'] as const) {
      $('walk').addEventListener(type, (event) => {
        const way = wayOf(event.target);
        if (!way || wayOf(event.relatedTarget) === way) return; // within the same way: nothing changes
        const on = type === 'pointerover' || type === 'focusin';
        if (on) this.fetchAhead(this.here.links[way as Direction]?.id); // one means to go there
        for (const el of $('walk').querySelectorAll<HTMLElement>(`[data-way="${way}"]`)) el.classList.toggle('lit', on);
      });
    }
    this.seen = new Promise((resolve) => {
      for (const type of ['load', 'error']) $('photo').addEventListener(type, () => resolve(), { once: true });
    });
    // a photograph first: it alone, then the maps (most of the code's weight)
    $<HTMLImageElement>('photo').addEventListener(
      'load',
      () => {
        performance.mark('first-photo'); // measured by tests/visual/walk.mjs
        void import('./map').then(({ Maps }) => {
          this.maps = new Maps($('minimap'), this.photos);
          this.maps.show(this.here);
          this.showYears(); // its photographs, of the years chosen
        });
      },
      { once: true },
    );
    this.route();
  }

  /** Show what the address names: a photograph, or else the plan (with the last photograph
   *  seen chosen on it, however one came back to it). */
  private route(): void {
    const place = mapPlace(location.hash);
    if (place && !this.here) {
      void this.showPlan().then(() => this.plan?.reveal(place, overlaysPadding()));
      return;
    }
    const id = photoIdFrom(location.hash);
    this.wait(this.album.load(id), (photo) => {
      if (photo) this.showPhoto(photo);
      else void this.showPlan(this.here as Photo | undefined); // unknown, or not to be had
    });
  }

  /** A photograph waited for, then what is done with it (undefined: not to be had), unless one
   *  went elsewhere since. */
  private wait(photo: Promise<Photo | undefined>, then: (photo: Photo | undefined) => void): void {
    const mine = ++this.trip;
    void photo.catch(() => undefined).then((found) => mine === this.trip && then(found));
  }

  private onKey(event: KeyboardEvent): void {
    if (typing(event) || $<HTMLDialogElement>('about-site').open) return;
    if (!$('home').hidden) {
      if (event.key === 'Escape') this.choose(null);
      return;
    }
    const way = WAYS.find((w) => w.key === event.key);
    if (way) {
      event.preventDefault();
      this.step(way.way);
    } else if (event.key === 't' || event.key === 'T') this.toggleToday();
    else if (event.key === 'm' || event.key === 'M' || event.key === 'Escape') this.toPlan();
  }

  /** The 3D walk where the plan is: on the photograph chosen, else at the plan's centre, around
   *  the years it shows. */
  private here3d(): string {
    const door = this.chosen && door3dOf(this.chosen);
    if (door) return door.href;
    const centre = this.plan?.centre();
    if (!centre) return '3d.html';
    const range: [number, number] = this.years.whole ? [FIRST_YEAR, LAST_YEAR] : this.years.range; // all: the 3D walk's all
    return `3d.html${format3d({ ...centre, heading: 0, range })}`;
  }

  /** From a photograph back to the plan, on it (on the plan already: nothing to do). */
  private toPlan(event?: Event): void {
    event?.preventDefault();
    if (!$('home').hidden) return;
    setAddress('#/', true);
    void this.showPlan(this.here); // not from the address: the browser may have refused it
  }

  /** The plan, with `photo` chosen on it (none: the welcome, until set aside). */
  private async showPlan(photo?: Photo): Promise<void> {
    this.trip++;
    $('walk').hidden = true;
    $('home').hidden = false;
    $('welcome').hidden = !!photo || !!this.chosen || welcomed();
    if (!this.plan) {
      const { Plan } = await (planCode ?? import('./map'));
      if ($('home').hidden) return; // the address changed meanwhile: the plan waits to be seen
      const choose = (id: string | null) => this.wait(this.album.load(id), (photo) => this.choose(photo ?? null));
      this.plan ??= new Plan($('map'), this.photos, choose, overlaysPadding());
      this.showYears();
    }
    this.plan.shown();
    if (photo && shownIn(photo.years, this.years.range, this.years.whole)) this.choose(photo, true);
    ($('print').hidden ? $('brand') : $('enter')).focus({ preventScroll: true });
  }

  /** A photograph chosen on the plan: its print, laid over the plan. */
  private choose(photo: Photo | null, reveal = false): void {
    this.trip++;
    this.chosen = photo;
    $('print').hidden = !photo;
    if (photo) $('welcome').hidden = true;
    this.plan?.select(photo);
    if (!photo) return;
    const img = $<HTMLImageElement>('print-img');
    img.srcset = srcsetOf(photo.images);
    img.src = DATA + largest(photo.images);
    img.alt = photo.title;
    img.classList.toggle('mirrored', !!photo.flipped);
    clipToPlate(img, photo); // an Albert-Kahn plate: its frame left out
    $('print-when').textContent = whenLabel(photo.years);
    $('print-title').textContent = photo.title;
    $('print-place').textContent = placeNote(photo);
    setDoor3d($('print-3d'), photo);
    if (reveal) {
      // once the print has its picture (and the sheet its height): what is left clear is known
      const place = () => this.chosen === photo && this.plan?.reveal(photo, overlaysPadding());
      void img.decode().then(place, place);
    }
  }

  /** The plan shows only the photographs of these years (the one chosen, if it is not, set
   *  aside); while a handle is dragged, once a frame at most. */
  private showYears(): void {
    if (this.yearsFrame) return;
    this.yearsFrame = requestAnimationFrame(() => {
      this.yearsFrame = 0;
      const [range, whole] = [this.years.range, this.years.whole];
      const ids = idsShownIn(this.photos, range, whole);
      this.plan?.only(ids);
      this.maps?.only(ids, ids); // the small map alike, its rings among them
      if (this.chosen && !shownIn(this.chosen.years, range, whole)) this.choose(null);
    });
  }

  /** Into a photograph from the plan: its print grows into it. */
  private enter(photo: Photo): void {
    this.trip++;
    setAddress(hashOf(photo.id), true);
    morph($('print-img'), $('photo'), () => this.showPhoto(photo));
  }

  private setWelcomeAside(): void {
    rememberWelcomed();
    $('welcome').hidden = true;
  }

  private showPhoto(photo: Photo): void {
    const fromPlan = !$('home').hidden; // (hidden until the address is read: see index.html)
    $('home').hidden = true;
    $('walk').hidden = false;
    if (photo !== this.here) this.arrive(photo);
    if (fromPlan) $('to-plan').focus({ preventScroll: true }); // focus leaves the hidden plan
  }

  /** Walk one step: the picture moves the way I go, then the next one comes in. */
  step(way: Direction): void {
    const link = this.here.links[way];
    const next = this.album.get(link?.id);
    if (!next && link && !this.moving) {
      this.wait(this.album.load(link.id), (photo) => photo && this.step(way)); // its cell still coming
    }
    if (!next || this.moving) return;
    this.trip++;
    // a way taken from the keyboard: the same way stays in focus on the next photo
    const from = document.activeElement?.closest('.step, .onward');
    this.refocus = from ? `.${from.classList.contains('step') ? 'step' : 'onward'}[data-way="${way}"]` : null;
    if (reducedMotion.matches) {
      this.go(next);
      return;
    }
    this.moving = true;
    const stage = $('stage');
    const photo = $('photo');
    let fallback = 0;
    const arrived = () => {
      window.clearTimeout(fallback);
      photo.removeEventListener('transitionend', arrived);
      stage.classList.remove(`going-${way}`);
      this.moving = false;
      this.go(next);
    };
    photo.addEventListener('transitionend', arrived);
    fallback = window.setTimeout(arrived, 600); // in case no transition ends
    stage.classList.add(`going-${way}`);
  }

  private go(photo: Photo): void {
    this.trip++;
    setAddress(hashOf(photo.id), true);
    this.arrive(photo);
  }

  private arrive(photo: Photo): void {
    this.here = photo;
    this.showingToday = false;
    const img = $<HTMLImageElement>('photo');
    img.classList.add('loading');
    img.onload = () => {
      img.classList.remove('loading');
      // which old photo is on screen, once it is (not today's picture, shown in the same place)
      if (!this.showingToday) img.dataset.photo = photo.id;
      // the photograph ahead, once this one is shown (the very file it will be shown with); the
      // other ways once one lingers here (looking around, one turns), or points at them
      this.fetchAhead(photo.links.forward?.id);
      window.clearTimeout(this.lingered);
      this.lingered = window.setTimeout(() => {
        for (const way of ['left', 'right', 'back'] as const) this.fetchAhead(photo.links[way]?.id);
      }, LINGER_MS);
    };
    drawPlate(photo);
    this.drawSteps(photo);
    this.drawWays(photo);
    this.drawAbout();
    // the photos it leads to, some perhaps in cells still to come: their ways and dates then
    const led = [...Object.values(photo.links).map((link) => link?.id), ...photo.eras].filter((id): id is string => !!id);
    const way = this.refocus; // taken from the keyboard: in focus again here
    this.refocus = null;
    if (way) ($('walk').querySelector<HTMLElement>(way) ?? $('to-plan')).focus({ preventScroll: true });
    if (led.some((id) => !this.album.get(id))) {
      void Promise.allSettled(led.map((id) => this.album.load(id))).then(() => {
        if (this.here !== photo) return;
        keepingFocus(() => {
          this.drawWays(photo);
          this.drawEras(photo);
        }, way);
      });
    }
    this.maps?.show(photo);
    setAddress(hashOf(photo.id), false); // last: the address never stands in the way of the photo
  }

  private drawSteps(photo: Photo): void {
    $('steps').replaceChildren(
      ...WAYS.filter(({ way }) => photo.links[way]).map(({ way, label, arrow }) => {
        const link = photo.links[way]!;
        const step = button('step', '', () => this.step(way));
        step.dataset.way = way;
        step.setAttribute('aria-label', `${label} (${distanceLabel(link.distance_m)})`);
        step.innerHTML =
          `<svg viewBox="0 0 54 54" aria-hidden="true"><path d="${arrow}" fill="none" ` +
          'stroke="currentColor" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
        if (way === 'forward' || way === 'back') {
          step.append(Object.assign(document.createElement('span'), { textContent: distanceLabel(link.distance_m) }));
        }
        return step;
      }),
    );
  }

  /** The size of a photograph for its frame on the stage, fitted in it as style.css does
   *  (object-fit: contain): the frame as last drawn, or before any photograph is, as style.css
   *  sets it (#stage, #photo). */
  private sizeFor(photo: Photo): string {
    const [w, h] = [window.innerWidth, window.innerHeight];
    const frame = this.box.width
      ? this.box
      : w <= 820
        ? { width: w * 0.96, height: h * 0.68 - h * 0.03 } // a phone: 68svh, inset 1.5vh 2vw
        : { width: w - 340 - w * 0.06, height: h * 0.94 }; // the side column, inset 3vh 3vw
    const shown = photo.aspect ? Math.min(frame.width, frame.height / photo.aspect) : frame.width;
    return fitting(photo.images, shown * density());
  }

  /** Fetch ahead, quietly, the photograph `id` names: the very file it will be shown with (the
   *  browser keeps it; asking again is free). */
  private fetchAhead(id: string | undefined): void {
    void this.album
      .load(id)
      .then((photo) => photo && Object.assign(new Image(), { fetchPriority: 'low', src: DATA + this.sizeFor(photo) }))
      .catch(() => {});
  }

  /** Where each way leads: the photograph there, small, with how far and when; laid out as
   *  the arrows are. Pointing at an arrow lights its way, and the way its arrow. */
  private drawWays(photo: Photo): void {
    $('onwards').replaceChildren(
      ...WAYS.flatMap(({ way, label }) => {
        const link = photo.links[way];
        const there = this.album.get(link?.id);
        if (!link || !there) return [];
        const item = button('onward', '', () => this.step(way));
        item.dataset.way = way;
        const img = Object.assign(document.createElement('img'), {
          alt: '',
          loading: 'lazy',
          sizes: '56px', // as wide as style.css draws it (.onward img)
        });
        // after the photograph: on a slow line, they would hold it back
        void this.seen.then(() => Object.assign(img, { srcset: srcsetOf(there.images), src: DATA + largest(there.images) }));
        img.classList.toggle('mirrored', !!there.flipped);
        const words = document.createElement('span');
        words.className = 'onward-words';
        words.append(
          Object.assign(document.createElement('span'), { className: 'onward-label', textContent: label }),
          Object.assign(document.createElement('span'), {
            className: 'onward-when',
            textContent: `${distanceLabel(link.distance_m)}, ${yearsLabel(there.years) || 'date inconnue'}`,
          }),
        );
        item.append(img, words);
        item.setAttribute('aria-label', `${label} : ${there.title}, ${whenLabel(there.years)}, à ${distanceLabel(link.distance_m)}`);
        return item;
      }),
    );
  }

  /** The picture and what is said of it: the archive photograph, or the view of today. */
  private drawAbout(): void {
    const photo = this.here;
    const today = this.showingToday ? photo.today : null;
    const img = $<HTMLImageElement>('photo');
    img.src = DATA + (today ? today.image : this.sizeFor(photo));
    img.alt = today ? "Le même endroit aujourd'hui" : photo.title;
    img.classList.toggle('mirrored', !today && !!photo.flipped); // a print turned the right way
    clipToPlate(img, today ? {} : photo); // an Albert-Kahn plate: its frame left out
    $('when').textContent = today ? today.taken.slice(0, 4) : whenLabel(photo.years);
    $('title').textContent = photo.title;
    $('caption').textContent = photo.caption ?? '';
    $('place').textContent = placeNote(photo);
    $('credit').replaceChildren(
      ...(today
        ? [`Vue d'aujourd'hui : ${today.credit}. `, ...outLinks(today.url, 'Ouvrir dans Panoramax')]
        : [`${photo.photographer}. ${photo.credit}. `, ...outLinks(photo.record_url, 'Voir la notice du musée')]),
    );
    this.drawEras(photo);
  }

  private drawEras(photo: Photo): void {
    const eras = erasOf(photo, (id) => this.album.get(id));
    const buttons: HTMLButtonElement[] =
      eras.length > 1
        ? eras.map((p) => {
            const era = button('era', yearsLabel(p.years) || 's. d.', () => p !== photo && this.go(p));
            era.setAttribute('aria-pressed', String(p === photo && !this.showingToday));
            return era;
          })
        : [];
    $('no-3d').hidden = setDoor3d($('photo-3d'), photo); // a statement, not one of the dates
    if (photo.today) {
      const today = button('era today', "Aujourd'hui", () => this.toggleToday());
      today.setAttribute('aria-pressed', String(this.showingToday));
      buttons.push(today);
    }
    $('eras').replaceChildren(...buttons);
  }

  /** Swap the photograph for the view of the same place today, in the same frame. */
  toggleToday(): void {
    if (!this.here.today) return;
    this.showingToday = !this.showingToday;
    this.drawAbout();
  }
}

loadIndex()
  .then((index) => new Walker(index))
  .catch(() => {
    $('home').hidden = false;
    $('welcome').hidden = false;
    $('welcome-text').textContent = NOT_LOADED;
  });
