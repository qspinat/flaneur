// The 3D walk's scene (scene/<cell>.json, see pipeline tiles.py) and what is worked out of it
// without the viewer: where photos show, the way on, the photo of the walk one faces.
import type { Cutting } from '../plate';
import { shownIn, type Photo } from '../walk';

export type Link = [index: number, bearing: number, metres: number, cell?: string]; // no cell: its own

/** A panorama of today: levelled from its azimuth (where its picture's centre faces), roll and
 *  pitch (as measured by the pipeline's `flaneur level`). */
export interface Panorama {
  id: string;
  lon: number;
  lat: number;
  azimuth: number;
  roll: number;
  pitch: number;
  taken: string;
  credit: number; // in Scene.credits
  image: string; // on the site (a photo in it), else on Panoramax
  links: Link[]; // the next ones along the street, by index in their cell's panoramas
  cell: string; // the cell it is in (said by Street)
}

/** An old photo in a panorama: a 3×3 matrix (row by row) from the photo's [0, 1]² to
 *  directions in the panorama picture's own frame (see the pipeline's registration). */
export interface Registration {
  panorama: string;
  m: number[];
  view: { heading: number; pitch: number; fov: number };
}

/** Where a photo shows: a flat print in a panorama. */
export interface Shown {
  panorama: string;
  registration: Registration;
  strength: number;
  metres: number; // how far its panorama stands from the photo's home (0 there)
}

/** What of it is drawn (Cutting): the plate its prints were cut to, else the walk's framing of
 *  it (the scene says which). */
export interface OldPhoto extends Cutting {
  id: string;
  title: string;
  years: [number | null, number | null];
  credit: string;
  image: string;
  images: Record<string, string> | null; // each size, as the walk has it
  flipped: boolean;
  shown: Shown[]; // its home first
  status: 'checked' | 'near' | 'automatic'; // said yes or placed by hand; near; not seen yet
  unchecked_area: boolean; // automatic: its matcher does not pass the check in its area yet
  proposed_marks: boolean; // automatic: it rests on landmarks only proposed
  unsure_sources: boolean; // automatic: found mostly from volunteers' panoramas nothing checks
  pin_approx: boolean; // its photographer's place only approached: a print's panorama
}

/** A cell's scene, as read. */
export interface Scene {
  credits: string[];
  panoramas: Panorama[];
  photos: OldPhoto[];
}

/** The street as loaded so far, a cell at a time. */
export class Street {
  readonly panoramas: Panorama[] = [];
  readonly photos: OldPhoto[] = [];
  readonly credits: string[] = [];
  private cells = new Map<string, Panorama[]>();
  private byId = new Map<string, Panorama>();

  add(cell: string, scene: Scene): void {
    if (this.cells.has(cell)) return;
    const credits = scene.credits.map((credit) => {
      const known = this.credits.indexOf(credit);
      return known >= 0 ? known : this.credits.push(credit) - 1;
    });
    for (const p of scene.panoramas) {
      Object.assign(p, { cell, credit: credits[p.credit] });
      this.byId.set(p.id, p);
    }
    this.cells.set(cell, scene.panoramas);
    this.panoramas.push(...scene.panoramas);
    this.photos.push(...scene.photos);
  }

  panorama(id: string): Panorama | undefined {
    return this.byId.get(id);
  }

  /** Where a link of `here` leads (none: its cell not loaded). */
  led(here: Panorama, [index, , , cell]: Link): Panorama | undefined {
    return this.cells.get(cell ?? here.cell)?.[index];
  }

  /** The panorama a photo was placed in. */
  homeOf(photo: OldPhoto): Panorama | undefined {
    return this.byId.get(photo.shown[0].panorama);
  }
}

/** A photo of the walk, where it was taken (see walk.ts). */
export type WalkSpot = Pick<Photo, 'id' | 'lon' | 'lat' | 'heading' | 'street' | 'arrondissement'>;

const rad = (degrees: number) => (degrees * Math.PI) / 180;
const STEP_DEG = 45; // a link this far from the way one looks is not ahead
const POINTED_M = 40; // a photo whose home is this near is pointed to when not shown here
const RETURN_M = 60;
const METRES_PER_DEGREE_TURNED = 0.2; // facing the other way weighs as 36 m further
const UNKNOWN_TURN_DEG = 90; // a photo whose direction is not known: as if facing aside

const EDGE_PX = 16; // an old photo's pin out of sight: on the screen's edge, this far in
const EDGE_TOP = 0.42; // at this height of the screen, the next ones on that edge below it
const EDGE_STEP_PX = 48;
const EDGE_FREE_PX = 270; // kept free at the foot for the controls (old and today, the years, the map, the photos of here)

/** A pin: how far the way to its photo turns from the way one looks (degrees), where its photo
 *  falls on the screen, and whether the photo is drawn here. */
export interface Pin {
  turned: number;
  at: { x: number; y: number };
  here: boolean;
}

/** Where the pins stand: a pin whose photo is in sight (on the screen, ahead) where the photo is,
 *  hidden if the photo is drawn here (seen: nothing to say); the others on the edge one would
 *  turn toward, the nearest to the way one looks first, as many as fit above the controls (the
 *  others hidden: their order kept as one turns). */
export function pinPlaces(pins: Pin[], { width, height }: { width: number; height: number }): { hidden: boolean; side: 'left' | 'right' | null; left: number; top: number }[] {
  const inSight = ({ turned, at }: Pin) =>
    Math.abs(turned) < 90 && at.x >= EDGE_PX && at.x <= width - EDGE_PX && at.y >= EDGE_PX && at.y <= height - EDGE_PX;
  const fit = Math.max(1, Math.floor((height * (1 - EDGE_TOP) - EDGE_FREE_PX) / EDGE_STEP_PX) + 1);
  const rank = new Map<Pin, number>();
  for (const side of ['left', 'right'] as const) {
    const there = pins.filter((p) => !inSight(p) && (p.turned < 0) === (side === 'left'));
    there.sort((a, b) => Math.abs(a.turned) - Math.abs(b.turned)).forEach((p, n) => rank.set(p, n));
  }
  return pins.map((p) => {
    if (inSight(p)) return { hidden: p.here, side: null, left: p.at.x, top: p.at.y };
    const side = p.turned < 0 ? 'left' : 'right';
    const n = rank.get(p)!;
    return { hidden: n >= fit, side, left: side === 'left' ? EDGE_PX : width - EDGE_PX, top: height * EDGE_TOP + n * EDGE_STEP_PX };
  });
}

/** From a to b, in degrees within (-180, 180]. */
export function turn(a: number, b: number): number {
  const d = ((((b - a) % 360) + 540) % 360) - 180;
  return d === -180 ? 180 : d;
}

/** Metres east and north from a to b (near enough for a street). */
function offset(a: { lon: number; lat: number }, b: { lon: number; lat: number }): [number, number] {
  const metres = 111_320;
  return [(b.lon - a.lon) * metres * Math.cos(rad(a.lat)), (b.lat - a.lat) * metres];
}

function bearing(a: { lon: number; lat: number }, b: { lon: number; lat: number }): number {
  const [east, north] = offset(a, b);
  return ((Math.atan2(east, north) * 180) / Math.PI + 360) % 360;
}

function metres(a: { lon: number; lat: number }, b: { lon: number; lat: number }): number {
  return Math.hypot(...offset(a, b));
}

/** A camera's right, ahead and up in the world (east, north, up), as rows: facing `azimuth`,
 *  its nose raised `pitch`, then leaning `roll` to its right (degrees): match.camera_axes. */
export function cameraAxes(azimuth: number, pitch: number, roll: number): number[][] {
  const [h, p, r] = [rad(azimuth), rad(pitch), rad(roll)];
  const forward = [Math.sin(h) * Math.cos(p), Math.cos(h) * Math.cos(p), Math.sin(p)];
  const right = [Math.cos(h), -Math.sin(h), 0];
  const down = [
    forward[1] * right[2] - forward[2] * right[1],
    forward[2] * right[0] - forward[0] * right[2],
    forward[0] * right[1] - forward[1] * right[0],
  ];
  return [
    right.map((v, i) => Math.cos(r) * v + Math.sin(r) * down[i]),
    forward,
    right.map((v, i) => Math.sin(r) * v - Math.cos(r) * down[i]),
  ];
}

/** The viewer's correction that levels a panorama (found right in the spike: its tilt the
 *  opposite of the pitch measured, its roll the same). */
export function correction(p: Panorama): { pan: number; tilt: number; roll: number } {
  return { pan: 0, tilt: rad(-p.pitch), roll: rad(p.roll) };
}

/** The viewer's yaw (radians) for a compass bearing (degrees), in a panorama. */
export function yawOf(p: Panorama, bearingDeg: number): number {
  return rad(turn(0, bearingDeg - p.azimuth));
}

/** The compass bearing (degrees) the viewer's yaw (radians) faces, in a panorama. */
export function bearingOf(p: Panorama, yaw: number): number {
  return ((yaw * 180) / Math.PI + p.azimuth + 360) % 360;
}

/** The photos shown on a panorama, in the years chosen, each with how it shows there, in the
 *  order they are drawn (the last on top): those carried here, the farthest from its home first,
 *  then those whose home this is. */
export function shownHere(photos: OldPhoto[], panorama: string, range: [number, number], whole: boolean): [OldPhoto, Shown][] {
  const found: [OldPhoto, Shown][] = [];
  for (const photo of photos) {
    const here = photo.shown.find((s) => s.panorama === panorama);
    if (here && shownIn(photo.years, range, whole)) found.push([photo, here]);
  }
  const under = ([photo, here]: [OldPhoto, Shown]) => (photo.shown[0].panorama === panorama ? -1 : here.metres);
  return found.sort((a, b) => under(b) - under(a) || a[1].strength - b[1].strength);
}

/** An old photo taken this near where one stands is « d'ici »: as near as a panorama must be to
 *  a camera for the 3D walk to show its street (the export's STREET_3D_M). */
const HERE_M = 20;

/** The old photos taken near where one stands (`here`) that the street does not show, nor
 *  points to (`shownNear`: their ids): each with how far its camera stood and how far the way it
 *  looked turns from the way one looks (`looking`), from the left of one's view to its right. */
export function photosNear(
  walk: Photo[],
  here: { lon: number; lat: number },
  shownNear: Set<string>,
  looking: number,
): { photo: Photo; metres: number; turned: number }[] {
  return walk
    .filter((p) => !shownNear.has(p.id))
    .map((photo) => ({ photo, metres: metres(here, photo) }))
    .filter(({ metres: m }) => m <= HERE_M)
    .map((near) => ({ ...near, turned: turn(looking, near.photo.heading ?? looking) }))
    .sort((a, b) => a.turned - b.turned);
}

/** The photos near, in the years chosen, not shown on this panorama: the way to their home. */
export function pointers(street: Street, here: Panorama, range: [number, number], whole: boolean): { photo: OldPhoto; home: Panorama; bearing: number }[] {
  const found = [];
  for (const photo of street.photos) {
    if (!shownIn(photo.years, range, whole) || photo.shown.some((s) => s.panorama === here.id)) continue;
    const home = street.homeOf(photo);
    if (home && metres(here, home) <= POINTED_M) found.push({ photo, home, bearing: bearing(here, home) });
  }
  return found;
}

/** The panorama along the link most nearly the way one looks, if one is ahead. */
export function stepTarget(street: Street, here: Panorama, heading: number): Panorama | null {
  const ahead = here.links.filter((link) => Math.abs(turn(heading, link[1])) <= STEP_DEG && street.led(here, link));
  if (!ahead.length) return null;
  const best = ahead.reduce((a, b) => (Math.abs(turn(heading, a[1])) <= Math.abs(turn(heading, b[1])) ? a : b));
  return street.led(here, best) ?? null;
}

export function nearestTo(street: Street, lon: number, lat: number): Panorama {
  const spot = { lon, lat };
  return street.panoramas.reduce((a, b) => (metres(a, spot) <= metres(b, spot) ? a : b));
}

/** The photo of the walk nearest where one stands and facing most nearly the way one looks;
 *  null when none was taken within 60 m. */
export function toward(walk: WalkSpot[], here: Panorama, heading: number): WalkSpot | null {
  let best: WalkSpot | null = null;
  let bestCost = Infinity;
  for (const p of walk) {
    const distance = metres(here, p);
    if (distance > RETURN_M) continue;
    const turned = p.heading == null ? UNKNOWN_TURN_DEG : Math.abs(turn(heading, p.heading));
    const cost = distance + turned * METRES_PER_DEGREE_TURNED;
    if (cost < bestCost) [best, bestCost] = [p, cost];
  }
  return best;
}

const STATUS: Record<OldPhoto['status'], string> = {
  checked: 'Placement vérifié.',
  near: 'Placement approché : le bon lieu, le cadrage à reprendre.',
  automatic: 'Placement automatique, pas encore vérifié.',
};

/** What a photo's card says of how sure its placement is. */
export function statusLabel(photo: OldPhoto): string {
  const notes = [STATUS[photo.status]];
  if (photo.unchecked_area) notes.push('La méthode n\'est pas encore contrôlée dans ce quartier.');
  if (photo.proposed_marks) notes.push('Ses repères sont proposés, pas encore vérifiés.');
  if (photo.unsure_sources) notes.push('Trouvé surtout depuis des panoramas de bénévoles dont la position n\'est pas vérifiée.');
  if (photo.pin_approx) notes.push('Lieu du photographe approché.');
  return notes.join(' ');
}
