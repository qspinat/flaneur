/** The site's data by area (see the pipeline's tiles.py): an index of every photo, loaded first,
 *  then the cells one walks in. */
import { DATA, json, type Photo } from './walk';

/** A photo as the index has it: what the plan draws. */
export interface Listed {
  id: string;
  lon: number;
  lat: number;
  heading: number | null;
  years: [number | null, number | null];
  in_3d: boolean;
  home: string | null; // the cell of the panorama it is placed in
}

export interface Index {
  version: string;
  start: string | null; // where a walk begins best
  photos: Listed[];
  streets: string[]; // the cells with panoramas
}

type Row = [string, number, number, number | null, number | null, number | null, string | null];

export async function loadIndex(): Promise<Index> {
  const { photos, ...rest } = await json<Omit<Index, 'photos'> & { photos: Row[] }>('index.json');
  return {
    ...rest,
    photos: photos.map(([id, lon, lat, heading, from, to, home]) => ({ id, lon, lat, heading, years: [from, to], in_3d: home != null, home })),
  };
}

const CELL_LON = 0.0034; // degrees, as tiles.py: about 250 m
const CELL_LAT = 0.00225;

type Place = { lon: number; lat: number };

export function cellOf({ lon, lat }: Place): string {
  return `${Math.floor(lon / CELL_LON)}_${Math.floor(lat / CELL_LAT)}`;
}

const REACH_M = 100; // what shows or is said of a place lies nearer (a photo faced: 60 m)
const REACH_LAT = REACH_M / 111_200; // in degrees
const REACH_LON = REACH_LAT / Math.cos((48.86 * Math.PI) / 180); // in Paris

/** The cells within reach of a place, its own first: one to four, a cell being wider. */
export function cellsAround({ lon, lat }: Place): string[] {
  const corners = [-1, 1].flatMap((i) => [-1, 1].map((j) => cellOf({ lon: lon + i * REACH_LON, lat: lat + j * REACH_LAT })));
  return [...new Set([cellOf({ lon, lat }), ...corners])];
}

/** The cell of `cells` nearest a place (none: null), for a place with no street near. */
export function nearestCell(cells: string[], { lon, lat }: Place): string | null {
  const away = (cell: string) => {
    const [x, y] = cell.split('_').map(Number);
    return Math.hypot(x + 0.5 - lon / CELL_LON, y + 0.5 - lat / CELL_LAT);
  };
  return cells.reduce<string | null>((best, cell) => (best && away(best) <= away(cell) ? best : cell), null);
}

/** A cell of another version than the index: the site was put online again meanwhile. */
export class Outdated extends Error {}

const RESTARTED = 'flaneur.restarted'; // the version started again for, in this tab

/** After a cell that could not be had: when the site was put online again since this page
 *  opened, the page starts again where it is (once a version, whatever the caches say). */
export async function restartIfOutdated(version: string): Promise<void> {
  const now = await fetch(`${DATA}index.json`, { cache: 'reload' }).then((r) => r.json() as Promise<{ version: string }>);
  if (now.version === version || sessionStorage.getItem(RESTARTED) === now.version) return;
  sessionStorage.setItem(RESTARTED, now.version);
  location.reload();
}

/** The cells of one kind (`walk`, `scene`), each asked for once; one that failed, again. */
export class Cells<T> {
  private asked = new Map<string, Promise<T | null>>();
  private folder: string;
  private version: string;
  private known: Set<string>; // those there are: the others hold nothing
  private fetched: (name: string) => Promise<T & { version: string }>;
  private failed: () => void;

  constructor(
    folder: string,
    version: string,
    known: Set<string>,
    fetched: (name: string) => Promise<T & { version: string }> = json,
    failed: () => void = () => void restartIfOutdated(version).catch(() => {}),
  ) {
    this.folder = folder;
    this.version = version;
    this.known = known;
    this.fetched = fetched;
    this.failed = failed;
  }

  load(cell: string): Promise<T | null> {
    let found = this.asked.get(cell);
    if (!found) {
      found = this.known.has(cell) ? this.read(cell) : Promise.resolve(null);
      this.asked.set(cell, found);
      found.catch(() => {
        this.asked.delete(cell);
        this.failed();
      });
    }
    return found;
  }

  private async read(cell: string): Promise<T> {
    const found = await this.fetched(`${this.folder}/${cell}.json?v=${this.version}`);
    if (found.version !== this.version) throw new Outdated(cell);
    return found;
  }
}

/** The photos of the walk, whole once their cell is loaded. */
export class Album {
  readonly listed: Map<string, Listed>;
  private whole = new Map<string, Photo>();
  private cells: Cells<{ photos: Photo[] }>;

  constructor(index: Index, fetched?: (name: string) => Promise<{ version: string; photos: Photo[] }>) {
    this.listed = new Map(index.photos.map((p) => [p.id, p]));
    this.cells = new Cells('walk', index.version, new Set(index.photos.map(cellOf)), fetched);
  }

  /** A photo already loaded. */
  get(id: string | null | undefined): Photo | undefined {
    return id ? this.whole.get(id) : undefined;
  }

  /** A photo, its cell loaded if need be; none unknown. */
  async load(id: string | null | undefined): Promise<Photo | undefined> {
    const listed = id ? this.listed.get(id) : undefined;
    if (listed && !this.whole.has(listed.id)) await this.cell(cellOf(listed));
    return this.get(id);
  }

  /** The photos taken in a cell. */
  async cell(cell: string): Promise<Photo[]> {
    const photos = (await this.cells.load(cell))?.photos ?? [];
    for (const p of photos) if (!this.whole.has(p.id)) this.whole.set(p.id, p);
    return photos;
  }

  /** The photos loaded so far. */
  all(): Photo[] {
    return [...this.whole.values()];
  }
}
