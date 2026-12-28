/** The site's data by area (see the pipeline's tiles.py): an index of every photo, loaded first,
 *  then the cells one walks in. */
import { NotFetched, json, type Photo } from './walk.ts'; // (.ts: the visual tests read this file as it is)

/** A photo as the index has it: what the plan draws. */
export type Listed = Pick<Photo, 'id' | 'lon' | 'lat' | 'heading' | 'years' | 'in_3d'> & {
  home: string | null; // the cell of the panorama it is placed in
};

export type Grid = [lon: number, lat: number]; // a cell's sides, in degrees
type Kind = 'walk' | 'scene';

export interface Index {
  grid: Grid;
  start: string | null; // where a walk begins best
  photos: Listed[];
  files: Record<Kind, Record<string, string>>; // each cell there is, and its content's hash
}

type Row = [string, number, number, number | null, number | null, number | null, string | null];

export async function loadIndex(): Promise<Index> {
  const { photos, ...rest } = await json<Omit<Index, 'photos'> & { photos: Row[] }>('index.json');
  return {
    ...rest,
    photos: photos.map(([id, lon, lat, heading, from, to, home]) => ({ id, lon, lat, heading, years: [from, to], in_3d: home != null, home })),
  };
}

type Place = { lon: number; lat: number };

const REACH = 0.4; // of a cell, 100 m: what shows or is said of a place lies nearer (a photo faced: 60 m)

/** The cell a place is in, or the one `east` and `north` of it (in cells). */
export function cellOf([w, h]: Grid, { lon, lat }: Place, east = 0, north = 0): string {
  return `${Math.floor(lon / w + east)}_${Math.floor(lat / h + north)}`;
}

/** The cells within reach of a place: one to four, a cell being wider. */
export function cellsAround(grid: Grid, place: Place): string[] {
  const either = [-REACH, REACH];
  return [...new Set(either.flatMap((east) => either.map((north) => cellOf(grid, place, east, north))))];
}

/** Of `cells`, the nearest a place: its own, if it is one. */
export function nearestCell([w, h]: Grid, cells: string[], { lon, lat }: Place): string {
  const away = (cell: string) => {
    const [x, y] = cell.split('_').map(Number);
    return Math.hypot(Math.max(x - lon / w, 0, lon / w - x - 1), Math.max(y - lat / h, 0, lat / h - y - 1));
  };
  return cells.reduce((best, cell) => (away(best) <= away(cell) ? best : cell));
}

const RESTARTED = 'flaneur.restarted'; // the file this tab started again for

/** A file that is no more: the site was put online again since the page opened. The page starts
 *  again where it is, once the index says so too (once a file, whatever the caches say). */
async function restart(kind: Kind, cell: string, hash: string): Promise<void> {
  const { files } = await json<Index>('index.json', { cache: 'reload' });
  const file = `${kind}/${cell}.${hash}`;
  if (files[kind][cell] === hash || sessionStorage.getItem(RESTARTED) === file) return;
  sessionStorage.setItem(RESTARTED, file);
  location.reload();
}

/** The cells of one kind, each asked for once; one that failed, again. */
export class Cells<T> {
  private asked = new Map<string, Promise<T | null>>();
  private kind: Kind;
  private hashes: Record<string, string>;
  private fetched: (name: string) => Promise<T>;
  private gone: typeof restart;

  constructor(kind: Kind, index: Index, fetched: (name: string) => Promise<T> = json, gone = restart) {
    this.kind = kind;
    this.hashes = index.files[kind];
    this.fetched = fetched;
    this.gone = gone;
  }

  /** What a cell holds (null: nothing there). */
  load(cell: string): Promise<T | null> {
    const hash = this.hashes[cell];
    if (!hash) return Promise.resolve(null);
    let found = this.asked.get(cell);
    if (!found) {
      found = this.fetched(`${this.kind}/${cell}.${hash}.json`);
      this.asked.set(cell, found);
      found.catch((error) => {
        this.asked.delete(cell);
        if (error instanceof NotFetched && error.status === 404) void this.gone(this.kind, cell, hash).catch(() => {});
      });
    }
    return found;
  }
}

/** The photos of the walk, whole once their cell is loaded. */
export class Album {
  readonly listed: Map<string, Listed>;
  private grid: Grid;
  private whole = new Map<string, Photo>();
  private byCell = new Map<string, Photo[]>();
  private cells: Cells<{ photos: Photo[] }>;

  constructor(index: Index, fetched?: (name: string) => Promise<{ photos: Photo[] }>) {
    this.grid = index.grid;
    this.listed = new Map(index.photos.map((p) => [p.id, p]));
    this.cells = new Cells('walk', index, fetched);
  }

  /** A photo already loaded. */
  get(id: string | null | undefined): Photo | undefined {
    return id ? this.whole.get(id) : undefined;
  }

  /** A photo, its cell loaded if need be; none unknown. */
  async load(id: string | null | undefined): Promise<Photo | undefined> {
    const listed = id ? this.listed.get(id) : undefined;
    if (listed && !this.whole.has(listed.id)) await this.cell(cellOf(this.grid, listed));
    return this.get(id);
  }

  /** The photos taken in a cell, loaded. */
  async cell(cell: string): Promise<void> {
    const photos = (await this.cells.load(cell))?.photos ?? [];
    this.byCell.set(cell, photos);
    for (const p of photos) this.whole.set(p.id, p);
  }

  /** The photos taken in a cell, if loaded. */
  taken(cell: string): Photo[] {
    return this.byCell.get(cell) ?? [];
  }
}
