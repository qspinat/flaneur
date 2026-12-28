import { describe, expect, it, vi } from 'vitest';
import { Album, Cells, cellOf, cellsAround, nearestCell, type Grid, type Index, type Listed } from './data';
import { NotFetched, type Photo } from './walk';

const GRID: Grid = [0.0034, 0.00225];
const HERE = { lon: 2.3421, lat: 48.8501 };
const EAST = { ...HERE, lon: HERE.lon + GRID[0] };
const [CELL, NEXT] = ['688_21711', '689_21711']; // as tiles.cell names them

const listed = (id: string, at: typeof HERE): Listed => ({ id, ...at, heading: null, years: [1900, 1900], in_3d: false, home: null });
const index = (photos: Listed[], walk: Record<string, string> = { [CELL]: 'h1', [NEXT]: 'h2' }): Index => ({ grid: GRID, start: null, photos, files: { walk, scene: {} } });
const whole = (id: string) => ({ id }) as unknown as Photo;

describe('the cells', () => {
  it('are those the pipeline names', () => {
    expect([cellOf(GRID, HERE), cellOf(GRID, EAST)]).toEqual([CELL, NEXT]);
  });

  it('are loaded around a place as far as one sees', () => {
    const middle = { lon: 688.5 * GRID[0], lat: 21711.5 * GRID[1] };
    const byTheEast = { ...middle, lon: 688.95 * GRID[0] };
    const corner = { ...byTheEast, lat: 21711.05 * GRID[1] };

    expect(cellsAround(GRID, middle)).toEqual([CELL]);
    expect(cellsAround(GRID, byTheEast)).toEqual([CELL, NEXT]);
    expect(cellsAround(GRID, corner).toSorted()).toEqual(['688_21710', CELL, '689_21710', NEXT]);
  });

  it('give a place its own, else the nearest', () => {
    expect(nearestCell(GRID, ['689_21711', CELL, '600_21700'], HERE)).toBe(CELL);
    expect(nearestCell(GRID, ['600_21700', '690_21711', '699_21711'], HERE)).toBe('690_21711');
  });

  it('are asked for once, not at all when there is none, and again after a failure', async () => {
    const fetched = vi.fn(async (name: string) => name);
    const cells = new Cells('walk', index([]), fetched);
    fetched.mockRejectedValueOnce(new Error('offline'));

    await expect(cells.load(CELL)).rejects.toThrow('offline');
    expect(await cells.load(CELL)).toBe(`walk/${CELL}.h1.json`);
    await cells.load(CELL);
    expect(await cells.load('9_9')).toBeNull();

    expect(fetched).toHaveBeenCalledTimes(2);
  });

  it('tell a file that is no more from a line that fails', async () => {
    const gone = vi.fn(async () => {});
    const errors = [new Error('offline'), new NotFetched('x', 503), new NotFetched('x', 404)];
    const cells = new Cells('walk', index([]), () => Promise.reject(errors.shift()), gone);

    for (let i = 0; i < 2; i++) await cells.load(CELL).catch(() => {});
    expect(gone).not.toHaveBeenCalled();
    await cells.load(CELL).catch(() => {});

    expect(gone).toHaveBeenCalledExactlyOnceWith('walk', CELL, 'h1');
  });
});

describe('the album', () => {
  it('loads a photo with those taken near, and no other', async () => {
    const fetched = vi.fn(async () => ({ photos: [whole('a'), whole('b')] }));
    const album = new Album(index([listed('a', HERE), listed('b', HERE), listed('c', EAST)]), fetched);

    const before = album.get('a');
    const a = await album.load('a');

    expect(before).toBeUndefined();
    expect([a?.id, album.get('b')?.id, album.get('c')]).toEqual(['a', 'b', undefined]);
    expect(await album.load('unknown')).toBeUndefined();
    expect(await album.load(null)).toBeUndefined();
    expect(fetched).toHaveBeenCalledExactlyOnceWith(`walk/${CELL}.h1.json`);
  });
});
