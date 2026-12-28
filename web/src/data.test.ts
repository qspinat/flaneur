import { describe, expect, it, vi } from 'vitest';
import { Album, Cells, Outdated, cellOf, cellsAround, nearestCell, type Index, type Listed } from './data';
import type { Photo } from './walk';

const HERE = { lon: 2.3421, lat: 48.8501 };
const EAST = { ...HERE, lon: HERE.lon + 0.0034 };

const listed = (id: string, at: typeof HERE): Listed => ({ id, ...at, heading: null, years: [1900, 1900], in_3d: false, home: null });
const index = (...photos: Listed[]): Index => ({ version: 'v1', start: null, photos, streets: [] });
const whole = (id: string) => ({ id }) as unknown as Photo;

describe('the cells', () => {
  it('are those the pipeline names', () => {
    expect(cellOf(HERE)).toBe('688_21711'); // tiles.cell(2.3421, 48.8501)
  });

  it('are loaded around a place as far as one sees', () => {
    const middle = { lon: 688.5 * 0.0034, lat: 21711.5 * 0.00225 };
    const byTheEast = { ...middle, lon: 688.95 * 0.0034 };
    const corner = { lon: 688.95 * 0.0034, lat: 21711.05 * 0.00225 };

    expect(cellsAround(middle)).toEqual(['688_21711']);
    expect(cellsAround(byTheEast)).toEqual(['688_21711', '689_21711']);
    expect(cellsAround(corner).toSorted()).toEqual(['688_21710', '688_21711', '689_21710', '689_21711']);
  });

  it('give the nearest with a street to a place with none', () => {
    expect(nearestCell(['600_21700', '690_21711', '699_21711'], HERE)).toBe('690_21711');
    expect(nearestCell([], HERE)).toBeNull();
  });

  it('are asked for once, not at all when there is none, and again after a failure', async () => {
    const fetched = vi.fn(async (name: string) => ({ version: 'v1', name }));
    const cells = new Cells('walk', 'v1', new Set(['1_1', '2_2']), fetched, () => {});
    fetched.mockRejectedValueOnce(new Error('offline'));

    await expect(cells.load('1_1')).rejects.toThrow('offline');
    expect((await cells.load('1_1'))?.name).toBe('walk/1_1.json?v=v1');
    await cells.load('1_1');
    expect(await cells.load('9_9')).toBeNull();

    expect(fetched).toHaveBeenCalledTimes(2);
  });
});

describe('a cell put online since the page opened', () => {
  it('is refused, and said, rather than mixed with the others', async () => {
    const failed = vi.fn();
    const cells = new Cells('scene', 'v1', new Set(['1_1']), async () => ({ version: 'v2' }), failed);

    await expect(cells.load('1_1')).rejects.toBeInstanceOf(Outdated);
    expect(failed).toHaveBeenCalledOnce();
  });
});

describe('the album', () => {
  it('loads a photo with those taken near, and no other', async () => {
    const asked: string[] = [];
    const album = new Album(index(listed('a', HERE), listed('b', HERE), listed('c', EAST)), async (name) => {
      asked.push(name);
      return { version: 'v1', photos: [whole('a'), whole('b')] };
    });

    const before = album.get('a');
    const a = await album.load('a');

    expect(before).toBeUndefined();
    expect([a?.id, album.get('b')?.id, album.get('c')]).toEqual(['a', 'b', undefined]);
    expect(asked).toEqual([`walk/${cellOf(HERE)}.json?v=v1`]);
    expect(await album.load('unknown')).toBeUndefined();
    expect(await album.load(null)).toBeUndefined();
  });
});
