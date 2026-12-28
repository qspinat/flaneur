import { describe, expect, it } from 'vitest';
import type { Photo } from '../walk';
import {
  photosNear,
  pinPlaces,
  bearingOf,
  cameraAxes,
  correction,
  nearestTo,
  pointers,
  shownHere,
  statusLabel,
  linkAhead,
  toward,
  turn,
  yawOf,
  type OldPhoto,
  type Panorama,
  type Scene,
  Street,
} from './walk3d';

const REG = { panorama: 'p1', m: [1, 0, 0, 0, 1, 0, 0, 0, 1], view: { heading: 30, pitch: 5, fov: 75 } };

function panorama(id: string, lon: number, links: [number, number, number][] = []): Panorama {
  return { id, lon, lat: 48.852, azimuth: 120, roll: 2, pitch: -1, taken: '2024-05-01', credit: 0, image: `${id}.jpg`, links, cell: '' };
}

/** A photo shown on these panoramas ([panorama, metres from its home]), its home first. */
function photo(id: string, years: [number, number], shown: [string, number][]): OldPhoto {
  return {
    id,
    title: 'Rue',
    years,
    credit: 'Paris Musées',
    image: `photos/${id}.webp`,
    images: null,
    flipped: false,
    shown: shown.map(([p, metres]) => ({ panorama: p, registration: { ...REG, panorama: p }, strength: 1, metres })),
    status: 'checked',
    unchecked_area: false,
    proposed_marks: false,
    unsure_sources: false,
    pin_approx: false,
  };
}

const SCENE: Scene = {
  credits: ['Panoramax'],
  panoramas: [panorama('p1', 2.3466, [[1, 90, 7]]), panorama('p2', 2.3467, [[0, 270, 7]]), panorama('p3', 2.351)],
  photos: [
    photo('a', [1900, 1900], [['p1', 0], ['p2', 7]]),
    photo('b', [1860, 1860], [['p2', 0]]),
    photo('c', [1910, 1910], [['p3', 0], ['p1', 30]]),
    photo('d', [1905, 1905], [['p3', 0], ['p1', 12]]),
    photo('f', [1940, 1940], [['p1', 0]]),
  ],
};

const STREET = new Street();
STREET.add('0_0', SCENE);

describe('the street, loaded a cell at a time', () => {
  const there = (): Scene => ({
    credits: ['Bénévole', 'Panoramax'],
    panoramas: [{ ...panorama('q1', 2.3468), links: [[1, 270, 7, '0_0']] }, { ...panorama('q2', 2.3469), credit: 1 }],
    photos: [photo('g', [1900, 1900], [['q1', 0]])],
  });
  const near = (): Scene => ({ ...structuredClone(SCENE), panoramas: [panorama('p1', 2.3466), { ...panorama('p2', 2.3467), links: [[0, 90, 7, '1_0']] }] });

  it('leads across cells once both are there, nowhere before', () => {
    const street = new Street();
    street.add('0_0', near());
    const p2 = street.panorama('p2')!;

    const before = street.led(p2, linkAhead(p2, 90)!);
    street.add('1_0', there());
    const q1 = street.led(p2, linkAhead(p2, 90)!)!;

    expect(before).toBeUndefined();
    expect(q1.id).toBe('q1');
    expect(street.led(q1, linkAhead(q1, 270)!)?.id).toBe('p2');
  });

  it('keeps each picture its own credit, and a cell added twice once', () => {
    const street = new Street();
    street.add('0_0', near());
    street.add('1_0', there());
    street.add('1_0', there());

    expect(['p1', 'q1', 'q2'].map((id) => street.credits[street.panorama(id)!.credit])).toEqual(['Panoramax', 'Bénévole', 'Panoramax']);
    expect(street.photos.filter((p) => p.id === 'g')).toHaveLength(1);
  });
});

describe('the 3D walk', () => {
  it('levels a panorama as the pipeline does', () => {
    const axes = cameraAxes(198, -8.4, 6.9); // match.camera_axes(198, -8.4, 6.9)
    const expected = [
      [-0.938745, 0.32347, -0.118848],
      [-0.305702, -0.940854, -0.146083],
      [-0.159072, -0.100803, 0.982107],
    ];
    axes.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(expected[i][j], 5)));
  });

  it('turns the viewer by the measured tilt, the way the spike found it right', () => {
    expect(correction(SCENE.panoramas[0])).toEqual({ pan: 0, tilt: (1 * Math.PI) / 180, roll: (2 * Math.PI) / 180 });
    expect(yawOf(SCENE.panoramas[0], 150)).toBeCloseTo((30 * Math.PI) / 180, 9);
  });

  it('shows the photos on this panorama, in the years, its own on top, then the nearest copies', () => {
    const here = shownHere(SCENE.photos, 'p1', [1890, 1920], false);

    expect(here.map(([p]) => p.id)).toEqual(['c', 'd', 'a']); // drawn in this order: the last on top
    expect(shownHere(SCENE.photos, 'p1', [1908, 1920], false).map(([p]) => p.id)).toEqual(['c']);
  });

  it('points to the photos near whose copies stopped, toward their home', () => {
    const found = pointers(STREET, SCENE.panoramas[1], [1850, 1950], true);

    expect(found.map((p) => p.photo.id)).toEqual(['f']); // a and b show here; f only on p1
    expect(found[0].bearing).toBeCloseTo(270, 0); // p1 lies west of p2
  });

  it('steps along the link most nearly ahead, none when none is', () => {
    const [p1] = SCENE.panoramas;

    expect(STREET.led(p1, linkAhead(p1, 80)!)?.id).toBe('p2');
    expect(linkAhead(p1, 200)).toBeNull();
  });

  it('starts at the panorama nearest a spot', () => {
    expect(nearestTo(STREET, 2.3509, 48.852).id).toBe('p3');
  });

  it('finds the photo of the walk nearest where one stands and facing the way one looks', () => {
    const walk = [
      { id: 'w1', lon: 2.3466, lat: 48.852, heading: 90, street: null, arrondissement: 5 },
      { id: 'w2', lon: 2.3466, lat: 48.852, heading: 270, street: null, arrondissement: 5 },
      { id: 'far', lon: 2.36, lat: 48.86, heading: 90, street: null, arrondissement: 5 },
    ];

    expect(toward(walk, SCENE.panoramas[0], 260)?.id).toBe('w2');
    expect(toward(walk, panorama('x', 2.38), 90)).toBeNull();
  });
});

describe('the way one looks', () => {
  it('is a compass bearing turned back from the viewer’s yaw', () => {
    const p = SCENE.panoramas[0]; // azimuth 120
    for (const bearing of [0, 30, 150, 300]) expect(bearingOf(p, yawOf(p, bearing))).toBeCloseTo(bearing, 9);
  });
});

describe('turning', () => {
  it('turns by -180 to 180 degrees, an opposite way by +180', () => {
    expect(turn(0, 180)).toBe(180);
    expect(turn(350, 10)).toBe(20);
    expect(turn(10, 350)).toBe(-20);
  });
});

describe('statusLabel', () => {
  const base = photo('a', [1900, 1900], []);

  it('says a placement checked, near, or automatic', () => {
    expect(statusLabel({ ...base, status: 'checked' })).toBe('Placement vérifié.');
    expect(statusLabel({ ...base, status: 'near' })).toBe('Placement approché : le bon lieu, le cadrage à reprendre.');
    expect(statusLabel({ ...base, status: 'automatic' })).toBe('Placement automatique, pas encore vérifié.');
  });

  it('says when its photographer\'s place is only approached (a print\'s panorama), last', () => {
    expect(statusLabel({ ...base, status: 'checked', pin_approx: true })).toBe(
      'Placement vérifié. Lieu du photographe approché.',
    );
  });

  it('adds what an automatic one is not sure of yet', () => {
    expect(statusLabel({ ...base, status: 'automatic', unchecked_area: true, proposed_marks: true })).toBe(
      'Placement automatique, pas encore vérifié. La méthode n\'est pas encore contrôlée dans ce quartier. Ses repères sont proposés, pas encore vérifiés.',
    );
    expect(statusLabel({ ...base, status: 'automatic', unsure_sources: true })).toBe(
      'Placement automatique, pas encore vérifié. Trouvé surtout depuis des panoramas de bénévoles dont la position n\'est pas vérifiée.',
    );
  });
});

describe("the old photos' pins", () => {
  const screen = { width: 1000, height: 900 };
  const at = (x: number, y = 300) => ({ x, y });

  it('stand where their photo is when it is in sight, hidden if it is drawn here', () => {
    const [near, here] = pinPlaces([{ turned: 10, at: at(600), here: false }, { turned: 10, at: at(600), here: true }], screen);

    expect(near).toEqual({ hidden: false, side: null, left: 600, top: 300 });
    expect(here.hidden).toBe(true);
  });

  it('count a photo above or below the screen as out of sight (looking up or down)', () => {
    const [below] = pinPlaces([{ turned: 10, at: at(600, 1200), here: true }], screen);

    expect(below).toMatchObject({ hidden: false, side: 'right' });
  });

  it('stand on the edge one would turn toward, the nearest to the way one looks first', () => {
    const places = pinPlaces(
      [
        { turned: 150, at: at(2000), here: false },
        { turned: 100, at: at(2000), here: false },
        { turned: -120, at: at(-500), here: true },
      ],
      screen,
    );

    expect(places.map((p) => [p.side, p.left, p.top])).toEqual([
      ['right', 984, 900 * 0.42 + 48],
      ['right', 984, 900 * 0.42],
      ['left', 16, 900 * 0.42],
    ]);
  });

  it('are as many on an edge as fit above the controls, the others hidden', () => {
    const many = Array.from({ length: 9 }, (_, n) => ({ turned: 100 + n, at: at(2000), here: false }));

    const shown = pinPlaces(many, { width: 1000, height: 700 }).filter((p) => !p.hidden);

    expect(shown.length).toBe(3); // from 42 % of 700 px, 48 px each, 270 px kept free at the foot
  });
});

describe('the old photos of here', () => {
  const here = { lon: 2.3466, lat: 48.852 };
  const east = (m: number) => here.lon + m / 73250; // metres east: a degree of longitude here
  const photo = (id: string, m: number, heading: number | null) => ({ id, lon: east(m), lat: here.lat, heading }) as unknown as Photo;

  it('are those taken within 20 m that the street neither shows nor points to, from the left of the view to its right', () => {
    const walk = [photo('right', 10, 90), photo('far', 30, 0), photo('shown', 5, 0), photo('left', 15, 270), photo('ahead', 0, 0)];

    const near = photosNear(walk, here, new Set(['shown']), 0);

    expect(near.map((n) => n.photo.id)).toEqual(['left', 'ahead', 'right']);
    expect(near.map((n) => n.turned)).toEqual([-90, 0, 90]);
    expect(near[0].metres).toBeCloseTo(15, 0);
  });
});
