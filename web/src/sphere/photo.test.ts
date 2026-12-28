import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Viewer } from '@photo-sphere-viewer/core';
import { PhotoLayer, SOFT_EDGE, flatMatrices, worldToViewer } from './photo';
import { cameraAxes, type OldPhoto, type Panorama, type Shown } from './walk3d';

const PANORAMA: Panorama = { id: 'p1', lon: 2.3466, lat: 48.852, azimuth: 120, roll: 2, pitch: -1, taken: '', credit: 'Panoramax', image: 'p1.jpg', links: [] };
// a print facing south-east, a little above the horizon (a camera's lens: the photo's [0, 1]² to directions)
const M = [0.6, 0.05, -0.2, -0.45, -0.1, 0.5, -0.02, -0.7, 0.3];

/** A viewer as the layer uses it: its frame, its objects. */
function viewer() {
  const added: THREE.Mesh[] = [];
  const fake = {
    dataHelper: {
      sphericalCoordsToVector3: ({ yaw, pitch }: { yaw: number; pitch: number }) =>
        new THREE.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)),
    },
    renderer: {
      addObject: (mesh: THREE.Mesh) => added.push(mesh),
      removeObject: (mesh: THREE.Mesh) => added.splice(added.indexOf(mesh), 1),
    },
    needsUpdate: () => undefined,
  };
  return { viewer: fake as unknown as Viewer, added };
}

function photo(id: string, shown: Shown): OldPhoto {
  return {
    id,
    title: 'Rue',
    years: [1900, 1900],
    credit: '',
    images: { 960: `photos/${id}.webp` },
    flipped: false,
    shown: [shown],
    status: 'checked',
    unchecked_area: false,
    proposed_marks: false,
    unsure_sources: false,
    pin_approx: false,
  };
}

const shown = (m = M): Shown => ({ panorama: 'p1', registration: { panorama: 'p1', m, view: { heading: 140, pitch: 5, fov: 75 } }, strength: 1, metres: 0 });

afterEach(() => vi.restoreAllMocks());

describe('the photos drawn in a panorama', () => {
  it('are drawn flat, in the order given (the last on top), at the strength chosen, edges soft', () => {
    vi.spyOn(THREE.TextureLoader.prototype, 'load').mockReturnValue(new THREE.Texture());
    const { viewer: v, added } = viewer();
    const layer = new PhotoLayer(v, (p) => p.images[960], 0.85);

    layer.stand(PANORAMA, [
      [photo('a', shown()), shown()],
      [photo('b', shown()), shown()],
    ]);

    expect(added.map((mesh) => mesh.renderOrder)).toEqual([10, 11]);
    const uniforms = (added[1].material as THREE.ShaderMaterial).uniforms;
    expect(uniforms.strength.value).toBeCloseTo(0.85, 9);
    expect(uniforms.edge.value).toBe(SOFT_EDGE);
    expect(SOFT_EDGE).toBe(0.02); // the pipeline's registration.SOFT_EDGE
  });
});

describe('a flipped photo cut to its plate', () => {
  it('is found where the plate, on the scan as it is, shows once mirrored', () => {
    vi.spyOn(THREE.TextureLoader.prototype, 'load').mockReturnValue(new THREE.Texture());
    const { viewer: v } = viewer();
    const flipped = { ...photo('a', shown()), flipped: true, plate: [0.5, 0, 1, 1] as [number, number, number, number] };
    const layer = new PhotoLayer(v, (p) => p.images[960], 1);
    layer.stand(PANORAMA, [[flipped, shown()]]);
    const a = cameraAxes(PANORAMA.azimuth, PANORAMA.pitch, PANORAMA.roll);
    const { fromPhoto } = flatMatrices(worldToViewer(v, PANORAMA), a, M)!;
    const toward = (u: number) => new THREE.Vector3(u, 0.5, 1).applyMatrix3(fromPhoto);

    expect(layer.at(toward(0.2))?.id).toBe('a'); // the scan's 0.8: on its plate
    expect(layer.at(toward(0.8))).toBeNull(); // the scan's 0.2: cut off
  });
});

describe('a print cut to its plate', () => {
  it('is drawn though its scan’s margin, never drawn, lies behind the panorama’s camera', () => {
    vi.spyOn(THREE.TextureLoader.prototype, 'load').mockReturnValue(new THREE.Texture());
    const { viewer: v, added } = viewer();
    const edgeOn = [0.2, 0, -0.1, 0, 0.2, -0.1, 1, 0, -0.15]; // the scan's left edge behind: its plate ahead
    const cut = { ...photo('a', shown(edgeOn)), plate: [0.2, 0, 1, 1] as [number, number, number, number] };

    new PhotoLayer(v, (p) => p.images[960], 1).stand(PANORAMA, [[cut, shown(edgeOn)]]);

    expect(added).toHaveLength(1);
  });
});

describe('a print wide in its panorama', () => {
  it('is drawn whole, though its corners lie more than a right angle apart (scene.json, 06/12)', () => {
    vi.spyOn(THREE.TextureLoader.prototype, 'load').mockReturnValue(new THREE.Texture());
    const { viewer: v, added } = viewer();
    const p = { ...PANORAMA, id: '7f55feec', azimuth: 21.26, roll: 5.13, pitch: -3.74 };
    const m = [0.6109288689560559, -0.03401583235411115, -0.17811662347020193, 0.01301934315256744, 0.17710262512497885,
      0.010676643746018002, -0.02874029833237226, -0.6428428092042988, 0.38491764408901136]; // paris_musees:831539 at home
    const wide = { ...shown(m), panorama: p.id };
    const layer = new PhotoLayer(v, (q) => q.images[960], 1);

    layer.stand(p, [[photo('a', wide), wide]]);

    expect(added).toHaveLength(1);
    const a = cameraAxes(p.azimuth, p.pitch, p.roll);
    const { fromPhoto } = flatMatrices(worldToViewer(v, p), a, m)!;
    for (const [u, w] of [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98], [0.5, 0.5]]) {
      const toward = new THREE.Vector3(u, w, 1).applyMatrix3(fromPhoto).normalize();
      const hit = new THREE.Raycaster(new THREE.Vector3(), toward).intersectObject(added[0]);
      expect(hit.length).toBeGreaterThan(0); // its plate covered, corner to corner
      expect(layer.at(toward)?.id).toBe('a');
    }
  });
});

describe('a print’s matrices', () => {
  const fromWorld = new THREE.Matrix3();
  const level = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  it('stay finite and within what the graphics chip holds, however far the print leans', () => {
    for (const scale of [1e-30, 1, 1e30]) {
      const steep = [1, 0, -0.5, 0, 1, -0.5, 0, 0, 1e-6].map((x) => x * scale); // seen nearly edge on
      const found = flatMatrices(fromWorld, level, steep);

      expect(found).not.toBeNull();
      for (const m of [found!.fromPhoto, found!.toPhoto]) {
        expect(m.elements.every(Number.isFinite)).toBe(true);
        expect(Math.max(...m.elements.map(Math.abs))).toBeCloseTo(1, 9); // float32 holds them
      }
      const round = found!.toPhoto.clone().multiply(found!.fromPhoto).elements;
      const unit = round[0];
      round.forEach((x, i) => expect(x / unit).toBeCloseTo([1, 0, 0, 0, 1, 0, 0, 0, 1][i], 6));
    }
  });

  it('give no print for a matrix that flattens the photo', () => {
    expect(flatMatrices(fromWorld, level, [1, 2, 3, 2, 4, 6, 0, 0, 1])).toBeNull();
    expect(flatMatrices(fromWorld, level, [Number.NaN, 0, 0, 0, 1, 0, 0, 0, 1])).toBeNull();
  });
});
