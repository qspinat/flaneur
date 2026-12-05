// Old photos drawn inside a panorama of Photo Sphere Viewer, each where its registration puts
// it: a quad in front of the camera whose every pixel's direction is taken back through the
// registration to the photo (exact: the warp is done per pixel, not by the quad's corners), its
// edges soft (as the pipeline's registration.composite). A scene written before the prints may
// give a photo a camera standing off the panorama, and walls: ignored, the photo drawn flat.
import type { Viewer } from '@photo-sphere-viewer/core';
import * as THREE from 'three';
import { drawn, framing, type Cutting } from '../plate';
import { cameraAxes, yawOf, type OldPhoto, type Panorama, type Shown } from './walk3d';

const DISTANCE = 5; // inside the viewer's sphere (radius 10)
const KEPT_TEXTURES = 12;
const UNSEEN = 0.05; // a photo fainter than this, faded out, catches no click
export const SOFT_EDGE = 0.02; // it fades in over this share of each side (registration.SOFT_EDGE)

const vertexShader = `
varying vec3 here;
void main() {
  here = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

// what of a photo is drawn (uv: shares of its image, as plate.drawn): an Albert-Kahn plate
// without its frame (the scan's black border and number) and the museum's label on it (see
// plate.ts: else the whole photo, nothing left out); it fades in from the plate's sides over
// `edge` of each side's own length
const fragmentShader = `
uniform sampler2D photo;
uniform mat3 toPhoto;
uniform float strength;
uniform float edge;
uniform bool flipped;
uniform vec4 plate;
uniform vec4 label;
varying vec3 here;
void main() {
  vec3 q = toPhoto * here;
  if (q.z <= 0.0) discard;
  vec2 uv = q.xy / q.z;
  if (flipped) uv.x = 1.0 - uv.x;
  vec2 inside = min(uv - plate.xy, plate.zw - uv) / (plate.zw - plate.xy);
  float soft = clamp(min(inside.x, inside.y) / edge, 0.0, 1.0);
  if (soft <= 0.0 || (uv.x >= label.x && uv.x <= label.z && uv.y >= label.y && uv.y <= label.w)) discard;
  gl_FragColor = vec4(texture2D(photo, vec2(uv.x, 1.0 - uv.y)).rgb, strength * soft);
}`;

/** A 3×3 matrix given row by row. */
const rows = (values: number[]) => new THREE.Matrix3().fromArray(values).transpose();

/** A matrix scaled so its largest entry is 1 in size (a homogeneous matrix is the same once
 *  scaled): what the graphics chip holds in single precision, whatever scale it came at. */
function unitScale(m: THREE.Matrix3): THREE.Matrix3 {
  return m.multiplyScalar(1 / Math.max(...m.elements.map(Math.abs)));
}

/** From a print's [0, 1]² (`m`, row by row: to its panorama picture's own directions) to the
 *  viewer's frame (`fromWorld`; `a`: the panorama's axes, own = a · world), and back, both
 *  scaled to hold in single precision; none when the photo is flattened to a line, or `m` is
 *  not numbers. */
export function flatMatrices(
  fromWorld: THREE.Matrix3,
  a: number[][],
  m: number[],
): { fromPhoto: THREE.Matrix3; toPhoto: THREE.Matrix3 } | null {
  if (!m.every(Number.isFinite) || !m.some((x) => x !== 0)) return null;
  const fromPhoto = unitScale(fromWorld.clone().multiply(new THREE.Matrix3().fromArray(a.flat())).multiply(unitScale(rows(m))));
  if (Math.abs(fromPhoto.determinant()) < 1e-12) return null;
  const toPhoto = unitScale(fromPhoto.clone().invert());
  return [...fromPhoto.elements, ...toPhoto.elements].every(Number.isFinite) ? { fromPhoto, toPhoto } : null;
}

/** From the world (east, north, up) to the viewer's frame, standing in panorama `p` (the
 *  viewer levels it by its correction: see walk3d.correction). */
export function worldToViewer(viewer: Viewer, p: Panorama): THREE.Matrix3 {
  const at = (yaw: number, pitch: number) => viewer.dataHelper.sphericalCoordsToVector3({ yaw, pitch }).normalize();
  const [east, north, up] = [at(yawOf(p, 90), 0), at(yawOf(p, 0), 0), at(0, Math.PI / 2)];
  return new THREE.Matrix3().set(east.x, north.x, up.x, east.y, north.y, up.y, east.z, north.z, up.z);
}

interface Drawn {
  photo: OldPhoto;
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  strength: number;
  /** Where a direction of the viewer's frame shows in the photo ([0, 1]²), if it does. */
  at: (direction: THREE.Vector3) => [number, number] | null;
}

export class PhotoLayer {
  private viewer: Viewer;
  private imageOf: (photo: OldPhoto) => string;
  private drawn: Drawn[] = [];
  private materials: THREE.ShaderMaterial[] = []; // kept: not compiled again
  private textures = new Map<string, THREE.Texture>();
  private loader = new THREE.TextureLoader();
  private fade: number;

  /** `imageOf`: the image of a photo to draw (its size chosen for the screen). */
  constructor(viewer: Viewer, imageOf: (photo: OldPhoto) => string, fade: number) {
    this.viewer = viewer;
    this.imageOf = imageOf;
    this.fade = fade;
  }

  /** Stand in panorama `p`: the photos shown there (see walk3d.shownHere), in that order, the
   *  last on top, each at its strength. */
  stand(p: Panorama, photos: [OldPhoto, Shown][]): void {
    this.clear();
    const a = cameraAxes(p.azimuth, p.pitch, p.roll);
    const fromWorld = worldToViewer(this.viewer, p);
    photos.forEach(([photo, shown], order) => {
      const found = flatMatrices(fromWorld, a, shown.registration.m);
      const [x0, y0, x1, y1] = framing(photo).plate; // the photo drawn: its plate, as it reads it
      const [u0, u1] = photo.flipped ? [1 - x1, 1 - x0] : [x0, x1];
      const corners = [[u0, y0], [u1, y0], [u1, y1], [u0, y1]];
      const geometry = found && quad(corners.map(([u, v]) => new THREE.Vector3(u, v, 1).applyMatrix3(found.fromPhoto)));
      if (!found || !geometry) return;
      const { toPhoto } = found;
      const material = this.materials[order] ?? (this.materials[order] = newMaterial());
      Object.assign(material.uniforms, {
        toPhoto: { value: toPhoto },
        photo: { value: this.texture(photo) },
        strength: { value: shown.strength * this.fade },
        flipped: { value: photo.flipped },
        ...framedUniforms(photo),
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.renderOrder = 10 + order;
      this.viewer.renderer.addObject(mesh);
      const at = (direction: THREE.Vector3): [number, number] | null => {
        const q = direction.clone().applyMatrix3(toPhoto);
        const [u, v] = [q.x / q.z, q.y / q.z];
        return q.z > 0 && u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [u, v] : null;
      };
      this.drawn.push({ photo, mesh, material, strength: shown.strength, at });
    });
    this.viewer.needsUpdate();
  }

  /** Only these photos shown (the years chosen), the others hidden. */
  only(shown: (photo: OldPhoto) => boolean): void {
    for (const d of this.drawn) d.mesh.visible = shown(d.photo);
    this.viewer.needsUpdate();
  }

  /** How strongly the old photos show against today (0 to 1). */
  setFade(fade: number): void {
    this.fade = fade;
    for (const d of this.drawn) d.material.uniforms.strength.value = d.strength * fade;
    this.viewer.needsUpdate();
  }

  /** The photo shown on top in a direction of the viewer's frame, if any: the last first. */
  at(direction: THREE.Vector3): OldPhoto | null {
    for (let i = this.drawn.length - 1; i >= 0; i--) {
      const d = this.drawn[i];
      if (!d.mesh.visible || d.strength * this.fade < UNSEEN) continue;
      const uv = d.at(direction);
      if (uv && drawn(d.photo, d.photo.flipped ? 1 - uv[0] : uv[0], uv[1])) return d.photo;
    }
    return null;
  }

  /** The photos drawn, shown or not. */
  get photos(): OldPhoto[] {
    return this.drawn.filter((d) => d.mesh.visible).map((d) => d.photo);
  }

  clear(): void {
    for (const d of this.drawn) {
      this.viewer.renderer.removeObject(d.mesh);
      d.mesh.geometry.dispose();
    }
    this.drawn = [];
  }

  /** A photo's texture, kept while used lately (the least lately used let go, never one drawn);
   *  in the colours the viewer draws its panoramas in (it does not manage colour spaces). */
  private texture(photo: OldPhoto): THREE.Texture {
    const image = this.imageOf(photo);
    const found = this.textures.get(image) ?? this.loader.load(image, () => this.viewer.needsUpdate());
    this.textures.delete(image);
    this.textures.set(image, found); // the latest used, last
    if (this.textures.size <= KEPT_TEXTURES) return found;
    const drawn = new Set(this.drawn.map((d) => this.imageOf(d.photo)));
    for (const [old, texture] of this.textures) {
      if (this.textures.size <= KEPT_TEXTURES) break;
      if (old === image || drawn.has(old)) continue;
      texture.dispose();
      this.textures.delete(old);
    }
    return found;
  }
}

/** A photo's plate and label as the shader takes them. */
function framedUniforms(photo: Cutting): Record<string, { value: THREE.Vector4 }> {
  const { plate, label } = framing(photo);
  return { plate: { value: new THREE.Vector4(...plate) }, label: { value: new THREE.Vector4(...label) } };
}

function newMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      photo: { value: null },
      toPhoto: { value: new THREE.Matrix3() },
      strength: { value: 1 },
      edge: { value: SOFT_EDGE },
      flipped: { value: false },
      ...framedUniforms({}),
    },
    vertexShader,
    fragmentShader,
    transparent: true,
    side: THREE.DoubleSide,
    depthTest: false,
    depthWrite: false,
  });
}

/** A rectangle on a plane in front of the camera holding `directions` (of the viewer's frame),
 *  across their middle; none when one lies behind it. The shader leaves out what is not drawn. */
function quad(directions: THREE.Vector3[]): THREE.BufferGeometry | null {
  const unit = directions.map((d) => d.clone().normalize());
  const middle = unit.reduce((sum, d) => sum.add(d), new THREE.Vector3()).normalize();
  if (unit.some((d) => d.dot(middle) <= 0.05)) return null;
  const across = new THREE.Vector3(0, 1, 0).cross(middle);
  if (across.lengthSq() < 1e-9) across.set(1, 0, 0);
  across.normalize();
  const up = middle.clone().cross(across).normalize();
  const onPlane = unit.map((d) => d.multiplyScalar(DISTANCE / d.dot(middle)));
  const xs = onPlane.map((c) => c.dot(across));
  const ys = onPlane.map((c) => c.dot(up));
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const corner = (x: number, y: number) => middle.clone().multiplyScalar(DISTANCE).addScaledVector(across, x).addScaledVector(up, y);
  const corners = [corner(x0, y0), corner(x1, y0), corner(x1, y1), corner(x0, y1)];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(corners.flatMap((c) => [c.x, c.y, c.z]), 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  return geometry;
}
