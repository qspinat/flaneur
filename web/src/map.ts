/** The maps: the plan the site opens on (every photograph, turned the way it looked), a small
 *  one beside a photograph (where I stand, which way I look), and the 3D walk's full-screen
 *  plan. Background: Plan IGN (Géoplateforme, Etalab 2.0), faded onto paper. */
import maplibregl, { type GeoJSONSource, type Map as MapLibre } from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import planStyle from './plan-style.json';
import { density } from './walk';
/** A photo on the map. */
export interface Dot {
  id: string;
  lon: number;
  lat: number;
  in_3d?: boolean; // held by the 3D walk: ringed
}

/** Where I stand and which way I look; `id`: the photo there, marked. */
export interface Spot {
  lon: number;
  lat: number;
  heading: number | null;
  id?: string;
}

// IGN's vector Plan IGN on faded paper (scripts/plan-style.mjs makes it): small tiles, sharp at
// any zoom, the street names drawn by the map itself
const STYLE = planStyle as maplibregl.StyleSpecification;
// the lowest zoom its tiles go to (scripts/plan-style.mjs): farther out, the plan would be blank
const LOWEST_ZOOM = Object.values(planStyle.sources)[0].minzoom;
// the closest: the tiles of 16 drawn four times larger and more, past it they would show their steps
const HIGHEST_ZOOM = 19.5;

let warmed = false;
/** The street names' letters asked for with the first tiles, not once a tile has come and been
 *  read (the map's own request then finds them in the cache). */
function warmGlyphs(): void {
  if (warmed) return;
  warmed = true;
  const fonts = new Set(STYLE.layers.flatMap((layer) => (layer.type === 'symbol' && Array.isArray(layer.layout?.['text-font']) ? [layer.layout['text-font'].join(',')] : [])));
  for (const font of fonts) fetch(STYLE.glyphs!.replace('{fontstack}', font).replace('{range}', '0-255')).catch(() => {});
}

/** A map on the plan: the style checked when it was made, never farther out than its tiles. */
function planMap(options: Omit<maplibregl.MapOptions, 'style'>): MapLibre {
  warmGlyphs();
  return new maplibregl.Map({
    style: STYLE,
    validateStyle: false,
    pixelRatio: density(),
    minZoom: LOWEST_ZOOM,
    maxZoom: HIGHEST_ZOOM,
    attributionControl: { compact: true },
    ...options,
  });
}

const ENAMEL = '#1b3a6b';
const RIM = '#2f6b4f';
const CONE_M = 40;
const CONE_HALF_DEG = 30;
const TAP_PX = 22; // how far from a dot a tap still reaches it

/** The photo whose mark is nearest a tap at `point` on `layer`, within TAP_PX; undefined
 *  when none is that near. */
function nearestAt(map: MapLibre, point: maplibregl.Point, layer: string): string | undefined {
  const { x, y } = point;
  return map
    .queryRenderedFeatures([[x - TAP_PX, y - TAP_PX], [x + TAP_PX, y + TAP_PX]], { layers: [layer] })
    .map((f) => {
      const p = map.project((f.geometry as GeoJSON.Point).coordinates as [number, number]);
      return { id: f.properties.id as string, d: Math.hypot(p.x - x, p.y - y) };
    })
    .sort((a, b) => a.d - b.d)[0]?.id;
}

/** A sector of a circle, in degrees, for the direction the camera faced. */
function cone(lon: number, lat: number, heading: number): GeoJSON.Feature {
  const metresPerLat = 111_200;
  const metresPerLon = metresPerLat * Math.cos((lat * Math.PI) / 180);
  const ring: [number, number][] = [[lon, lat]];
  for (let a = heading - CONE_HALF_DEG; a <= heading + CONE_HALF_DEG; a += 5) {
    const r = (a * Math.PI) / 180;
    ring.push([lon + (CONE_M * Math.sin(r)) / metresPerLon, lat + (CONE_M * Math.cos(r)) / metresPerLat]);
  }
  ring.push([lon, lat]);
  return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } };
}

function points(photos: { id?: string; lon: number; lat: number; in_3d?: boolean }[]): GeoJSON.FeatureCollection {
  return {
    type: 'FeatureCollection',
    features: photos.map((p) => ({
      type: 'Feature',
      properties: { id: p.id, three: !!p.in_3d }, // held by the 3D walk: ringed, as on the plan
      geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
    })),
  };
}

const ALL_3D: maplibregl.FilterSpecification = ['get', 'three']; // every photograph the 3D walk holds

/** Only the photographs of these ids (null: all of them). */
function onlyIds(ids: string[] | null): maplibregl.FilterSpecification | null {
  return ids && ['in', ['get', 'id'], ['literal', ids]];
}

/** What the small maps show of the photographs: the dots (null: all of them) and the rings. */
interface Shown3d {
  dots: maplibregl.FilterSpecification | null;
  rings: maplibregl.FilterSpecification;
}

/** Every photograph, laid once (`shown`: which of them); the one here drawn apart over them
 *  (moving it redraws one point, not all of them). */
function addLayers(map: MapLibre, photos: Dot[], here?: Spot, shown: Shown3d = { dots: null, rings: ALL_3D }): void {
  map.addSource('photos', { type: 'geojson', data: points(photos) });
  map.addSource('here', { type: 'geojson', data: points(here ? [here] : []) });
  map.addSource('cone', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
  map.addLayer({ id: 'cone', type: 'fill', source: 'cone', paint: { 'fill-color': RIM, 'fill-opacity': 0.35 } });
  const dot = (color: string, radius: number) => ({ 'circle-radius': radius, 'circle-color': color, 'circle-stroke-color': '#fff', 'circle-stroke-width': 1.5 });
  map.addLayer({
    id: 'photos-3d', // a ring around the photographs the 3D walk holds (their shape, as on the plan)
    type: 'circle',
    source: 'photos',
    filter: shown.rings,
    paint: { 'circle-radius': 10, 'circle-color': 'rgba(0, 0, 0, 0)', 'circle-stroke-color': ENAMEL, 'circle-stroke-width': 2.5 },
  });
  map.addLayer({ id: 'photos', type: 'circle', source: 'photos', paint: dot(ENAMEL, 6), ...(shown.dots && { filter: shown.dots }) });
  map.addLayer({ id: 'here', type: 'circle', source: 'here', paint: dot(RIM, 8) }); // as on the plan: green
}

export class Maps {
  private mini: MapLibre | null = null; // made when first seen (on a phone it lies below the story)
  private plan: MapLibre | null = null;
  private photos: Dot[];
  private next: Spot | null = null; // the place to show, kept while out of sight or not ready
  private inView = false;
  private made = false;
  private shown: Shown3d = { dots: null, rings: ALL_3D }; // which photographs, and which ringed
  private shownKey = ''; // what they were set from: the same again changes nothing

  constructor(miniContainer: HTMLElement, photos: Dot[]) {
    this.photos = photos;
    new IntersectionObserver(([entry]) => {
      this.inView = entry.isIntersecting;
      if (!this.inView) return;
      if (!this.made) this.make(miniContainer);
      else this.update();
    }).observe(miniContainer);
  }

  /** Only the photographs of these years (`dots`: their ids, null: all) and, of those the 3D
   *  walk holds, these ringed (`rings`). */
  only(dots: string[] | null, rings: string[] | null): void {
    const key = JSON.stringify([dots, rings]);
    if (key === this.shownKey) return;
    this.shownKey = key;
    const ringed = onlyIds(rings);
    this.shown = { dots: onlyIds(dots), rings: ringed ? (['all', ALL_3D, ringed] as maplibregl.FilterSpecification) : ALL_3D };
    for (const map of [this.mini, this.plan]) {
      if (!map?.getLayer('photos')) continue;
      map.setFilter('photos', this.shown.dots);
      map.setFilter('photos-3d', this.shown.rings);
    }
  }

  /** Show where I stand and which way I look (drawn when the minimap can be seen). */
  show(spot: Spot): void {
    this.next = spot;
    if (this.inView) this.update();
  }

  private make(container: HTMLElement): void {
    this.made = true;
    const here = this.next ?? { ...this.photos[0], heading: null };
    const mini = planMap({
      container,
      center: [here.lon, here.lat],
      zoom: 17,
      interactive: false,
      fadeDuration: 0, // a jump at each step: its labels shown at once, not faded in over 300 ms
    });
    mini.on('load', () => {
      addLayers(mini, this.photos, undefined, this.shown);
      this.mini = mini;
      this.update();
    });
  }

  private update(): void {
    const spot = this.next;
    if (!spot || !this.mini) return;
    this.next = null;
    (this.mini.getSource('here') as GeoJSONSource).setData(points(spot.id ? [spot] : []));
    (this.mini.getSource('cone') as GeoJSONSource).setData({
      type: 'FeatureCollection',
      features: spot.heading == null ? [] : [cone(spot.lon, spot.lat, spot.heading)],
    });
    this.mini.jumpTo({ center: [spot.lon, spot.lat] }); // one redraw a step, not one a frame
  }

  /** The plan of every photograph; `go` is called with the photo nearest a tap. */
  openPlan(container: HTMLElement, here: Spot, go: (id: string) => void): void {
    if (this.plan) {
      this.plan.resize();
      this.plan.jumpTo({ center: [here.lon, here.lat] });
      (this.plan.getSource('here') as GeoJSONSource | undefined)?.setData(points(here.id ? [here] : []));
      return;
    }
    const plan = planMap({ container, center: [here.lon, here.lat], zoom: 17.5 });
    this.plan = plan;
    plan.on('load', () => {
      addLayers(plan, this.photos, here.id ? here : undefined, this.shown);
    });
    plan.on('click', (event) => {
      const id = nearestAt(plan, event.point, 'photos'); // a tap beside every dot goes nowhere
      if (id) go(id);
    });
  }
}

/** A photo on the plan: where its camera stood and which way it looked. */
export type Viewpoint = Dot & { heading: number | null };

/** The mark of a photo on the plan, as old maps drew a viewpoint: a wedge opening the way the
 *  camera looked (drawn pointing up; the map turns it), from a round foot where it stood; a ring
 *  around the foot for a photo the 3D walk holds (`ring`: told by its shape, not its colour). */
function viewpointIcon(size: number, fill: string, edge: string, wedge = true, ring = false): ImageData {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d')!;
  const c = size / 2;
  g.lineJoin = 'round';
  g.lineWidth = size * 0.06;
  g.strokeStyle = edge;
  g.fillStyle = fill;
  if (wedge) {
    g.beginPath();
    g.moveTo(c, c);
    g.arc(c, c, c - g.lineWidth, -Math.PI / 2 - 0.5, -Math.PI / 2 + 0.5);
    g.closePath();
    g.fill();
    g.stroke();
  }
  if (ring) {
    g.save(); // the ring: the photo's colour, between two albumen edges
    g.beginPath();
    g.arc(c, c, size * 0.3, 0, 2 * Math.PI);
    g.lineWidth = size * 0.11;
    g.stroke();
    g.lineWidth = size * 0.055;
    g.strokeStyle = fill;
    g.stroke();
    g.restore();
  }
  g.beginPath();
  g.arc(c, c, size * (wedge ? 0.12 : 0.18), 0, 2 * Math.PI);
  g.fill();
  g.stroke();
  return g.getImageData(0, 0, size, size);
}

function viewpoints(photos: Viewpoint[]): GeoJSON.FeatureCollection {
  return {
    type: 'FeatureCollection',
    features: photos.map((p) => ({
      type: 'Feature',
      // unknown heading: a foot alone; held by the 3D walk: ringed
      properties: { id: p.id, heading: p.heading ?? 0, turned: p.heading != null, three: !!p.in_3d },
      geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
    })),
  };
}

/** Marks turned the way their camera looked (a foot alone when that is not known), all drawn
 *  however close; `image`: which mark. */
function turned(image: string): maplibregl.SymbolLayerSpecification['layout'] {
  return {
    'icon-image': ['concat', image, ['case', ['get', 'three'], '-3d', ''], ['case', ['get', 'turned'], '', '-foot']],
    'icon-rotate': ['get', 'heading'],
    'icon-rotation-alignment': 'map',
    'icon-allow-overlap': true,
    'icon-ignore-placement': true,
    'icon-size': ['interpolate', ['linear'], ['zoom'], 14, 0.45, 17, 0.8, 19, 1.1],
  };
}

/** The plan the site opens on: every photograph where its camera stood, turned the way it
 *  looked. A tap on one (or near it) calls `choose` with its id; a tap elsewhere, with null.
 *  All the marks are laid once; the one chosen is drawn apart, over them. */
export class Plan {
  private map: MapLibre;
  private pending: Viewpoint | null = null; // chosen before the plan was ready
  private filter: maplibregl.FilterSpecification | null = null; // the years shown (null: all)

  constructor(container: HTMLElement, photos: Viewpoint[], choose: (id: string | null) => void, padding: maplibregl.PaddingOptions) {
    const lons = photos.map((p) => p.lon);
    const lats = photos.map((p) => p.lat);
    this.map = planMap({
      container,
      center: [(Math.min(...lons) + Math.max(...lons)) / 2, (Math.min(...lats) + Math.max(...lats)) / 2],
      zoom: 15,
      dragRotate: false,
      pitchWithRotate: false,
    });
    this.map.touchZoomRotate.disableRotation();
    // every photograph in view, in what the overlays (the plate, the welcome) leave clear
    this.map.setPadding(padding);
    this.map.fitBounds(
      [
        [Math.min(...lons), Math.min(...lats)],
        [Math.max(...lons), Math.max(...lats)],
      ],
      { animate: false },
    );
    // the marks as soon as the style is read, without waiting for every tile of the plan
    this.map.once('style.load', () => {
      const ratio = density(); // the icons, as sharp as the map they lie on
      for (const [name, size, fill] of [['view', 44, ENAMEL], ['view-here', 70, RIM]] as const) {
        for (const ring of [false, true]) {
          for (const wedge of [true, false]) {
            const named = `${name}${ring ? '-3d' : ''}${wedge ? '' : '-foot'}`; // as turned() names it
            this.map.addImage(named, viewpointIcon(Math.round(size * ratio), fill, '#f5efe3', wedge, ring), { pixelRatio: ratio });
          }
        }
      }
      this.map.addSource('views', { type: 'geojson', data: viewpoints(photos) });
      this.map.addSource('chosen', { type: 'geojson', data: viewpoints(this.pending ? [this.pending] : []) });
      this.map.addLayer({ id: 'views', type: 'symbol', source: 'views', layout: turned('view'), ...(this.filter && { filter: this.filter }) });
      this.map.addLayer({
        id: 'chosen-ring', // a soft ring under the photograph chosen
        type: 'circle',
        source: 'chosen',
        paint: { 'circle-radius': 22, 'circle-color': RIM, 'circle-opacity': 0.18, 'circle-stroke-color': RIM, 'circle-stroke-width': 2 },
      });
      this.map.addLayer({ id: 'chosen', type: 'symbol', source: 'chosen', layout: turned('view-here') });
    });
    this.map.on('click', (event) => this.map.getLayer('views') && choose(nearestAt(this.map, event.point, 'views') ?? null));
    this.map.on('mousemove', (event) => {
      if (this.map.isMoving() || event.originalEvent.buttons || !this.map.getLayer('views')) return;
      const over = nearestAt(this.map, event.point, 'views') !== undefined;
      this.map.getCanvas().style.cursor = over ? 'pointer' : '';
    });
  }

  /** Mark one photograph (null: none). */
  select(photo: Viewpoint | null): void {
    const chosen = this.map.getSource('chosen') as GeoJSONSource | undefined;
    if (chosen) chosen.setData(viewpoints(photo ? [photo] : []));
    else this.pending = photo; // laid with the marks, when the style is read
  }

  /** Bring a photograph (or a place) into view, in what the overlays leave clear (`padding`). */
  reveal({ lon, lat }: { lon: number; lat: number }, padding: maplibregl.PaddingOptions): void {
    this.map.easeTo({ center: [lon, lat], zoom: Math.max(this.map.getZoom(), 17.5), padding, duration: 500 });
  }

  /** Where the plan is centred. */
  centre(): { lon: number; lat: number } {
    const { lng, lat } = this.map.getCenter();
    return { lon: lng, lat };
  }

  /** Only these photographs (null: all of them). */
  only(ids: string[] | null): void {
    const filter = onlyIds(ids);
    this.filter = filter;
    if (this.map.getLayer('views')) this.map.setFilter('views', filter);
  }

  /** After the plan was hidden: its size may have changed meanwhile. */
  shown(): void {
    this.map.resize();
  }
}
