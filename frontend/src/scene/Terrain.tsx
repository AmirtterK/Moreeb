import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { useApp } from '../store'
import type { TerrainData } from '../types'

/** Traction colour ramp. Thresholds match the legend (dark red < orange < yellow < green). */
export function tractionColor(mu: number, out: THREE.Color) {
  const stops: [number, [number, number, number]][] = [
    [0.22, [0.45, 0.02, 0.02]], // dark red  - poor
    [0.5, [0.85, 0.2, 0.05]],
    [0.62, [1.0, 0.55, 0.05]], // orange    - moderate
    [0.78, [1.0, 0.9, 0.1]], // yellow    - good
    [0.92, [0.15, 0.85, 0.2]], // green     - excellent
  ]
  if (mu <= stops[0][0]) return out.setRGB(...stops[0][1])
  for (let i = 1; i < stops.length; i++) {
    if (mu <= stops[i][0]) {
      const [a, ca] = stops[i - 1]
      const [b, cb] = stops[i]
      const t = (mu - a) / (b - a)
      return out.setRGB(ca[0] + (cb[0] - ca[0]) * t, ca[1] + (cb[1] - ca[1]) * t, ca[2] + (cb[2] - ca[2]) * t)
    }
  }
  return out.setRGB(...stops[stops.length - 1][1])
}

/** World size (m) of one repeat of the ripple texture. */
export const TILE = 12

/**
 * Seamless wind-ripple height texture (aeolian sand): long crests that meander and fork, with a steep lee face and
 * a gentle windward face, plus a faint large undulation. Every wave number is an integer so the tile repeats exactly.
 * No per-pixel noise, so there is no "dotted" look.
 */
let _sandTex: THREE.CanvasTexture | null = null
/** One shared texture instance, so the terrain and the surrounding hill have the identical sand. */
export function getSandTexture() {
  if (!_sandTex) _sandTex = sandTexture()
  return _sandTex
}
function sandTexture() {
  const s = 1024
  const c = document.createElement('canvas')
  c.width = c.height = s
  const g = c.getContext('2d')!
  const img = g.createImageData(s, s)
  const TAU = Math.PI * 2
  for (let y = 0; y < s; y++)
    for (let x = 0; x < s; x++) {
      const u = (x / s) * TAU, v = (y / s) * TAU
      const warp = 0.9 * Math.sin(u * 2 + Math.sin(v * 3) * 0.9) + 0.45 * Math.sin(u * 5 - v * 2 + 1.3)
      const p1 = 3 * u + 14 * v + warp * 1.6
      const r1 = Math.sin(p1) + 0.38 * Math.sin(2 * p1 + 0.9) // asymmetric crest
      const p2 = -5 * u + 9 * v + warp * 2.2 + 2.0
      const r2 = Math.sin(p2) + 0.3 * Math.sin(2 * p2 + 0.4)
      const big = Math.sin(2 * u + 3 * v + warp)
      const mod = 0.65 + 0.35 * Math.sin(u * 4 - v * 3 + 0.5) // crests fade in and out like real ripple fields
      const val = 128 + 38 * r1 * mod + 22 * r2 * (1 - 0.5 * mod) + 16 * big + (Math.random() - 0.5) * 3
      const i = (y * s + x) * 4
      img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.max(0, Math.min(255, val))
      img.data[i + 3] = 255
    }
  g.putImageData(img, 0, 0)
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.anisotropy = 16
  return t
}

/** The physics friction field as a data texture, so the shader can "read" the ground exactly like the physics does. */
function muTexture(t: TerrainData) {
  const data = new Uint8Array(t.nx * t.nz)
  for (let k = 0; k < data.length; k++) data[k] = Math.max(0, Math.min(255, Math.round((t.mu[k] / 1.2) * 255)))
  const tex = new THREE.DataTexture(data, t.nx, t.nz, THREE.RedFormat, THREE.UnsignedByteType)
  tex.magFilter = tex.minFilter = THREE.LinearFilter
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping
  tex.generateMipmaps = false
  tex.needsUpdate = true
  return tex
}

/** How far the decorative dune flank extends past the playable area, and the desert-floor height it settles to. */
export const APRON = 260
export const GROUND_Y = -12.5

/** Height of the rendered terrain surface at (x, z): the physics grid inside the playable area, the decorative apron outside it. */
export function surfaceY(t: TerrainData, x: number, z: number): number {
  const { nx, nz, dx, x0, z0, heights } = t
  const xL = x0 + (nx - 1) * dx, zL = z0 + (nz - 1) * dx
  if (x >= x0 && x <= xL && z >= z0 && z <= zL) {
    const fx = Math.min((x - x0) / dx, nx - 1.001), fz = Math.min((z - z0) / dx, nz - 1.001)
    const i = Math.floor(fx), j = Math.floor(fz), ax = fx - i, az = fz - j
    const h00 = heights[j * nx + i], h10 = heights[j * nx + i + 1], h01 = heights[(j + 1) * nx + i], h11 = heights[(j + 1) * nx + i + 1]
    return (h00 * (1 - ax) + h10 * ax) * (1 - az) + (h01 * (1 - ax) + h11 * ax) * az
  }
  const ci = Math.min(nx - 1, Math.max(0, Math.round((x - x0) / dx)))
  const cj = Math.min(nz - 1, Math.max(0, Math.round((z - z0) / dx)))
  const d = Math.hypot(x - (x0 + ci * dx), z - (z0 + cj * dx))
  const u = Math.min(1, d / APRON)
  return GROUND_Y + (heights[cj * nx + ci] - GROUND_Y) * (1 - u) * (1 - u)
}
/** Axis values going outward from `start`: steps grow geometrically so the far flank needs few vertices. */
function outward(start: number, dir: 1 | -1, dx: number) {
  const out: number[] = []
  let s = dx, d = 0
  while (d < APRON - 1e-6) {
    s = Math.min(s * 1.25, 45)
    d = Math.min(APRON, d + s)
    out.push(start + dir * d)
  }
  return out
}

/**
 * ONE watertight mesh. The inner part reproduces the Python heightfield sample-for-sample (this is what the physics
 * drives on). Outside the playable rectangle the surface is purely decorative: it continues from the edge height and
 * flows down to the desert floor.
 */
function build(t: TerrainData) {
  const { nx, nz, dx, x0, z0, heights, mu } = t
  const xL = x0 + (nx - 1) * dx, zL = z0 + (nz - 1) * dx
  const ox0 = outward(x0, -1, dx).reverse(), ox1 = outward(xL, 1, dx)
  const oz0 = outward(z0, -1, dx).reverse(), oz1 = outward(zL, 1, dx)
  const xs = [...ox0, ...Array.from({ length: nx }, (_, i) => x0 + i * dx), ...ox1]
  const zs = [...oz0, ...Array.from({ length: nz }, (_, j) => z0 + j * dx), ...oz1]
  const NX = xs.length, NZ = zs.length
  const n = NX * NZ
  const pos = new Float32Array(n * 3), uv = new Float32Array(n * 2)
  const H = new Float32Array(n)
  const edgeMu = new Float32Array(n)
  const inside = new Uint8Array(n)
  for (let j = 0; j < NZ; j++)
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i
      const X = xs[i], Z = zs[j]
      const ci = Math.min(nx - 1, Math.max(0, Math.round((X - x0) / dx)))
      const cj = Math.min(nz - 1, Math.max(0, Math.round((Z - z0) / dx)))
      const he = heights[cj * nx + ci]
      const d = Math.hypot(X - (x0 + ci * dx), Z - (z0 + cj * dx))
      const u = Math.min(1, d / APRON)
      const w = (1 - u) * (1 - u)
      H[k] = d < 1e-6 ? he : GROUND_Y + (he - GROUND_Y) * w
      edgeMu[k] = mu[cj * nx + ci]
      inside[k] = d < 1e-6 ? 1 : 0
      pos.set([X, H[k], Z], k * 3)
      uv.set([X / TILE, Z / TILE], k * 2)
    }
  const sand = new Float32Array(n * 3), trac = new Float32Array(n * 3)
  const c = new THREE.Color()
  for (let j = 0; j < NZ; j++)
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i
      const X = xs[i], Z = zs[j]
      const iL = Math.max(0, i - 1), iR = Math.min(NX - 1, i + 1)
      const lee = Math.max(-1, Math.min(1, (H[j * NX + iR] - H[j * NX + iL]) / (xs[iR] - xs[iL]) * 1.5))
      const streak = Math.sin(X * 0.31 + Z * 0.12) * Math.sin(Z * 0.23 - X * 0.07) * 0.5 + 0.5
      const f = 0.58 + 0.18 * streak - 0.2 * lee
      sand.set([0.93 * f + 0.14, 0.64 * f + 0.1, 0.32 * f + 0.05], k * 3)
      tractionColor(edgeMu[k], c)
      const dim = inside[k] ? 1 : 0.3 // the overlay is only meaningful where the physics runs
      trac.set([c.r * dim, c.g * dim, c.b * dim], k * 3)
    }
  const idx = new Uint32Array((NX - 1) * (NZ - 1) * 6)
  let p = 0
  for (let j = 0; j < NZ - 1; j++)
    for (let i = 0; i < NX - 1; i++) {
      const a = j * NX + i, b = a + 1, d = a + NX, e = d + 1
      idx[p++] = a; idx[p++] = d; idx[p++] = b; idx[p++] = b; idx[p++] = d; idx[p++] = e
    }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2))
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(sand), 3))
  g.setIndex(new THREE.BufferAttribute(idx, 1))
  g.computeVertexNormals()
  return { geometry: g, sand, trac }
}

export default function Terrain() {
  const terrain = useApp((s) => s.terrain)!
  const showTraction = useApp((s) => s.showTraction)
  const built = useMemo(() => build(terrain), [terrain])
  const bump = useMemo(() => getSandTexture(), [])
  const muTex = useMemo(() => muTexture(terrain), [terrain])
  const shaderRef = useRef<any>(null)
  const colorAttr = built.geometry.getAttribute('color') as THREE.BufferAttribute
  colorAttr.array.set(showTraction ? built.trac : built.sand)
  colorAttr.needsUpdate = true

  useEffect(() => {
    if (shaderRef.current) shaderRef.current.uniforms.uOn.value = showTraction ? 0 : 1
  }, [showTraction])

  /**
   * "Ground reading" (cosmetic only): the fragment shader samples the same friction field the physics uses.
   *   firm sand (high mu)  -> darker, warmer, compacted: smooth surface, slightly glossier
   *   soft sand (low mu)   -> paler, loose: crisp, deep wind ripples
   * so a viewer can see the drivable corridor and the soft traps directly on the dune.
   */
  const onBeforeCompile = useMemo(() => (shader: any) => {
    shader.uniforms.uMu = { value: muTex }
    shader.uniforms.uGrid = { value: new THREE.Vector4(terrain.x0, terrain.z0, terrain.dx, 0) }
    shader.uniforms.uSize = { value: new THREE.Vector2(terrain.nx, terrain.nz) }
    shader.uniforms.uOn = { value: useApp.getState().showTraction ? 0 : 1 }
    shaderRef.current = shader
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWPos;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vWPos;
uniform sampler2D uMu; uniform vec4 uGrid; uniform vec2 uSize; uniform float uOn;
float gBumpMod = 1.0; float gFirm = 0.0;`)
      .replace('#include <bumpmap_pars_fragment>', THREE.ShaderChunk.bumpmap_pars_fragment.replace(/bumpScale \*/g, 'bumpScale * gBumpMod *'))
      .replace('#include <color_fragment>', `#include <color_fragment>
{
  vec2 gq = ((vWPos.xz - uGrid.xy) / uGrid.z + 0.5) / uSize;
  float mu = texture2D(uMu, clamp(gq, 0.0, 1.0)).r * 1.2;
  vec2 dOut = max(max(uGrid.xy - vWPos.xz, vWPos.xz - (uGrid.xy + (uSize - 1.0) * uGrid.z)), vec2(0.0));
  float fade = (1.0 - smoothstep(0.0, 70.0, length(dOut))) * uOn;
  float firm = smoothstep(0.58, 0.95, mu) * fade;
  float soft = (1.0 - smoothstep(0.28, 0.60, mu)) * fade;
  float n1 = sin(vWPos.x * 0.21 + vWPos.z * 0.13) * sin(vWPos.z * 0.17 - vWPos.x * 0.09);
  vec3 firmTint = vec3(0.70, 0.58, 0.46);
  vec3 softTint = vec3(1.10, 1.08, 1.02);
  diffuseColor.rgb *= mix(mix(vec3(1.0), softTint, soft), firmTint, firm);
  gBumpMod = mix(1.0, 0.15, firm) * mix(1.0, 1.4, soft) * (0.88 + 0.12 * n1);
  gFirm = firm;
}`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.78, gFirm);')
  }, [muTex, terrain])

  return (
    <mesh geometry={built.geometry} castShadow receiveShadow>
      <meshStandardMaterial
        vertexColors
        roughness={0.93}
        metalness={0}
        bumpMap={bump}
        bumpScale={showTraction ? 0 : 2.6}
        onBeforeCompile={onBeforeCompile}
      />
    </mesh>
  )
}
