import { Suspense, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls, PerformanceMonitor, Sky } from '@react-three/drei'
import * as THREE from 'three'
import { useApp } from '../store'
import Terrain, { APRON, surfaceY } from './Terrain'
import SurroundingHill from './SurroundingHill'
import Truck from './Truck'
import SandSpray from './SandSpray'
import { Ghosts, Trail } from './Overlays'
import type { VehicleState } from '../types'

function Markers() {
  const t = useApp((s) => s.terrain)!
  const [sx, sy, sz] = t.summit
  return (
    <group>
      {/* summit flag */}
      <group position={[sx, sy, sz]}>
        <mesh position={[0, 5, 0]} castShadow>
          <cylinderGeometry args={[0.12, 0.12, 10, 8]} />
          <meshStandardMaterial color="#eee" />
        </mesh>
        <mesh position={[1.6, 8.6, 0]} castShadow>
          <boxGeometry args={[3.2, 1.8, 0.06]} />
          <meshStandardMaterial color="#e11d2e" emissive="#7a0a12" />
        </mesh>
        <mesh position={[0, 0.05, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[6, 7, 48]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.7} side={THREE.DoubleSide} />
        </mesh>
      </group>
    </group>
  )
}

/** White start line, draped over the dunes (a flat plane got buried by the slope). It crosses the truck's centre of mass, where the physics spawns it (start_z = 6). */
function StartLine() {
  const t = useApp((s) => s.terrain)!
  const geo = useMemo(() => {
    const Z = 6, HALF_W = 0.6, X_MAX = 17, STEP = 0.5
    const n = Math.round((2 * X_MAX) / STEP) + 1
    const pos = new Float32Array(n * 2 * 3)
    for (let i = 0; i < n; i++) {
      const x = -X_MAX + i * STEP
      pos.set([x, surfaceY(t, x, Z - HALF_W) + 0.06, Z - HALF_W], i * 6)
      pos.set([x, surfaceY(t, x, Z + HALF_W) + 0.06, Z + HALF_W], i * 6 + 3)
    }
    const idx: number[] = []
    for (let i = 0; i < n - 1; i++) {
      const a = i * 2, b = a + 1, c = a + 2, d = a + 3
      idx.push(a, c, b, b, c, d)
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    g.setIndex(idx)
    return g
  }, [t])
  return (
    <mesh geometry={geo}>
      <meshBasicMaterial color="#ffffff" transparent opacity={0.55} side={THREE.DoubleSide} polygonOffset polygonOffsetFactor={-2} polygonOffsetUnits={-2} />
    </mesh>
  )
}
function Rig({ getState }: { getState: () => VehicleState | null }) {
  const mode = useApp((s) => s.cameraMode)
  const { camera } = useThree()
  const controls = useRef<any>(null)
  const smooth = useRef(new THREE.Vector3(0, 6, -20))
  const look = useRef(new THREE.Vector3(0, 3, 10))
  const sun = useRef<THREE.DirectionalLight>(null)
  const terrain = useApp((s) => s.terrain)!

  // Keep every camera above the dunes (and inside the ring of surrounding dunes) so the view never ends up underground.
  const keepAbove = useMemo(() => {
    const m = APRON + 40
    const xa = terrain.x0 - m, xb = terrain.x0 + (terrain.nx - 1) * terrain.dx + m
    const za = terrain.z0 - m, zb = terrain.z0 + (terrain.nz - 1) * terrain.dx + m
    return (v: THREE.Vector3) => {
      v.x = Math.min(xb, Math.max(xa, v.x))
      v.z = Math.min(zb, Math.max(za, v.z))
      const lowest = surfaceY(terrain, v.x, v.z) + 2
      if (v.y < lowest) v.y = lowest
    }
  }, [terrain])

  useFrame((_, dt) => {
    const s = getState()
    const p = s ? new THREE.Vector3(...s.p) : new THREE.Vector3(0, 2, 6)
    const q = s ? new THREE.Quaternion(s.q[1], s.q[2], s.q[3], s.q[0]) : new THREE.Quaternion()
    const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(q)
    fwd.y = 0
    if (fwd.lengthSq() < 1e-4) fwd.set(0, 0, 1)
    fwd.normalize()
    const k = 1 - Math.exp(-dt * 4)
    if (mode === 'chase') {
      const want = p.clone().addScaledVector(fwd, -15).add(new THREE.Vector3(0, 6.5, 0))
      keepAbove(want)
      smooth.current.lerp(want, k)
      camera.position.copy(smooth.current)
      keepAbove(camera.position)
      look.current.lerp(p.clone().addScaledVector(fwd, 8).add(new THREE.Vector3(0, 1.5, 0)), k)
      camera.lookAt(look.current)
    } else if (mode === 'side') {
      const want = p.clone().add(new THREE.Vector3(34, 6, 4))
      keepAbove(want)
      smooth.current.lerp(want, k)
      camera.position.copy(smooth.current)
      keepAbove(camera.position)
      look.current.lerp(p.clone().add(new THREE.Vector3(0, 2, 6)), k)
      camera.lookAt(look.current)
    } else if (mode === 'analysis') {
      camera.position.lerp(new THREE.Vector3(150, 120, -55), k)
      keepAbove(camera.position)
      look.current.lerp(new THREE.Vector3(0, 28, 105), k)
      camera.lookAt(look.current)
    } else if (controls.current) {
      controls.current.target.lerp(p.clone().add(new THREE.Vector3(0, 1.5, 0)), k)
      controls.current.update()
      keepAbove(camera.position)
    }
    if (sun.current) {
      sun.current.position.set(p.x + 90, p.y + 120, p.z - 60)
      sun.current.target.position.copy(p)
      sun.current.target.updateMatrixWorld()
    }
  })

  return (
    <>
      {mode === 'orbit' && <OrbitControls ref={controls} makeDefault enableDamping zoomSpeed={4} maxDistance={500} minDistance={5} maxPolarAngle={Math.PI * 0.495} />}
      <directionalLight
        ref={sun}
        intensity={3.2}
        color="#ffe2b0"
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-70}
        shadow-camera-right={70}
        shadow-camera-top={70}
        shadow-camera-bottom={-70}
        shadow-camera-near={1}
        shadow-camera-far={400}
        shadow-bias={-0.0004}
        shadow-normalBias={0.6}
      />
    </>
  )
}

export default function Scene({ getState }: { getState: () => VehicleState | null }) {
  const cfg = useApp((s) => s.vehicleCfg)
  const [dpr, setDpr] = useState(1.25)
  return (
    <Canvas shadows camera={{ position: [35, 14, -28], fov: 50, near: 0.5, far: 6000 }} dpr={dpr} gl={{ powerPreference: 'high-performance', antialias: dpr <= 1.5 }}>
      <PerformanceMonitor flipflops={3} onFallback={() => setDpr(1)} onDecline={() => setDpr((d) => Math.max(0.75, d - 0.25))} onIncline={() => setDpr((d) => Math.min(1.5, d + 0.25))} />
      <color attach="background" args={['#e9c99b']} />
      <fog attach="fog" args={['#eacb9d', 220, 2600]} />
      <Sky distance={450000} sunPosition={[90, 120, -60]} turbidity={9} rayleigh={1.6} mieCoefficient={0.012} mieDirectionalG={0.85} />
      <hemisphereLight args={['#bcd4ff', '#c98a45', 0.7]} />
      <Rig getState={getState} />
      <SurroundingHill />
      <Terrain />
      <Markers />
      <StartLine />
      <Trail />
      <Ghosts />
      {cfg && (
          <Suspense fallback={null}>
            <Truck getState={getState} cfg={cfg} />
          </Suspense>
        )}
      {cfg && <SandSpray getState={getState} cfg={cfg} />}
    </Canvas>
  )
}
