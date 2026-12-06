import { create } from 'zustand'
import { live, resetLive } from './live'
import { useApp } from './store'
import { hooks, onMessage } from './ws'
import type { Config, VehicleState } from './types'

/**
 * Demo mode = the live train mode, recorded.
 *
 * `backend/record_demo.py` ran the real TrainingSession (same environment, PPO, learning-rate schedule and feedback engine as the
 * live app) and saved every control step of every episode plus the exact event messages the server emitted. This file is a tiny
 * in-browser stand-in for that server: it plays the recording back in time and feeds it through the SAME message handler the
 * WebSocket uses (`onMessage`), so the HUD, charts, scene, sand spray, episode list and network views are the live UI, unchanged.
 * Nothing here is simulated or invented: the network view runs the recorded weights on the recorded observations.
 */
export const DEMO_FORCED = import.meta.env.MODE === 'demo' || new URLSearchParams(location.search).has('demo')
const BASE = import.meta.env.BASE_URL

const MAX_MULT = 40        // what "Max" speed means for a recording (live "Max" is simply unthrottled)
const DEFAULT_SPEED = 5
const FRAME_MS = 30        // the live server pushes a frame at most ~32 times a second
const STATS_MS = 250       // ...and stats 4 times a second
const PATH_STRIDE = 6      // same sampling the live session uses for ghost paths
const REPLAY_STRIDE = 2    // ...and for episode replays

interface Field { name: string; n: number; scale: number }
interface Version { from: number; update: number; kind: string }
interface Meta {
  control_hz: number; dt: number; frames: number; total_steps: number; episodes: number; updates: number; summits: number
  best_summit_time: number | null; stop_reason: string
  arch: Config['arch']; obs_labels: string[]; obs_groups: [string, number, number][]; speeds: number[]
  ppo: Record<string, any>; reward: Record<string, number>; env: Record<string, number>
  i16: Field[]; i32: Field[]; versions: Version[]; weights: { actor: number[]; critic: number[] }
  check: { frame: number; mean: number[]; value: number }[]
}
interface Ev { at: number; type: string; [k: string]: any }
interface EpRef { id: number; f0: number; fn: number }
interface Layer { w: Float32Array; b: Float32Array; nin: number; nout: number }
type Status = 'idle' | 'training' | 'paused' | 'stopped' | 'completed'

export interface DemoUI {
  active: boolean; loading: boolean; loadPct: number
  frames: number; pos: number; episodes: number; totalEpisodes: number; stopReason: string
  summits: number; bestTime: number | null; caption: string
}
export const useDemo = create<DemoUI>(() => ({
  active: false, loading: false, loadPct: 0, frames: 1, pos: 0, episodes: 0, totalEpisodes: 0, stopReason: '',
  summits: 0, bestTime: null, caption: '',
}))
const ui = (d: Partial<DemoUI>) => useDemo.setState(d)
const app = () => useApp.getState()
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))

// ---------------------------------------------------------------- recorded data
let M: Meta
let EV: Ev[] = []
let EPS: EpRef[] = []
let N = 0
let I16: Int16Array
let I32: Int32Array
const o16: Record<string, number> = {}
const s16: Record<string, number> = {}
const o32: Record<string, number> = {}
const s32: Record<string, number> = {}
let W: Float32Array
let P = 0
let config: Config
let startPromise: Promise<boolean> | null = null

const g16 = (name: string, c: number, i: number) => I16[(o16[name] + c) * N + i] / s16[name]
const gv16 = (name: string, n: number, i: number) => { const a = new Array<number>(n); for (let c = 0; c < n; c++) a[c] = g16(name, c, i); return a }
const g32 = (name: string, c: number, i: number) => I32[(o32[name] + c) * N + i] / s32[name]

/** The episode that frame `i` belongs to (EPS is sorted by first frame). */
function epOf(i: number): EpRef | null {
  let lo = 0, hi = EPS.length - 1, ans = -1
  while (lo <= hi) {
    const m = (lo + hi) >> 1
    if (EPS[m].f0 <= i) { ans = m; lo = m + 1 } else hi = m - 1
  }
  return ans >= 0 ? EPS[ans] : null
}
function versionAt(i: number): number {
  const v = M.versions
  let lo = 0, hi = v.length - 1, ans = 0
  while (lo <= hi) {
    const m = (lo + hi) >> 1
    if (v[m].from <= i) { ans = m; lo = m + 1 } else hi = m - 1
  }
  return ans
}

// ---------------------------------------------------------------- policy forward pass (same maths as the PyTorch networks)
const layerCache = new Map<number, { actor: Layer[]; critic: Layer[] }>()
function layersOf(v: number) {
  let c = layerCache.get(v)
  if (c) return c
  let off = v * P
  const build = (sizes: number[]) => {
    const out: Layer[] = []
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l], nout = sizes[l + 1]
      out.push({ w: W.subarray(off, off + nout * nin), b: W.subarray(off + nout * nin, off + nout * nin + nout), nin, nout })
      off += nout * nin + nout
    }
    return out
  }
  c = { actor: build(M.weights.actor), critic: build(M.weights.critic) }
  layerCache.set(v, c)
  return c
}
function run(layers: Layer[], x: number[]) {
  const hid: number[][] = []
  let h = x
  for (let li = 0; li < layers.length; li++) {
    const L = layers[li]
    const out = new Array<number>(L.nout)
    for (let j = 0; j < L.nout; j++) {
      let s = L.b[j]
      const base = j * L.nin
      for (let i = 0; i < L.nin; i++) s += L.w[base + i] * h[i]
      out[j] = li < layers.length - 1 ? Math.tanh(s) : s
    }
    if (li < layers.length - 1) hid.push(out)
    h = out
  }
  return { hid, out: h }
}
function policyAt(i: number, obs: number[]) {
  const L = layersOf(versionAt(i))
  const a = run(L.actor, obs)
  const c = run(L.critic, obs)
  return { a: a.hid, c: c.hid, mean: a.out, value: c.out[0] }
}

/** Check the browser's forward pass against the PyTorch outputs the recorder stored. */
export function verify() {
  let worst = 0
  for (const k of M.check) {
    const p = policyAt(k.frame, gv16('obs', M.arch.obs_dim, k.frame))
    for (let c = 0; c < k.mean.length; c++) worst = Math.max(worst, Math.abs(p.mean[c] - k.mean[c]))
    worst = Math.max(worst, Math.abs(p.value - k.value) / Math.max(1, Math.abs(k.value)))
  }
  return { samples: M.check.length, worstError: worst }
}

// ---------------------------------------------------------------- messages exactly as the live server sends them
function frameMsg(i: number) {
  const e = epOf(i)!
  const local = i - e.f0
  const obs = gv16('obs', M.arch.obs_dim, i)
  const viz = policyAt(i, obs)
  const wa = [0, 1, 2, 3].map((c) => g32('wa', c, i))
  return {
    type: 'frame', seq: i + 1, mode: 'train', ep: e.id, t: Math.round((local + 1) * M.dt * 1000) / 1000,
    p: gv16('p', 3, i), q: gv16('q', 4, i), v: gv16('v', 3, i), wa, om: gv16('om', 4, i), comp: gv16('comp', 4, i),
    slip: gv16('slip', 4, i), sink: gv16('sink', 4, i), mu: gv16('mu', 4, i), steer: g16('steer', 0, i),
    act: gv16('act', 3, i), ctrl: gv16('ctrl', 3, i), elev: g16('elev', 0, i), dist: g16('dist', 0, i),
    speed: g16('speed', 0, i), slip_mean: g16('slip_mean', 0, i), obs, viz,
  }
}

/** The truck's pose at frame 0, so the idle scene shows where episode 1 starts (the stored preview pose is from another run, so the truck jumped when Start was pressed). */
function startPose(): VehicleState {
  return {
    p: gv16('p', 3, 0), q: gv16('q', 4, 0), v: gv16('v', 3, 0), wa: [0, 1, 2, 3].map((c) => g32('wa', c, 0)), om: gv16('om', 4, 0),
    comp: gv16('comp', 4, 0), slip: gv16('slip', 4, 0), sink: gv16('sink', 4, 0), mu: gv16('mu', 4, 0), steer: g16('steer', 0, 0),
  } as VehicleState
}
// ---------------------------------------------------------------- playback state (what TrainingSession keeps in the live app)
let status: Status = 'idle'
let speed = DEFAULT_SPEED
let cur = 0          // fractional frame position of the training clock
let pos = -1         // last frame played
let evPtr = 0
let trainSeconds = 0
let lastTick = 0, lastPush = 0, lastStats = 0
let spsWin: { t: number; s: number }[] = []
let acc = fresh()
function fresh() {
  return {
    episodes: 0, updates: 0, bestReward: null as number | null, bestElev: 0, bestTime: null as number | null,
    recent: [] as any[], policyStd: null as number[] | null, curEp: -1, curMax: 0, maxAt: -1,
  }
}

function onEv(ev: Ev) {
  if (ev.type === 'episode') {
    const e = ev.episode
    acc.episodes++
    acc.recent.push(e)
    if (acc.recent.length > 30) acc.recent.shift()
    acc.bestReward = acc.bestReward == null ? e.reward : Math.max(acc.bestReward, e.reward)
    acc.bestElev = Math.max(acc.bestElev, e.max_elev)
    if (e.success) acc.bestTime = acc.bestTime == null ? e.time : Math.min(acc.bestTime, e.time)
  } else if (ev.type === 'update') {
    acc.updates++
    acc.policyStd = ev.metrics.policy_std
  } else if (ev.type === 'notice' && typeof ev.message === 'string' && ev.message.startsWith('Performance collapsed')) {
    acc.recent = [] // a rollback clears the recent window, as in the live session
  }
}

function statsMsg() {
  const i = pos
  const have = i >= 0
  const e = have ? epOf(i) : null
  const local = have && e ? i - e.f0 : -1
  let elev = 0
  if (have && e) {
    elev = g16('elev', 0, i)
    // running max elevation of the episode in progress
    if (acc.curEp !== e.id) { acc.curEp = e.id; acc.curMax = 0; acc.maxAt = e.f0 - 1 }
    for (let k = Math.max(acc.maxAt + 1, e.f0); k <= i; k++) acc.curMax = Math.max(acc.curMax, g16('elev', 0, k))
    acc.maxAt = i
  }
  const now = performance.now()
  spsWin.push({ t: now, s: i + 1 })
  if (spsWin.length > 40) spsWin.shift()
  let sps = 0
  if (status === 'training' && spsWin.length >= 2) {
    const a = spsWin[0], b = spsWin[spsWin.length - 1]
    sps = (b.s - a.s) / Math.max(1e-6, (b.t - a.t) / 1000)
  }
  const rec = acc.recent
  const mean = (k: string) => (rec.length ? rec.reduce((x, y) => x + y[k], 0) / rec.length : null)
  const mins = Math.max(trainSeconds / 60, 1e-9)
  return {
    type: 'stats', status, mode: 'train', total_steps: i + 1, target_steps: N, episodes: acc.episodes, updates: acc.updates,
    train_seconds: trainSeconds, env_steps_per_sec: sps, sim_speed: speed, sim_realtime: sps / M.control_hz,
    eps_per_min: acc.episodes ? acc.episodes / mins : 0, episode: e ? e.id : 1,
    ep_reward: have ? g32('ep_reward', 0, i) : 0, ep_steps: local + 1, ep_time: (local + 1) * M.dt,
    elev, max_elev_now: acc.curMax, dist: have ? g16('dist', 0, i) : 0, speed: have ? g16('speed', 0, i) : 0,
    slip: have ? g16('slip_mean', 0, i) : 0,
    best_reward: acc.bestReward, best_elev: acc.bestElev, best_time: acc.bestTime,
    recent_reward: mean('reward'), recent_max_elev: mean('max_elev'),
    success_rate: rec.length ? rec.filter((x) => x.success).length / rec.length : null, recent_n: rec.length,
    policy_std: acc.policyStd,
  }
}

/** Everything the server would send a fresh browser at this point of the run (also used to seek). */
function helloMsg(upto: number) {
  acc = fresh()
  const episodes: any[] = [], updates: any[] = [], evals: any[] = [], feedback: any[] = []
  evPtr = 0
  while (evPtr < EV.length && EV[evPtr].at <= upto) {
    const ev = EV[evPtr++]
    onEv(ev)
    const wall = (ev.at + 1) / M.control_hz
    if (ev.type === 'episode') episodes.push({ ...ev.episode, wall })
    else if (ev.type === 'update') updates.push({ ...ev.metrics, wall })
    else if (ev.type === 'eval_result') evals.push(ev.result)
    else if (ev.type === 'feedback') feedback.push({ episode: ev.episode, kind: ev.kind, text: ev.text })
  }
  spsWin = []
  return {
    type: 'hello', status, sim_speed: speed, config, episodes, updates, evals, feedback: feedback.slice(-60), checkpoints: [],
    stats: statsMsg(), error: null,
  }
}

function setStatus(s: Status) {
  status = s
  lastTick = performance.now()
  onMessage({ type: 'status', status: s })
  onMessage(statsMsg())
  ui({ pos })
}

function restart() {
  cur = 0; pos = -1; trainSeconds = 0; status = 'idle'
  resetLive()
  live.replay = null
  onMessage(helloMsg(-1))
  app().setData({ vehicle: startPose() })
  ui({ pos: 0, episodes: 0, caption: introCaption() })
}

function jumpTo(idx: number) {
  idx = clamp(Math.round(idx), 0, N - 1)
  cur = idx; pos = idx
  trainSeconds = (idx + 1) / M.control_hz
  if (idx >= N - 1) status = 'completed'
  else if (status === 'completed' || status === 'idle') status = 'paused'
  resetLive()
  onMessage(helloMsg(idx))
  onMessage(frameMsg(idx))
  ui({ pos: idx, episodes: acc.episodes, caption: idx >= N - 1 ? endCaption() : introCaption() })
}

const introCaption = () =>
  `A recording of the live train mode: a real PPO run, every episode in order, stopping once the truck reached the summit. ` +
  `Press Start. Speed buttons work as in live; drag the bar below to jump.`
const endCaption = () =>
  `End of the recording: ${M.stop_reason}. ${M.episodes} episodes, ${M.total_steps.toLocaleString()} steps, ${M.updates} PPO updates. Press Start to watch it again.`

function tick() {
  const now = performance.now()
  const dt = Math.min(0.25, (now - lastTick) / 1000)
  lastTick = now
  if (status === 'training') {
    trainSeconds += dt
    cur = Math.min(N - 1, cur + dt * M.control_hz * (speed > 0 ? speed : MAX_MULT))
    const target = Math.floor(cur)
    if (target > pos) {
      while (evPtr < EV.length && EV[evPtr].at <= target) {
        const ev = EV[evPtr++]
        onEv(ev)
        if (ev.type === 'episode') onMessage({ ...ev, episode: { ...ev.episode, wall: trainSeconds } })
        else if (ev.type === 'update') onMessage({ ...ev, metrics: { ...ev.metrics, wall: trainSeconds } })
        else onMessage(ev)
      }
      pos = target
      if (now - lastPush >= FRAME_MS || target >= N - 1) { lastPush = now; onMessage(frameMsg(target)) }
    }
    if (target >= N - 1) {
      status = 'completed'
      onMessage({ type: 'status', status })
      onMessage(statsMsg())
      ui({ pos, episodes: acc.episodes, caption: endCaption() })
      lastStats = now
      return
    }
  }
  if (now - lastStats >= STATS_MS) {
    lastStats = now
    onMessage(statsMsg())
    ui({ pos: Math.max(0, pos), episodes: acc.episodes })
  }
}

// ---------------------------------------------------------------- what the UI asks the "backend" for
const blocked = (what: string) => onMessage({ type: 'notice', message: `This is a recording: ${what} needs the live backend.` })

function demoCommand(cmd: Record<string, unknown>) {
  if (!M) return
  switch (cmd.cmd) {
    case 'start':
      if (status === 'completed') restart()
      if (status === 'idle' || status === 'stopped' || status === 'paused') setStatus('training')
      break
    case 'pause': if (status === 'training') setStatus('paused'); break
    case 'resume': if (status === 'paused') setStatus('training'); break
    case 'stop': if (status === 'training' || status === 'paused') setStatus('stopped'); break
    case 'reset_env': {
      // the recording can't cut an episode short, so this skips ahead to the start of the next one
      const e = pos >= 0 ? epOf(pos) : null
      const next = e ? EPS.find((x) => x.f0 > e.f0) : EPS[0]
      if (next) { cur = Math.max(cur, next.f0 - 0.001); if (status !== 'training') jumpTo(next.f0) }
      break
    }
    case 'reset_training': restart(); break
    case 'set_speed':
      speed = Number(cmd.speed) > 0 ? Number(cmd.speed) : 0
      onMessage({ type: 'speed', sim_speed: speed })
      onMessage(statsMsg())
      break
    case 'save': blocked('saving a checkpoint'); break
    case 'load': blocked('loading a checkpoint'); break
    case 'evaluate': blocked('evaluating'); break
    case 'set_hparams': case 'set_reward': blocked('changing settings'); break
    case 'get_weights': onMessage(weightsMsg()); break
    case 'get_paths': onMessage(pathsMsg((cmd.ids as number[]) ?? [])); break
    case 'get_replay': onMessage(replayMsg(Number(cmd.episode))); break
    case 'list_checkpoints': onMessage({ type: 'checkpoints', checkpoints: [] }); break
  }
}

const r = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d
const finished = (id: number) => EPS.find((e) => e.id === id && e.f0 + e.fn - 1 <= pos)

function pathsMsg(ids: number[]) {
  const paths: Record<string, number[][]> = {}
  for (const id of ids.slice(0, 60)) {
    const e = finished(id)
    if (!e) continue
    const pts: number[][] = []
    for (let s = 0; s < e.fn; s += PATH_STRIDE) pts.push([r(g16('p', 0, e.f0 + s), 1), r(g16('p', 1, e.f0 + s), 1), r(g16('p', 2, e.f0 + s), 1)])
    const l = e.f0 + e.fn - 1
    pts.push([r(g16('p', 0, l), 1), r(g16('p', 1, l), 1), r(g16('p', 2, l), 1)])
    paths[String(id)] = pts
  }
  return { type: 'paths', paths }
}

function replayMsg(id: number) {
  const e = finished(id)
  if (!e) return { type: 'replay', episode: id, frames: null, note: 'That episode has not finished playing in the recording yet.' }
  const frames: number[][] = []
  for (let s = REPLAY_STRIDE - 1; s < e.fn; s += REPLAY_STRIDE) {
    const i = e.f0 + s
    frames.push([(s + 1) * M.dt, ...gv16('p', 3, i), ...gv16('q', 4, i), ...[0, 1, 2, 3].map((c) => g32('wa', c, i)), g16('steer', 0, i), ...gv16('comp', 4, i)])
  }
  return { type: 'replay', episode: id, stride_dt: REPLAY_STRIDE * M.dt, frames }
}

const wcache = new Map<number, any>()
function weightsMsg() {
  const v = versionAt(Math.max(0, pos))
  let m = wcache.get(v)
  if (!m) {
    const mats = (L: Layer[]) => L.map((l) => Array.from({ length: l.nout }, (_, j) => Array.from(l.w.subarray(j * l.nin, (j + 1) * l.nin), (x) => r(x, 4))))
    const L = layersOf(v)
    m = { type: 'weights', updates: M.versions[v].update, actor: mats(L.actor), critic: mats(L.critic) }
    if (wcache.size > 6) wcache.clear()
    wcache.set(v, m)
  }
  return { ...m, total_steps: pos + 1 }
}

// ---------------------------------------------------------------- loading
async function getJson(name: string) {
  const res = await fetch(`${BASE}demo/${name}.json`)
  if (!res.ok) throw new Error(name)
  return res.json()
}
/** Fetch a .gz file (already decompressed if the server sent Content-Encoding), reporting progress. */
async function getBin(name: string, onProgress: (frac: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(`${BASE}demo/${name}`)
  if (!res.ok || !res.body) throw new Error(name)
  const total = Number(res.headers.get('content-length')) || 0
  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let got = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    got += value.length
    if (total) onProgress(Math.min(1, got / total))
  }
  const all = new Uint8Array(got)
  let o = 0
  for (const c of chunks) { all.set(c, o); o += c.length }
  onProgress(1)
  if (all[0] === 0x1f && all[1] === 0x8b) {
    return new Response(new Blob([all.buffer as ArrayBuffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  }
  return all.buffer as ArrayBuffer
}

function decodeFrames(buf: ArrayBuffer) {
  const hd = new DataView(buf)
  N = hd.getUint32(0, true)
  const ni = hd.getUint32(4, true), nf = hd.getUint32(8, true)
  I16 = new Int16Array(buf, 16, ni * N)
  I32 = new Int32Array(buf, 16 + ni * N * 2, nf * N)
  // each column was stored as differences from the previous frame; the typed-array assignment wraps exactly like the encoder did
  for (let c = 0; c < ni; c++) { const b = c * N; for (let i = 1; i < N; i++) I16[b + i] = I16[b + i] + I16[b + i - 1] }
  for (let c = 0; c < nf; c++) { const b = c * N; for (let i = 1; i < N; i++) I32[b + i] = I32[b + i] + I32[b + i - 1] }
  let k = 0
  for (const f of M.i16) { o16[f.name] = k; s16[f.name] = f.scale; k += f.n }
  k = 0
  for (const f of M.i32) { o32[f.name] = k; s32[f.name] = f.scale; k += f.n }
}

export function startDemo(): Promise<boolean> {
  if (!startPromise) startPromise = load()
  return startPromise
}

async function load(): Promise<boolean> {
  ui({ loading: true, loadPct: 0 })
  try {
    let pf = 0, pw = 0
    const prog = () => ui({ loadPct: Math.round(100 * (0.9 * pf + 0.1 * pw)) })
    const [terrain, vehicle, preview, meta, events, fbuf, wbuf] = await Promise.all([
      getJson('terrain'), getJson('vehicle'), getJson('preview'), getJson('meta'), getJson('events'),
      getBin('frames.bin.gz', (f) => { pf = f; prog() }), getBin('weights.bin.gz', (f) => { pw = f; prog() }),
    ])
    M = meta as Meta
    EV = events as Ev[]
    EPS = EV.filter((e) => e.type === 'episode').map((e) => ({ id: e.episode.id, f0: e.episode.f0, fn: e.episode.fn }))
    decodeFrames(fbuf as ArrayBuffer)
    const wh = new DataView(wbuf as ArrayBuffer)
    P = wh.getUint32(4, true)
    W = new Float32Array(wbuf as ArrayBuffer, 8, wh.getUint32(0, true) * P)
    config = {
      env: M.env, vehicle, reward: M.reward, ppo: M.ppo, arch: M.arch, algorithm: 'PPO',
      obs_labels: M.obs_labels, obs_groups: M.obs_groups, speeds: M.speeds,
    }
    live.demo = true
    hooks.demoSend = demoCommand
    hooks.demoStop = null
    ;(window as any).__moreeb = { live, useDemo, useApp, verify, jumpTo, demoCommand, M }
    app().setData({
      terrain, vehicleCfg: vehicle, vehicle: preview, config, loadError: null, conn: 'connected', checkpoints: [],
      tab: 'charts', showGhosts: true,
    })
    ui({ active: true, loading: false, frames: N, totalEpisodes: M.episodes, stopReason: M.stop_reason, summits: M.summits, bestTime: M.best_summit_time })
    restart()
    lastTick = performance.now()
    window.setInterval(tick, 16)
    return true
  } catch (err) {
    console.error('demo load failed', err)
    ui({ loading: false })
    startPromise = null // allow a later retry
    return false
  }
}

// ---------------------------------------------------------------- extras the demo adds on top of the live controls
export function seekFrac(frac: number) { if (M) jumpTo(frac * (N - 1)) }
export function seekToEpisode(id: number) { const e = EPS.find((x) => x.id === id); if (e) jumpTo(e.f0) }
/** Jump to the start of the first (next) episode that reached the summit. */
export function seekToNextSummit() {
  const wins = EV.filter((e) => e.type === 'episode' && e.episode.success).map((e) => e.episode.id as number)
  const here = pos >= 0 ? epOf(pos)?.id ?? 0 : 0
  const id = wins.find((w) => w > here) ?? wins[0]
  if (id != null) seekToEpisode(id)
}
export function demoSummitCount() { return M ? EV.filter((e) => e.type === 'episode' && e.episode.success).length : 0 }
