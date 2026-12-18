// This machine's GPU in the cluster: start lending, follow the engine as it
// downloads and grows, and keep the numbers the status line shows.
//
// The engine does the work (web/engine.js serve() and #growClaim()). This
// file turns its events into log lines and a state, and measures tokens per
// second. Growth stops at the VRAM limit, and a raised limit wakes it again.

import { describeRange, positions } from '../web/split.js';
import { classify } from '../web/errors.js';
import { readFileSync } from 'node:fs';
import os from 'node:os';
import { size } from './vram.js';

const GB = 2 ** 30;

// What a `--ram` pledge can take on this machine, in bytes: /proc/meminfo's
// MemAvailable and, under a cgroup memory limit, what the limit leaves. A
// rented container's limit is often far below what `free` shows (meminfo is
// the host's), and passing it gets the process OOM-killed, not swapped.
// { avail, memAvailable, cgroupFree } (cgroupFree null with no limit). Not
// Linux: os.freemem(). `read` is for the tests.
export function hostRam({ read = (p) => readFileSync(p, 'utf8') } = {}) {
    const tryRead = (p) => { try { return read(p); } catch { return null; } };
    const meminfo = tryRead('/proc/meminfo');
    const m = meminfo && /^MemAvailable:\s+(\d+)\s*kB/m.exec(meminfo);
    const memAvailable = m ? Number(m[1]) * 1024 : os.freemem();
    let cgroupFree = null;
    const limit = (max, current, stat) => {
        if (max == null || current == null) return;
        const cap = Number(max.trim());
        if (!Number.isFinite(cap) || cap >= 2 ** 60) return;      // 'max', or v1's "no limit"
        // The cgroup counts its page cache, which it gives back under pressure.
        const file = stat && /^(?:total_)?inactive_file\s+(\d+)/m.exec(stat);
        const used = Number(current.trim()) - (file ? Number(file[1]) : 0);
        const free = Math.max(0, cap - used);
        cgroupFree = cgroupFree == null ? free : Math.min(cgroupFree, free);
    };
    const self = tryRead('/proc/self/cgroup') ?? '';
    const v2 = /^0::(\/.*)$/m.exec(self);
    if (v2) {
        // Every level up to the root: a parent's limit binds as well.
        for (let path = v2[1].replace(/\/$/, ''); ; path = path.slice(0, path.lastIndexOf('/'))) {
            const dir = `/sys/fs/cgroup${path}`;
            limit(tryRead(`${dir}/memory.max`), tryRead(`${dir}/memory.current`), tryRead(`${dir}/memory.stat`));
            if (!path) break;
        }
    }
    const v1 = /^\d+:[^:]*\bmemory\b[^:]*:(\/.*)$/m.exec(self);
    if (v1) {
        for (const dir of [`/sys/fs/cgroup/memory${v1[1]}`, '/sys/fs/cgroup/memory']) {
            limit(tryRead(`${dir}/memory.limit_in_bytes`), tryRead(`${dir}/memory.usage_in_bytes`),
                  tryRead(`${dir}/memory.stat`));
        }
    }
    return { avail: Math.min(memAvailable, cgroupFree ?? Infinity), memAvailable, cgroupFree };
}

// `--ram <GiB>` checked against hostRam(): the error text, or null when it fits.
export function ramPledgeError(bytes, host) {
    if (bytes <= host.avail) return null;
    const g = (b) => `${(b / GB).toFixed(1)} GiB`;
    const where = host.cgroupFree != null && host.cgroupFree < host.memAvailable
        ? `this container's memory limit leaves ${g(host.cgroupFree)} (the machine shows ${g(host.memAvailable)} available)`
        : `this machine has ${g(host.memAvailable)} available`;
    return `--ram ${+(bytes / GB).toFixed(2)}: ${where}. Pledge at most that, less what else will run here`
        + ' (an --engram ram copy, for one).';
}

// The headroom `--experts ram` without `--ram` leaves the rest of the machine.
const leave = (avail) => Math.max(2 * GB, 0.1 * avail);

// engine.serve()'s `experts` from the invite link's (cli/join.js
// expertsFromHash: null, or { mode, ramBytes, vramBytes }) and this
// machine's flags, which win: `mode` (--experts ram|disk|auto) and
// `ramBytes` (--ram, real bytes). `availBytes` is hostRam().avail, the
// pledge a forced 'ram' takes when no --ram says how much. Returns
// { experts, text }: `text` says what was asked for and why, for the
// startup line (null when the flags change nothing). The engine resolves
// 'auto' per claim and says what it chose (status 'experts').
export function expertOptions(link, { mode = null, ramBytes = null, availBytes = null, uploadCost = null } = {}) {
    const g = (b) => `${(b / GB).toFixed(1)} GiB`;
    const linkMode = link?.mode && link.mode !== 'resident' ? link.mode : null;
    if (!mode && ramBytes == null) return { experts: link, text: null };
    if (!mode && !linkMode) {
        return { experts: link, text: '--ram does nothing here: this cluster keeps its experts on the GPU. '
            + 'Add --experts auto to offload them anyway.' };
    }
    const want = mode ?? linkMode;
    let ram = ramBytes, from = '--ram';
    if (ram == null && want === 'ram' && availBytes != null) {
        ram = Math.max(0, Math.floor(availBytes - leave(availBytes)));
        from = 'what this machine has free';
    }
    const experts = { ...(link ?? {}), mode: want };
    if (ram != null) experts.ramBytes = ram;
    else delete experts.ramBytes;
    const cost = uploadCost ? ` at ${uploadCost}x` : '';
    const by = mode ? `--experts ${mode}` : 'the invite link';
    const text = want === 'ram'
        ? `ram (${by}) · ${ram != null ? `${g(ram)} of RAM lent (${from})` : 'RAM as the link lends it'}`
        : want === 'disk'
            ? `disk (${by})${ram != null ? ` · ${g(ram)} of RAM lent (${from}) for staging and a cache` : ''}`
            : `auto (${by}) · ${ram != null ? `${g(ram)} of RAM lent (${from})` : 'no --ram, so ~1 GiB lent'}: `
                + `RAM if this machine's slice of experts fits${cost}, else disk`;
    return { experts, text };
}

// `--at <lo>-<hi>`: hold exactly positions [lo, hi), as the page's `?at=lo-hi`
// (web/peer.js placement()). Positions are the engine's: 0 is the embedding,
// block i is i + 1, the head is n_layer + 1; hi is exclusive. The end of the
// range is checked against the model in start(), once the mesh says its size.
export function parseAt(text) {
    const m = /^(\d+)\s*[-:]\s*(\d+)$/.exec(String(text ?? '').trim());
    if (!m) throw new Error(`--at ${text} is not a range. Write it as --at lo-hi (positions, hi exclusive), e.g. --at 0-10`);
    const [lo, hi] = [Number(m[1]), Number(m[2])];
    if (lo >= hi) throw new Error(`--at ${text} is empty: lo must be below hi`);
    return [lo, hi];
}

// `log(text, { error })` writes a line. `onChange()` asks for a redraw.
// `downloads` is cache.js's { hit, fetched } counts, to say where the weights came from.
// `onLit()` is called the moment lending begins, for the box's light-up.
export function makeLender(engine, { log = () => {}, onChange = () => {}, downloads = null,
                                     onLit = () => {}, experts = null, at = null } = {}) {
    // off -> starting -> lending | failed. `progress` is the last progress
    // text while starting (shown pinned, not logged: there are many).
    // `rates` is the last minute of tok/s samples, for the sparkline.
    const state = { phase: 'off', progress: null, fraction: null, since: null, rate: 0, rates: [], note: null, litAt: null };
    let lastRan = 0, lastAt = 0, timer = null;

    const sample = () => {
        const now = Date.now(), ran = engine.ran;
        if (lastAt) {
            const r = (ran - lastRan) / ((now - lastAt) / 1000);
            state.rate = state.rate * 0.7 + r * 0.3;      // smoothed, so one busy second does not jump
            state.rates.push(state.rate);
            if (state.rates.length > 120) state.rates.shift();
        }
        lastRan = ran;
        lastAt = now;
    };

    return {
        state,
        // Engine events, as join()'s onEvent gets them. Ignored until start().
        event(type, d) {
            if (state.phase === 'off') return;
            if (type === 'progress' && d.text) {
                state.progress = d.text;
                state.fraction = d.fraction ?? null;
                onChange();
            } else if (type === 'status' && d.text) {
                // As the page words them (web/peer.js). Retries are left out,
                // as there.
                const said = {
                    limit: () => `reached the ${Math.round(d.limit / GB)} GB limit · → to lend more`,
                    'limit-room': () => 'the limit has room again: growing',
                    'grow-stopped': () => classify(d.cause, '') === 'GPU_FULL'
                        ? 'the GPU is full. It keeps lending what it holds.' : d.text,
                    ceiling: () => d.text,
                    whole: () => 'holding the whole model',
                    'gpu-lost': () => d.text,
                    'gpu-recovering': () => 'the GPU ran out of memory. Reloading a smaller part of the model…',
                    'gpu-recovered': () => 'lending again, with less of the model',
                    'gpu-error': () => d.text,
                    // Speculative drafter (MTP draft head or DeepSeek-V4.1's DSpark): loaded, or why not.
                    mtp: () => d.text,
                    // Where the experts went (ram or disk) and why.
                    experts: () => d.text,
                }[d.code];
                if (said) log(said(), { error: /^gpu-(lost|error)$/.test(d.code) });
                if (/^(whole|limit|ceiling|grow-stopped)$/.test(d.code)) { state.progress = null; state.fraction = null; }
                if (d.code === 'gpu-lost') {
                    clearInterval(timer);
                    timer = null;
                    state.progress = null;
                    state.fraction = null;
                    state.phase = 'failed';
                    state.note = d.cause?.message ?? d.text;
                }
                onChange();
            } else if (type === 'grow') {
                log(`grew to ${size(engine.vramBytes)}`);
            }
        },

        // Resolves once the first claim is held (or lending failed). Growth
        // goes on in the background.
        async start(limitBytes) {
            engine.setVramLimit(limitBytes);
            state.phase = 'starting';
            state.progress = 'checking this GPU…';
            onChange();
            const before = downloads && { ...downloads };
            const N = engine.net?.positions;
            const r = at && N && at[1] > N
                ? { role: 'spectator', note: `--at ${at[0]}-${at[1]} runs past the end of the model, `
                    + `which has ${N} positions (0–${N - 1})` }
                : await engine.serve({ ...(experts && { experts }), ...(at && { at }) });
            if (r.role !== 'worker') {
                state.phase = 'failed';
                state.note = r.cause?.message ?? r.note;
                log(`could not lend: ${state.note}`, { error: true });
                onChange();
                return r;
            }
            state.phase = 'lending';
            state.since = Date.now();
            state.litAt = Date.now();
            state.progress = null;
            onLit();
            lastRan = engine.ran;
            lastAt = Date.now();
            timer = setInterval(() => { sample(); onChange(); }, 1000).unref();
            const hit = before ? downloads.hit - before.hit : 0, got = before ? downloads.fetched - before.fetched : 0;
            const from = !hit ? '' : !got ? ' · all from the cache' : ` · ${size(got)} downloaded, ${size(hit)} from the cache`;
            const held = r.held ? ` · positions ${r.held[0]}–${r.held[1] - 1}${at ? ' (--at)' : ''}`
                + `${engine.net?.id != null ? ` · peer ${engine.net.id}` : ''}` : '';
            log(`lending ${size(engine.vramBytes)}${held}${from}`);
            onChange();
            return r;
        },

        setLimit(bytes) { engine.setVramLimit(bytes); onChange(); },

        stop() { clearInterval(timer); timer = null; state.phase = 'off'; },

        // What the status line and /clusterchat show.
        get stats() {
            const r = engine.runner;
            const L = engine.dims?.n_layer;
            return {
                phase: state.phase,
                bytes: engine.vramBytes,
                limit: engine.vramLimit,
                held: r ? [r.lo, r.have] : null,
                range: r && L ? describeRange(r.lo, r.have, L) : null,
                share: r && L ? (r.have - r.lo) / positions(L) : 0,
                ran: engine.ran,
                rate: state.rate,
                since: state.since,
            };
        },
    };
}
