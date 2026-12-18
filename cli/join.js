// From the command line's target to a joined Engine.
//
// The target is an invite link, whose origin is the server, or `demo` for a
// server's public demo. Nothing else is accepted: a missing or damaged link
// must not fall back to the demo, where strangers' GPUs see the prompts.

import { webcrypto } from 'node:crypto';
import { Engine } from '../web/engine.js';
import { REFUSED } from '../web/net.js';
import { readInvite, inviteModel, inviteExperts, inviteExpertVram, openRoom } from '../web/room.js';
import { resolveExperts } from '../web/moe-settings.js';
import { chatFormat } from '../web/prompt.js';
import { templates } from './plugins.js';
import { cacheTokenizer, cacheWeights } from './cache.js';
import { diskCache } from './hf-cache.js';
import { fsExpertDisk } from './expert-disk.js';
import { setCache as setHfCache } from '../web/hf/source.js';
import { setToken as setHfToken } from '../web/hf/repo.js';
import { fsPleReader } from './ple.js';
import { fsEngramReader, cachedEngramReader, memCache } from './engram.js';
import { httpEngramReader } from '../web/engram.js';
import { setUploadCost } from '../web/model/experts.js';
import { DAWN_UPLOAD_COST } from './gpu.js';

globalThis.crypto ??= webcrypto;    // Node 18
// Expert RAM is charged at what Dawn in this process costs, not the browser's.
setUploadCost(DAWN_UPLOAD_COST);
cacheTokenizer();
// Bytes of weights from the disk cache and from the network, for the screen.
export const downloads = cacheWeights();
// A checkpoint loaded straight from HuggingFace is converted here; keep the result.
export const hfDiskCache = diskCache();
setHfCache(hfDiskCache);
// For gated repositories. Sent to huggingface.co only.
setHfToken(process.env.HF_TOKEN);

export const DEFAULT_SERVER = 'https://clusterchat.io';
const LINK_WAIT_MS = 30000;
const JOIN_WAIT_MS = 20000;

// { server, hash, demo } for `connect`'s argument. Throws with what to do.
export function parseTarget(arg, { server = null } = {}) {
    if (!arg) throw new Error("say which cluster: clusterchat connect '<invite link>', or "
        + 'clusterchat connect demo for the public demo');
    if (arg === 'demo') {
        return { server: origin(server ?? process.env.CLUSTERCHAT_SERVER ?? DEFAULT_SERVER), hash: '', demo: true };
    }
    if (server) throw new Error('--server is only for demo. An invite link already names its server.');
    let url;
    try { url = new URL(arg); } catch {
        throw new Error(`"${arg.slice(0, 60)}" is not a link. Expected an invite link `
            + "(https://…/chat#mesh=…, in quotes) or demo.");
    }
    if (readInvite(url.hash) == null) {
        throw new Error('this link has no invite code (#mesh=…). Copy the invite link from the '
            + "cluster's page, in quotes. For the public demo, run: clusterchat connect demo");
    }
    return { server: url.origin, hash: url.hash, demo: false };
}

function origin(s) {
    try { return new URL(s).origin; } catch { throw new Error(`--server "${s}" is not a URL`); }
}

// Resolve expert-offload settings from an invite hash (or null when resident/none).
export function expertsFromHash(hash) {
    return resolveExperts({
        link: { mode: inviteExperts(hash), floorGb: inviteExpertVram(hash) },
    });
}

// Pick the CLI prompt template for `manifest` when the HTTP bridge is enabled.
// Returns null when the bridge is off (GPU-only lenders never render prompts).
// Falls back to 'transcript' via chatFormat(manifest) for base / custom HF
// models whose chat_format is null or unrecognized, matching web/prompt.js.
export function resolveTemplate(manifest, { bridge = true, known = templates } = {}) {
    if (!bridge) return null;
    const format = chatFormat(manifest);
    const template = known.find((t) => t.format === format);
    if (!template) {
        throw new Error(`${manifest.model} uses the "${manifest.chat_format}" chat format, and this `
            + `client knows ${known.map((t) => t.format).join(', ')}`);
    }
    return template;
}

// Join `target` as a chat-only peer. Resolves { engine, template, info, experts }
// once the mesh has welcomed it, after waiting up to LINK_WAIT_MS for a link
// to the GPUs; requests are refused until there is one.
//
// `on(step, detail)` follows along: 'joined' with info, then 'no-gpus', or
// 'linking' and then 'linked' { seconds } or 'unlinked'. `onEvent` is the
// Engine's (web/engine.js), for a caller that wants its repairs and, when
// lending, its progress. `gpu` (cli/gpu.js) lets this peer serve() later;
// `relayOnly` false lets GPU-to-GPU links go direct (--direct); `noRelay`
// also leaves TURN out of this peer's ICE config (--no-relay).
//
// `ple` is a local ple.bin path: the Engine reads PLE rows from it through
// fsPleReader instead of HTTP ranges from the weights URL (`--ple`, an
// optimization for a box that has the converted weights on disk).
export async function join(target, { on = () => {}, client = null, onEvent = () => {},
                                     gpu = null, relayOnly = true, noRelay = false, ple = null, engram = null,
                                     bridge = true } = {}) {
    let Polyfill, WebSocket;
    try {
        ({ RTCPeerConnection: Polyfill } = await import('node-datachannel/polyfill'));
        ({ default: WebSocket } = await import('ws'));
    } catch (err) {
        throw new Error(`a dependency is missing (${err.message}). Run npm install in the cli folder.`);
    }
    // libdatachannel's SCTP caps each send burst (usrsctp max_burst), so a
    // message of a few dozen packets goes out over several round trips. A
    // DeepSeek-V4.1 decode hop is ~42 KB (4 x 5120 f16 + its side payload):
    // measured between two rented boxes 33 ms apart (bare node-datachannel
    // echo, 2026-12-18), 42 KB took 100 ms by default and 35 ms with
    // maxBurst 0 (no cap). initialCongestionWindow, delayedSackTime, buffer
    // sizes and congestionControlModule changed nothing on their own.
    // CLUSTERCHAT_SCTP (JSON, node-datachannel setSctpSettings) is merged over
    // this. Set before the first link: it applies to links opened after it.
    {
        const { setSctpSettings } = await import('node-datachannel');
        const s = { maxBurst: 0, ...(process.env.CLUSTERCHAT_SCTP ? JSON.parse(process.env.CLUSTERCHAT_SCTP) : {}) };
        setSctpSettings(s);
        if (process.env.CLUSTERCHAT_SCTP) console.info(`sctp settings: ${JSON.stringify(s)}`);
    }
    // The polyfill writes TURN credentials into a turn:user:pass@host URL as
    // they are, and the server's have a ":" in the username (expiry:peer) and
    // base64 in the password, so libdatachannel misreads them and no relay
    // link opens. Escaped, they come through.
    class RTCPeerConnection extends Polyfill {
        constructor(config = {}) {
            super({ ...config, iceServers: (config.iceServers ?? []).map((s) => s.username == null ? s
                : { ...s, username: encodeURIComponent(s.username), credential: encodeURIComponent(s.credential) }) });
        }
    }
    const room = await openRoom(readInvite(target.hash), { model: inviteModel(target.hash) });
    const experts = expertsFromHash(target.hash);
    const engramReader = engram === 'http'
        ? (_cfg, base) => httpEngramReader(base)
        : engram === 'ram'
            ? (cfg, base) => cachedEngramReader(base, cfg, memCache())
        : engram
            ? () => fsEngramReader(engram)
            : (cfg, base) => cachedEngramReader(base, cfg, hfDiskCache);
    // DeepSeek V4.1: the peer holding the head and the target layers loads
    // the DSpark drafter (the Qwen MTP head stays off on the command line).
    const engine = new Engine({ onEvent, expertDisk: fsExpertDisk(), engramReader, dspark: true,
        ...(ple ? { pleReader: (cfg) => fsPleReader(ple, cfg) } : {}) });
    let manifest, timer;
    try {
        // The mesh retries a server it cannot reach for as long as it runs,
        // which a page wants and a command line does not.
        // The deadline is for reaching the server only. Once it has answered,
        // the manifest is built, which for a HuggingFace source reads every
        // shard's header and can take well over 20 s behind a slow proxy
        // (seen on a rented box with ~2.2 s per HF request).
        const connecting = engine.connect({ room, relayOnly,
            platform: { server: target.server, WebSocket, RTCPeerConnection, client, gpu, noRelay } });
        let reached = false;
        engine.net?.ready.then(() => { reached = true; }, () => {});
        ({ manifest } = await Promise.race([
            connecting,
            new Promise((_, reject) => {
                const check = () => {
                    if (reached) return;        // connecting settles the race
                    reject(new Error(`could not reach ${target.server}: `
                        + `${engine.net?.trouble?.replace(/, retrying in .*/, '') ?? 'no answer'}`));
                };
                timer = setTimeout(check, JOIN_WAIT_MS);
            }),
        ]));
    } catch (err) {
        engine.drop();
        if (err.message === REFUSED[4001]) throw new Error(`${target.server} speaks a different `
            + 'version of the protocol. Update clusterchat (npm i -g clusterchat@latest), or if '
            + "the server runs modified code, run the client from that server's checkout.");
        if (err.message === REFUSED[4003]) throw new Error(`${target.server} does not offer this `
            + "link's model. Check the link, and that it was quoted.");
        throw err;
    } finally {
        clearTimeout(timer);
    }
    let template;
    try {
        template = resolveTemplate(manifest, { bridge });
    } catch (err) {
        engine.drop();
        throw err;
    }

    const net = engine.net;
    const info = {
        server: target.server,
        room: target.demo ? 'public demo' : `private cluster ${room.tag}`,
        model: manifest.model,
        id: room.model ?? manifest.model.split('/').pop().toLowerCase(),
        ctx: engine.ctxMax,
        get gpus() { return net.peers.filter((p) => p.ready).length; },
        get ready() { return net.connected; },
    };
    on('joined', info);
    if (!info.gpus) {
        on('no-gpus', { demo: target.demo });
        return { engine, template, info, experts };
    }
    on('linking');
    const t0 = Date.now();
    while (!net.connected && Date.now() - t0 < LINK_WAIT_MS) await new Promise((r) => setTimeout(r, 250));
    on(net.connected ? 'linked' : 'unlinked', { seconds: (Date.now() - t0) / 1000 });
    return { engine, template, info, experts };
}
