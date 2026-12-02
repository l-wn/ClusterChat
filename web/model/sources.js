// Where a model's weights come from. Everything that loads a model (the
// loader, the tokenizer, the signaling server, the create page) goes through
// this file, so a new place to get weights from is a provider registered
// here and nothing else.
//
// A weights reference is a string. Two kinds:
//
//   a URL          `/weights/<dir>` or `https://host/dir`: a directory already
//                  converted for the kernels (manifest.json + .bin files).
//                  The native case, read by loader.js's own HTTP code; no
//                  provider is involved and isSource() is false.
//
//   <scheme>:...   anything else, opened by the provider registered for the
//                  scheme. A provider converts on the way in, so what it
//                  hands back has the same shape as a converted directory.
//
// Providers shipped here:
//
//   hf:<org>/<name>[@<commit>][:<dtype>]    a HuggingFace repository
//   raw:<url>[@<fingerprint>][:<dtype>]     an unconverted checkpoint
//                                           (config.json + safetensors) at
//                                           any URL
//
// Both are one format reader (web/hf/: config + safetensors → manifest and
// files) over two transports. A transport is { id, revision, json(path),
// text(path), range(path, from, to) }; a third (object storage, a peer) is
// that much code plus a registerSource() call. A new format (GGUF) is a new
// reader producing the same Source.
//
// A Source:
//
//   ref          the reference, canonical and pinned (a commit, a
//                fingerprint): what every peer of a mesh must be handed, so
//                they all load the same bytes
//   manifest()   the ClusterChat manifest
//   file(name, { from, to })      a weight file's bytes, an async iterator
//   buffer(name, onBytes, range)  the same in one ArrayBuffer
//   tokenizer()  the tokenizer.json object
//   chat()       the chat template's text, or null
//   notice       something the user should be told (the reference was a
//                re-upload and its original was loaded instead), or null
//   warnings     reasons to distrust the result that did not stop it
//
// open() rejects, with `reasons`, when the model cannot run.

import { hfProvider } from '../hf/source.js';
import { rawProvider } from '../hf/url-repo.js';

const providers = new Map();

// provider: { open(ref) → Promise<Source>, pinned(ref) → boolean,
//             name(ref) → a short display name }
export function registerSource(scheme, provider) {
    providers.set(scheme.toLowerCase(), provider);
}

// The provider scheme of a reference, or null for a URL (a converted
// directory). http and https are never provider schemes.
export function schemeOf(ref) {
    const m = typeof ref === 'string' ? /^([a-z][a-z0-9+.-]*):/i.exec(ref) : null;
    const scheme = m?.[1].toLowerCase();
    return scheme && scheme !== 'http' && scheme !== 'https' && providers.has(scheme) ? scheme : null;
}

export const isSource = (ref) => schemeOf(ref) !== null;

// Whether a reference names exact bytes (a commit, a fingerprint). A mesh is
// only ever handed pinned references. A URL counts: a published weights
// directory never changes (signal-server.js).
export function isPinned(ref) {
    if (typeof ref !== 'string') return false;
    const scheme = schemeOf(ref);
    return scheme ? providers.get(scheme).pinned(ref)
                  : (ref.startsWith('/') && !ref.startsWith('//')) || /^https?:\/\//.test(ref);
}

export function sourceName(ref) {
    const scheme = schemeOf(ref);
    return scheme ? providers.get(scheme).name(ref) : String(ref).replace(/\/$/, '').split('/').pop();
}

// One open per reference for the life of the page or process. A failure is
// not remembered: it may have been the network. Callers that pass `{ cache: false }`
// or non-default transport/auth options bypass the shared cache so server-side
// opens never leak memory and authenticated/unauthenticated opens never collide.
const opened = new Map();
export function openSource(ref, opts) {
    const scheme = schemeOf(ref);
    if (!scheme) throw new Error(`${ref}: not a source reference (a URL is read by the loader itself)`);
    if (opts?.cache === false || opts?.token !== undefined || opts?.allowedOrigins !== undefined
        || opts?.fetch !== undefined || opts?.signal !== undefined) {
        return providers.get(scheme).open(ref, opts);
    }
    if (!opened.has(ref)) {
        const p = providers.get(scheme).open(ref, opts);
        p.catch(() => { if (opened.get(ref) === p) opened.delete(ref); });
        opened.set(ref, p);
    }
    return opened.get(ref);
}

// For tests: forget what was opened.
export function forgetSources() { opened.clear(); }

registerSource('hf', hfProvider);
registerSource('raw', rawProvider);
