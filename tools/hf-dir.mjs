// A directory holding a HuggingFace checkpoint, as the transport web/hf/
// reads through (see web/hf/repo.js for the HTTP one). For tests and for
// converting a checkpoint that is already on disk, with no network.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export { dirRepo } from '../web/hf/dir-repo.js';

// The snapshot directory of a model already in the local HuggingFace cache
// (what `huggingface-cli download <id>` fills), or null.
export function cachedSnapshot(id) {
    const root = process.env.HF_HUB_CACHE
        ?? path.join(process.env.HF_HOME ?? path.join(os.homedir(), '.cache', 'huggingface'), 'hub');
    const snaps = path.join(root, `models--${id.replace(/\//g, '--')}`, 'snapshots');
    try {
        const all = fs.readdirSync(snaps).filter((s) => fs.existsSync(path.join(snaps, s, 'config.json')));
        return all.length ? path.join(snaps, all.sort().at(-1)) : null;
    } catch {
        return null;
    }
}
