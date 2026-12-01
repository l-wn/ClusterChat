// The CLI's PLE row reader: positional reads of a local ple.bin, the Node
// counterpart of web/ple.js's httpPleReader. The table never fits in RAM
// (~51 GB on Flash-Next), so rows are read one record at a time through the
// same bounded LRU.

import { open } from 'node:fs/promises';

import { rowLru } from '../web/ple.js';

export function fsPleReader(path, cfg, { cacheRows = 8192 } = {}) {
    const lru = rowLru(cacheRows);
    let opening = null;
    let closed = false;
    const getHandle = () => {
        if (closed) return Promise.reject(new Error(`${path}: PLE reader is closed`));
        if (!opening) {
            const p = open(path, 'r');
            opening = p;
            p.catch(() => { if (opening === p) opening = null; });
        }
        return opening;
    };
    return {
        async read(row) {
            if (closed) throw new Error(`${path}: PLE reader is closed`);
            const hit = lru.get(row);
            if (hit) return hit;
            const handle = await getHandle();
            if (closed) throw new Error(`${path}: PLE reader is closed`);
            const rec = new Uint8Array(cfg.rowBytes);
            const { bytesRead } = await handle.read(rec, 0, cfg.rowBytes, row * cfg.rowBytes);
            if (bytesRead !== cfg.rowBytes) {
                throw new Error(`${path}: ${bytesRead} bytes for PLE row ${row} `
                    + `(records are ${cfg.rowBytes} B; is the file complete?)`);
            }
            lru.set(row, rec);
            return rec;
        },
        async close() {
            closed = true;
            const p = opening;
            opening = null;
            if (!p) return;
            const handle = await p.catch(() => null);
            await handle?.close();
        },
    };
}
