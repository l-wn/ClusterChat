// The CLI's PLE row reader: positional reads of a local ple.bin, the Node
// counterpart of web/ple.js's httpPleReader. The table never fits in RAM
// (~51 GB on Flash-Next), so rows are read one record at a time through the
// same bounded LRU.

import { open } from 'node:fs/promises';

import { rowLru } from '../web/ple.js';

export function fsPleReader(path, cfg, { cacheRows = 8192 } = {}) {
    const lru = rowLru(cacheRows);
    let handle = null;
    return {
        async read(row) {
            const hit = lru.get(row);
            if (hit) return hit;
            handle ??= await open(path, 'r');
            const rec = new Uint8Array(cfg.rowBytes);
            const { bytesRead } = await handle.read(rec, 0, cfg.rowBytes, row * cfg.rowBytes);
            if (bytesRead !== cfg.rowBytes) {
                throw new Error(`${path}: ${bytesRead} bytes for PLE row ${row} `
                    + `(records are ${cfg.rowBytes} B; is the file complete?)`);
            }
            lru.set(row, rec);
            return rec;
        },
        async close() { await handle?.close(); handle = null; },
    };
}
