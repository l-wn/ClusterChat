// web/moe-settings.js: whose setting wins, the creator's floor, and where
// Auto keeps a share of experts.
//
//   node tools/moe-settings.test.mjs

import { resolveExperts, autoMode, shareNeed, cacheStops } from '../web/moe-settings.js';

let passed = 0, failed = 0;
function eq(name, got, want) {
    const ok = JSON.stringify(got) === JSON.stringify(want);
    console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${name}${ok ? '' : `: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`}`);
    if (ok) passed++; else failed++;
}
const GIB = 2 ** 30;
const auto = { mode: 'auto', floorGb: null };

console.log('resolveExperts: whose setting wins');
eq('no link mode, no url: the tab does not offload', resolveExperts({ link: { mode: null } }), null);
eq('a dense cluster ignores a remembered choice',
    resolveExperts({ personal: { experts: 'ram', expertGb: 8 }, link: { mode: null } }), null);
eq('the link alone', resolveExperts({ link: auto }), { mode: 'auto' });
eq('the link\'s floor is the cache', resolveExperts({ link: { mode: 'auto', floorGb: 4 } }),
    { mode: 'auto', vramBytes: 4 * GIB });
eq('a person may raise the cache', resolveExperts({ personal: { expertGb: 8 }, link: { mode: 'auto', floorGb: 4 } }),
    { mode: 'auto', vramBytes: 8 * GIB });
eq('but not go under the floor', resolveExperts({ personal: { expertGb: 2 }, link: { mode: 'auto', floorGb: 4 } }),
    { mode: 'auto', vramBytes: 4 * GIB });
eq('a person\'s cache with no floor', resolveExperts({ personal: { expertGb: 3 }, link: auto }),
    { mode: 'auto', vramBytes: 3 * GIB });
eq('a person picks disk', resolveExperts({ personal: { experts: 'disk' }, link: auto }), { mode: 'disk' });
eq('a person picks RAM, and lends what the share needs',
    resolveExperts({ personal: { experts: 'ram' }, link: auto, ramPledge: 10 * GIB }),
    { mode: 'ram', ramBytes: 10 * GIB });
eq('Auto lends no RAM of its own', resolveExperts({ personal: {}, link: auto, ramPledge: 10 * GIB }), { mode: 'auto' });
eq('an unknown choice is the link\'s', resolveExperts({ personal: { experts: 'resident' }, link: auto }), { mode: 'auto' });
eq('the address wins over the person',
    resolveExperts({ url: { mode: 'disk', vramBytes: 2 * GIB }, personal: { experts: 'ram', expertGb: 8 },
                     link: { mode: 'auto', floorGb: 4 }, ramPledge: 10 * GIB }),
    { mode: 'disk', vramBytes: 2 * GIB });
eq('the address can ask for offload on a link that does not',
    resolveExperts({ url: { mode: 'ram', ramBytes: GIB }, link: { mode: null } }), { mode: 'ram', ramBytes: GIB });
eq('a link made to hold experts on the GPU is not tuned',
    resolveExperts({ personal: { experts: 'disk', expertGb: 8 }, link: { mode: 'resident', floorGb: null } }),
    { mode: 'resident' });

console.log('autoMode: RAM when it fits');
eq('fits exactly', autoMode(4 * GIB, 10 * GIB, 2.5), 'ram');
eq('one byte over', autoMode(4 * GIB + 1, 10 * GIB, 2.5), 'disk');
eq('nothing to hold', autoMode(0, GIB, 2.5), 'ram');

console.log('shareNeed: the readout');
eq('disk needs the experts\' bytes', shareNeed('disk', 40 * GIB, GIB, 2.5), { where: 'disk', bytes: 40 * GIB });
eq('RAM needs them at the upload cost', shareNeed('ram', 40 * GIB, GIB, 2.5), { where: 'ram', bytes: 100 * GIB });
eq('Auto, too big for RAM', shareNeed('auto', 40 * GIB, GIB, 2.5), { where: 'disk', bytes: 40 * GIB });
eq('Auto, small enough', shareNeed('auto', 0.2 * GIB, GIB, 2.5), { where: 'ram', bytes: 0.5 * GIB });

console.log('cacheStops: the slider');
eq('no floor starts at Auto', cacheStops({ minGb: 2, maxGb: 5 }), [null, 2, 3, 4, 5]);
eq('a floor is the first stop', cacheStops({ floorGb: 4, minGb: 2, maxGb: 7 }), [4, 5, 6, 7]);
eq('a floor at the top leaves one stop', cacheStops({ floorGb: 16, minGb: 2, maxGb: 16 }), [16]);

console.log(`\n${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
