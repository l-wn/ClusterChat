// Render the coding-agent demo (index.html here) to a gif, one frame at a
// time: each frame calls the page's renderAt(t) and takes a screenshot, so the
// result does not depend on how fast this machine is.
//
//   node tools/agent-demo/render.mjs [--page index.html] [--out docs/img/agents.gif]
//                                    [--fps 15] [--still 12000 --out frame.png]
//
// index.html is the four coding agents (docs/img/agents.gif); mixed.html is
// the landing demo with two agents among the chats (docs/img/demo-agents.gif).
//
// Needs Chrome (tools/harness/cdp.mjs finds it) and ffmpeg.

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { launch } from '../harness/cdp.mjs';

const ROOT = fileURLToPath(new URL('../..', import.meta.url));
const arg = (name, dflt) => {
    const i = process.argv.indexOf(`--${name}`);
    return i < 0 ? dflt : process.argv[i + 1];
};
const pageName = arg('page', 'index.html');
const out = arg('out', join(ROOT, 'docs/img', pageName === 'mixed.html' ? 'demo-agents.gif' : 'agents.gif'));
const fps = Number(arg('fps', 15));
const still = arg('still', null);

const chrome = await launch();
try {
    const page = pathToFileURL(fileURLToPath(new URL(pageName, import.meta.url))).href;
    const tab = await chrome.tab(page);
    const send = (m, p) => chrome.browser.send(m, p, tab.sessionId);
    await send('Emulation.setDeviceMetricsOverride', { width: 1152, height: 800, deviceScaleFactor: 1, mobile: false });
    await tab.waitFor('typeof window.renderAt === "function" && document.fonts.status === "loaded"');
    const box = JSON.parse(await tab.eval(
        'JSON.stringify((({ x, y, width, height }) => ({ x, y, width, height }))(document.querySelector(".stage").getBoundingClientRect()))'));
    const clip = { ...box, scale: 1 };
    const shot = async (t) => {
        await tab.eval(`renderAt(${t}); new Promise((r) => requestAnimationFrame(() => r(1)))`);
        const { data } = await send('Page.captureScreenshot', { format: 'png', clip });
        return Buffer.from(data, 'base64');
    };

    if (still != null) {
        writeFileSync(out, await shot(Number(still)));
    } else {
        const loop = Number(await tab.eval('window.LOOP_MS'));
        const dir = mkdtempSync(join(tmpdir(), 'agent-demo-'));
        const n = Math.round((loop / 1000) * fps);
        for (let i = 0; i < n; i++) {
            writeFileSync(join(dir, `f${String(i).padStart(4, '0')}.png`), await shot((i * 1000) / fps));
            if (i % 30 === 0) process.stdout.write(`frame ${i}/${n}\r`);
        }
        // One palette for the whole loop, so colours do not flicker between frames.
        execFileSync('ffmpeg', ['-v', 'error', '-y', '-framerate', String(fps), '-i', join(dir, 'f%04d.png'),
            '-vf', 'split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=none',
            '-loop', '0', out], { stdio: 'inherit' });
        rmSync(dir, { recursive: true, force: true });
    }
    console.log(`wrote ${out}`);
} finally {
    await chrome.close();
    process.exit(process.exitCode ?? 0);  // cdp.mjs leaves handles open
}
