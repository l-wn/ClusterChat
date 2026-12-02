import { existsSync, readFileSync } from 'node:fs';
import { win32 } from 'node:path';
import { shellQuote } from '../../web/room.js';

export { shellQuote };

// Claude Code, through the Anthropic protocol, authenticating with the local
// bridge's per-session bearer token.
//
// Every model Claude Code might pick is pointed at the cluster's: the main
// one, the aliases (haiku runs its background work), and subagents. The
// names are Claude Code's (code.claude.com/docs/en/model-config);
// ANTHROPIC_SMALL_FAST_MODEL is kept for versions from before
// ANTHROPIC_DEFAULT_HAIKU_MODEL replaced it.
export function claudeEnv(url, info, token = null) {
    const m = info.id;
    return {
        ANTHROPIC_BASE_URL: url,
        ...(token ? { ANTHROPIC_AUTH_TOKEN: token } : {}),
        ANTHROPIC_MODEL: m,
        ANTHROPIC_DEFAULT_HAIKU_MODEL: m,
        ANTHROPIC_DEFAULT_SONNET_MODEL: m,
        ANTHROPIC_DEFAULT_OPUS_MODEL: m,
        CLAUDE_CODE_SUBAGENT_MODEL: m,
        ANTHROPIC_SMALL_FAST_MODEL: m,
    };
}

// Escape an argument for a Windows .cmd/.bat file invoked via `cmd.exe /d /s /c`
// with `windowsVerbatimArguments: true`. Applies Windows CRT quoting followed
// by double `^` escaping of cmd.exe metacharacters (one layer consumed by the
// outer cmd.exe, one by the batch script expanding %*).
function escapeCmdBatchArg(arg) {
    const raw = String(arg);
    if (/[\r\n\0]/.test(raw)) {
        throw new Error('argument contains a control character that cannot be passed safely to a Windows batch script');
    }
    let s = `"${raw.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\*)$/, '$1$1')}"`;
    const escapeMeta = (str) => str.replace(/([()%!^"<>&|])/g, '^$1');
    return escapeMeta(escapeMeta(s));
}

// Extract the target of an npm/yarn/pnpm Windows .cmd passthrough shim if it
// forwards `%*` to a local `.exe` or `.js`/`.cjs`/`.mjs` relative to `%dp0%` / `%~dp0%`.
function parseCmdShim(cmdPath, text, exists) {
    const dir = win32.dirname(cmdPath);
    const exeMatch = /"%(?:~)?dp0%[\\/]([^"\r\n%]+?\.exe)"\s+%\*/i.exec(text);
    if (exeMatch) {
        const exe = win32.resolve(dir, exeMatch[1]);
        if (exists(exe)) return { kind: 'exe', dir, target: exe };
    }
    const jsMatch = /"%(?:~)?dp0%[\\/]([^"\r\n%]+?\.(?:c|m)?js)"\s+%\*/i.exec(text);
    if (jsMatch) {
        const script = win32.resolve(dir, jsMatch[1]);
        if (exists(script)) return { kind: 'js', dir, target: script };
    }
    return null;
}

// Resolve how to spawn `claude` without passing raw user arguments through
// `shell: true`. On Windows, prefers direct `.exe`/`.com` execution, unwraps
// passthrough `.cmd` shims (pointing at a `.exe` or `.js` entry point) to run
// directly with `shell: false`, and only falls back to `ComSpec /v:off /d /s /c`
// with strict batch escaping for custom `.cmd`/`.bat` scripts.
export function resolveClaudeSpawn(rest, {
    platform = process.platform,
    env = process.env,
    execPath = process.execPath,
    exists = existsSync,
    readFile = (p) => readFileSync(p, 'utf8'),
} = {}) {
    if (platform !== 'win32') {
        return { command: 'claude', args: rest, options: { shell: false } };
    }
    const pathVal = env.PATH ?? env.Path ?? '';
    const dirs = pathVal.split(';').map((d) => d.trim().replace(/^"(.*)"$/, '$1')).filter(Boolean);
    const exts = (env.PATHEXT ?? '.COM;.EXE;.BAT;.CMD')
        .split(';')
        .map((e) => e.trim().toLowerCase())
        .filter((e) => /^\.[a-z0-9]+$/.test(e));
    const orderedExts = exts.length ? exts : ['.com', '.exe', '.bat', '.cmd'];

    let resolved = null;
    let resolvedExt = '';
    for (const dir of dirs) {
        for (const ext of orderedExts) {
            const candidate = win32.join(dir, `claude${ext}`);
            if (exists(candidate)) {
                resolved = candidate;
                resolvedExt = ext;
                break;
            }
        }
        if (resolved) break;
    }

    if (!resolved) {
        const err = new Error('spawn claude ENOENT');
        err.code = 'ENOENT';
        throw err;
    }

    if (resolvedExt === '.exe' || resolvedExt === '.com') {
        return { command: resolved, args: rest, options: { shell: false } };
    }

    if (resolvedExt === '.cmd' || resolvedExt === '.bat') {
        let shimText = null;
        try { shimText = readFile(resolved); } catch { /* fall through to batch launch */ }
        if (shimText != null) {
            const shim = parseCmdShim(resolved, shimText, exists);
            if (shim?.kind === 'exe') {
                return { command: shim.target, args: rest, options: { shell: false } };
            }
            if (shim?.kind === 'js') {
                const localNode = win32.join(shim.dir, 'node.exe');
                const nodeBin = exists(localNode) ? localNode : execPath;
                return { command: nodeBin, args: [shim.target, ...rest], options: { shell: false } };
            }
        }
        if (/[\r\n\0"%]/.test(resolved)) {
            throw new Error(`unsafe characters in resolved batch path: ${resolved}`);
        }
        const comspec = env.ComSpec || env.COMSPEC || 'cmd.exe';
        const line = [`"${resolved}"`, ...rest.map(escapeCmdBatchArg)].join(' ');
        return {
            command: comspec,
            args: ['/v:off', '/d', '/s', '/c', `"${line}"`],
            options: { shell: false, windowsVerbatimArguments: true },
        };
    }

    return { command: resolved, args: rest, options: { shell: false } };
}

export default {
    name: 'claude-code',
    label: 'Claude Code',
    protocol: 'anthropic',
    agent: /claude-cli|claude-code/i,      // its User-Agent, for the request log
    // On connect's screen: the launcher, which sets all of the above.
    brief: ({ run }) => run('claude'),
    // `clusterchat setup claude-code`: the same, as one line to paste.
    setup: (url, info, token = null) => `${Object.entries(claudeEnv(url, info, token)).map(([k, v]) => `${k}=${shellQuote(v)}`).join(' ')} claude`,
};
