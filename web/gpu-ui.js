// Shared GPU hardware card, high-VRAM stability warning, and Danger Zone
// disclosure widgets used by welcome.js, peer.js (Your GPU drawer), and
// create.js.
//
// Pure and DOM-free at import time (touches `document` only inside mount*).

import { VRAM_TIERS, MAC_RAM_TIERS, HIGH_VRAM_WARN_GB } from './gpu-detect.js';

export function highVramWarning(gb) {
    if (!(gb > HIGH_VRAM_WARN_GB)) return '';
    return `Allocating over ${HIGH_VRAM_WARN_GB} GB in a browser tab is not recommended: WebGPU `
        + 'and OS memory limits can still drop the GPU or slow the whole system. Start lower unless '
        + 'your cluster needs it.';
}

function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
        if (k === 'className') node.className = v;
        else if (k === 'textContent') node.textContent = v;
        else if (k === 'type') node.type = v;
        else if (k.startsWith('aria-') || k.startsWith('data-')) node.setAttribute(k, String(v));
        else node[k] = v;
    }
    for (const c of children) {
        if (c == null || c === false) continue;
        node.append(typeof c === 'string' ? c : c);
    }
    return node;
}

function makeHelpDetails(isApple) {
    const details = el('details', { className: 'gpu-help' });
    details.append(el('summary', { textContent: 'How do I check?' }));
    const list = el('ul');
    if (isApple) {
        list.append(el('li', { textContent: 'macOS: Apple menu → About This Mac → Memory.' }));
    } else {
        list.append(
            el('li', { textContent: 'Windows: Task Manager → Performance → GPU → Dedicated GPU memory.' }),
            el('li', { textContent: 'macOS: Apple menu → About This Mac → Memory.' }),
            el('li', { textContent: 'Linux: Run nvidia-smi in a terminal, or check System Info → Graphics.' }),
        );
    }
    details.append(list);
    return details;
}

// Mount the GPU hardware status + 1-click capacity/tier picker inside `root`.
// `onPick()` is called after a user selection is saved to `hardwareStore`, so
// the caller can recompute its GpuReport and update slider bounds.
export function mountHardwareCard(root, { hardwareStore, onPick = () => {} } = {}) {
    let current = null;
    let editing = false;

    function pickTier(tier) {
        if (!current) return;
        hardwareStore?.set(current.gpuKey, { capacityGb: tier.capacityGb, kind: tier.kind });
        editing = false;
        onPick();
    }

    function pickNumeric(gb, kind) {
        if (!current) return;
        hardwareStore?.set(current.gpuKey, { capacityGb: gb, kind });
        editing = false;
        onPick();
    }

    function renderTierChips(tiers, selectedKind, selectedGb) {
        const wrap = el('div', { className: 'gpu-chips', role: 'group', 'aria-label': 'Select GPU memory' });
        for (const t of tiers) {
            const active = selectedKind === t.kind && selectedGb === t.capacityGb;
            const btn = el('button', {
                type: 'button',
                className: `gpu-chip${active ? ' on' : ''}`,
                textContent: t.label,
                'aria-pressed': String(active),
            });
            btn.addEventListener('click', () => pickTier(t));
            wrap.append(btn);
        }
        return wrap;
    }

    function render() {
        if (!root) return;
        if (!current) {
            root.replaceChildren();
            root.hidden = true;
            return;
        }
        root.hidden = false;
        const r = current;
        const isApple = r.vendorHint === 'apple' || r.kind === 'unified';
        const nodes = [];

        if (r.state === 'no-gpu') {
            nodes.push(el('p', {
                className: 'gpu-line muted',
                textContent: "No lendable WebGPU GPU found. You can still chat; lending needs desktop Chrome, Edge, or Safari 26.",
            }));
            root.replaceChildren(...nodes);
            return;
        }

        if (r.state === 'masked') {
            const prompt = r.vendorMismatch
                ? `WebGPU is using a different GPU (${r.vendorMismatch.webgpuVendor.toUpperCase()}) than WebGL (${r.vendorMismatch.webglName}). Pick your active GPU's memory to unlock lending:`
                : r.softwareWebgl
                    ? "WebGL is on a software renderer, so your GPU model can't be auto-detected. Pick your GPU memory to unlock lending:"
                    : isApple
                        ? "Your browser hides your Mac's memory. Pick your unified RAM to unlock lending:"
                        : 'Your browser hides your GPU model. Pick your GPU memory (VRAM) to unlock lending:';
            nodes.push(
                el('p', { className: 'gpu-line warn', textContent: prompt }),
                renderTierChips(isApple ? MAC_RAM_TIERS : VRAM_TIERS, null, null),
            );
            if (r.vendorMismatch && r.isWindows) {
                nodes.push(el('p', {
                    className: 'gpu-note',
                    textContent: 'Want to use your dedicated GPU? Set this browser to High Performance in Windows Graphics Settings.',
                }));
            }
            nodes.push(makeHelpDetails(isApple));
            root.replaceChildren(...nodes);
            return;
        }

        // Header line with detected name, assumed/confirmed capacity, and safe
        // cap. The unrestricted "Change" tier picker is shown ONLY when the
        // browser originally hid/masked the GPU (`wasMasked`), so positively
        // detected cards or iGPUs cannot bypass Danger Zone friction.
        const head = el('div', { className: 'gpu-head' });
        const summary = el('span', { className: 'gpu-summary' });
        const nameEl = el('b', { textContent: r.displayName });

        if (r.state === 'integrated') {
            summary.append(nameEl, ` · Shared memory · Safe limit ${r.safeMaxGb} GB`);
        } else if (r.state === 'ambiguous') {
            const unit = r.choiceKind === 'ram' ? 'GB RAM' : 'GB VRAM';
            const prefix = r.hasOverride ? '' : 'Assuming ';
            summary.append(nameEl, ` · ${prefix}${r.capacityGb} ${unit} · Safe limit ${r.safeMaxGb} GB`);
        } else {
            const capText = r.kind === 'unified'
                ? `${r.capacityGb} GB RAM`
                : `${r.capacityGb} GB VRAM`;
            const showCap = !r.displayName.includes(`${r.capacityGb} GB`);
            summary.append(nameEl, showCap ? ` (${capText})` : '', ` · Safe limit ${r.safeMaxGb} GB`);
        }

        head.append(summary);
        if (r.wasMasked) {
            const changeBtn = el('button', {
                type: 'button',
                className: 'inline-link',
                textContent: editing ? 'Done' : 'Change',
            });
            changeBtn.addEventListener('click', () => { editing = !editing; render(); });
            head.append(changeBtn);
        }
        nodes.push(head);

        // Inline 1-click SKU / Apple RAM chips for ambiguous cards.
        if (r.state === 'ambiguous' && r.choices?.length && !editing) {
            const kind = r.choiceKind === 'ram' ? 'unified' : 'discrete';
            const hint = r.choiceKind === 'ram' ? 'Mac unified memory:' : 'Your card size:';
            const row = el('div', { className: 'gpu-chips-row' });
            row.append(el('span', { className: 'gpu-chips-label', textContent: hint }));
            const wrap = el('div', { className: 'gpu-chips', role: 'group', 'aria-label': hint });
            for (const gb of r.choices) {
                const active = r.capacityGb === gb && r.kind === kind;
                const btn = el('button', {
                    type: 'button',
                    className: `gpu-chip${active ? ' on' : ''}`,
                    textContent: `${gb} GB`,
                    'aria-pressed': String(active),
                });
                btn.addEventListener('click', () => pickNumeric(gb, kind));
                wrap.append(btn);
            }
            row.append(wrap);
            nodes.push(row);
        }

        // Integrated GPU warnings + Windows hybrid-laptop tip.
        if (r.state === 'integrated') {
            nodes.push(el('p', {
                className: 'gpu-note warn',
                textContent: 'Shared system memory: lending past the safe limit can freeze apps or crash this tab.',
            }));
            if (r.isWindows) {
                nodes.push(el('p', {
                    className: 'gpu-note',
                    textContent: 'Laptop with a dedicated GPU? Set this browser to High Performance in Windows Graphics Settings.',
                }));
            }
        }

        // Learned crash ceiling notice when it caps safeMaxGb or hardMaxGb.
        if (r.cappedByCeiling && r.learnedCeilingBytes) {
            nodes.push(el('p', {
                className: 'gpu-note warn',
                textContent: `Capped at ${(r.learnedCeilingBytes / 2 ** 30).toFixed(1)} GiB after a previous GPU crash. Reset the learned cap in Your GPU to raise it.`,
            }));
        }

        // Expanded override picker when user clicks "Change" (only for masked GPUs).
        if (editing && r.wasMasked) {
            nodes.push(
                renderTierChips(isApple ? MAC_RAM_TIERS : VRAM_TIERS, r.kind, r.capacityGb),
                makeHelpDetails(isApple),
            );
        }

        root.replaceChildren(...nodes);
    }

    return {
        update(report) {
            current = report;
            render();
        },
        closeEditor() {
            editing = false;
            render();
        },
    };
}

// Mount the collapsed Danger Zone disclosure plus a visible high-VRAM stability
// warning banner (always shown when lending > 32 GB, even within safeMaxGb).
export function mountDangerZone(root, { onToggle = () => {} } = {}) {
    if (!root) {
        return {
            update() {},
            isUnlocked: () => false,
            setUnlocked() {},
            setHighWarning() {},
            reset() {},
        };
    }

    const highWarn = el('p', { className: 'vram-warn', hidden: true });
    const details = el('details', { className: 'danger-zone', hidden: true });
    const summary = el('summary', { textContent: 'Push past safe limit (advanced / risky)' });
    const body = el('div', { className: 'danger-body' });
    const warnCopy = el('p', { className: 'danger-copy' });
    const checkLabel = el('label', { className: 'danger-check' });
    const checkbox = el('input', { type: 'checkbox' });
    const checkText = el('span', { textContent: 'I understand this may crash my GPU or slow other apps' });
    checkLabel.append(checkbox, checkText);
    body.append(warnCopy, checkLabel);
    details.append(summary, body);
    root.replaceChildren(highWarn, details);

    let report = null;

    checkbox.addEventListener('change', () => {
        onToggle(checkbox.checked);
    });

    return {
        update(nextReport) {
            report = nextReport;
            const canPush = !!(report && report.canLend && !report.needsHardwarePick
                && report.hardMaxGb > report.safeMaxGb);
            details.hidden = !canPush;
            if (!canPush) {
                checkbox.checked = false;
                details.open = false;
                return;
            }
            const ceilingHint = report.cappedByCeiling
                ? ' Your GPU previously crashed above this cap — reset the learned cap in Your GPU to raise it further.'
                : '';
            const memWord = report.kind === 'unified' ? 'unified RAM'
                : report.kind === 'integrated' ? 'shared system RAM' : 'VRAM';
            warnCopy.textContent = `Going past ${report.safeMaxGb} GB (up to ${report.hardMaxGb} GB of your ${memWord}) `
                + 'leaves little room for your OS and browser. This can cause stuttering, black screens, or a '
                + `WebGPU device loss that wipes loaded weights.${ceilingHint}`;
        },
        isUnlocked: () => !details.hidden && checkbox.checked,
        setUnlocked(on) {
            checkbox.checked = !!on;
            if (on) details.open = true;
        },
        setHighWarning(gb) {
            const msg = highVramWarning(gb);
            highWarn.textContent = msg;
            highWarn.hidden = !msg;
        },
        reset() {
            checkbox.checked = false;
            details.open = false;
            highWarn.textContent = '';
            highWarn.hidden = true;
        },
    };
}
