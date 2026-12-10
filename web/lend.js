// The lending slider and the model bar's preview, shared by the pre-join
// screen (welcome.js), the Your GPU drawer (peer.js), and the create page
// (create.js).

import { place } from './split.js';

export const MAX_GB = 32;          // default slider upper bound before detection
export const DEFAULT_GB = 4;

// "4gb" -> 4. Blank and anything unreadable -> null.
export function limitGb(limit) {
    const m = /^(\d+(?:\.\d+)?)\s*(gb|gib)?$/i.exec(String(limit ?? '').trim());
    return m ? Math.round(Number(m[1])) : null;
}

// The range a new tab ends up holding with `n` pieces: the server's place()
// for the minimum claim, then growth toward the side with fewer copies,
// alternating when both sides have the same (as engine.js's #growClaim()).
// `held` is the copies of each piece that can run now.
export function previewRange(claims, held, L, floor, n) {
    const f = Math.min(Math.max(1, floor || 1), L);
    if (n < f) return null;
    let lo = place(claims, f, L, { spread: true }), hi = lo + f, side = 'left';
    while (hi - lo < n) {
        const canLeft = lo > 0, canRight = hi < L;
        if (!canLeft && !canRight) break;
        const left = canLeft ? held[lo - 1] : Infinity;
        const right = canRight ? held[hi] : Infinity;
        const dir = !canLeft ? 'right' : !canRight ? 'left'
            : left < right ? 'left' : right < left ? 'right' : side;
        if (dir === 'left') lo--; else hi++;
        side = dir === 'left' ? 'right' : 'left';
    }
    return [lo, hi];
}

// One cell per piece in `bar`, rebuilt when the count changes.
export function cellsFor(bar, L) {
    if (bar.childElementCount !== L) {
        bar.replaceChildren(...Array.from({ length: L }, (_, x) => {
            const cell = document.createElement('i');
            cell.style.setProperty('--i', x);        // its place in the full-bar wave
            return cell;
        }));
        bar.style.setProperty('--n', L);
    }
    return [...bar.children];
}

function toggleClass(el, cls, on) {
    if (!el?.classList) return;
    if (typeof el.classList.toggle === 'function') el.classList.toggle(cls, on);
    else if (on) el.classList.add(cls);
    else el.classList.remove(cls);
}

// Wire a finite lending slider: `bar` the track, `fill` the part up to the
// value, `handle` the knob (role="slider"), `out` the number shown. Drag or
// click the track, or use the arrow keys on the handle. Calls onChange(gb) on
// every change.
//
// Every lender must have a finite, hardware-grounded GB limit (no "No limit" /
// Infinity stop). `hi` can be updated dynamically via `setRange()` / `setMax()`
// as GPU detection resolves or the user unlocks the Danger Zone, and `lock()` /
// `unlock()` gate the slider for browsers that can't lend or hide the GPU.
//
// `lo` is the lowest amount offered. The pre-join screens start at 0, which
// means "don't lend"; the Your GPU drawer starts at 1, because stopping is
// its own button there.
export function lendSlider({ bar, fill, handle, out, value = DEFAULT_GB,
                             lo = 0, hi = MAX_GB, dangerFrom = null,
                             onChange = () => {} }) {
    let minGb = Math.max(0, Math.round(lo));
    let maxGb = Math.max(minGb, Math.round(Number.isFinite(hi) ? hi : MAX_GB));
    let warnAt = Number.isFinite(dangerFrom) ? dangerFrom : null;
    const clamp = (v) => Math.max(minGb, Math.min(maxGb, Math.round(Number.isFinite(v) ? v : maxGb)));
    const label = () => (gb ? `${gb} GB` : 'None');
    let gb = clamp(value);
    let locked = false;
    let lockedText = null;

    const show = () => {
        out.textContent = locked && lockedText != null ? lockedText : label();
        const span = maxGb - minGb;
        const pct = span > 0 ? ((gb - minGb) / span) * 100 : (gb > 0 ? 100 : 0);
        fill.style.width = `${pct}%`;
        handle.setAttribute('aria-valuemin', String(minGb));
        handle.setAttribute('aria-valuemax', String(maxGb));
        handle.setAttribute('aria-valuenow', String(gb));
        handle.setAttribute('aria-valuetext', locked && lockedText != null ? lockedText : (gb ? `${gb} GB` : 'none'));
        const over = !locked && warnAt != null && gb > warnAt;
        toggleClass(bar, 'over-safe', over);
        const showMark = !locked && warnAt != null && span > 0 && warnAt > minGb && warnAt < maxGb;
        toggleClass(bar, 'has-danger', showMark);
        if (showMark) bar.style?.setProperty?.('--safe-pct', `${((warnAt - minGb) / span) * 100}%`);
    };

    // `notify` is false when the value is being brought in from elsewhere (the
    // drawer's backing field), so syncing cannot loop back into onChange.
    const apply = (v, notify = true) => {
        if (locked) return;
        const next = clamp(v);
        if (next === gb) return;
        gb = next;
        show();
        if (notify) onChange(gb);
    };

    const fromPointer = (e) => {
        const r = bar.getBoundingClientRect();
        if (!(r.width > 0)) return;
        apply(minGb + ((e.clientX - r.left) / r.width) * (maxGb - minGb));
    };

    bar.addEventListener('pointerdown', (e) => {
        if (locked) return;
        bar.setPointerCapture(e.pointerId);
        bar.classList.add('dragging');
        fromPointer(e);
        handle.focus({ preventScroll: true });
    });
    bar.addEventListener('pointermove', (e) => { if (bar.hasPointerCapture(e.pointerId)) fromPointer(e); });
    const stop = () => bar.classList.remove('dragging');
    bar.addEventListener('pointerup', stop);
    bar.addEventListener('pointercancel', stop);
    handle.addEventListener('keydown', (e) => {
        if (locked) return;
        const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 4, PageDown: -4 }[e.key];
        if (step) { e.preventDefault(); apply(gb + step); }
        else if (e.key === 'Home') { e.preventDefault(); apply(minGb); }
        else if (e.key === 'End') { e.preventDefault(); apply(maxGb); }
    });
    show();

    return {
        get value() { return gb; },
        get min() { return minGb; },
        get max() { return maxGb; },
        get locked() { return locked; },
        // Bring the knob to a value decided elsewhere, without calling back.
        set(v) { apply(v, false); },
        setRange({ lo: nextLo = minGb, hi: nextHi = maxGb, value: nextVal,
                   dangerFrom: nextDanger = warnAt, notify = false } = {}) {
            const prev = gb;
            minGb = Math.max(0, Math.round(nextLo));
            maxGb = Math.max(minGb, Math.round(Number.isFinite(nextHi) ? nextHi : MAX_GB));
            warnAt = Number.isFinite(nextDanger) ? nextDanger : null;
            gb = locked ? minGb : clamp(nextVal !== undefined ? nextVal : gb);
            show();
            if (!locked && notify && gb !== prev) onChange(gb);
        },
        setMax(nextHi, opts = {}) {
            this.setRange({ hi: nextHi, ...opts });
        },
        lock(text = null) {
            lockedText = text;
            gb = minGb;
            locked = true;
            bar.classList.add('locked');
            handle.setAttribute('aria-disabled', 'true');
            handle.tabIndex = -1;
            show();
        },
        unlock(nextVal = undefined) {
            locked = false;
            lockedText = null;
            bar.classList.remove('locked');
            handle.removeAttribute?.('aria-disabled');
            handle.tabIndex = 0;
            if (nextVal !== undefined) gb = clamp(nextVal);
            else gb = clamp(gb);
            show();
        },
    };
}
