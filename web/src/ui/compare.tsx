/** Two registered images share one view, with the divider in screen space. */
import { useEffect, useRef, useState } from "preact/hooks";
import type { JobImage } from "../lib/api";
import { diffMap, imagePixels, mapUrl, themeRamp } from "../lib/heatmap";
import { Cross } from "./icons";

export function Compare({ images, onClose }: { images: readonly [JobImage, JobImage]; onClose: () => void }) {
  const [swapped, setSwapped] = useState(false);
  const [horizontal, setHorizontal] = useState(false);
  const [difference, setDifference] = useState(false);
  const [divider, setDivider] = useState(50);
  const [heat, setHeat] = useState("");
  const [error, setError] = useState("");
  const [view, setView] = useState({ zoom: 1, x: 0, y: 0 });
  const held = useRef(view);
  const frame = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDivElement>(null);
  const space = useRef(false);
  const drag = useRef<{ id: number; x: number; y: number; divider: boolean } | null>(null);
  const a = images[swapped ? 1 : 0], b = images[swapped ? 0 : 1];
  const move = (next: typeof view) => { held.current = next; setView(next); };

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    dialog.current?.querySelector<HTMLButtonElement>("button")?.focus();
    const down = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); event.stopImmediatePropagation(); onClose(); }
      if (event.code === "Space" && !(event.target as HTMLElement)?.closest("button")) { space.current = true; event.preventDefault(); }
      if (event.key === "Tab") {
        const buttons = [...(dialog.current?.querySelectorAll<HTMLElement>("button, [tabindex='0']") ?? [])];
        const first = buttons[0], last = buttons[buttons.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    };
    const up = (event: KeyboardEvent) => { if (event.code === "Space") space.current = false; };
    const blur = () => { space.current = false; drag.current = null; };
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
      document.body.style.overflow = overflow;
      previous?.focus();
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setHeat(""); setError("");
    if (difference) void (async () => {
      try {
        const first = await imagePixels(a.url);
        const second = await imagePixels(b.url, first);
        const url = mapUrl(diffMap(first, second), themeRamp());
        if (!cancelled) setHeat(url);
      } catch (error) { if (!cancelled) setError(error instanceof Error ? error.message : "Could not compare images"); }
    })();
    return () => { cancelled = true; };
  }, [difference, a.url, b.url]);

  useEffect(() => {
    const stage = frame.current;
    if (!stage) return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      const old = held.current;
      const zoom = Math.max(1, Math.min(12, old.zoom * Math.exp(-event.deltaY * 0.0015)));
      const rect = stage.getBoundingClientRect();
      const x = event.clientX - rect.left - rect.width / 2;
      const y = event.clientY - rect.top - rect.height / 2;
      const ratio = zoom / old.zoom;
      move(zoom === 1 ? { zoom, x: 0, y: 0 } : { zoom, x: x - (x - old.x) * ratio, y: y - (y - old.y) * ratio });
    };
    stage.addEventListener("wheel", wheel, { passive: false });
    return () => stage.removeEventListener("wheel", wheel);
  }, []);

  const placeDivider = (event: PointerEvent) => {
    const rect = frame.current!.getBoundingClientRect();
    setDivider(Math.max(0, Math.min(100, horizontal ? (event.clientY - rect.top) / rect.height * 100 : (event.clientX - rect.left) / rect.width * 100)));
  };
  const transform = `translate(${view.x}px, ${view.y}px) scale(${view.zoom})`;
  const clipPath = horizontal ? `inset(0 0 ${100 - divider}% 0)` : `inset(0 ${100 - divider}% 0 0)`;
  return (
    <div class="scrim compare-scrim" role="dialog" aria-modal="true" aria-label="Compare cells" ref={dialog}>
      <div class="compare-window">
        <div class="validation-tools">
          <button type="button" class="btn" aria-pressed={!horizontal} onClick={() => setHorizontal(false)}>Vertical</button>
          <button type="button" class="btn" aria-pressed={horizontal} onClick={() => setHorizontal(true)}>Horizontal</button>
          <button type="button" class="btn" onClick={() => setSwapped(!swapped)}>Swap</button>
          <button type="button" class="btn" aria-pressed={difference} onClick={() => setDifference(!difference)}>Difference</button>
          <button type="button" class="btn" onClick={() => move({ zoom: 1, x: 0, y: 0 })}>Reset zoom</button>
          <span class="hint">Wheel: zoom, Space + drag or middle mouse: pan</span>
          <button type="button" class="icon-btn compare-close" aria-label="Close compare" title="Close (Esc)" onClick={onClose}><Cross size={18} /></button>
        </div>
        <div class="compare-stage" ref={frame} tabIndex={0} aria-label="Comparison images"
          onPointerDown={(event) => {
            const isDivider = !!(event.target as HTMLElement).closest(".compare-divider");
            if (!isDivider && event.button !== 1 && !(event.button === 0 && space.current)) return;
            event.preventDefault();
            drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, divider: isDivider };
            event.currentTarget.setPointerCapture(event.pointerId);
            if (isDivider) placeDivider(event);
          }}
          onPointerMove={(event) => {
            const from = drag.current;
            if (!from || from.id !== event.pointerId) return;
            if (from.divider) placeDivider(event);
            else move({ ...held.current, x: held.current.x + event.clientX - from.x, y: held.current.y + event.clientY - from.y });
            from.x = event.clientX; from.y = event.clientY;
          }}
          onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}
          onDblClick={() => move({ zoom: 1, x: 0, y: 0 })}>
          {difference ? heat ? <img src={heat} alt="Luminance difference" draggable={false} style={{ transform }} /> : <p role="status">{error || "Computing difference..."}</p> : <>
            <img src={b.url} alt={b.name} draggable={false} style={{ transform }} />
            <div class="compare-layer" style={{ clipPath }}><img src={a.url} alt={a.name} draggable={false} style={{ transform }} /></div>
            <div class="compare-divider" data-horizontal={horizontal} style={horizontal ? { top: `${divider}%` } : { left: `${divider}%` }}
              role="slider" tabIndex={0} aria-label="Comparison divider" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(divider)} aria-orientation={horizontal ? "vertical" : "horizontal"}
              onKeyDown={(event) => {
                if (["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown", "Home", "End"].includes(event.key)) {
                  event.preventDefault(); event.stopPropagation();
                  setDivider(event.key === "Home" ? 0 : event.key === "End" ? 100 : Math.max(0, Math.min(100, divider + (["ArrowLeft", "ArrowUp"].includes(event.key) ? -2 : 2))));
                }
              }} />
          </>}
        </div>
        <p class="cap">{a.name} / {b.name}{difference ? ", luminance difference" : ""}</p>
      </div>
    </div>
  );
}
