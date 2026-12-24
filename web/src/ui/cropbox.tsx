/** A fixed output frame, or a floating source rectangle, in a fitted view. */
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { centeredFrame, clampFrame, coverScale, frameBox, maxFrameScale, moveRect, rectFromPoints, resizeRect, zoomFrame,
  type CropRect, type FrameView, type Handle } from "../lib/cropbox";
import { Check, Slider } from "./controls";

type Props = {
  src: string; imageW: number; imageH: number;
  onChange: (box: CropRect) => void; onApply?: () => void; disabled?: boolean;
} & ({ mode: "frame"; frameW: number; frameH: number } | { mode: "free"; aspect?: number });
const handles: Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

export function CropBox(props: Props) {
  const { src, imageW: iw, imageH: ih, onChange, onApply, disabled } = props;
  const fw = props.mode === "frame" ? props.frameW : iw;
  const fh = props.mode === "frame" ? props.frameH : ih;
  const stage = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 1, h: 1 });
  const [view, setView] = useState(() => centeredFrame(iw, ih, fw, fh));
  const [box, setBox] = useState<CropRect | null>(null);
  const [locked, setLocked] = useState(false);
  const held = useRef(view);
  const callbacks = useRef({ onChange, disabled });
  callbacks.current = { onChange, disabled };
  const move = (next: FrameView) => {
    held.current = next; setView(next);
    if (props.mode === "frame") callbacks.current.onChange(frameBox(next, iw, ih, fw, fh));
  };
  const draw = (next: CropRect) => {
    setBox(next);
    if (next.right > next.left && next.bottom > next.top) callbacks.current.onChange(next);
  };
  useLayoutEffect(() => {
    move(centeredFrame(iw, ih, fw, fh));
    setBox(null);
  }, [src, iw, ih, fw, fh, props.mode]);
  useEffect(() => {
    const element = stage.current;
    if (!element) return;
    const observer = new ResizeObserver(() => setSize({ w: element.clientWidth, h: element.clientHeight }));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const element = stage.current;
    if (!element || props.mode !== "frame") return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      if (!callbacks.current.disabled) move(zoomFrame(held.current, held.current.scale * Math.exp(-event.deltaY * .0015), iw, ih, fw, fh));
    };
    element.addEventListener("wheel", wheel, { passive: false });
    return () => element.removeEventListener("wheel", wheel);
  }, [iw, ih, fw, fh, props.mode]);

  const fit = Math.max(.0001, Math.min(size.w / fw, size.h / fh) * (props.mode === "frame" ? .82 : .96));
  const ox = (size.w - fw * fit) / 2, oy = (size.h - fh * fit) / 2;
  const aspect = props.mode === "free" && locked ? props.aspect ?? iw / ih : undefined;
  const drag = useRef<{ id: number; x: number; y: number; view: FrameView; box: CropRect | null; handle?: Handle; inside: boolean } | null>(null);
  const point = (event: PointerEvent) => {
    const rect = stage.current!.getBoundingClientRect();
    return { x: (event.clientX - rect.left - ox) / fit, y: (event.clientY - rect.top - oy) / fit };
  };
  const down = (event: PointerEvent) => {
    if (event.button !== 0 || disabled) return;
    event.preventDefault();
    stage.current?.focus();
    stage.current?.setPointerCapture(event.pointerId);
    const p = point(event), target = event.target as HTMLElement;
    drag.current = { id: event.pointerId, ...p, view: held.current, box,
      handle: target.dataset.handle as Handle | undefined, inside: !!target.closest(".cropbox-rect") };
    if (props.mode === "free" && !drag.current.inside) draw(rectFromPoints(p.x, p.y, p.x, p.y, iw, ih));
  };
  const moving = (event: PointerEvent) => {
    const from = drag.current;
    if (!from || from.id !== event.pointerId || disabled) return;
    const p = point(event);
    if (props.mode === "frame") move(clampFrame({ ...from.view, x: from.view.x + p.x - from.x, y: from.view.y + p.y - from.y }, iw, ih, fw, fh));
    else if (from.box && from.handle) draw(resizeRect(from.box, from.handle, p.x, p.y, iw, ih, aspect));
    else if (from.box && from.inside) draw(moveRect(from.box, p.x - from.x, p.y - from.y, iw, ih));
    else draw(rectFromPoints(from.x, from.y, p.x, p.y, iw, ih, aspect));
  };
  const stop = (event: PointerEvent) => {
    if (drag.current?.id === event.pointerId) drag.current = null;
    if (stage.current?.hasPointerCapture(event.pointerId)) stage.current.releasePointerCapture(event.pointerId);
  };
  const minimum = coverScale(iw, ih, fw, fh);
  const maximum = maxFrameScale(minimum);
  const frame = props.mode === "frame";
  const selection = frame ? { left: 0, top: 0, right: fw, bottom: fh } : box;
  return <div class="cropbox-root">
    <div class="cropbox-stage" ref={stage} tabIndex={0} aria-label={frame ? "Drag image under crop frame" : "Draw, move or resize crop rectangle"}
      onPointerDown={down} onPointerMove={moving} onPointerUp={stop} onPointerCancel={stop}
      onKeyDown={(event) => {
        if (event.key === "Enter" && !disabled && (frame || (box && box.right > box.left && box.bottom > box.top))) {
          event.preventDefault(); event.stopPropagation(); onApply?.();
        }
      }}>
      <img class="cropbox-image" src={src} alt="Crop preview" draggable={false}
        style={{ left: ox + (frame ? view.x : 0) * fit, top: oy + (frame ? view.y : 0) * fit,
          width: iw * fit * (frame ? view.scale : 1), height: ih * fit * (frame ? view.scale : 1) }} />
      {selection ? <>
        <svg class="cropbox-shade" width={size.w} height={size.h} aria-hidden="true">
          <path fill-rule="evenodd" d={`M0 0H${size.w}V${size.h}H0Z M${ox + selection.left * fit} ${oy + selection.top * fit}V${oy + selection.bottom * fit}H${ox + selection.right * fit}V${oy + selection.top * fit}Z`} />
        </svg>
        <div class={`cropbox-rect${frame ? " cropbox-fixed" : ""}`} style={{ left: ox + selection.left * fit, top: oy + selection.top * fit,
          width: (selection.right - selection.left) * fit, height: (selection.bottom - selection.top) * fit }}>
          {!frame ? handles.map((h) => <span key={h} class="cropbox-handle" data-handle={h} />) : null}
        </div>
      </> : null}
    </div>
    {frame ? <Slider label="Scale" value={view.scale} min={minimum} max={maximum} step={.01} disabled={disabled || minimum === maximum}
      onChange={(scale) => move(zoomFrame(view, scale, iw, ih, fw, fh))} /> :
      <Check label="Lock aspect" checked={locked} onChange={setLocked} />}
  </div>;
}
