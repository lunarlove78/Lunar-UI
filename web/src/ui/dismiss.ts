/**
 * How every small popup here closes: a press anywhere outside it, or Esc.
 *
 * The button that opened it is left to its own click, or that click would
 * close the popup and open it again. Esc is caught on the way down, so it
 * shuts the popup and goes no further -- the lightbox under it, say, stays.
 */

import type { RefObject } from "preact";
import { useEffect } from "preact/hooks";

export function useDismiss(
  box: RefObject<HTMLElement>,
  toggle: HTMLElement | null,
  onClose: () => void,
  /** Esc's first job, when it has one: backing out of a half-typed name. */
  onEscape?: () => boolean,
): void {
  useEffect(() => {
    const away = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target || box.current?.contains(target) || toggle?.contains(target)) return;
      onClose();
    };
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      event.preventDefault();
      if (!onEscape?.()) onClose();
    };
    addEventListener("pointerdown", away, true);
    addEventListener("keydown", key, true);
    return () => {
      removeEventListener("pointerdown", away, true);
      removeEventListener("keydown", key, true);
    };
  }, [toggle, onClose, onEscape]);
}
