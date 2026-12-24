/**
 * The empty well that takes a picture: drop it, click to pick one, or paste.
 *
 * img2img, Extras and PNG Info all start the same way -- one column-wide
 * dashed box asking for an image -- and all three got it wrong in the same
 * three places when it was written three times: a drag that carries no files
 * must not be swallowed, the file input must be cleared so picking the same
 * file twice still fires, and a paste can carry text instead of a file.
 */

import { useRef } from "preact/hooks";
import { DropImage } from "./icons";

/** The first image in a file list, or null. */
export function firstImage(items: FileList | null | undefined): File | null {
  if (!items) return null;
  for (const file of Array.from(items)) {
    if (file.type.startsWith("image/")) return file;
  }
  return null;
}

/** True while a drag carrying files is in flight. */
export function carriesFiles(event: DragEvent): boolean {
  const types = event.dataTransfer?.types;
  return !!types && Array.from(types).includes("Files");
}

export function ImageWell({
  label,
  onFile,
  onText,
}: {
  /** What the well says, and what a screen reader hears. */
  label: string;
  onFile: (file: File) => void;
  /** Given, a paste of plain text goes here instead of being ignored. */
  onText?: (text: string) => void;
}) {
  const picker = useRef<HTMLInputElement>(null);

  const take = (file: File | null) => {
    if (file) onFile(file);
  };

  return (
    <div
      class="srcwell"
      tabIndex={0}
      role="button"
      aria-label={label}
      title={label}
      onClick={() => picker.current?.click()}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          picker.current?.click();
        }
      }}
      onDragOver={(event) => {
        if (!carriesFiles(event)) return;
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      }}
      onDrop={(event) => {
        event.preventDefault();
        take(firstImage(event.dataTransfer?.files));
      }}
      onPaste={(event) => {
        const image = firstImage(event.clipboardData?.files);
        if (image) {
          event.preventDefault();
          take(image);
          return;
        }
        if (!onText) return;
        const text = event.clipboardData?.getData("text") ?? "";
        if (text.trim()) {
          event.preventDefault();
          onText(text);
        }
      }}
    >
      <DropImage size={22} />
      <span>{label}</span>
      <input
        ref={picker}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        hidden
        onChange={(event) => {
          const input = event.currentTarget as HTMLInputElement;
          take(firstImage(input.files));
          input.value = "";
        }}
      />
    </div>
  );
}
