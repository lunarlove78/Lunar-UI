/** The native dialog belongs to the server computer, so remote clients hide it. */
import { get, isMissing, optional, post } from "./api";

let availability: Promise<boolean> | undefined;
export function folderPickerAvailable(): Promise<boolean> {
  return availability ??= optional(() => get<{ available: boolean }>("/pick-folder"))
    .then((answer) => !isMissing(answer) && answer.available)
    .catch(() => { availability = undefined; return false; });
}

export async function pickFolder(start = ""): Promise<string | null> {
  return (await post<{ path: string | null }>("/pick-folder", { start })).path;
}
