import { TagFileEditor } from "./tagfileeditor";
import "../utility.css";

/** A tool strip leaves room for more utilities without advertising empty tools. */
export function UtilityPanel() {
  return <div class="utility">
    <nav class="utility-tools" aria-label="Utilities"><strong>Tag file editor</strong></nav>
    <TagFileEditor />
  </div>;
}
