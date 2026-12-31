import { useEffect, useState, type ReactNode } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Copy, Minus, Square, X } from "lucide-react";
import logoUrl from "../../../assets/icons/sludgemu128.png";

/** Tauri hit-tests the actual event target. Only the brand and unused chrome
 * are drag regions: route buttons and native window controls stay interactive. */
export function Titlebar({ navigation }: { navigation: ReactNode }) {
  const [maximized, setMaximized] = useState(false);

  useEffect(() => {
    const win = getCurrentWindow();
    let unlisten: (() => void) | undefined;
    let cancelled = false;
    win
      .isMaximized()
      .then((value) => {
        if (!cancelled) setMaximized(value);
      })
      .catch(() => undefined);
    win
      .onResized(() => {
        win
          .isMaximized()
          .then((value) => {
            if (!cancelled) setMaximized(value);
          })
          .catch(() => undefined);
      })
      .then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      if (unlisten) unlisten();
    };
  }, []);

  const win = getCurrentWindow();
  return (
    <header
      data-tauri-drag-region
      className="launcher-titlebar"
    >
      <div className="launcher-brand" data-tauri-drag-region>
        <img src={logoUrl} alt="" draggable={false} />
        <span data-tauri-drag-region>sludgemu</span>
      </div>
      {navigation}
      <div className="launcher-drag-space" data-tauri-drag-region />
      <div className="launcher-window-controls" role="group" aria-label="Window controls">
        <button type="button" className="launcher-window-control"
          aria-label="Minimize"
          title="Minimize"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={() => void win.minimize().catch(() => undefined)}
        >
          <Minus aria-hidden="true" size={14} />
        </button>
        <button type="button" className="launcher-window-control"
          aria-label={maximized ? "Restore" : "Maximize"}
          title={maximized ? "Restore" : "Maximize"}
          onMouseDown={(e) => e.stopPropagation()}
          onClick={() => void win.toggleMaximize().catch(() => undefined)}
        >
          {maximized ? <Copy aria-hidden="true" size={12} /> : <Square aria-hidden="true" size={12} />}
        </button>
        <button type="button" className="launcher-window-control launcher-window-close"
          aria-label="Close"
          title="Close"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={() => void win.close().catch(() => undefined)}
        >
          <X aria-hidden="true" size={15} />
        </button>
      </div>
    </header>
  );
}
