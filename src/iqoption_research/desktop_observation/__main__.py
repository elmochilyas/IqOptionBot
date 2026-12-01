"""One-shot passive desktop diagnostic; never sends input or broker messages."""

from __future__ import annotations

import json
import time

from iqoption_research.desktop_observation.contracts import AccountMode
from iqoption_research.desktop_observation.windows_adapter import WindowsDesktopAdapter


def main() -> None:
    adapter = WindowsDesktopAdapter()
    snapshots = []
    # Account recognition requires fresh agreeing frames. Repeat read-only
    # captures until agreement is reached or the bounded attempt limit expires.
    for index in range(4):
        snapshot = adapter.observe()
        adapter.journal.append_snapshot(snapshot)
        snapshots.append(snapshot)
        if (
            index + 1 >= adapter.account_min_frames
            and snapshot.account_mode is not AccountMode.UNKNOWN
        ):
            break
        if index < 3:
            time.sleep(0.5)
    final = snapshots[-1]
    print(
        json.dumps(
            {
                "genuine_execution_enabled": False,
                "interaction_enabled": False,
                "frames_observed": len(snapshots),
                "observed_account_modes": [item.account_mode.value for item in snapshots],
                "observation": final.to_dict(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
